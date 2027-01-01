"""Phase 6E.0 quota ledger, authorization, Retry-After and attempt recovery. Offline: no provider is contacted.

Shared-ledger tests run against a temporary local PostgreSQL cluster (``initdb``/``pg_ctl`` on a random port in a
temporary directory). They are marked ``shared_quota``; set ARCHWATCH_REQUIRE_SHARED_QUOTA=1 to fail instead of skip
when PostgreSQL is not installed.
"""

import datetime as dt
import email.utils
import json
import multiprocessing
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import quota
import research_guard as guard
import research_runner as runner

MODEL = "gemini-4-hydrogen"
TODAY = dt.date.today()


def policy(**models):
    p = quota.load_policy()
    p["providers"]["gemini"]["confirmed_on"] = TODAY.isoformat()
    for name, values in models.items():
        p["providers"]["gemini"]["models"][name.replace("_", "-").replace("3-", "3.")].update(values)
    return p


def digest(i):
    return f"{i:064x}"


# ---------------------------------------------------------------------------------------------- authorization
class Shared(quota.SQLiteLedger):
    shared = True  # stands in for a shared backend in the authorization matrix only


def verified(p, status="owner_verified_free_tier", on=TODAY):
    p["billing"].update(status=status, verified_on=on.isoformat())
    p["automated_research"]["enabled"] = True
    return p


AUTO = {"ARCHWATCH_AUTOMATED_RESEARCH": "1"}


def test_automated_research_disabled_by_default(tmp_path):
    ledger = Shared(tmp_path / "q.sqlite")
    with pytest.raises(quota.Refused, match="automation_disabled"):
        quota.authorize(policy(), "gemini", MODEL, "automated", ledger, env=AUTO, credential="k")
    assert quota.load_policy()["automated_research"]["enabled"] is False
    assert quota.load_policy()["billing"]["status"] == "unknown"


@pytest.mark.parametrize(
    "change, env, reason",
    [
        (lambda p: p, {}, "automation_disabled"),  # policy on, environment opt-in missing
        (lambda p: p["billing"].update(status="unknown"), AUTO, "billing_unverified"),
        (lambda p: p["billing"].update(verified_on=None), AUTO, "billing_unverified"),
        (
            lambda p: p["billing"].update(verified_on=(TODAY - dt.timedelta(days=31)).isoformat()),
            AUTO,
            "billing_unverified",
        ),  # fmt: skip
        (lambda p: p["providers"]["gemini"].update(confirmed_on=None), AUTO, "ceilings_unconfirmed"),
        (lambda p: p["providers"]["gemini"].update(confirmed_on="2020-01-01"), AUTO, "ceilings_unconfirmed"),
        (lambda p: p, dict(AUTO, ARCHWATCH_RESEARCH_OFF="1"), "emergency_off"),
    ],
)
def test_automated_authorization_fails_closed(tmp_path, change, env, reason):
    p = verified(policy())
    change(p)
    with pytest.raises(quota.Refused) as refused:
        quota.authorize(p, "gemini", MODEL, "automated", Shared(tmp_path / "q.sqlite"), env=env, credential="k")
    assert refused.value.reason == reason


def test_automated_needs_shared_ledger_and_free_tier_flag_is_not_billing(tmp_path):
    p = verified(policy())
    local = quota.SQLiteLedger(tmp_path / "q.sqlite")
    with pytest.raises(quota.Refused, match="ledger_not_shared"):
        quota.authorize(p, "gemini", MODEL, "automated", local, env=AUTO, credential="k")
    assert quota.authorize(p, "gemini", MODEL, "automated", Shared(tmp_path / "s.sqlite"), env=AUTO,
                           credential="k").startswith("billing:owner_verified_free_tier")  # fmt: skip
    unverified = policy()
    unverified["automated_research"]["enabled"] = True
    with pytest.raises(quota.Refused, match="billing_unverified"):
        quota.authorize(unverified, "gemini", MODEL, "automated", Shared(tmp_path / "s.sqlite"), env=AUTO,
                        declared_free_tier=True, credential="k")  # fmt: skip
    with pytest.raises(quota.LedgerUnavailable):
        quota.open_ledger("automated", env={})


def test_manual_authorization(tmp_path):
    ledger = quota.SQLiteLedger(tmp_path / "q.sqlite")
    p = policy()
    with pytest.raises(quota.Refused, match="billing_unverified"):
        quota.authorize(p, "gemini", MODEL, "manual", ledger, env={}, credential="k")
    with pytest.raises(quota.Refused, match="missing_credential"):
        quota.authorize(p, "gemini", MODEL, "manual", ledger, env={}, declared_free_tier=True, credential=" ")
    with pytest.raises(quota.Refused, match="unknown_model"):
        quota.authorize(p, "gemini", "paid-model", "manual", ledger, env={}, declared_free_tier=True, credential="k")
    basis = quota.authorize(p, "gemini", MODEL, "manual", ledger, env={}, declared_free_tier=True, credential="k")
    assert basis == "manual_declaration_unverified"
    with pytest.raises(quota.Refused, match="emergency_off"):
        quota.authorize(p, "gemini", MODEL, "manual", ledger, env={"ARCHWATCH_RESEARCH_OFF": "1"},
                        declared_free_tier=True, credential="k")  # fmt: skip


def test_kill_switch_persists_until_explicit_resume(tmp_path):
    ledger = quota.SQLiteLedger(tmp_path / "q.sqlite")
    p = policy()
    ledger.suspend("incident", actor="owner")
    again = quota.SQLiteLedger(tmp_path / "q.sqlite")
    for call in (
        lambda: quota.authorize(p, "gemini", MODEL, "manual", again, env={}, declared_free_tier=True, credential="k"),
        lambda: again.reserve(p, "gemini", MODEL, digest(1)),
    ):
        with pytest.raises(quota.Refused, match="suspended"):
            call()
    again.resume("owner", "checked")
    again.reserve(p, "gemini", MODEL, digest(1))
    assert [row[1] for row in again.audit_log()][:3] == ["suspend", "resume", "reserve"]


def test_policy_rejects_duplicate_keys_and_bad_values(tmp_path):
    text = quota.POLICY.read_text()
    path = tmp_path / "p.yaml"
    path.write_text(text.replace("version: 1", "version: 1\nversion: 1"))
    with pytest.raises(ValueError, match="duplicate"):
        quota.load_policy(path)
    path.write_text(text.replace("rpm: 5,", "rpm: -5,", 1))
    with pytest.raises(ValueError, match="non-negative"):
        quota.load_policy(path)
    path.write_text(text.replace("max_seconds: 86400", "max_seconds: 10"))
    with pytest.raises(ValueError, match="retry_after"):
        quota.load_policy(path)


# ---------------------------------------------------------------------------------------------- retry-after
P = policy()["providers"]["gemini"]
NOW = 1_800_000_000.0


def http(ts):
    return email.utils.formatdate(ts, usegmt=True)


@pytest.mark.parametrize(
    "value, date, expected",
    [
        (None, None, (60, "cooldown")),  # 429 without a header: minimum
        ("120", None, (120, "cooldown")),
        ("5", None, (60, "cooldown")),  # below the minimum
        ("0", None, (60, "cooldown")),
        ("-30", None, (60, "cooldown")),  # negative: malformed
        ("1e3", None, (60, "cooldown")),
        ("soon", None, (60, "cooldown")),
        ("", None, (60, "cooldown")),
        ("9" * 12, None, (86400, "suspend")),  # extreme
        ("9" * 40, None, (60, "cooldown")),  # unparseable length
        ("86401", None, (86400, "suspend")),
        (http(NOW + 300), None, (300, "cooldown")),
        (http(NOW - 300), None, (60, "cooldown")),  # already expired
        (http(NOW + 10 * 86400), None, (86400, "suspend")),
        # Provider clock is 1 h ahead of ours: the delay is measured against its Date header, not our clock.
        (http(NOW + 3600 + 600), http(NOW + 3600), (600, "cooldown")),
        (http(NOW + 600), "garbage", (600, "cooldown")),
        ("Mon, 99 Foo 2020 99:99:99 GMT", None, (60, "cooldown")),
    ],
)
def test_retry_after(value, date, expected):
    assert quota.retry_schedule(P, 429, value, date, NOW) == expected


def test_retry_after_success_and_other_errors_have_no_cooldown():
    assert quota.retry_schedule(P, 200, None, None, NOW) == (0, "none")
    assert quota.retry_schedule(P, 400, None, None, NOW) == (0, "none")
    assert quota.retry_schedule(P, 503, None, None, NOW) == (60, "cooldown")


def test_excessive_retry_after_suspends_research(tmp_path):
    ledger = quota.SQLiteLedger(tmp_path / "q.sqlite")
    record = run_attempt(tmp_path / "a", ledger, lambda *a, **k: ({"status": 429, "error": "quota",
                                                                   "retry_after_raw": "31536000"}, None))  # fmt: skip
    assert record["cooldown_action"] == "suspend" and record["cooldown_seconds"] == 86400
    assert ledger.state()["suspended"]
    with pytest.raises(quota.Refused, match="suspended"):
        run_attempt(tmp_path / "b", ledger, lambda *a, **k: pytest.fail("sent while suspended"))
    ledger.resume("owner", "provider checked")
    with pytest.raises(quota.Refused, match="cooldown"):  # the bounded cooldown still applies
        run_attempt(tmp_path / "b", ledger, lambda *a, **k: pytest.fail("sent during cooldown"))


# ---------------------------------------------------------------------------------------------- ledger behaviour
def test_budget_counts_uncertain_expired_and_failed(tmp_path):
    p = policy(gemini_4_hydrogen=dict(rpd=9, reserve_rpd=5, rpm=100, tpm=10**9))
    ledger = quota.SQLiteLedger(tmp_path / "q.sqlite")
    a = ledger.reserve(p, "gemini", MODEL, digest(1), now=NOW)
    ledger.mark_sent(a, now=NOW)
    ledger.finish(a, "uncertain", now=NOW + 1)
    b = ledger.reserve(p, "gemini", MODEL, digest(2), now=NOW + 2)
    ledger.finish(b, "failed", now=NOW + 3)
    c = ledger.reserve(p, "gemini", MODEL, digest(3), now=NOW + 4)  # crashes, never finished
    d = ledger.reserve(p, "gemini", MODEL, digest(4), now=NOW + 5)
    ledger.finish(d, "released", now=NOW + 6)  # released before sending: free
    ledger.reserve(p, "gemini", MODEL, digest(5), now=NOW + 7)
    with pytest.raises(quota.Refused, match="daily_limit"):
        ledger.reserve(p, "gemini", MODEL, digest(6), now=NOW + 2000)
    statuses = {r[0]: r[3] for r in ledger.reservations()}
    assert statuses[c] == "expired"  # past its TTL, still counted
    with pytest.raises(ValueError):
        ledger.finish(a, "succeeded")  # completed reservations are immutable
    with pytest.raises(ValueError):
        ledger.finish(b, "released")


def test_token_estimate_and_reported_usage(tmp_path):
    p = policy(gemini_4_hydrogen=dict(rpm=100, tpm=300000, tokens_per_request=100000))
    ledger = quota.SQLiteLedger(tmp_path / "q.sqlite")
    a = ledger.reserve(p, "gemini", MODEL, digest(1), now=NOW)
    ledger.finish(a, "succeeded", tokens_used=190000, now=NOW + 1)
    with pytest.raises(quota.Refused, match="token_limit"):  # 190K reported use + 150K implied by the body > 300K
        ledger.reserve(p, "gemini", MODEL, digest(2), body_size=3 * 150000, now=NOW + 2)  # body implies 150K
    ledger.reserve(p, "gemini", MODEL, digest(3), now=NOW + 3)


def test_daily_window_follows_configured_reset(tmp_path):
    p = policy(gemini_4_hydrogen=dict(rpd=6, reserve_rpd=5))
    p["providers"]["gemini"]["reset"] = {"timezone": "UTC", "hour": 7}
    ledger = quota.SQLiteLedger(tmp_path / "q.sqlite")
    day = dt.datetime(2027, 3, 1, 6, 59, tzinfo=dt.UTC).timestamp()
    ledger.reserve(p, "gemini", MODEL, digest(1), now=day)
    with pytest.raises(quota.Refused, match="daily_limit"):
        ledger.reserve(p, "gemini", MODEL, digest(2), now=day + 30)
    ledger.reserve(p, "gemini", MODEL, digest(2), now=day + 61)  # 07:00 UTC boundary crossed


def test_project_budget_spans_models(tmp_path):
    p = policy()
    p["providers"]["gemini"]["project_rpd"] = 2
    ledger = quota.SQLiteLedger(tmp_path / "q.sqlite")
    ledger.reserve(p, "gemini", "gemini-3.5-flash-lite", digest(1), now=NOW)
    ledger.reserve(p, "gemini", "gemini-3.8-flash", digest(2), now=NOW)
    with pytest.raises(quota.Refused, match="project_daily_limit"):
        ledger.reserve(p, "gemini", MODEL, digest(3), now=NOW)


def test_storage_failure_refuses(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("")
    with pytest.raises(quota.LedgerUnavailable):
        quota.SQLiteLedger(blocker / "q.sqlite")
    ledger = quota.SQLiteLedger(tmp_path / "q.sqlite")
    (tmp_path / "q.sqlite").unlink()
    (tmp_path / "q.sqlite").mkdir()
    with pytest.raises(quota.LedgerUnavailable):
        quota.authorize(policy(), "gemini", MODEL, "manual", ledger, env={}, declared_free_tier=True, credential="k")
    with pytest.raises(quota.Refused):
        ledger.reserve(policy(), "gemini", MODEL, digest(1))


def test_legacy_import_keeps_counting(tmp_path):
    legacy = tmp_path / "legacy.sqlite"
    with sqlite3.connect(legacy) as db:
        db.execute("CREATE TABLE attempts(model TEXT, digest TEXT, ts REAL, used INTEGER)")
        db.execute("CREATE TABLE cooldown(model TEXT PRIMARY KEY, until REAL)")
        db.executemany("INSERT INTO attempts VALUES(?,?,?,?)", [(MODEL, digest(i), NOW + i, i) for i in range(15)])
        db.execute("INSERT INTO cooldown VALUES(?,?)", ("gemini-3.8-flash", NOW + 500))
    before = legacy.read_bytes()
    ledger = quota.SQLiteLedger(tmp_path / "q.sqlite")
    assert ledger.import_legacy(legacy, now=NOW) == 15
    assert ledger.import_legacy(legacy, now=NOW) == 0  # idempotent
    assert legacy.read_bytes() == before  # source opened read-only
    p = policy()
    with pytest.raises(quota.Refused, match="daily_limit"):
        ledger.reserve(p, "gemini", MODEL, digest(99), now=NOW + 100)
    with pytest.raises(quota.Refused, match="cooldown"):
        ledger.reserve(p, "gemini", "gemini-3.8-flash", digest(99), now=NOW + 100)


# ---------------------------------------------------------------------------------------------- races
def _race(args):
    kind, target, i, now = args
    ledger = quota.SQLiteLedger(Path(target)) if kind == "sqlite" else quota.PostgresLedger(target)
    p = policy(gemini_4_hydrogen=dict(rpm=1000, tpm=10**12, rpd=12, reserve_rpd=5))
    try:
        ledger.reserve(p, "gemini", MODEL, digest(i), runner=f"proc-{os.getpid()}", now=now)
        return 1
    except quota.Refused:
        return 0


def race(kind, target, workers=8, attempts=40):
    ctx = multiprocessing.get_context("spawn")  # each worker is a fresh interpreter: a new runner
    with ctx.Pool(workers) as pool:
        return sum(pool.map(_race, [(kind, str(target), i, NOW) for i in range(attempts)]))


def test_independent_processes_never_exceed_budget_sqlite(tmp_path):
    target = tmp_path / "q.sqlite"
    quota.SQLiteLedger(target)
    assert race("sqlite", target) == 7  # 12 per day minus a reserve of 5
    assert len(quota.SQLiteLedger(target).reservations()) == 7


# ---------------------------------------------------------------------------------------------- shared backend
def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def postgres(tmp_path_factory):
    initdb, pg_ctl = shutil.which("initdb"), shutil.which("pg_ctl")
    if not (initdb and pg_ctl):
        if os.environ.get("ARCHWATCH_REQUIRE_SHARED_QUOTA"):
            pytest.fail("ARCHWATCH_REQUIRE_SHARED_QUOTA is set but PostgreSQL (initdb, pg_ctl) is not installed")
        pytest.skip("PostgreSQL not installed: shared-ledger tests need initdb and pg_ctl")
    base = tmp_path_factory.mktemp("pg")
    data, port = base / "data", _free_port()
    subprocess.run([initdb, "-D", data, "-A", "trust", "-U", "archwatch"], check=True, capture_output=True)
    options = f"-p {port} -c listen_addresses=127.0.0.1 -c unix_socket_directories=''"
    started = subprocess.run(
        [pg_ctl, "-D", data, "-l", base / "log", "-w", "-o", options, "start"], capture_output=True
    )
    if started.returncode:
        pytest.fail(f"temporary PostgreSQL did not start: {(base / 'log').read_text()[-500:]}")
    try:
        yield f"host=127.0.0.1 port={port} user=archwatch dbname=postgres"
    finally:
        subprocess.run([pg_ctl, "-D", data, "-m", "immediate", "stop"], capture_output=True)


@pytest.fixture
def pg(postgres):
    import psycopg

    with psycopg.connect(postgres, autocommit=True) as db:
        for table in ("reservations", "cooldowns", "ledger_state", "audit"):
            db.execute(f"DROP TABLE IF EXISTS {table}")
    return postgres


@pytest.mark.shared_quota
def test_shared_ledger_processes_and_fresh_runners(pg):
    quota.PostgresLedger(pg)
    assert race("postgres", pg, workers=8, attempts=40) == 7
    ledger = quota.PostgresLedger(pg)  # a fresh runner sees the same totals
    assert len(ledger.reservations()) == 7 and ledger.shared
    with pytest.raises(quota.Refused, match="daily_limit"):
        ledger.reserve(policy(gemini_4_hydrogen=dict(rpm=1000, tpm=10**12, rpd=12, reserve_rpd=5)), "gemini", MODEL,
                       digest(999), now=NOW)  # fmt: skip


@pytest.mark.shared_quota
def test_shared_ledger_behaviour_matches_local(pg):
    ledger = quota.PostgresLedger(pg)
    p = policy()
    rid = ledger.reserve(p, "gemini", MODEL, digest(1), now=NOW)
    ledger.mark_sent(rid, now=NOW)
    ledger.finish(rid, "uncertain", outcome="timeout", now=NOW + 1)
    ledger.cooldown(f"gemini:default:{MODEL}", 120, "http 429", now=NOW + 1)
    with pytest.raises(quota.Refused, match="cooldown"):
        quota.PostgresLedger(pg).reserve(p, "gemini", MODEL, digest(2), now=NOW + 60)
    ledger.suspend("incident")
    with pytest.raises(quota.Refused, match="suspended"):
        quota.authorize(verified(p), "gemini", MODEL, "automated", ledger, env=AUTO, credential="k")
    ledger.resume("owner", "ok")
    assert quota.authorize(verified(p), "gemini", MODEL, "automated", ledger, env=AUTO, credential="sk-secret-9")
    assert "sk-secret-9" not in json.dumps([list(r) for r in ledger.audit_log()])
    assert isinstance(quota.open_ledger("automated", env={"ARCHWATCH_QUOTA_DSN": pg}), quota.PostgresLedger)


@pytest.mark.shared_quota
def test_shared_ledger_unavailable_refuses(postgres):
    with pytest.raises(quota.LedgerUnavailable) as error:
        quota.PostgresLedger(postgres.replace("dbname=postgres", "dbname=missing_db_x"), connect_timeout=2)
    assert "missing_db_x" not in str(error.value)  # connection details are not echoed


# ---------------------------------------------------------------------------------------------- attempt recovery
def ok(raw=b'{"ok": 1}'):
    return lambda *a, **k: ({"status": 200, "tokens": 10}, raw.decode())


def run_attempt(folder, ledger, transport, *, body=b"body", p=None, env=None):
    record, _ = runner.run(folder, body, "secret-key", MODEL, lambda raw: guard.strict(raw), mode="manual",
                           policy=p or policy(), ledger=ledger, transport=transport, declared_free_tier=True,
                           env=env or {})  # fmt: skip
    return record


def test_attempt_lifecycle_and_immutability(tmp_path):
    ledger = quota.SQLiteLedger(tmp_path / "q.sqlite")
    folder = tmp_path / "exchange"
    record = run_attempt(folder, ledger, ok())
    assert record["status"] == "succeeded" and record["tokens"] == 10
    reply = folder / f"response-{record['attempt']}.json"
    assert reply.read_bytes() == b'{"ok": 1}' and not os.access(reply, os.W_OK)
    assert not os.access(folder / "attempts" / f"{record['attempt']}.json", os.W_OK)
    with pytest.raises(runner.AttemptRefused, match="completed"):
        run_attempt(folder, ledger, lambda *a, **k: pytest.fail("resent a completed exchange"))
    text = json.dumps([json.loads(p.read_text()) for p in (folder / "attempts").glob("*.json")])
    assert "secret-key" not in text and "body" not in text.replace("body_bytes", "")
    assert "secret-key" not in json.dumps([list(r) for r in ledger.audit_log()])


def test_interrupted_attempt_is_recovered_and_still_counted(tmp_path):
    ledger = quota.SQLiteLedger(tmp_path / "q.sqlite")
    folder = tmp_path / "exchange"
    with pytest.raises(KeyboardInterrupt):
        run_attempt(folder, ledger, lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    (stuck,) = [json.loads(p.read_text()) for p in (folder / "attempts").glob("*.json")]
    assert stuck["status"] == "sent" and not (folder / ".attempt.lock").exists()
    record = run_attempt(folder, ledger, ok(), body=b"body2")
    states = sorted(json.loads(p.read_text())["status"] for p in (folder / "attempts").glob("*.json"))
    assert states == ["interrupted", "succeeded"] and record["status"] == "succeeded"
    assert {r[3] for r in ledger.reservations()} == {"sent", "succeeded"}  # the interrupted request still counts


def test_transport_exception_is_uncertain(tmp_path):
    ledger = quota.SQLiteLedger(tmp_path / "q.sqlite")
    record = run_attempt(tmp_path / "x", ledger, lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert record["status"] == "uncertain" and record["error"] == "transport_exception"


def test_concurrent_runs_on_one_folder_are_refused(tmp_path):
    folder = tmp_path / "exchange"
    (folder / "attempts").mkdir(parents=True)
    (folder / ".attempt.lock").write_text(json.dumps({"pid": os.getpid(), "host": socket.gethostname()}))
    with pytest.raises(runner.AttemptRefused, match="attempt_in_progress"):
        run_attempt(folder, quota.SQLiteLedger(tmp_path / "q.sqlite"), ok())
    # A lock left by a dead process is reclaimed.
    dead = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    (folder / ".attempt.lock").write_text(json.dumps({"pid": int(dead.stdout), "host": socket.gethostname()}))
    assert run_attempt(folder, quota.SQLiteLedger(tmp_path / "q.sqlite"), ok())["status"] == "succeeded"


@pytest.mark.parametrize("name", runner.FROZEN)
def test_historical_exchanges_are_never_touched(tmp_path, name):
    folder = tmp_path / "frozen"
    folder.mkdir()
    (folder / name).write_text("historical")
    before = sorted(p.name for p in folder.iterdir())
    with pytest.raises(runner.AttemptRefused, match="frozen_exchange"):
        run_attempt(folder, quota.SQLiteLedger(tmp_path / "q.sqlite"), ok())
    assert sorted(p.name for p in folder.iterdir()) == before


def test_refusals_across_runners_need_no_cleanup(tmp_path):
    ledger = quota.SQLiteLedger(tmp_path / "q.sqlite")
    ledger.cooldown(f"gemini:default:{MODEL}", 60, "http 429", now=time.time())
    folder = tmp_path / "exchange"
    with pytest.raises(quota.Refused, match="cooldown"):
        run_attempt(folder, ledger, lambda *a, **k: pytest.fail("sent during cooldown"))
    other = quota.SQLiteLedger(tmp_path / "q.sqlite")  # another runner process
    with pytest.raises(quota.Refused, match="cooldown"):
        run_attempt(folder, other, lambda *a, **k: pytest.fail("sent during cooldown"))
    with sqlite3.connect(tmp_path / "q.sqlite") as db:  # simulate the cooldown passing
        db.execute("UPDATE cooldowns SET until=0")
    assert run_attempt(folder, other, ok())["status"] == "succeeded"
    states = sorted(json.loads(p.read_text())["status"] for p in (folder / "attempts").glob("*.json"))
    assert states == ["refused", "refused", "succeeded"]


# ---------------------------------------------------------------------------------------------- 6E.0.1 policy types
@pytest.mark.parametrize(
    "change, error",
    [
        (lambda p: p["automated_research"].update(enabled="false"), "enabled must be true or false"),
        (lambda p: p["automated_research"].update(enabled="true"), "enabled must be true or false"),
        (lambda p: p["automated_research"].update(enabled=1), "enabled must be true or false"),
        (lambda p: p["automated_research"].update(extra=True), "unknown"),
        (lambda p: p["billing"].update(status="verified"), "billing.status"),
        (lambda p: p["billing"].update(verified_on="yesterday"), "verified_on"),
        (lambda p: p["billing"].update(max_age_days="30"), "max_age_days"),
        (lambda p: p["providers"]["gemini"]["models"][MODEL].update(rpd="20"), "rpd"),
        (lambda p: p["providers"]["gemini"]["models"][MODEL].update(rpm=True), "rpm"),
        (lambda p: p["providers"]["gemini"]["models"][MODEL].update(reserve_rpd=50), "reserve_rpd exceeds"),
        (lambda p: p["providers"]["gemini"]["reset"].update(timezone="Mars/Olympus"), "time zone"),
        (lambda p: p["providers"]["gemini"]["reset"].update(hour=24), "hour"),
        (lambda p: p["providers"]["gemini"].update(project_rpd=0), "project_rpd"),
        (lambda p: p["providers"]["gemini"].pop("duplicate_requests_per_day"), "missing"),
        (lambda p: p.update(version="1"), "version"),
    ],
)
def test_malformed_policy_fails_closed(tmp_path, change, error):
    p = verified(policy())
    change(p)
    with pytest.raises(ValueError, match=error):
        quota.validate_policy(p)
    ledger = Shared(tmp_path / "q.sqlite")
    with pytest.raises(quota.Refused) as refused:
        quota.authorize(p, "gemini", MODEL, "automated", ledger, env=AUTO, credential="k")
    assert refused.value.reason == "policy_invalid"
    with pytest.raises(quota.Refused, match="policy_invalid"):
        ledger.reserve(p, "gemini", MODEL, digest(1))


def test_quoted_false_in_the_policy_file_refuses_loading(tmp_path):
    path = tmp_path / "p.yaml"
    path.write_text(quota.POLICY.read_text().replace("enabled: false", 'enabled: "false"'))
    with pytest.raises(ValueError, match="enabled must be true or false"):
        quota.load_policy(path)


def test_only_a_literal_true_enables_automation(tmp_path):
    p = verified(policy())
    assert p["automated_research"]["enabled"] is True
    assert quota.authorize(p, "gemini", MODEL, "automated", Shared(tmp_path / "q.sqlite"), env=AUTO, credential="k")
