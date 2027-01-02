"""Phase 6E.2: durable preview jobs. Offline: synthetic interactions, temporary SQLite files and a temporary local
PostgreSQL cluster (the shared_quota fixture from tests/test_quota.py), mocked GitHub and Discord transports."""

import json
import logging
import multiprocessing
import sqlite3
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import discord_intake as di  # noqa: E402
import preview_jobs as pj  # noqa: E402
from test_discord_intake import (  # noqa: E402
    APP,
    NOW,
    SOURCES,
    USER,
    Recorder,
    add,
    config,
    intake,
    send,
    text,
)

CFG = pj.load_config()
MARK = "ZZJOBSECRETZZ"


@pytest.fixture(autouse=True)
def quick_builder(monkeypatch):
    """These tests exercise job-state behaviour; the real preview build is covered in tests/test_preview_approval.py."""
    monkeypatch.setattr(pj, "PREVIEW_BUILDER", pj.validate_only)


def request_for(iid="555555555555555555", selector="synthetic-lab/Toy-Alpha-7B", resolution=None):
    rid = di.request_id(APP, iid)
    res = resolution or di.resolve_selector(selector, SOURCES)
    d = config()["dispatch"]
    request = dict(schema=di.SCHEMA_ID, request_id=rid, mode="preview_only",
                   interaction=dict(id=iid, application_id=APP, guild_id="333333333333333333",
                                    channel_id="444444444444444444", user_id=USER, signed_at=NOW, command="add"),
                   selector=selector,
                   resolution=dict(status=res.status, checkpoint=res.checkpoint, revision=res.revision,
                                   revision_status=res.revision_status, publisher=res.publisher, basis=res.reason),
                   destination=dict(repository=d["repository"], workflow=d["workflow"], ref=d["ref"]))  # fmt: skip
    di.validate_request(request, config())
    return request


def submit(store, iid="555555555555555555", selector="synthetic-lab/Toy-Alpha-7B", now=NOW, token="tok", **kw):
    r = request_for(iid, selector)
    return store.submit(r, di.identity_digest(r), max_attempts=kw.get("max_attempts", 2), notify_app=APP,
                        notify_token=token, token_expires=now + pj.TOKEN_LIFETIME, now=now)  # fmt: skip


def adapter(transport):
    return pj.ActionsAdapter(config(), transport, env={})


@pytest.fixture
def store(tmp_path):
    return pj.SQLiteJobStore(tmp_path / "jobs.sqlite")


# ---------------------------------------------------------------------------------------------- acknowledgement
class SlowStore(pj.SQLiteJobStore):
    delay = 5.0

    def submit(self, *a, **k):
        time.sleep(self.delay)
        return super().submit(*a, **k)


class BrokenStore(pj.SQLiteJobStore):
    def _tx(self):
        raise pj.StoreUnavailable("OperationalError")


def test_slow_dispatch_cannot_delay_acknowledgement(tmp_path):
    """Codex measured 3.24 s with a slow mock when 6E.1 dispatched inline. Dispatch now happens in the worker."""

    class SlowGitHub(Recorder):
        def __call__(self, *a):
            time.sleep(4)
            return super().__call__(*a)

    it, h = intake(tmp_path, transport=SlowGitHub())
    started = time.monotonic()
    replies = [text(send(it, add(f"synthetic-lab/Toy-{i}", iid=f"55555555555555550{i}"))) for i in range(3)]
    elapsed = time.monotonic() - started
    assert elapsed < 1.5 and all("Queued preview job" in r for r in replies)  # three acks, no dispatch waited on
    assert not h.transport.calls


def test_slow_store_yields_a_truthful_unconfirmed_reply_within_the_budget(tmp_path):
    store = SlowStore(tmp_path / "jobs.sqlite")
    store.delay = 3.5
    it, h = intake(tmp_path, store=store)
    started = time.monotonic()
    message = text(send(it, add()))
    elapsed = time.monotonic() - started
    assert elapsed < CFG["ack_budget_seconds"] + 0.5 < 3.0
    jid = pj.job_id_for(di.request_id(APP, "555555555555555555"))
    assert "could not confirm in time" in message and jid in message and "Queued" not in message
    time.sleep(2.5)  # the store finished after the reply: the job exists and /status finds it
    assert store.get(jid)["state"] == "queued"


def test_storage_failure_never_claims_success(tmp_path):
    it, h = intake(tmp_path, store=BrokenStore.__new__(BrokenStore))
    message = text(send(it, add()))
    assert message.startswith("Not confirmed") and "unavailable" in message and "Queued" not in message
    with pytest.raises(pj.StoreUnavailable):
        (tmp_path / "file").write_text("")
        pj.SQLiteJobStore(tmp_path / "file" / "jobs.sqlite")


# ---------------------------------------------------------------------------------------------- submission
def test_submission_is_idempotent_and_deduplicates_equivalent_active_requests(store):
    status, job = submit(store)
    assert (
        status == "created"
        and job["state"] == "queued"
        and job["request_id"] == di.request_id(APP, "555555555555555555")
    )
    assert submit(store)[0] == "duplicate"
    status, other = submit(store, iid="555555555555555556")  # a new interaction for the same checkpoint
    assert status == "equivalent" and other["job_id"] == job["job_id"]
    r = request_for(selector="synthetic-lab/Toy-Alpha-7B-Base")
    with pytest.raises(pj.Conflict):  # same request ID, different content
        store.submit(dict(r, request_id=job["request_id"]), di.identity_digest(r), max_attempts=2, now=NOW)
    assert submit(store, iid="555555555555555557", selector="  Completely Unknown  ")[0] == "created"
    assert submit(store, iid="555555555555555558", selector="completely unknown")[0] == "equivalent"
    stored = [json.loads(j["request_json"])["selector"] for j in store.jobs(*pj.ACTIVE)]
    assert "  Completely Unknown  " in stored  # exact selector kept


def test_equivalence_ends_when_the_job_is_terminal(store):
    _, job = submit(store)
    store.transition(job["job_id"], ("queued",), "blocked", reason="test")
    assert submit(store, iid="555555555555555556")[0] == "created"


# ---------------------------------------------------------------------------------------------- leases and outcomes
@pytest.mark.parametrize(
    "response, state, reason",
    [
        ((200, {"workflow_run_id": 42, "run_url": "u", "html_url": "https://h/42"}), "running", "dispatch_200"),
        ((204, None), "dispatched", "dispatch_204"),
        ((503, None), "uncertain", "dispatch_http_503"),
        ((500, None), "uncertain", "dispatch_http_500"),
        ((422, None), "queued", "dispatch_http_422"),
        ((404, None), "queued", "dispatch_http_404"),
    ],
)
def test_dispatch_outcomes(store, response, state, reason):
    submit(store)
    t = Recorder(status=response[0], payload=response[1] or {})
    assert pj.dispatch_once(store, adapter(t), "w", CFG, now=NOW) == state
    job = store.jobs(*pj.ACTIVE, *pj.TERMINAL)[0]
    assert (job["state"], job["reason"]) == (state, reason)
    assert t.calls[0]["body"]["inputs"] == {"job_id": job["job_id"], "attempt": "1"}
    if state == "running":
        assert job["run_id"] == 42


@pytest.mark.parametrize("error, state", [(pj.NotSent(), "queued"), (TimeoutError(), "uncertain"),
                                          (ConnectionResetError(), "uncertain")])  # fmt: skip
def test_transport_failures_before_and_after_sending(store, error, state):
    submit(store)
    assert pj.dispatch_once(store, adapter(Recorder(error=error)), "w", CFG, now=NOW) == state


def test_confirmed_failures_retry_up_to_the_limit_and_uncertain_never_redispatches(store):
    submit(store, max_attempts=2)
    refused = Recorder(status=422)
    assert pj.dispatch_once(store, adapter(refused), "w", CFG, now=NOW) == "queued"
    assert pj.dispatch_once(store, adapter(refused), "w", CFG, now=NOW + 10) == "failed"
    assert pj.dispatch_once(store, adapter(refused), "w", CFG, now=NOW + 20) is None and len(refused.calls) == 2
    submit(store, iid="555555555555555600", selector="synthetic-lab/Toy-Other")
    uncertain = Recorder(error=TimeoutError())
    assert pj.dispatch_once(store, adapter(uncertain), "w", CFG, now=NOW) == "uncertain"
    for i in range(5):  # redelivery or more workers never send it again
        assert pj.dispatch_once(store, adapter(uncertain), f"w{i}", CFG, now=NOW + 100 * i) is None
    assert len(uncertain.calls) == 1


def test_lease_expiry_before_and_after_sending(store):
    _, job = submit(store, max_attempts=2)
    claimed, token = store.claim("crashed", lease_seconds=CFG["lease_seconds"], now=NOW)  # crash before sending
    assert store.claim("other", lease_seconds=60, now=NOW + 1) == (None, None)  # leased: nobody else takes it
    later, token2 = store.claim("other", lease_seconds=60, now=NOW + CFG["lease_seconds"] + 1)
    assert later["job_id"] == job["job_id"] and later["attempts"] == 2
    store.mark_sent(later["job_id"], token2, now=NOW + CFG["lease_seconds"] + 2)  # crash after sending
    assert store.claim("third", lease_seconds=60, now=NOW + 10_000) == (None, None)
    assert store.get(job["job_id"])["state"] == "uncertain"
    events = [e[1] for e in store.events(job["job_id"])]
    assert events == ["queued", "claimed", "queued", "claimed", "sending", "uncertain"]
    with pytest.raises(pj.StaleLease):  # the stale workers can change nothing
        store.record_dispatch(job["job_id"], token, "accepted", now=NOW + 10_001)
    with pytest.raises(pj.StaleLease):
        store.record_dispatch(job["job_id"], token2, "accepted", now=NOW + 10_001)


def test_lease_expiry_before_sending_with_no_attempts_left_fails(store):
    submit(store, max_attempts=1)
    store.claim("crashed", lease_seconds=CFG["lease_seconds"], now=NOW)
    assert store.claim("other", lease_seconds=60, now=NOW + 10_000) == (None, None)
    assert store.jobs("failed")[0]["reason"] == "lease_expired_attempts_exhausted"


def test_stale_worker_cannot_overwrite_a_replacement(store):
    _, job = submit(store)
    _, old = store.claim("slow", lease_seconds=10, now=NOW)
    _, new = store.claim("fresh", lease_seconds=60, now=NOW + 11)  # the slow worker's lease expired unsent
    store.mark_sent(job["job_id"], new, now=NOW + 12)
    with pytest.raises(pj.StaleLease):
        store.mark_sent(job["job_id"], old, now=NOW + 12)
    assert store.record_dispatch(job["job_id"], new, "accepted", run_id=5, now=NOW + 13) == "running"


def test_restart_reopens_the_store_and_continues(tmp_path):
    path = tmp_path / "jobs.sqlite"
    submit(pj.SQLiteJobStore(path))
    _, token = pj.SQLiteJobStore(path).claim("before-restart", lease_seconds=10, now=NOW)
    fresh = pj.SQLiteJobStore(path)  # a new process
    assert pj.dispatch_once(fresh, adapter(Recorder()), "after-restart", CFG, now=NOW + 11) == "running"


# ---------------------------------------------------------------------------------------------- reconciliation
class GitHub:
    """Mock GitHub with runs named by the template's run-name."""

    def __init__(self):
        self.runs, self.calls, self.fail_lookup = {}, [], False

    def __call__(self, method, url, headers, body):
        self.calls.append((method, url))
        if method == "POST":
            return 204, None
        if self.fail_lookup:
            return 502, None
        if "/runs/" in url:
            run = self.runs[int(url.rsplit("/", 1)[1])]
            return 200, dict(status=run["status"], conclusion=run["conclusion"], html_url="https://h")
        return 200, {"workflow_runs": [dict(id=i, display_title=r["title"], status=r["status"], conclusion=r["conclusion"],
                                            html_url=f"https://h/{i}") for i, r in self.runs.items()]}  # fmt: skip

    def add_run(self, rid, job_id, status="in_progress", conclusion=None, attempt=1):
        self.runs[rid] = dict(
            title=pj.run_name(CFG["run_name_prefix"], job_id, attempt), status=status, conclusion=conclusion
        )


def test_reconciliation_correlates_accepted_and_uncertain_dispatches(store):
    gh = GitHub()
    _, a = submit(store)
    _, b = submit(store, iid="555555555555555601", selector="synthetic-lab/Toy-B")
    pj.dispatch_once(store, adapter(gh), "w", CFG, now=NOW)  # 204: dispatched, no run ID
    pj.dispatch_once(store, adapter(Recorder(error=TimeoutError())), "w", CFG, now=NOW)  # uncertain
    assert {store.get(a["job_id"])["state"], store.get(b["job_id"])["state"]} == {"dispatched", "uncertain"}
    gh.add_run(101, a["job_id"])
    gh.add_run(102, b["job_id"])
    gh.add_run(103, "job-" + "0" * 32)  # an unrelated run is ignored
    pj.reconcile(store, adapter(gh), CFG, now=NOW + 30)
    assert (store.get(a["job_id"])["state"], store.get(a["job_id"])["run_id"]) == ("running", 101)
    assert (store.get(b["job_id"])["state"], store.get(b["job_id"])["run_id"]) == ("running", 102)


def test_unresolvable_uncertainty_goes_to_an_operator_not_a_redispatch(store):
    gh = GitHub()
    _, job = submit(store)
    pj.dispatch_once(store, adapter(Recorder(error=TimeoutError())), "w", CFG, now=NOW)
    pj.reconcile(store, adapter(gh), CFG, now=NOW + 60)
    assert store.get(job["job_id"])["state"] == "uncertain"  # still inside the window
    gh.fail_lookup = True
    pj.reconcile(store, adapter(gh), CFG, now=NOW + CFG["uncertain_window_seconds"] + 100)
    assert store.get(job["job_id"])["state"] == "uncertain"  # lookup failure changes nothing
    gh.fail_lookup = False
    pj.reconcile(store, adapter(gh), CFG, now=NOW + CFG["uncertain_window_seconds"] + 100)
    job = store.get(job["job_id"])
    assert (job["state"], job["reason"]) == ("needs_operator", "no_run_found_within_window")
    assert pj.dispatch_once(store, adapter(gh), "w", CFG, now=NOW + 99_999) is None
    store.release(job["job_id"], "owner", "checked GitHub: no run exists")
    assert pj.dispatch_once(store, adapter(gh), "w", CFG, now=NOW + 100_000) == "dispatched"
    assert [e[1] for e in store.events(job["job_id"])][-3:] == ["claimed", "sending", "dispatched"]
    assert "operator_release" in [e[1] for e in store.events(job["job_id"])]
    with pytest.raises(pj.Conflict):
        store.release(job["job_id"], "owner", "again")


def test_several_matching_runs_need_an_operator(store):
    gh = GitHub()
    _, job = submit(store)
    pj.dispatch_once(store, adapter(gh), "w", CFG, now=NOW)
    gh.add_run(1, job["job_id"])
    gh.add_run(2, job["job_id"])
    pj.reconcile(store, adapter(gh), CFG, now=NOW + 30)
    assert store.get(job["job_id"])["reason"] == "several_runs"


@pytest.mark.parametrize("conclusion, reason", [("failure", "run_failure"), ("cancelled", "run_cancelled"),
                                                 ("success", "run_succeeded_without_result")])  # fmt: skip
def test_concluded_runs_without_a_result_are_failures(store, conclusion, reason):
    gh = GitHub()
    _, job = submit(store)
    pj.dispatch_once(store, adapter(Recorder(payload={"workflow_run_id": 77})), "w", CFG, now=NOW)
    gh.runs[77] = dict(title="x", status="completed", conclusion=conclusion)
    pj.reconcile(store, adapter(gh), CFG, now=NOW + 30)
    assert (store.get(job["job_id"])["state"], store.get(job["job_id"])["reason"]) == ("failed", reason)


def test_crash_after_sending_then_recovery_by_reconciliation(tmp_path):
    path = tmp_path / "jobs.sqlite"
    _, job = submit(pj.SQLiteJobStore(path))
    s1 = pj.SQLiteJobStore(path)
    claimed, token = s1.claim("doomed", lease_seconds=30, now=NOW)
    s1.mark_sent(claimed["job_id"], token, now=NOW)  # the process dies here, after GitHub may have accepted
    gh = GitHub()
    gh.add_run(500, job["job_id"])
    s2 = pj.SQLiteJobStore(path)
    assert s2.claim("next", lease_seconds=30, now=NOW + 31) == (None, None)  # expired lease -> uncertain
    pj.reconcile(s2, adapter(gh), CFG, now=NOW + 40)
    assert (s2.get(job["job_id"])["state"], s2.get(job["job_id"])["run_id"]) == ("running", 500)
    assert not [c for c in gh.calls if c[0] == "POST"]  # never re-dispatched


# ---------------------------------------------------------------------------------------------- the job run
def test_run_job_loads_the_request_by_opaque_id_and_reports(store):
    _, done = submit(store)
    _, pending = submit(store, iid="555555555555555602", selector="Completely Unknown Model")
    for _ in range(2):
        pj.dispatch_once(store, adapter(Recorder()), "w", CFG, now=NOW)
    assert pj.execute_job(store, done["job_id"], 1, config(), sources=SOURCES) == "complete"
    assert pj.execute_job(store, pending["job_id"], 1, config(), sources=SOURCES) == "blocked"
    assert json.loads(store.get(done["job_id"])["result_json"])["outcome"] == "preview_request_validated"
    assert store.get(pending["job_id"])["reason"] == "resolution_pending_requires_hub_resolution"
    for bad, error in (("job-" + "f" * 32, "unknown_job"), ("not-a-job", "invalid_job_id"), (None, "invalid_job_id")):
        with pytest.raises(ValueError, match=error):
            pj.execute_job(store, bad, 1, config(), sources=SOURCES)


def test_run_job_refuses_a_tampered_stored_request(store):
    _, job = submit(store)
    pj.dispatch_once(store, adapter(Recorder()), "w", CFG, now=NOW)
    request = json.loads(store.get(job["job_id"])["request_json"])
    request["selector"] = "synthetic-lab/Toy-Evil"
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE preview_jobs SET request_json=? WHERE job_id=?", (json.dumps(request), job["job_id"]))
    with pytest.raises(ValueError, match="stored_request_mismatch"):
        pj.execute_job(store, job["job_id"], 1, config(), sources=SOURCES)
    request["destination"]["ref"] = "attacker"
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE preview_jobs SET request_json=? WHERE job_id=?", (json.dumps(request), job["job_id"]))
    with pytest.raises(ValueError, match="destination"):
        pj.execute_job(store, job["job_id"], 1, config(), sources=SOURCES)


def test_run_job_cli_output_is_redacted(store, capsys, monkeypatch):
    _, job = submit(store, selector="Completely Unknown " + MARK)
    pj.dispatch_once(store, adapter(Recorder()), "w", CFG, now=NOW)
    monkeypatch.setattr(pj, "open_store", lambda *a, **k: store)
    trusted = config()
    monkeypatch.setattr(di, "load_config", lambda path=None: trusted)
    pj.main(["run-job", "--job-id", job["job_id"], "--attempt", "1"])
    with pytest.raises(SystemExit):
        pj.main(["run-job", "--job-id", "job-" + "e" * 32, "--attempt", "1"])
    out = capsys.readouterr()
    assert MARK not in out.out + out.err and json.loads(out.out)["state"] == "blocked"


# ---------------------------------------------------------------------------------------------- requester updates
class Discord:
    def __init__(self, status=200):
        self.status, self.calls = status, []

    def __call__(self, method, url, headers, body):
        self.calls.append(dict(url=url, body=json.loads(body)))
        return self.status


def test_followups_report_each_state_once_redacted_and_ephemeral(store, caplog):
    caplog.set_level(logging.INFO)
    _, job = submit(store, selector="Completely Unknown " + MARK, token="tok-" + MARK)
    pj.dispatch_once(store, adapter(Recorder()), "w", CFG, now=NOW)
    d = Discord()
    assert pj.notify(store, d, CFG, now=NOW + 5) == [job["job_id"]]  # running
    assert pj.notify(store, d, CFG, now=NOW + 6) == []  # not repeated
    pj.execute_job(store, job["job_id"], 1, config(), sources=SOURCES)
    pj.notify(store, d, CFG, now=NOW + 7)  # blocked
    assert len(d.calls) == 2
    assert "running" in d.calls[0]["body"]["content"] and "blocked" in d.calls[1]["body"]["content"]
    for c in d.calls:
        assert c["body"]["flags"] == 64 and c["body"]["allowed_mentions"] == {"parse": []}
        assert MARK not in json.dumps(c["body"])  # selector never in follow-ups
        assert c["url"].startswith(f"https://discord.com/api/v10/webhooks/{APP}/")
    assert store.get(job["job_id"])["notify_token"] is None  # purged after the terminal report
    assert MARK not in caplog.text


@pytest.mark.parametrize("case", ["expired", "refused"])
def test_expired_or_refused_tokens_keep_job_state(store, case):
    _, job = submit(store)
    pj.dispatch_once(store, adapter(Recorder()), "w", CFG, now=NOW)
    d = Discord(status=401 if case == "refused" else 200)
    when = NOW + pj.TOKEN_LIFETIME if case == "expired" else NOW + 10
    assert pj.notify(store, d, CFG, now=when) == []
    job = store.get(job["job_id"])
    assert job["state"] == "running" and job["notify_token"] is None and job["notified_state"] == "queued"
    assert (len(d.calls), [e[1] for e in store.events(job["job_id"])][-1]) == (
        (0, "notify_token_expired") if case == "expired" else (1, "notify_refused_401"))  # fmt: skip


def test_status_is_visible_only_to_the_requester(tmp_path):
    it, h = intake(tmp_path)
    send(it, add())
    jid = pj.job_id_for(di.request_id(APP, "555555555555555555"))
    status = dict(id="1", name="status", type=1, options=[{"name": "job", "type": 3, "value": jid}])
    assert "is queued" in text(send(it, add(data=status, iid="555555555555555700")))
    other_user = "666666666666666666"
    it.config["allowed_users"].append(other_user)
    reply = text(send(it, add(data=status, iid="555555555555555701", member={"user": {"id": other_user}})))
    unknown = dict(status, options=[{"name": "job", "type": 3, "value": "job-" + "0" * 32}])
    unknown_reply = text(send(it, add(data=unknown, iid="555555555555555702", member={"user": {"id": other_user}})))
    assert reply.replace(jid, "ID") == unknown_reply.replace("job-" + "0" * 32, "ID")
    assert "No job" in reply  # foreign and unknown jobs are indistinguishable
    bad = dict(status, options=[{"name": "job", "type": 3, "value": "anything"}])
    assert "a job ID" in text(send(it, add(data=bad, iid="555555555555555703")))
    outsider = text(send(it, add(data=status, iid="555555555555555704", member={"user": {"id": "777777777777777777"}})))
    assert "not authorized" in outsider
    h.calls  # noqa: B018
    assert "running" in text(send(it, add(data=status, iid="555555555555555705")))


# ---------------------------------------------------------------------------------------------- configuration
@pytest.mark.parametrize("edit", [lambda d: d.update(ack_budget_seconds=3), lambda d: d.update(lease_seconds=1),
                                  lambda d: d.update(extra=1), lambda d: d.update(run_name_prefix="Bad Prefix")])  # fmt: skip
def test_jobs_config_is_validated(tmp_path, edit):
    import yaml

    data = yaml.safe_load(pj.CONFIG.read_text())
    edit(data)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        pj.load_config(tmp_path / "c.yaml")


def test_demo_runs_offline(capsys):
    pj.demo()
    out = capsys.readouterr().out
    assert "mocked GitHub dispatches: 2; mocked Discord follow-ups: 2" in out and ": complete" in out


# ---------------------------------------------------------------------------------------------- independent processes
def _worker(args):
    """A fresh interpreter draining the shared queue; records each dispatched job ID to its own file."""
    kind, target, out, n = args
    sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
    import preview_jobs as pj2
    from test_discord_intake import config as cfg

    store = pj2.SQLiteJobStore(Path(target)) if kind == "sqlite" else pj2.PostgresJobStore(target)
    sent = []

    def github(method, url, headers, body):
        sent.append(json.loads(body)["inputs"]["job_id"])
        return 200, {"workflow_run_id": abs(hash(sent[-1])) % 10**9}

    a = pj2.ActionsAdapter(cfg(), github, env={})
    while pj2.dispatch_once(store, a, f"proc-{n}", pj2.load_config(), now=NOW) is not None:
        pass
    Path(out).write_text(json.dumps(sent))
    return len(sent)


def _submitter(args):
    kind, target, iid = args
    sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
    import preview_jobs as pj2
    from test_preview_jobs import submit as sub

    store = pj2.SQLiteJobStore(Path(target)) if kind == "sqlite" else pj2.PostgresJobStore(target)
    return sub(store, iid=iid)[0]


def race(kind, target, tmp_path, store):
    for i in range(12):
        submit(store, iid=f"5555555555555558{i:02d}", selector=f"synthetic-lab/Toy-Race-{i}")
    ctx = multiprocessing.get_context("spawn")
    outs = [tmp_path / f"w{i}.json" for i in range(6)]
    with ctx.Pool(6) as pool:
        pool.map(_worker, [(kind, str(target), str(o), i) for i, o in enumerate(outs)])
        statuses = pool.map(_submitter, [(kind, str(target), "555555555555559999")] * 8)
    sent = [j for o in outs for j in json.loads(o.read_text())]
    assert len(sent) == 12 and len(set(sent)) == 12  # every job dispatched exactly once across processes
    assert sorted(statuses) == ["created"] + ["duplicate"] * 7  # one job for one interaction across processes
    assert len(store.jobs("running")) == 12


def test_independent_processes_sqlite(tmp_path):
    path = tmp_path / "jobs.sqlite"
    race("sqlite", path, tmp_path, pj.SQLiteJobStore(path))


@pytest.mark.shared_quota
def test_independent_processes_postgres(pg, tmp_path):
    for table in ("preview_jobs", "preview_job_events"):
        import psycopg

        with psycopg.connect(pg, autocommit=True) as db:
            db.execute(f"DROP TABLE IF EXISTS {table}")
    store = pj.PostgresJobStore(pg)
    race("postgres", pg, tmp_path, store)
    # The shared store enforces the same semantics as the local one.
    assert submit(store, iid="555555555555555800", selector="synthetic-lab/Toy-Race-0")[0] == "duplicate"
    with pytest.raises(pj.Conflict):
        r = request_for(iid="555555555555555800", selector="synthetic-lab/Toy-Other")
        store.submit(r, di.identity_digest(r), max_attempts=2, now=NOW)


@pytest.mark.shared_quota
def test_postgres_store_failure_is_reported(postgres):
    with pytest.raises(pj.StoreUnavailable):
        pj.PostgresJobStore(postgres.replace("dbname=postgres", "dbname=no_such_db"), connect_timeout=2)
