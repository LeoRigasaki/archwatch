"""Research quota accounting and authorization (Phase 6E.0).

One ledger contract, two backends:

* ``SQLiteLedger``: a local file for manual, offline development. Serialized with ``BEGIN IMMEDIATE``. It is never
  accepted for automated research, because independent runners would each hold their own copy.
* ``PostgresLedger``: the shared ledger for automated research (any PostgreSQL 13+, for example a free-tier hosted
  instance the owner provisions). Every reservation runs in one transaction holding a per-project advisory lock, so
  concurrent workers on different machines are serialized by the database itself.

A reservation is written before any network request. Budgets count every reservation that may have reached the
provider: sent, succeeded, failed, uncertain and expired (crashed or cancelled before finishing) all count. Only a
reservation explicitly released before sending is free. Limits enforced here are local ceilings; the provider
enforces its own, and other applications using the same provider project are invisible to this ledger.

The ledger never stores credentials or request bodies: only digests, sizes, model names, statuses and reasons.
"""

from __future__ import annotations

import datetime as dt
import email.utils
import json
import os
import re
import sqlite3
import time
import uuid
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "config/research.yaml"
LOCAL = ROOT / "build/research/quota.sqlite"
COUNTED = ("reserved", "sent", "succeeded", "failed", "uncertain", "expired")
FINAL = ("succeeded", "failed", "uncertain", "released")
VERIFIED_BILLING = ("owner_verified_free_tier", "owner_verified_budget")


class Refused(ValueError):
    """The request must not be sent. ``reason`` is a short machine-readable code."""

    def __init__(self, reason, detail=""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


class LedgerUnavailable(Refused):
    def __init__(self, detail):
        super().__init__("ledger_unavailable", detail)


# ---------------------------------------------------------------------------------------------- policy
class _Strict(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    keys = [loader.construct_object(k, deep=deep) for k, _ in node.value]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate key in research policy")
    return loader.construct_mapping(node, deep=deep)


_Strict.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


BILLING_STATES = ("unknown", *VERIFIED_BILLING)


def _date(value, where):
    """None, a YAML date or an ISO date string; anything else is malformed."""
    if value is None or type(value) is dt.date:
        return value
    if isinstance(value, str):
        try:
            return dt.date.fromisoformat(value)
        except ValueError:
            pass
    raise ValueError(f"{where} must be a date (YYYY-MM-DD) or null")


def _keys(d, where, required, optional=()):
    if not isinstance(d, dict):
        raise ValueError(f"{where} must be a mapping")
    missing, extra = set(required) - d.keys(), d.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(f"{where}: missing {sorted(missing)} unknown {sorted(extra)}")


def _int(v, where, minimum=0):
    if type(v) is not int or v < minimum:
        raise ValueError(f"{where} must be an integer >= {minimum}")


def validate_policy(policy):
    """Closed, typed schema. Malformed policy refuses research entirely (fail closed): a quoted "false", a string
    number, an unknown key or an unknown billing state is an error, never coerced."""
    _keys(policy, "policy", ("version", "automated_research", "billing", "providers"))
    if type(policy["version"]) is not int or policy["version"] != 1:
        raise ValueError("research policy version 1 required")
    _keys(policy["automated_research"], "automated_research", ("enabled",))
    if type(policy["automated_research"]["enabled"]) is not bool:
        raise ValueError("automated_research.enabled must be true or false (unquoted)")
    b = policy["billing"]
    _keys(b, "billing", ("status", "verified_on", "evidence", "max_age_days"))
    if b["status"] not in BILLING_STATES or not isinstance(b["status"], str):
        raise ValueError(f"billing.status must be one of {BILLING_STATES}")
    _date(b["verified_on"], "billing.verified_on")
    if b["evidence"] is not None and not isinstance(b["evidence"], str):
        raise ValueError("billing.evidence must be text or null")
    _int(b["max_age_days"], "billing.max_age_days", 1)
    if not isinstance(policy["providers"], dict) or not policy["providers"]:
        raise ValueError("providers must be a non-empty mapping")
    for name, p in policy["providers"].items():
        w = f"providers.{name}"
        _keys(p, w, ("project", "confirmed_on", "max_age_days", "reset", "retry_after", "reservation_ttl_seconds",
                     "duplicate_requests_per_day", "project_rpd", "models"))  # fmt: skip
        if not isinstance(p["project"], str) or not p["project"]:
            raise ValueError(f"{w}.project must be text")
        _date(p["confirmed_on"], f"{w}.confirmed_on")
        _int(p["max_age_days"], f"{w}.max_age_days", 1)
        _keys(p["reset"], f"{w}.reset", ("timezone", "hour"))
        try:
            ZoneInfo(p["reset"]["timezone"])
        except (ValueError, TypeError, KeyError, OSError) as error:
            raise ValueError(f"{w}.reset.timezone is not a time zone") from error
        _int(p["reset"]["hour"], f"{w}.reset.hour")
        if p["reset"]["hour"] > 23:
            raise ValueError(f"{w}.reset.hour must be 0-23")
        _keys(p["retry_after"], f"{w}.retry_after", ("min_seconds", "max_seconds"))
        lo, hi = p["retry_after"]["min_seconds"], p["retry_after"]["max_seconds"]
        if not (type(lo) is int and type(hi) is int and 0 < lo <= hi):
            raise ValueError(f"provider {name}: invalid retry_after range")
        for key in ("reservation_ttl_seconds", "duplicate_requests_per_day", "project_rpd"):
            _int(p[key], f"{w}.{key}", 1)
        if not isinstance(p["models"], dict) or not p["models"]:
            raise ValueError(f"{w}.models must be a non-empty mapping")
        for model, m in p["models"].items():
            _keys(m, f"{w}.models.{model}", ("rpm", "tpm", "rpd", "reserve_rpd", "tokens_per_request"))
            for key in ("rpm", "tpm", "rpd", "reserve_rpd", "tokens_per_request"):
                if type(m.get(key)) is not int or m[key] < 0:
                    raise ValueError(f"{name}/{model}: {key} must be a non-negative integer")
            if m["reserve_rpd"] > m["rpd"]:
                raise ValueError(f"{name}/{model}: reserve_rpd exceeds rpd")
    return policy


def load_policy(path=None):
    return validate_policy(yaml.load(Path(path or POLICY).read_text(), Loader=_Strict))


def _fresh(date, days, today):
    date = _date(date, "date")
    if date is None:
        return False
    return 0 <= (today - date).days <= days


def provider(policy, name, model):
    p = policy["providers"].get(name)
    if p is None or model not in p["models"]:
        raise Refused("unknown_model", f"{name}/{model} has no configured ceilings")
    return p, p["models"][model]


def day_start(p, now):
    zone = ZoneInfo(p["reset"]["timezone"])
    local = dt.datetime.fromtimestamp(now, zone)
    start = local.replace(hour=p["reset"].get("hour", 0), minute=0, second=0, microsecond=0)
    if start > local:
        start -= dt.timedelta(days=1)
    return start.timestamp()


# ---------------------------------------------------------------------------------------------- authorization
def authorize(policy, name, model, mode, ledger, *, env=None, declared_free_tier=False, credential="", today=None):
    """Decide whether one request may be reserved. Returns the basis recorded with the reservation."""
    env = os.environ if env is None else env
    today = today or dt.date.today()
    if env.get("ARCHWATCH_RESEARCH_OFF"):
        raise Refused("emergency_off", "ARCHWATCH_RESEARCH_OFF is set")
    try:
        validate_policy(policy)  # a policy edited in memory is held to the same schema as one loaded from disk
    except ValueError as error:
        raise Refused("policy_invalid", str(error)) from error
    if not credential or not credential.strip():
        raise Refused("missing_credential")
    p, _ = provider(policy, name, model)
    if not _fresh(p.get("confirmed_on"), p.get("max_age_days", 30), today):
        raise Refused("ceilings_unconfirmed", f"{name} ceilings need a current confirmed_on date")
    billing = policy.get("billing", {})
    if mode == "automated":
        if policy["automated_research"]["enabled"] is not True or env.get("ARCHWATCH_AUTOMATED_RESEARCH") != "1":
            raise Refused("automation_disabled", "policy and ARCHWATCH_AUTOMATED_RESEARCH=1 are both required")
        if billing.get("status") not in VERIFIED_BILLING or not _fresh(
            billing.get("verified_on"), billing.get("max_age_days", 30), today
        ):
            raise Refused("billing_unverified", "automated research needs current owner-verified billing")
        if not ledger.shared:
            raise Refused("ledger_not_shared", "automated research needs the shared ledger")
        basis = f"billing:{billing['status']}:{billing['verified_on']}"
    elif mode == "manual":
        if billing.get("status") in VERIFIED_BILLING and _fresh(
            billing.get("verified_on"), billing.get("max_age_days", 30), today
        ):
            basis = f"billing:{billing['status']}:{billing['verified_on']}"
        elif declared_free_tier:
            basis = "manual_declaration_unverified"  # a statement by the operator, not proof of billing status
        else:
            raise Refused("billing_unverified", "manual research needs --confirm-free-tier or verified billing")
    else:
        raise Refused("unknown_mode", mode)
    ledger.check_available()
    state = ledger.state()
    if state.get("suspended"):
        raise Refused("suspended", state.get("reason", ""))
    return basis


# ---------------------------------------------------------------------------------------------- retry-after
def retry_schedule(p, status, retry_after, date_header, now):
    """Return (seconds, action) for a provider refusal. ``action`` is ``cooldown`` or ``suspend``.

    Seconds and HTTP dates are accepted. An HTTP date is measured against the provider's own Date header when present,
    so local clock skew cannot shorten or lengthen the delay. Missing, malformed, negative or past values fall back to
    the minimum. A delay above the configured maximum, or an unreadable header on a quota refusal that cannot be
    bounded, suspends research until an operator resumes it, instead of locking the project for an absurd period
    or retrying early.
    """
    lo, hi = p["retry_after"]["min_seconds"], p["retry_after"]["max_seconds"]
    if retry_after is None:
        return (lo, "cooldown") if status in (429, 503) else (0, "none")
    value = str(retry_after).strip()
    seconds = None
    if re.fullmatch(r"\d{1,12}", value):
        seconds = int(value)
    else:
        try:
            when = email.utils.parsedate_to_datetime(value)
        except (TypeError, ValueError, IndexError, OverflowError):
            when = None
        if when is not None and when.tzinfo is not None:
            base = now
            if date_header:
                try:
                    sent = email.utils.parsedate_to_datetime(str(date_header))
                    base = sent.timestamp() if sent.tzinfo else now
                except (TypeError, ValueError, IndexError, OverflowError):
                    base = now
            seconds = int(when.timestamp() - base)
    if seconds is None or seconds <= 0:
        return lo, "cooldown"
    if seconds > hi:
        return hi, "suspend"
    return max(lo, seconds), "cooldown"


# ---------------------------------------------------------------------------------------------- ledgers
SCHEMA = [
    """CREATE TABLE IF NOT EXISTS reservations(
        id TEXT PRIMARY KEY, provider TEXT NOT NULL, project TEXT NOT NULL, model TEXT NOT NULL,
        request_digest TEXT NOT NULL, created DOUBLE PRECISION NOT NULL, expires DOUBLE PRECISION NOT NULL,
        tokens_estimated BIGINT NOT NULL, tokens_used BIGINT, status TEXT NOT NULL, basis TEXT NOT NULL,
        runner TEXT NOT NULL, updated DOUBLE PRECISION NOT NULL, outcome TEXT)""",
    "CREATE INDEX IF NOT EXISTS reservations_window ON reservations(provider, project, created)",
    """CREATE TABLE IF NOT EXISTS cooldowns(scope TEXT PRIMARY KEY, until DOUBLE PRECISION NOT NULL,
        reason TEXT NOT NULL)""",
    "CREATE TABLE IF NOT EXISTS ledger_state(key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    """CREATE TABLE IF NOT EXISTS audit(ts DOUBLE PRECISION NOT NULL, event TEXT NOT NULL, reservation TEXT,
        scope TEXT, detail TEXT NOT NULL)""",
]


class Ledger:
    shared = False
    placeholder = "?"

    # backend hooks: _tx() -> context manager yielding a cursor-like object with execute/fetchone/fetchall
    def _q(self, sql):
        return sql.replace("?", self.placeholder)

    def _audit(self, cur, now, event, reservation=None, scope=None, **detail):
        cur.execute(self._q("INSERT INTO audit VALUES(?,?,?,?,?)"),
                    (now, event, reservation, scope, json.dumps(detail, sort_keys=True)))  # fmt: skip

    def state(self):
        with self._tx() as cur:
            cur.execute("SELECT key, value FROM ledger_state")
            rows = dict(cur.fetchall())
        return json.loads(rows["research"]) if "research" in rows else {}

    def suspend(self, reason, actor="operator", now=None):
        now = time.time() if now is None else now
        with self._tx() as cur:
            self._set_state(cur, {"suspended": True, "reason": reason, "actor": actor, "at": now})
            self._audit(cur, now, "suspend", reason=reason, actor=actor)

    def resume(self, actor, reason, now=None):
        """Explicit operator recovery after a suspension (kill switch, absurd Retry-After, storage doubts)."""
        now = time.time() if now is None else now
        with self._tx() as cur:
            self._set_state(cur, {"suspended": False, "resumed_by": actor, "reason": reason, "at": now})
            self._audit(cur, now, "resume", reason=reason, actor=actor)

    def reserve(self, policy, name, model, request_digest, *, body_size=0, runner="local", basis="", now=None):
        now = time.time() if now is None else now
        try:
            validate_policy(policy)
        except ValueError as error:
            raise Refused("policy_invalid", str(error)) from error
        p, m = provider(policy, name, model)
        if not re.fullmatch(r"[0-9a-f]{64}", request_digest or ""):
            raise Refused("invalid_request_digest")
        project = p["project"]
        tokens = max(m["tokens_per_request"], body_size // 3)
        rid = f"{request_digest[:16]}-{uuid.uuid4().hex[:16]}"
        with self._tx(project=f"{name}:{project}") as cur:  # committed even when this reservation is refused
            cur.execute(self._q("SELECT id FROM reservations WHERE status IN ('reserved','sent') AND expires<? "
                                "AND provider=? AND project=?"), (now, name, project))  # fmt: skip
            for (stale,) in cur.fetchall():
                cur.execute(self._q("UPDATE reservations SET status='expired', updated=? WHERE id=?"), (now, stale))
                self._audit(cur, now, "expired", stale, f"{name}:{project}")
        with self._tx(project=f"{name}:{project}") as cur:
            state = self._get_state(cur)
            if state.get("suspended"):
                raise Refused("suspended", state.get("reason", ""))
            for scope in (f"{name}:{project}", f"{name}:{project}:{model}"):
                cur.execute(self._q("SELECT until, reason FROM cooldowns WHERE scope=?"), (scope,))
                row = cur.fetchone()
                if row and row[0] > now:
                    raise Refused("cooldown", f"{scope} until {row[0]:.0f} ({row[1]})")
            counted = "('" + "','".join(COUNTED) + "')"
            since = day_start(p, now)

            def count(where, args):
                cur.execute(self._q(f"SELECT COUNT(*), COALESCE(SUM(CASE WHEN tokens_used IS NULL OR "
                                    f"tokens_used < tokens_estimated THEN tokens_estimated ELSE tokens_used END),0) "
                                    f"FROM reservations WHERE provider=? AND project=? AND status IN {counted} {where}"),
                            (name, project, *args))  # fmt: skip
                n, t = cur.fetchone()
                return int(n), int(t)

            day_model, _ = count("AND model=? AND created>=?", (model, since))
            day_project, _ = count("AND created>=?", (since,))
            minute, minute_tokens = count("AND model=? AND created>?", (model, now - 60))
            if day_model >= m["rpd"] - m["reserve_rpd"]:
                raise Refused("daily_limit", f"{model}: {day_model} of {m['rpd']} (reserve {m['reserve_rpd']})")
            if day_project >= p["project_rpd"]:
                raise Refused("project_daily_limit", f"{day_project} of {p['project_rpd']}")
            if minute >= m["rpm"]:
                raise Refused("minute_limit", f"{minute} of {m['rpm']} requests")
            if minute_tokens + tokens > m["tpm"]:
                raise Refused("token_limit", f"{minute_tokens}+{tokens} of {m['tpm']} tokens")
            cur.execute(self._q("SELECT COUNT(*) FROM reservations WHERE request_digest=? AND model=? AND status IN "
                                "('reserved','sent')"), (request_digest, model))  # fmt: skip
            if cur.fetchone()[0]:
                raise Refused("duplicate_in_flight", request_digest[:16])
            cur.execute(self._q(f"SELECT COUNT(*) FROM reservations WHERE request_digest=? AND model=? AND created>? "
                                f"AND status IN {counted}"), (request_digest, model, now - 86400))  # fmt: skip
            if cur.fetchone()[0] >= p.get("duplicate_requests_per_day", 2):
                raise Refused("duplicate_limit", request_digest[:16])
            cur.execute(self._q("INSERT INTO reservations VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)"),
                        (rid, name, project, model, request_digest, now, now + p["reservation_ttl_seconds"], tokens,
                         None, "reserved", basis, runner, now, None))  # fmt: skip
            self._audit(cur, now, "reserve", rid, f"{name}:{project}:{model}", tokens=tokens, basis=basis,
                        runner=runner)  # fmt: skip
        return rid

    def mark_sent(self, rid, now=None):
        self._transition(rid, ("reserved",), "sent", now=now)

    def finish(self, rid, status, *, tokens_used=None, outcome="", now=None):
        """Record a final outcome. ``released`` is only valid for a reservation that was never sent."""
        if status not in FINAL:
            raise ValueError(f"invalid final status {status}")
        allowed = ("reserved",) if status == "released" else ("reserved", "sent", "expired")
        self._transition(rid, allowed, status, tokens_used=tokens_used, outcome=outcome, now=now)

    def _transition(self, rid, allowed, status, *, tokens_used=None, outcome="", now=None):
        now = time.time() if now is None else now
        with self._tx() as cur:
            cur.execute(self._q("SELECT status FROM reservations WHERE id=?"), (rid,))
            row = cur.fetchone()
            if row is None or row[0] not in allowed:
                raise ValueError(f"reservation {rid} cannot move from {row and row[0]} to {status}")
            cur.execute(self._q("UPDATE reservations SET status=?, tokens_used=COALESCE(?, tokens_used), outcome=?,"
                                " updated=? WHERE id=?"), (status, tokens_used, outcome[:200], now, rid))  # fmt: skip
            self._audit(cur, now, status, rid, outcome=outcome[:200], tokens_used=tokens_used)

    def cooldown(self, scope, seconds, reason, now=None):
        now = time.time() if now is None else now
        with self._tx() as cur:
            cur.execute(self._q("SELECT until FROM cooldowns WHERE scope=?"), (scope,))
            row = cur.fetchone()
            until = max(now + seconds, row[0] if row else 0)
            if row:
                cur.execute(self._q("UPDATE cooldowns SET until=?, reason=? WHERE scope=?"), (until, reason, scope))
            else:
                cur.execute(self._q("INSERT INTO cooldowns VALUES(?,?,?)"), (scope, until, reason))
            self._audit(cur, now, "cooldown", scope=scope, seconds=seconds, reason=reason)

    def reservations(self):
        with self._tx() as cur:
            cur.execute("SELECT id, model, request_digest, status, tokens_estimated, tokens_used, basis "
                        "FROM reservations ORDER BY created")  # fmt: skip
            return cur.fetchall()

    def audit_log(self):
        with self._tx() as cur:
            cur.execute("SELECT ts, event, reservation, scope, detail FROM audit ORDER BY ts")
            return cur.fetchall()

    def _get_state(self, cur):
        cur.execute(self._q("SELECT value FROM ledger_state WHERE key=?"), ("research",))
        row = cur.fetchone()
        return json.loads(row[0]) if row else {}

    def _set_state(self, cur, value):
        cur.execute(self._q("DELETE FROM ledger_state WHERE key=?"), ("research",))
        cur.execute(self._q("INSERT INTO ledger_state VALUES(?,?)"), ("research", json.dumps(value, sort_keys=True)))

    def check_available(self):
        try:
            with self._tx() as cur:
                cur.execute("SELECT 1")
        except LedgerUnavailable:
            raise
        except Exception as error:  # noqa: BLE001 - any storage failure refuses the request
            raise LedgerUnavailable(type(error).__name__) from error


class _SQLiteCursor:
    def __init__(self, db):
        self.db = db
        self.cur = db.cursor()

    def execute(self, sql, args=()):
        self.cur.execute(sql, args)

    def fetchone(self):
        return self.cur.fetchone()

    def fetchall(self):
        return self.cur.fetchall()


class SQLiteLedger(Ledger):
    """Local, single-machine ledger for manual development. Not valid for automated research."""

    shared = False

    def __init__(self, path=LOCAL, timeout=5.0):
        self.path = Path(path)
        self.timeout = timeout
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._tx() as cur:
                for statement in SCHEMA:
                    cur.execute(statement.replace("DOUBLE PRECISION", "REAL").replace("BIGINT", "INTEGER"))
        except LedgerUnavailable:
            raise
        except (OSError, sqlite3.Error) as error:
            raise LedgerUnavailable(f"{type(error).__name__}: {error}") from error

    def _tx(self, project=None):
        ledger = self

        class Tx:
            def __enter__(self):
                try:
                    self.db = sqlite3.connect(ledger.path, timeout=ledger.timeout, isolation_level=None)
                    self.db.execute("BEGIN IMMEDIATE")
                except sqlite3.Error as error:
                    raise LedgerUnavailable(f"{type(error).__name__}: {error}") from error
                return _SQLiteCursor(self.db)

            def __exit__(self, kind, value, tb):
                try:
                    self.db.execute("ROLLBACK" if kind else "COMMIT")
                finally:
                    self.db.close()
                return False

        return Tx()

    def import_legacy(self, legacy, provider_name="gemini", project="default", now=None):
        """Carry the earlier local ledger (attempts, cooldown tables) forward once. Legacy attempts have unknown
        outcomes, so they are imported as ``uncertain`` and keep counting against their windows."""
        now = time.time() if now is None else now
        src = sqlite3.connect(f"file:{legacy}?mode=ro", uri=True)
        try:
            tables = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            attempts = src.execute("SELECT model, digest, ts FROM attempts").fetchall() if "attempts" in tables else []
            cooldowns = src.execute("SELECT model, until FROM cooldown").fetchall() if "cooldown" in tables else []
        finally:
            src.close()
        imported = 0
        with self._tx() as cur:
            for model, digest, ts in attempts:
                rid = f"legacy-{digest[:16]}-{int(ts * 1000)}"
                cur.execute("SELECT 1 FROM reservations WHERE id=?", (rid,))
                if cur.fetchone():
                    continue
                cur.execute("INSERT INTO reservations VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (rid, provider_name, project, model, digest, ts, ts, 0, None, "uncertain",
                             "legacy_import", "legacy", now, "imported without outcome"))  # fmt: skip
                imported += 1
            for model, until in cooldowns:
                scope = f"{provider_name}:{project}:{model}"
                cur.execute("SELECT until FROM cooldowns WHERE scope=?", (scope,))
                row = cur.fetchone()
                if not row:
                    cur.execute("INSERT INTO cooldowns VALUES(?,?,?)", (scope, until, "legacy_import"))
                elif row[0] < until:
                    cur.execute("UPDATE cooldowns SET until=? WHERE scope=?", (until, scope))
            self._audit(cur, now, "legacy_import", source=str(legacy), attempts=imported, cooldowns=len(cooldowns))
        return imported


class PostgresLedger(Ledger):
    """Shared ledger. ``dsn`` comes from ARCHWATCH_QUOTA_DSN (an owner-provisioned secret); it is never logged."""

    shared = True
    placeholder = "%s"

    def __init__(self, dsn, connect_timeout=10):
        try:
            import psycopg
        except ImportError as error:
            raise LedgerUnavailable("psycopg is not installed") from error
        self._psycopg = psycopg
        self.dsn = dsn
        self.connect_timeout = connect_timeout
        with self._tx() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('archwatch-quota-schema'))")
            for statement in SCHEMA:
                cur.execute(statement)

    def _tx(self, project=None):
        ledger = self

        class Tx:
            def __enter__(self):
                try:
                    self.db = ledger._psycopg.connect(ledger.dsn, connect_timeout=ledger.connect_timeout)
                    self.cur = self.db.cursor()
                    if project:  # serialize every reservation for one provider project, across all machines
                        self.cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (project,))
                except ledger._psycopg.Error as error:
                    raise LedgerUnavailable(type(error).__name__) from error
                return self.cur

            def __exit__(self, kind, value, tb):
                try:
                    if kind:
                        self.db.rollback()
                    else:
                        self.db.commit()
                finally:
                    self.db.close()
                return False

        return Tx()


def open_ledger(mode, env=None):
    """The ledger for a run: shared when ARCHWATCH_QUOTA_DSN is set, otherwise local (manual mode only)."""
    env = os.environ if env is None else env
    dsn = env.get("ARCHWATCH_QUOTA_DSN", "").strip()
    if dsn:
        return PostgresLedger(dsn)
    if mode == "automated":
        raise LedgerUnavailable("automated research needs ARCHWATCH_QUOTA_DSN")
    return SQLiteLedger(Path(env.get("ARCHWATCH_QUOTA_PATH") or LOCAL))


def main(argv=None):
    """Operator commands. The ledger is chosen exactly as research runs choose it (ARCHWATCH_QUOTA_DSN or local)."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--mode", choices=("manual", "automated"), default="manual")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    off = sub.add_parser("suspend", help="emergency stop for every runner sharing this ledger")
    off.add_argument("reason")
    on = sub.add_parser("resume", help="explicit recovery after a suspension")
    on.add_argument("--actor", required=True)
    on.add_argument("reason")
    legacy = sub.add_parser("import-legacy", help="carry build/lab66/quota.sqlite forward (read-only, idempotent)")
    legacy.add_argument("path", type=Path, nargs="?", default=ROOT / "build/lab66/quota.sqlite")
    args = parser.parse_args(argv)
    ledger = open_ledger(args.mode)
    if args.command == "suspend":
        ledger.suspend(args.reason)
    elif args.command == "resume":
        ledger.resume(args.actor, args.reason)
    elif args.command == "import-legacy":
        if not isinstance(ledger, SQLiteLedger):
            parser.error("legacy import targets the local ledger")
        print(f"imported {ledger.import_legacy(args.path)} attempts")
        return
    rows = ledger.reservations()
    counts = {}
    for row in rows:
        counts[row[3]] = counts.get(row[3], 0) + 1
    print(json.dumps({"backend": type(ledger).__name__, "shared": ledger.shared, "state": ledger.state(),
                      "reservations": counts}, indent=1, sort_keys=True))  # fmt: skip


if __name__ == "__main__":
    main()
