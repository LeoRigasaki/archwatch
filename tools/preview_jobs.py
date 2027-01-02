"""Durable preview jobs: shared job state, asynchronous dispatch, run reconciliation and requester updates (6E.2).

The Discord intake (tools/discord_intake.py) only verifies, authorizes and *persists* a request, then acknowledges.
Everything after that happens here, in workers that share one job store:

    queued ─claim─▶ dispatching ─accepted─▶ dispatched ─run found─▶ running ─run-job result─▶ complete | blocked
       ▲                │  │                    │                        └─run concluded badly─▶ failed
       │  lease expired │  └─sent, outcome unknown (timeout, 5xx, lease expired after send)─▶ uncertain
       └─ before send ──┘                                                                       │
       ▲       confirmed failure (GitHub refused, or nothing sent) with attempts left ─┐        run found ─▶ running
       └──────────────────────────────────────────────────────────────────────────────┘        no run within window
                                                          confirmed failure, no attempts left ─▶ failed   ─▶ needs_operator

* **Store.** ``JobStore`` has one contract and two backends: SQLite (``BEGIN IMMEDIATE``) for local work and tests,
  PostgreSQL for the shared store (``ARCHWATCH_JOBS_DSN``). Every mutation is one transaction; on PostgreSQL it also
  holds ``pg_advisory_xact_lock(hashtext('archwatch-preview-jobs'))``, so independent workers on any host are
  serialized. Job tables are separate from the quota ledger's. A partial unique index forbids two *active* jobs with
  the same equivalence key (checkpoint and revision, or normalised unresolved selector).
* **Idempotent submission.** The job ID is derived from the request ID (itself derived from the Discord application
  and interaction IDs), so redelivery maps to the same job. The same request ID with different content is refused;
  an equivalent active request returns the existing job. The exact selector and resolution are stored verbatim.
* **Leases.** A worker claims the oldest queued job with an expiring lease and a lease token and counts the attempt.
  It records ``sent_at`` in its own committed transaction *before* calling GitHub. A stale worker (expired or
  replaced lease) can change nothing. An expired lease before sending returns the job to the queue (attempt counted);
  after sending it makes the job ``uncertain``, never queued: GitHub may already have accepted it.
* **Dispatch outcomes.** 200 with ``workflow_run_id`` (GitHub's current contract) correlates the run immediately; a
  bare 204 leaves correlation to the reconciler; 4xx is a confirmed refusal; 5xx, a timeout or a broken connection
  after sending is uncertain; a failure before any byte was sent (``NotSent``) is a confirmed failure. Confirmed
  failures retry up to ``max_attempts``; uncertain outcomes are never re-dispatched automatically.
* **Reconciliation.** Dispatched and uncertain jobs without a run are matched to workflow runs by the run name the
  workflow sets from the opaque job ID and attempt (``preview-job <job_id> attempt <n>``). A run found makes the job ``running``; a run's
  conclusion finishes it. Without a run within ``uncertain_window_seconds`` the job becomes ``needs_operator``:
  GitHub cannot tell us whether it was accepted, so only an audited operator action (``release``) dispatches again.
* **Actions inputs** carry only the opaque job ID and the dispatch attempt. The workflow loads the verified request from the store
  (``run-job``), validates it against trusted configuration and, in 6E.2, performs a fixture-backed preview check.
* **Requester updates.** Follow-ups go to the requester's own interaction webhook, ephemeral and mention-free,
  reporting job ID, state and a reason code only. Tokens expire after 15 minutes; an expired or refused token is
  purged without touching job state, and the requester can still use ``/status``.

The audit table records every transition with fixed reason codes. Logs never contain selectors, request bodies,
interaction tokens or access tokens.

Usage:
    python tools/preview_jobs.py worker [--once] | reconcile | notify | status JOB | release JOB --actor NAME REASON
    python tools/preview_jobs.py run-job --job-id JOB --attempt N   # what the inactive workflow template runs
    python tools/preview_jobs.py demo                      # local end-to-end run with mocked Discord and GitHub
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sqlite3
import sys
import time
import uuid
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/preview_jobs.yaml"
for p in (ROOT / "reader", ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

LOG = logging.getLogger("archwatch.preview_jobs")
ACTIVE = ("queued", "dispatching", "dispatched", "uncertain", "running")
# Equivalent requests are grouped while a job is active *or* waits for an operator: an unresolved dispatch outcome
# must not be side-stepped by a fresh /add for the same target (6E.2 audit fix).
GUARDED = (*ACTIVE, "needs_operator")
TERMINAL = ("complete", "blocked", "failed", "needs_operator")
REPORTED = ("running", "complete", "blocked", "failed", "needs_operator")
JOB_ID = re.compile(r"job-[0-9a-f]{32}")
TOKEN_LIFETIME = 15 * 60


class StoreUnavailable(RuntimeError):
    pass


class StaleLease(RuntimeError):
    """The caller's lease expired or was replaced; nothing was changed."""


class Conflict(ValueError):
    pass


def _log(event, **fields):
    LOG.info(json.dumps(dict(event=event, **fields), sort_keys=True))


# ---------------------------------------------------------------------------------------------- configuration
def load_config(path=None):
    data = yaml.safe_load(Path(path or CONFIG).read_text())
    keys = {"version", "dsn_env", "local_path", "lease_seconds", "uncertain_window_seconds", "ack_budget_seconds",
            "run_name_prefix", "notify_margin_seconds"}  # fmt: skip
    if not isinstance(data, dict) or set(data) != keys or data["version"] != 1:
        raise ValueError("preview jobs config version 1 with exactly the documented keys required")
    for key, lo, hi in (("lease_seconds", 10, 3600), ("uncertain_window_seconds", 60, 86400),
                        ("notify_margin_seconds", 0, 600)):  # fmt: skip
        if type(data[key]) is not int or not lo <= data[key] <= hi:
            raise ValueError(f"{key} must be an integer from {lo} to {hi}")
    if not isinstance(data["ack_budget_seconds"], (int, float)) or not 0.1 <= data["ack_budget_seconds"] <= 2.5:
        raise ValueError("ack_budget_seconds must leave margin inside Discord's 3-second deadline (0.1-2.5)")
    if not re.fullmatch(r"[a-z][a-z-]{2,30}", str(data["run_name_prefix"])):
        raise ValueError("run_name_prefix must be a short lowercase label")
    return data


def job_id_for(request_id):
    return "job-" + hashlib.sha256(f"archwatch-6e2-job:{request_id}".encode()).hexdigest()[:32]


def equivalence_key(request):
    """Two active jobs are equivalent when they target the same checkpoint and revision, or, unresolved, the same
    normalised selector. The exact selector is still stored per job."""
    import onboard

    r = request["resolution"]
    if r["checkpoint"]:
        return "checkpoint:" + r["checkpoint"].casefold() + "@" + (r["revision"] or "*")
    return "selector:" + onboard.normalize(request["selector"])


# ---------------------------------------------------------------------------------------------- store
SCHEMA = [
    """CREATE TABLE IF NOT EXISTS preview_jobs(
        job_id TEXT PRIMARY KEY, request_id TEXT NOT NULL UNIQUE, equivalence_key TEXT NOT NULL,
        request_json TEXT NOT NULL, request_sha256 TEXT NOT NULL, requester TEXT NOT NULL,
        state TEXT NOT NULL, attempts INTEGER NOT NULL, max_attempts INTEGER NOT NULL,
        lease_token TEXT, lease_owner TEXT, lease_expires DOUBLE PRECISION, sent_at DOUBLE PRECISION,
        run_id BIGINT, run_url TEXT, reason TEXT, result_json TEXT,
        notify_app TEXT, notify_token TEXT, token_expires DOUBLE PRECISION, notified_state TEXT,
        created DOUBLE PRECISION NOT NULL, updated DOUBLE PRECISION NOT NULL, result_attempt INTEGER,
        exec_attempt INTEGER, exec_token TEXT, exec_expires DOUBLE PRECISION)""",
    # Every request ID ever accepted, with its content digest and the job it belongs to, including requests grouped
    # with an existing equivalent job. Redelivery resolves here, whatever state the job is in.
    """CREATE TABLE IF NOT EXISTS preview_job_requests(request_id TEXT PRIMARY KEY, request_sha256 TEXT NOT NULL,
        job_id TEXT NOT NULL, grouped INTEGER NOT NULL, created DOUBLE PRECISION NOT NULL)""",
    "DROP INDEX IF EXISTS preview_jobs_active_equivalent",  # 2902e99: covered only the active states
    """CREATE UNIQUE INDEX IF NOT EXISTS preview_jobs_guarded_equivalent ON preview_jobs(equivalence_key)
        WHERE state IN ('queued','dispatching','dispatched','uncertain','running','needs_operator')""",
    "CREATE INDEX IF NOT EXISTS preview_jobs_state ON preview_jobs(state, created)",
    """CREATE TABLE IF NOT EXISTS preview_job_events(ts DOUBLE PRECISION NOT NULL, job_id TEXT NOT NULL,
        event TEXT NOT NULL, detail TEXT NOT NULL)""",
    # Owner approvals of one reviewed artifact per job attempt (tools/preview_approval.py).
    """CREATE TABLE IF NOT EXISTS preview_approvals(job_id TEXT NOT NULL, attempt INTEGER NOT NULL,
        output_sha256 TEXT NOT NULL, preview_sha256 TEXT NOT NULL, approver TEXT NOT NULL, proposal TEXT NOT NULL,
        created DOUBLE PRECISION NOT NULL, base_commit TEXT, PRIMARY KEY(job_id, attempt))""",
]
COLUMNS = ("job_id", "request_id", "equivalence_key", "request_json", "request_sha256", "requester", "state", "attempts",
           "max_attempts", "lease_token", "lease_owner", "lease_expires", "sent_at", "run_id", "run_url", "reason",
           "result_json", "notify_app", "notify_token", "token_expires", "notified_state", "created", "updated",
           "result_attempt", "exec_attempt", "exec_token", "exec_expires")  # fmt: skip
# (table, column, type) added after a store may already exist locally.
MIGRATIONS = [("preview_jobs", "result_attempt", "INTEGER"), ("preview_jobs", "exec_attempt", "INTEGER"),
              ("preview_jobs", "exec_token", "TEXT"), ("preview_jobs", "exec_expires", "DOUBLE PRECISION"),
              ("preview_approvals", "base_commit", "TEXT")]  # fmt: skip


_ANY = object()  # transition(): no run-ID condition


class JobStore:
    """Shared job state. Subclasses provide ``_tx()`` (one transaction, serialized across workers)."""

    placeholder = "?"
    shared = False

    def _q(self, sql):
        return sql.replace("?", self.placeholder)

    def _event(self, cur, now, job_id, event, **detail):
        cur.execute(self._q("INSERT INTO preview_job_events VALUES(?,?,?,?)"),
                    (now, job_id, event, json.dumps(detail, sort_keys=True)))  # fmt: skip

    def _row(self, cur, job_id):
        cur.execute(self._q(f"SELECT {', '.join(COLUMNS)} FROM preview_jobs WHERE job_id=?"), (job_id,))
        row = cur.fetchone()
        return dict(zip(COLUMNS, row)) if row else None

    def _set(self, cur, job_id, now, **fields):
        cols = ", ".join(f"{k}=?" for k in fields)
        cur.execute(self._q(f"UPDATE preview_jobs SET {cols}, updated=? WHERE job_id=?"),
                    (*fields.values(), now, job_id))  # fmt: skip

    def _run(self, fn):
        try:
            with self._tx() as cur:
                return fn(cur)
        except (StaleLease, Conflict):
            raise
        except StoreUnavailable:
            raise
        except Exception as error:  # noqa: BLE001 - any storage fault is reported as unavailable, never as success
            if type(error).__module__.startswith(("sqlite3", "psycopg")):
                raise StoreUnavailable(type(error).__name__) from error
            raise

    def _remember(self, cur, request_id, identity, job_id, grouped, now):
        cur.execute(self._q("INSERT INTO preview_job_requests VALUES(?,?,?,?,?)"),
                    (request_id, identity, job_id, int(grouped), now))  # fmt: skip

    # -- submission --------------------------------------------------------------------------------------------
    def submit(self, request, identity, *, max_attempts, notify_app=None, notify_token=None, token_expires=None,
               now=None):  # fmt: skip
        """Persist a verified request. Returns (status, job): ``created``, ``duplicate`` (same request ID and
        content), ``equivalent`` (another active job targets the same checkpoint or selector)."""
        now = time.time() if now is None else now
        job_id = job_id_for(request["request_id"])
        key = equivalence_key(request)

        def go(cur):
            cur.execute(self._q("SELECT request_sha256, job_id FROM preview_job_requests WHERE request_id=?"),
                        (request["request_id"],))  # fmt: skip
            known = cur.fetchone()
            if known:  # redelivery: the original job, even if it finished or the request was grouped with another
                if known[0] != identity:
                    raise Conflict("request ID reused for a different request")
                return "duplicate", self._row(cur, known[1])
            existing = self._row(cur, job_id)
            if existing:  # a job created before the request table existed
                if existing["request_sha256"] != identity:
                    raise Conflict("request ID reused for a different request")
                self._remember(cur, request["request_id"], identity, job_id, False, now)
                return "duplicate", existing
            cur.execute(self._q(f"SELECT job_id FROM preview_jobs WHERE equivalence_key=? AND state IN "
                                f"({','.join('?' * len(GUARDED))})"), (key, *GUARDED))  # fmt: skip
            other = cur.fetchone()
            if other:
                self._remember(cur, request["request_id"], identity, other[0], True, now)
                self._event(cur, now, other[0], "equivalent_request", request_id=request["request_id"])
                return "equivalent", self._row(cur, other[0])
            values = dict(job_id=job_id, request_id=request["request_id"], equivalence_key=key,
                          request_json=json.dumps(request, sort_keys=True), request_sha256=identity,
                          requester=request["interaction"]["user_id"], state="queued", attempts=0,
                          max_attempts=max_attempts, lease_token=None, lease_owner=None, lease_expires=None,
                          sent_at=None, run_id=None, run_url=None, reason=None, result_json=None,
                          notify_app=notify_app, notify_token=notify_token, token_expires=token_expires,
                          notified_state="queued", created=now, updated=now, result_attempt=None,
                          exec_attempt=None, exec_token=None, exec_expires=None)  # fmt: skip
            cur.execute(self._q(f"INSERT INTO preview_jobs({', '.join(COLUMNS)}) VALUES({','.join('?' * len(COLUMNS))})"),
                        tuple(values[c] for c in COLUMNS))  # fmt: skip
            self._remember(cur, request["request_id"], identity, job_id, False, now)
            self._event(cur, now, job_id, "queued", resolution=request["resolution"]["status"])
            return "created", values

        return self._run(go)

    # -- dispatch leases ----------------------------------------------------------------------------------------
    def _expire_leases(self, cur, now):
        cur.execute(self._q("SELECT job_id, sent_at, attempts, max_attempts FROM preview_jobs WHERE state='dispatching' "
                            "AND lease_expires<?"), (now,))  # fmt: skip
        for job_id, sent_at, attempts, max_attempts in cur.fetchall():
            if self._finish_pending(cur, job_id, now, "lease_expired_after_result"):
                continue
            if sent_at is not None:  # GitHub may have accepted it: never back to the queue
                state, reason = "uncertain", "lease_expired_after_send"
            elif attempts >= max_attempts:
                state, reason = "failed", "lease_expired_attempts_exhausted"
            else:
                state, reason = "queued", "lease_expired_before_send"
            self._set(cur, job_id, now, state=state, reason=reason, lease_token=None, lease_owner=None,
                      lease_expires=None)  # fmt: skip
            self._event(cur, now, job_id, state, reason=reason)

    def claim(self, worker, *, lease_seconds, now=None):
        """Lease the oldest queued job. Returns (job, lease_token) or (None, None)."""
        now = time.time() if now is None else now

        def go(cur):
            self._expire_leases(cur, now)
            cur.execute("SELECT job_id FROM preview_jobs WHERE state='queued' ORDER BY created, job_id LIMIT 1")
            row = cur.fetchone()
            if not row:
                return None, None
            token = uuid.uuid4().hex
            self._set(cur, row[0], now, state="dispatching", lease_token=token, lease_owner=worker,
                      lease_expires=now + lease_seconds, sent_at=None, reason=None)  # fmt: skip
            cur.execute(self._q("UPDATE preview_jobs SET attempts=attempts+1 WHERE job_id=?"), (row[0],))
            self._event(cur, now, row[0], "claimed", worker=worker)
            return self._row(cur, row[0]), token

        return self._run(go)

    def _leased(self, cur, job_id, token, now):
        job = self._row(cur, job_id)
        if not job or job["state"] != "dispatching" or job["lease_token"] != token or job["lease_expires"] < now:
            raise StaleLease(job_id)
        return job

    def mark_sent(self, job_id, token, now=None):
        """Committed before the GitHub call: from here on, an interrupted dispatch is uncertain, not retryable."""
        now = time.time() if now is None else now

        def go(cur):
            self._leased(cur, job_id, token, now)
            self._set(cur, job_id, now, sent_at=now)
            self._event(cur, now, job_id, "sending")

        self._run(go)

    def record_dispatch(self, job_id, token, outcome, *, run_id=None, run_url=None, reason="", now=None):
        """``accepted`` | ``uncertain`` | ``refused`` (confirmed, GitHub said no) | ``not_sent`` (confirmed)."""
        now = time.time() if now is None else now

        def go(cur):
            job = self._leased(cur, job_id, token, now)
            clear = dict(lease_token=None, lease_owner=None, lease_expires=None)
            if job["result_json"] and job["result_attempt"] == job["attempts"]:
                # The workflow already reported for this attempt (it ran before GitHub's response reached us): the
                # run provably exists, so whatever the response says, the recorded result stands.
                self._set(cur, job_id, now, run_id=run_id or job["run_id"], run_url=run_url or job["run_url"], **clear)
                state = self._finish_pending(cur, job_id, now, f"result_before_ack_{outcome}")
                return state
            if outcome == "accepted":
                state = "running" if run_id else "dispatched"
                self._set(cur, job_id, now, state=state, run_id=run_id, run_url=run_url, reason=reason or None, **clear)
            elif outcome == "uncertain":
                state = "uncertain"
                self._set(cur, job_id, now, state=state, reason=reason, **clear)
            elif outcome in ("refused", "not_sent"):
                state = "queued" if job["attempts"] < job["max_attempts"] else "failed"
                self._set(cur, job_id, now, state=state, reason=reason, sent_at=None, **clear)
            else:
                raise ValueError(f"unknown dispatch outcome {outcome}")
            self._event(cur, now, job_id, state, outcome=outcome, reason=reason, run_id=run_id)
            return state

        return self._run(go)

    def _finish_pending(self, cur, job_id, now, event):
        """Apply a result recorded while the dispatch was still leased. Returns the new state, or None."""
        job = self._row(cur, job_id)
        if not (job and job["result_json"] and job["result_attempt"] == job["attempts"]):
            return None
        state = json.loads(job["result_json"])["state"]
        self._set(cur, job_id, now, state=state, reason=json.loads(job["result_json"])["outcome"], lease_token=None,
                  lease_owner=None, lease_expires=None)  # fmt: skip
        self._event(cur, now, job_id, state, reason=event, attempt=job["attempts"])
        return state

    def claim_execution(self, job_id, attempt, runner, *, lease_seconds, now=None):
        """Claim the right to run one dispatch attempt's workflow, atomically and before any preview file is touched.
        Refused (ValueError) when the attempt is stale, already has a result, is not dispatched, or another run holds
        an unexpired claim for it. Returns the execution token."""
        now = time.time() if now is None else now

        def go(cur):
            job = self._row(cur, job_id)
            if job is None:
                raise ValueError("unknown_job")
            if type(attempt) is not int or attempt != job["attempts"] or attempt < 1:
                raise ValueError("stale_attempt")
            if job["result_json"] or job["state"] in ("complete", "blocked", "failed"):
                raise ValueError("attempt_completed")
            if job["state"] not in ("dispatching", "dispatched", "uncertain", "running", "needs_operator"):
                raise ValueError("not_executable")
            if job["exec_attempt"] == attempt and job["exec_token"] and (job["exec_expires"] or 0) > now:
                raise ValueError("already_executing")
            token = uuid.uuid4().hex
            self._set(cur, job_id, now, exec_attempt=attempt, exec_token=token, exec_expires=now + lease_seconds)
            self._event(cur, now, job_id, "executing", attempt=attempt, runner=runner[:64])
            return token

        return self._run(go)

    def release_execution(self, job_id, token, now=None):
        now = time.time() if now is None else now

        def go(cur):
            job = self._row(cur, job_id)
            if job and job["exec_token"] == token:
                self._set(cur, job_id, now, exec_token=None, exec_expires=None)
                self._event(cur, now, job_id, "execution_released", attempt=job["exec_attempt"])

        self._run(go)

    def record_result(self, job_id, attempt, state, result, now=None, exec_token=None):
        """A workflow run's result, bound to its job and dispatch attempt, safe in either order with the dispatch
        response: recorded while the dispatch is still leased, it is applied when the worker records GitHub's
        answer (or the lease expires); recorded afterwards, it finishes the job at once. A result for an older
        attempt, or a second result for the same attempt, is refused and never overwrites."""
        now = time.time() if now is None else now
        if state not in ("complete", "blocked"):
            raise ValueError("invalid_result_state")

        def go(cur):
            job = self._row(cur, job_id)
            if job is None:
                raise ValueError("unknown_job")
            if type(attempt) is not int or attempt != job["attempts"] or attempt < 1:
                self._event(cur, now, job_id, "result_refused", reason="stale_attempt", attempt=attempt
                            if type(attempt) is int else None)  # fmt: skip
                raise ValueError("stale_attempt")
            if job["result_json"]:
                raise ValueError("result_recorded")
            if exec_token is not None and job["exec_token"] != exec_token:  # our claim lapsed and was taken over
                raise ValueError("execution_claim_lost")
            payload = json.dumps(dict(result, state=state, attempt=attempt), sort_keys=True)
            if job["state"] == "dispatching":
                self._set(
                    cur, job_id, now, result_json=payload, result_attempt=attempt, exec_token=None, exec_expires=None
                )
                self._event(cur, now, job_id, "result_pending_ack", attempt=attempt, outcome=result["outcome"])
                return "dispatching"
            if job["state"] not in ("dispatched", "uncertain", "running", "needs_operator"):
                raise ValueError(f"result_not_expected_{job['state']}")
            self._set(cur, job_id, now, state=state, reason=result["outcome"], result_json=payload,
                      result_attempt=attempt, exec_token=None, exec_expires=None)  # fmt: skip
            self._event(cur, now, job_id, state, reason=result["outcome"], attempt=attempt)
            return state

        return self._run(go)

    # -- reconciliation and results ---------------------------------------------------------------------------
    def jobs(self, *states):
        def go(cur):
            cur.execute(self._q(f"SELECT job_id FROM preview_jobs WHERE state IN ({','.join('?' * len(states))}) "
                                "ORDER BY created, job_id"), states)  # fmt: skip
            return [self._row(cur, r[0]) for r in cur.fetchall()]

        return self._run(go)

    def get(self, job_id):
        return self._run(lambda cur: self._row(cur, job_id))

    def transition(self, job_id, expected, state, *, attempt=None, run_id=_ANY, now=None, **fields):
        """Move a job only if it is still in one of the ``expected`` states and, when given, still on dispatch
        ``attempt`` with correlated run ``run_id``. The checks and the change share one transaction, so a lookup that
        began before a release or a re-dispatch can never write its answer onto a newer attempt."""
        now = time.time() if now is None else now

        def go(cur):
            job = self._row(cur, job_id)
            if not job or job["state"] not in expected:
                return False
            if attempt is not None and job["attempts"] != attempt:
                return False
            if run_id is not _ANY and job["run_id"] != run_id:
                return False
            if "new_run_id" in fields:
                fields["run_id"] = fields.pop("new_run_id")
            self._set(cur, job_id, now, state=state, **fields)
            self._event(cur, now, job_id, state, reason=fields.get("reason"), run_id=fields.get("run_id"))
            return True

        return self._run(go)

    def notified(self, job_id, *, state=None, purge_token=False, event="notified", now=None):
        now = time.time() if now is None else now

        def go(cur):
            fields = {}
            if state:
                fields["notified_state"] = state
            if purge_token:
                fields.update(notify_token=None, token_expires=None)
            if fields:
                self._set(cur, job_id, now, **fields)
            self._event(cur, now, job_id, event, state=state)

        self._run(go)

    def release(self, job_id, actor, reason, now=None):
        """Operator decision to dispatch a ``needs_operator`` or ``uncertain`` job again (audited)."""
        now = time.time() if now is None else now

        def go(cur):
            job = self._row(cur, job_id)
            if not job or job["state"] not in ("needs_operator", "uncertain"):
                raise Conflict(f"{job_id} is not awaiting an operator decision")
            self._set(cur, job_id, now, state="queued", reason="operator_release", sent_at=None,
                      max_attempts=job["attempts"] + 1)  # fmt: skip
            self._event(cur, now, job_id, "operator_release", actor=actor[:64], reason=reason[:200])

        self._run(go)

    def approval(self, job_id):
        keys = ("attempt", "output_sha256", "preview_sha256", "approver", "proposal", "created", "base_commit")

        def go(cur):
            cur.execute(self._q("SELECT attempt, output_sha256, preview_sha256, approver, proposal, created, base_commit "
                                "FROM preview_approvals WHERE job_id=? ORDER BY attempt DESC"), (job_id,))  # fmt: skip
            row = cur.fetchone()
            return dict(zip(keys, row)) if row else None

        return self._run(go)

    def record_approval(self, job_id, attempt, output_sha, preview_sha, approver, proposal, base_commit=None, now=None):
        """Insert once per job attempt. Returns (committed approval, created). A concurrent or repeated approval of the
        same artifact returns the row that won; an approval of different digests for the same attempt is refused.
        Exports (proposal.json) are written from the returned committed row, never from the caller's arguments."""
        now = time.time() if now is None else now
        keys = ("attempt", "output_sha256", "preview_sha256", "approver", "proposal", "created", "base_commit")

        def go(cur):
            job = self._row(cur, job_id)
            if not job or job["state"] != "complete" or job["attempts"] != attempt:
                raise Conflict("job_not_reviewable")
            cur.execute(self._q("SELECT attempt, output_sha256, preview_sha256, approver, proposal, created, base_commit "
                                "FROM preview_approvals WHERE job_id=? AND attempt=?"), (job_id, attempt))  # fmt: skip
            row = cur.fetchone()
            if row:
                if (row[1], row[2]) != (output_sha, preview_sha):
                    raise Conflict("approved_artifact_differs")
                return dict(zip(keys, row)), False
            values = (attempt, output_sha, preview_sha, approver, proposal, now, base_commit)
            cur.execute(self._q("INSERT INTO preview_approvals(job_id, attempt, output_sha256, preview_sha256, approver, "
                                "proposal, created, base_commit) VALUES(?,?,?,?,?,?,?,?)"), (job_id, *values))  # fmt: skip
            self._event(cur, now, job_id, "approved", attempt=attempt, approver=approver[:32],
                        output_sha256=output_sha, preview_sha256=preview_sha)  # fmt: skip
            return dict(zip(keys, values)), True

        return self._run(go)

    def events(self, job_id):
        def go(cur):
            cur.execute(
                self._q("SELECT ts, event, detail FROM preview_job_events WHERE job_id=? ORDER BY ts"), (job_id,)
            )
            return cur.fetchall()

        return self._run(go)


class _SQLiteCursor:
    def __init__(self, db):
        self.cur = db.cursor()

    def execute(self, sql, args=()):
        self.cur.execute(sql, args)

    def fetchone(self):
        return self.cur.fetchone()

    def fetchall(self):
        return self.cur.fetchall()


class SQLiteJobStore(JobStore):
    """Local, single-host store for development and tests. Not valid for shared deployment."""

    def __init__(self, path, timeout=10.0):
        self.path, self.timeout = Path(path), timeout
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._tx() as cur:
                cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='preview_jobs'")
                existed = cur.fetchone() is not None
                for statement in SCHEMA:
                    cur.execute(statement.replace("DOUBLE PRECISION", "REAL").replace("BIGINT", "INTEGER"))
                if existed:
                    for table, column, kind in MIGRATIONS:
                        cur.execute(f"PRAGMA table_info({table})")
                        if column not in {r[1] for r in cur.fetchall()}:
                            cur.execute(
                                f"ALTER TABLE {table} ADD COLUMN {column} {kind.replace('DOUBLE PRECISION', 'REAL')}"
                            )
        except (OSError, sqlite3.Error) as error:
            raise StoreUnavailable(type(error).__name__) from error

    def _tx(self):
        store = self

        class Tx:
            def __enter__(self):
                try:
                    self.db = sqlite3.connect(store.path, timeout=store.timeout, isolation_level=None)
                    self.db.execute("BEGIN IMMEDIATE")
                except sqlite3.Error as error:
                    raise StoreUnavailable(type(error).__name__) from error
                return _SQLiteCursor(self.db)

            def __exit__(self, kind, value, tb):
                try:
                    self.db.execute("ROLLBACK" if kind else "COMMIT")
                finally:
                    self.db.close()
                return False

        return Tx()


class PostgresJobStore(JobStore):
    """Shared store. ``dsn`` comes from the environment (an owner-provisioned secret) and is never logged."""

    placeholder = "%s"
    shared = True

    def __init__(self, dsn, connect_timeout=5):
        try:
            import psycopg
        except ImportError as error:
            raise StoreUnavailable("psycopg is not installed") from error
        self._psycopg, self.dsn, self.connect_timeout = psycopg, dsn, connect_timeout
        with self._tx() as cur:
            for statement in SCHEMA:
                cur.execute(statement)
            for table, column, kind in MIGRATIONS:
                cur.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {kind}")

    def _tx(self):
        store = self

        class Tx:
            def __enter__(self):
                try:
                    self.db = store._psycopg.connect(store.dsn, connect_timeout=store.connect_timeout)
                    self.cur = self.db.cursor()
                    self.cur.execute("SELECT pg_advisory_xact_lock(hashtext('archwatch-preview-jobs'))")
                except store._psycopg.Error as error:
                    raise StoreUnavailable(type(error).__name__) from error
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


def open_store(config=None, env=None):
    """Shared PostgreSQL when the DSN variable is set, else the local SQLite file."""
    config = config or load_config()
    env = os.environ if env is None else env
    dsn = env.get(config["dsn_env"], "").strip()
    return PostgresJobStore(dsn) if dsn else SQLiteJobStore(ROOT / config["local_path"])


# ---------------------------------------------------------------------------------------------- GitHub adapter
class NotSent(Exception):
    """Raised by a transport when the request provably never left this host (DNS failure, connection refused)."""


class ActionsAdapter:
    """``workflow_dispatch`` and run lookups for the destination in config/discord_intake.yaml only.

    ``transport(method, url, headers, body) -> (status, json_or_None)``. 6E.2 ships no live transport."""

    def __init__(self, intake_config, transport=None, env=None):
        self.config, self.transport = intake_config, transport
        self.env = os.environ if env is None else env
        d = intake_config["dispatch"]
        self.base = f"https://api.github.com/repos/{d['repository']}/actions"
        self.workflow, self.ref = d["workflow"], d["ref"]

    def _headers(self):
        token = self.env.get(self.config["dispatch"]["token_env"], "")
        return {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
                "Authorization": f"Bearer {token}"}  # fmt: skip

    def dispatch(self, job_id, attempt):
        """Returns (outcome, run_id, run_url, reason). Inputs hold only the opaque job ID and the attempt number,
        which binds the run's result to this dispatch attempt."""
        if not JOB_ID.fullmatch(job_id) or type(attempt) is not int or attempt < 1:
            return "not_sent", None, None, "invalid_job_id"
        if self.transport is None:
            return "not_sent", None, None, "dispatch_disabled"
        body = json.dumps(
            {"ref": self.ref, "inputs": {"job_id": job_id, "attempt": str(attempt)}}, sort_keys=True
        ).encode()
        try:
            status, payload = self.transport("POST", f"{self.base}/workflows/{self.workflow}/dispatches",
                                             self._headers(), body)  # fmt: skip
        except NotSent:
            return "not_sent", None, None, "transport_not_sent"
        except Exception as error:  # noqa: BLE001 - after sending, any failure leaves the outcome unknown
            return "uncertain", None, None, f"transport_{type(error).__name__}"[:64]
        if status == 200 and isinstance(payload, dict) and type(payload.get("workflow_run_id")) is int:
            return "accepted", payload["workflow_run_id"], str(payload.get("html_url") or "")[:300], "dispatch_200"
        if status in (200, 204):
            return "accepted", None, None, f"dispatch_{status}"
        if isinstance(status, int) and 400 <= status < 500:
            return "refused", None, None, f"dispatch_http_{status}"
        return (
            "uncertain",
            None,
            None,
            f"dispatch_http_{status}" if isinstance(status, int) else "dispatch_http_invalid",
        )

    def runs_since(self, since):
        """Workflow runs created since ``since`` (epoch seconds): [(id, display_title, status, conclusion, url)]."""
        created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(since))
        url = f"{self.base}/workflows/{self.workflow}/runs?event=workflow_dispatch&per_page=100&created=%3E%3D{created}"
        status, payload = self.transport("GET", url, self._headers(), None)
        if status != 200 or not isinstance(payload, dict):
            raise RuntimeError(f"run_list_http_{status}")
        return [(r.get("id"), r.get("display_title"), r.get("status"), r.get("conclusion"), r.get("html_url"))
                for r in payload.get("workflow_runs") or [] if isinstance(r, dict)]  # fmt: skip

    def run(self, run_id):
        status, payload = self.transport("GET", f"{self.base}/runs/{int(run_id)}", self._headers(), None)
        if status != 200 or not isinstance(payload, dict):
            raise RuntimeError(f"run_get_http_{status}")
        return payload.get("status"), payload.get("conclusion"), payload.get("html_url")


# ---------------------------------------------------------------------------------------------- workers
def dispatch_once(store, adapter, worker, jobs_config, now=None):
    """Claim and dispatch one job. Returns the new state, or None when the queue is empty."""
    job, token = store.claim(worker, lease_seconds=jobs_config["lease_seconds"], now=now)
    if job is None:
        return None
    store.mark_sent(job["job_id"], token, now=now)
    outcome, run_id, run_url, reason = adapter.dispatch(job["job_id"], job["attempts"])
    try:
        state = store.record_dispatch(job["job_id"], token, outcome, run_id=run_id, run_url=run_url, reason=reason,
                                      now=None if now is None else now + 1)  # fmt: skip
    except StaleLease:
        _log("stale_worker", job_id=job["job_id"], outcome=outcome)
        return "stale"
    _log("dispatch", job_id=job["job_id"], outcome=outcome, reason=reason, state=state)
    return state


def run_name(prefix, job_id, attempt):
    """The template's run-name: job and dispatch attempt, so a released job's second run is not a duplicate."""
    return f"{prefix} {job_id} attempt {attempt}"


def reconcile(store, adapter, jobs_config, now=None):
    """Correlate dispatched and uncertain jobs with runs and finish jobs whose runs concluded."""
    now = time.time() if now is None else now
    prefix = jobs_config["run_name_prefix"]
    changed = []
    unmatched = [j for j in store.jobs("dispatched", "uncertain") if not j["run_id"]]
    if unmatched:
        since = min(j["sent_at"] or j["created"] for j in unmatched) - 120
        try:
            runs = adapter.runs_since(since)
        except Exception as error:  # noqa: BLE001 - lookups failing changes nothing; the next pass retries
            _log(
                "reconcile_unavailable",
                reason=str(error)[:64] if isinstance(error, RuntimeError) else type(error).__name__,
            )
            runs = None
        for job in unmatched:
            if runs is None:
                break
            title = run_name(prefix, job["job_id"], job["attempts"])
            found = [r for r in runs if r[1] == title]
            # Guarded by the attempt and the still-missing run ID the lookup was made for.
            guard = dict(attempt=job["attempts"], run_id=None, now=now)
            if len(found) > 1:
                if store.transition(job["job_id"], ("dispatched", "uncertain"), "needs_operator", reason="several_runs",
                                    **guard):  # fmt: skip
                    changed.append((job["job_id"], "needs_operator"))
            elif found:
                run_id, _, _, _, url = found[0]
                if store.transition(job["job_id"], ("dispatched", "uncertain"), "running", run_url=str(url or "")[:300],
                                    reason="run_correlated", **guard, **{"new_run_id": run_id}):  # fmt: skip
                    changed.append((job["job_id"], "running"))
            elif now - (job["sent_at"] or job["created"]) > jobs_config["uncertain_window_seconds"]:
                if store.transition(job["job_id"], ("dispatched", "uncertain"), "needs_operator",
                                    reason="no_run_found_within_window", **guard):  # fmt: skip
                    changed.append((job["job_id"], "needs_operator"))
    for job in store.jobs("running"):
        if job["result_json"] or not job["run_id"]:
            continue
        try:
            status, conclusion, _ = adapter.run(job["run_id"])
        except Exception:  # noqa: BLE001
            continue
        # The poll answered for this attempt's run: apply it only if the job is still on that attempt and run.
        guard = dict(attempt=job["attempts"], run_id=job["run_id"], now=now)
        if status == "completed" and conclusion != "success":
            if store.transition(job["job_id"], ("running",), "failed", reason=f"run_{conclusion}"[:64], **guard):
                changed.append((job["job_id"], "failed"))
        elif status == "completed":
            if store.transition(job["job_id"], ("running",), "failed", reason="run_succeeded_without_result", **guard):
                changed.append((job["job_id"], "failed"))
    return changed


def validate_only(request, job, attempt, *, sources=None, **_):
    """The 6E.2 fixture-backed check, kept for the quick demo and unit tests: no preview is built."""
    import discord_intake

    r = request["resolution"]
    sources = sources or discord_intake.eligibility_sources()
    known = {k.casefold(): v for k, v in sources["catalog"].items()} | {
        k.casefold(): v for k, v in sources["registry"].items()}  # fmt: skip
    if r["status"] == "verified" and r["checkpoint"] and r["revision"] in known.get(r["checkpoint"].casefold(), ()):
        return "complete", dict(outcome="preview_request_validated", checkpoint=r["checkpoint"], revision=r["revision"])
    if r["status"] == "verified":
        return "blocked", dict(outcome="verified_revision_not_found")
    return "blocked", dict(outcome="resolution_pending_requires_hub_resolution")


def real_preview(request, job, attempt, *, sources=None, **kwargs):
    import preview_build

    return preview_build.build(request, job, attempt, sources=sources, **kwargs)


PREVIEW_BUILDER = real_preview  # what run-job uses; tests and the quick demo pass validate_only explicitly


def execute_job(store, job_id, attempt, intake_config, sources=None, now=None, builder=None, exec_lease=1800):
    """What the workflow runs: load the verified request by opaque ID, build its preview (tools/preview_build.py)
    and record the result for ``attempt``, the dispatch attempt that started this run."""
    import discord_intake

    if not isinstance(job_id, str) or not JOB_ID.fullmatch(job_id):
        raise ValueError("invalid_job_id")
    if type(attempt) is not int or attempt < 1:
        raise ValueError("invalid_attempt")
    job = store.get(job_id)
    if job is None:
        raise ValueError("unknown_job")
    request = json.loads(job["request_json"])
    discord_intake.validate_request(request, intake_config)
    if discord_intake.identity_digest(request) != job["request_sha256"] or job_id_for(request["request_id"]) != job_id:
        raise ValueError("stored_request_mismatch")
    # Claim this attempt's execution atomically before the builder may clear or rewrite its attempt folder: a
    # completed, stale or concurrently running attempt is refused here with zero builder calls.
    token = store.claim_execution(job_id, attempt, f"run-{os.getpid()}", lease_seconds=exec_lease, now=now)
    try:
        state, result = (builder or PREVIEW_BUILDER)(request, job, attempt, sources=sources)
    except BaseException:
        store.release_execution(job_id, token)
        raise
    recorded = store.record_result(job_id, attempt, state, result, now=now, exec_token=token)
    _log("job_result", job_id=job_id, attempt=attempt, state=recorded, reason=result["outcome"])
    return state if recorded == "dispatching" else recorded


# ---------------------------------------------------------------------------------------------- requester updates
MESSAGES = {
    "running": "Preview job {job} is running.",
    "complete": "Preview job {job} finished: {reason}. Preview only; nothing was published.",
    "blocked": "Preview job {job} is blocked: {reason}. Nothing was published.",
    "failed": "Preview job {job} failed: {reason}. Nothing was published.",
    "needs_operator": "Preview job {job} needs an operator: {reason}. It will not be dispatched again automatically.",
    "queued": "Preview job {job} is queued.",
    "dispatching": "Preview job {job} is being dispatched.",
    "dispatched": "Preview job {job} was accepted and is waiting for its run.",
    "uncertain": "Preview job {job} may have started; ArchWatch is confirming with GitHub.",
}


def describe(job, approval=None):
    """Redacted status text: job ID, state, reason code and, for a finished job, the exact artifact identity (or the
    blocker detail). Selectors and tokens never appear."""
    text = MESSAGES[job["state"]].format(job=job["job_id"], reason=job["reason"] or job["state"])
    result = json.loads(job["result_json"]) if job.get("result_json") else {}
    if job["state"] == "complete" and result.get("preview"):
        text += (f" Preview: {result['preview']} ({result['checkpoint']}@{result['revision'][:12]}). "
                 f"Output {result['output_sha256'][:12]}, preview {result['preview_sha256'][:12]}, "
                 f"packet {result['packet_sha256'][:12]}, evidence {result['evidence_sha256'][:12]}. "
                 f"Approve with: preview_jobs.py approve {job['job_id']} --revision {result['revision']} "
                 f"--output-sha {result['output_sha256'][:12]} --preview-sha {result['preview_sha256'][:12]}")  # fmt: skip
    elif job["state"] == "blocked" and result.get("detail"):
        text += f" Detail: {result['detail'][:200]}"
    if approval:
        text += f" Approved by {approval['approver']}; PR proposal: {approval['proposal']}."
    return text


def notify(store, discord_transport, jobs_config, now=None):
    """Send one ephemeral follow-up per newly reached reported state while the interaction token is valid."""
    now = time.time() if now is None else now
    sent = []
    for job in store.jobs(*REPORTED):
        if job["notified_state"] == job["state"] or not job["notify_token"]:
            continue
        if (job["token_expires"] or 0) - jobs_config["notify_margin_seconds"] <= now:
            store.notified(job["job_id"], purge_token=True, event="notify_token_expired", now=now)
            continue
        body = json.dumps({"content": describe(job), "flags": 64, "allowed_mentions": {"parse": []}}).encode()
        url = f"https://discord.com/api/v10/webhooks/{job['notify_app']}/{job['notify_token']}"
        try:
            status = discord_transport("POST", url, {"Content-Type": "application/json"}, body)
        except Exception as error:  # noqa: BLE001 - delivery failure never changes job state
            store.notified(job["job_id"], event=f"notify_error_{type(error).__name__}"[:64], now=now)
            continue
        if status in (200, 204):
            store.notified(job["job_id"], state=job["state"], purge_token=job["state"] in TERMINAL, now=now)
            sent.append(job["job_id"])
        elif status in (401, 404):  # the token is no longer accepted: keep the job, drop the token
            store.notified(job["job_id"], purge_token=True, event=f"notify_refused_{status}", now=now)
        else:
            store.notified(job["job_id"], event=f"notify_http_{status}"[:64], now=now)
    return sent


# ---------------------------------------------------------------------------------------------- CLI
def demo():
    """End to end on a temporary SQLite store with mocked Discord and GitHub; no credentials, nothing external."""
    import tempfile

    import discord_intake as di
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    tmp = Path(tempfile.mkdtemp(prefix="jobs-demo-"))
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    cfg = di.load_config()
    cfg.update(application_id="100", allowed_users=["200"], allowed_guilds=["300"], allowed_channels=["400"])
    jobs_cfg = load_config()
    store = SQLiteJobStore(tmp / "jobs.sqlite")
    intake = di.Intake(cfg, public_key=public, jobs=store, jobs_config=jobs_cfg)
    known = sorted(di.eligibility_sources()["catalog"])[0]
    followups, runs = [], {}

    def github(method, url, headers, body):
        if method == "POST":
            job = json.loads(body)["inputs"]["job_id"]
            runs[9000 + len(runs)] = job
            return 200, {
                "workflow_run_id": 8999 + len(runs),
                "run_url": "",
                "html_url": f"https://example.test/runs/{len(runs)}",
            }
        return 200, {"workflow_runs": []}

    def discord(method, url, headers, body):
        followups.append(json.loads(body)["content"])
        return 200

    def add(iid, value):
        payload = dict(id=iid, application_id="100", type=2, version=1, token="demo-token", guild_id="300",
                       channel_id="400", member={"user": {"id": "200"}},
                       data={"id": "1", "name": "add", "type": 1, "options": [{"name": "model", "type": 3, "value": value}]})  # fmt: skip
        body, ts = json.dumps(payload).encode(), str(int(time.time()))
        return intake.handle(
            {"X-Signature-Timestamp": ts, "X-Signature-Ed25519": key.sign(ts.encode() + body).hex()}, body
        )

    for iid, value in (("500", known), ("500", known), ("501", known), ("502", "Synthetic Lab Model Nine")):
        status, payload = add(iid, value)
        print(f"/add {iid}: HTTP {status} {payload['data']['content']}")
    adapter = ActionsAdapter(cfg, github, env={})
    while dispatch_once(store, adapter, "demo-worker", jobs_cfg):
        pass
    for job in store.jobs(*ACTIVE):
        execute_job(store, job["job_id"], job["attempts"], cfg, builder=validate_only)
    notify(store, discord, jobs_cfg)
    for job in store.jobs(*ACTIVE, *TERMINAL):
        print(f"{job['job_id']}: {job['state']} ({job['reason']})")
    print(f"mocked GitHub dispatches: {len(runs)}; mocked Discord follow-ups: {len(followups)}")


def main(argv=None):
    import discord_intake

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--once", action="store_true")
    sub.add_parser("reconcile")
    sub.add_parser("notify")
    sub.add_parser("demo")
    s = sub.add_parser("status")
    s.add_argument("job_id")
    r = sub.add_parser("release")
    r.add_argument("job_id")
    r.add_argument("--actor", required=True)
    r.add_argument("reason")
    ap = sub.add_parser("approve", help="explicit owner approval of one reviewed preview (identifiers from /status)")
    ap.add_argument("job_id")
    ap.add_argument("--approver", required=True, help="the owner's Discord user ID (allowed_users)")
    ap.add_argument("--revision", required=True)
    ap.add_argument("--output-sha", required=True)
    ap.add_argument("--preview-sha", required=True)
    j = sub.add_parser("run-job")
    j.add_argument("--job-id", required=True)
    j.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args(argv)
    if args.command == "demo":
        return demo()
    jobs_cfg = load_config()
    store = open_store(jobs_cfg)
    intake_cfg = discord_intake.load_config()
    if args.command == "run-job":
        try:
            state = execute_job(store, args.job_id, args.attempt, intake_cfg)
        except (ValueError, discord_intake.ConfigError) as error:
            print(f"job refused: {str(error)[:120]}", file=sys.stderr)
            raise SystemExit(2) from None
        print(json.dumps(dict(job_id=args.job_id, attempt=args.attempt, state=state)))
        return None
    if args.command == "status":
        job = store.get(args.job_id)
        print(describe(job, store.approval(args.job_id)) if job else "unknown job")
        return None
    if args.command == "approve":
        import preview_approval

        try:
            approval, created = preview_approval.approve(store, args.job_id, args.approver, revision=args.revision,
                                                         output_sha=args.output_sha, preview_sha=args.preview_sha,
                                                         intake_config=intake_cfg)  # fmt: skip
        except preview_approval.ApprovalRefused as refused:
            print(f"approval refused: {refused}", file=sys.stderr)
            raise SystemExit(2) from None
        print(json.dumps(dict(job_id=args.job_id, approved=True, new=created, proposal=approval["proposal"])))
        return None
    if args.command == "release":
        store.release(args.job_id, args.actor, args.reason)
        return None
    adapter = ActionsAdapter(intake_cfg, None)  # 6E.2 ships no live GitHub or Discord transport
    if args.command == "worker":
        while dispatch_once(store, adapter, f"worker-{os.getpid()}", jobs_cfg) and not args.once:
            pass
    elif args.command == "reconcile":
        print(json.dumps(reconcile(store, adapter, jobs_cfg)))
    else:
        raise SystemExit("notify needs a Discord transport; 6E.2 ships none (tests and demo use mocks)")
    return None


if __name__ == "__main__":
    main()
