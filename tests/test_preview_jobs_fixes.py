"""Regressions for the three 6E.2 audit findings at 2902e99 (grouped request identity, the equivalence guard through
needs_operator, and workflow results that arrive before the dispatch response). Each runs on SQLite and on the
temporary PostgreSQL cluster from tests/conftest.py. Offline, mocked GitHub."""

import json
import multiprocessing
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import discord_intake as di  # noqa: E402
import preview_jobs as pj  # noqa: E402
from test_discord_intake import APP, NOW, SOURCES, Recorder, add, config, intake, send, text  # noqa: E402
from test_preview_jobs import CFG, adapter, request_for, submit  # noqa: E402

A, B, C = "555555555555555001", "555555555555555002", "555555555555555003"


@pytest.fixture(autouse=True)
def quick_builder(monkeypatch):
    """These tests exercise job-state behaviour; the real preview build is covered in tests/test_preview_approval.py."""
    monkeypatch.setattr(pj, "PREVIEW_BUILDER", pj.validate_only)


def _reset_pg(dsn):
    import psycopg

    with psycopg.connect(dsn, autocommit=True) as db:
        for table in ("preview_job_requests", "preview_job_events", "preview_jobs"):
            db.execute(f"DROP TABLE IF EXISTS {table}")


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.shared_quota)])
def kind(request, tmp_path):
    if request.param == "sqlite":
        path = tmp_path / "jobs.sqlite"
        return "sqlite", str(path), lambda: pj.SQLiteJobStore(path)
    dsn = request.getfixturevalue("pg")
    _reset_pg(dsn)
    return "postgres", dsn, lambda: pj.PostgresJobStore(dsn)


# ---------------------------------------------------------------------------------------------- 1. grouped identity
def test_redelivery_of_a_grouped_request_resolves_to_the_original_job_after_it_finishes(kind):
    _, _, open_store = kind
    store = open_store()
    _, job_a = submit(store, iid=A)
    status, grouped = submit(store, iid=B)  # equivalent while A is active: grouped with A's job
    assert status == "equivalent" and grouped["job_id"] == job_a["job_id"]
    store.transition(job_a["job_id"], ("queued",), "complete", reason="test_finished")
    reopened = open_store()  # a restart between deliveries
    status, again = submit(reopened, iid=B)  # Discord redelivers interaction B
    assert status == "duplicate" and again["job_id"] == job_a["job_id"]  # was "created" at 2902e99
    assert len(reopened.jobs(*pj.ACTIVE, *pj.TERMINAL)) == 1
    r = request_for(iid=B, selector="synthetic-lab/Toy-Alpha-7B-Base")  # same request ID, different content
    with pytest.raises(pj.Conflict):
        reopened.submit(r, di.identity_digest(r), max_attempts=2, now=NOW)
    assert submit(reopened, iid=C)[0] == "created"  # a genuinely new request after completion is a new job


def test_grouped_redelivery_through_the_intake_keeps_status_private(tmp_path):
    it, h = intake(tmp_path)
    send(it, add(iid=A))
    other = "666666666666666666"
    it.config["allowed_users"].append(other)
    first = text(send(it, add(iid=B, member={"user": {"id": other}})))
    job_a = pj.job_id_for(di.request_id(APP, A))
    assert "equivalent preview is already active" in first and job_a in first
    it.jobs.transition(job_a, ("queued",), "complete", reason="test_finished")
    again = text(send(it, add(iid=B, member={"user": {"id": other}}), ts=NOW + 5))
    assert job_a in again and "duplicate" in again and len(h.jobs()) == 1
    status = dict(id="1", name="status", type=1, options=[{"name": "job", "type": 3, "value": job_a}])
    assert "No job" in text(send(it, add(data=status, iid=C, member={"user": {"id": other}})))  # not B's job
    assert "finished" in text(send(it, add(data=status, iid="555555555555555004")))  # A's requester sees it


# ---------------------------------------------------------------------------------------------- 2. needs_operator guard
def _to_needs_operator(store, iid=A):
    _, job = submit(store, iid=iid)
    pj.dispatch_once(store, adapter(Recorder(error=TimeoutError())), "w", CFG, now=NOW)
    store.transition(job["job_id"], ("uncertain",), "needs_operator", reason="no_run_found_within_window")
    return job


def test_equivalent_request_returns_the_operator_blocker_without_a_new_job(kind):
    _, _, open_store = kind
    store = open_store()
    job = _to_needs_operator(store)
    reopened = open_store()
    status, existing = submit(reopened, iid=C)
    assert status == "equivalent" and existing["job_id"] == job["job_id"]  # was "created" at 2902e99
    assert existing["state"] == "needs_operator"
    assert pj.dispatch_once(reopened, adapter(Recorder()), "w", CFG, now=NOW + 10) is None  # nothing dispatchable
    reopened.release(job["job_id"], "owner", "checked GitHub: no run")  # the audited path still works
    sent = Recorder()
    assert pj.dispatch_once(reopened, adapter(sent), "w", CFG, now=NOW + 20) == "running" and len(sent.calls) == 1


def test_operator_blocker_is_reported_by_the_intake(tmp_path):
    it, h = intake(tmp_path)
    job = _to_needs_operator(it.jobs)
    reply = text(send(it, add(iid=C)))
    assert "equivalent preview is already active" in reply and "needs_operator" in reply and job["job_id"] in reply
    assert len(h.jobs()) == 1


def _submit_equivalent(args):
    kind, target, iid = args
    sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
    import preview_jobs as pj2
    from test_preview_jobs import submit as sub

    store = pj2.SQLiteJobStore(Path(target)) if kind == "sqlite" else pj2.PostgresJobStore(target)
    status, job = sub(store, iid=iid)
    return status, job["job_id"]


def test_concurrent_equivalent_submitters_cannot_bypass_the_blocker(kind):
    name, target, open_store = kind
    job = _to_needs_operator(open_store())
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(6) as pool:
        results = pool.map(_submit_equivalent, [(name, target, f"5555555555555551{i:02d}") for i in range(8)])
    assert {r for r in results} == {("equivalent", job["job_id"])}
    store = open_store()
    assert (
        len(store.jobs(*pj.ACTIVE, *pj.TERMINAL)) == 1
        and pj.dispatch_once(store, adapter(Recorder()), "w", CFG) is None
    )


def test_a_store_created_with_the_old_index_gets_the_guard(tmp_path):
    path = tmp_path / "jobs.sqlite"
    pj.SQLiteJobStore(path)
    with sqlite3.connect(path) as db:  # the 2902e99 schema: index covering only the active states
        for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='preview_jobs'"
        ).fetchall():
            if "equivalent" in row[0]:
                db.execute(f"DROP INDEX {row[0]}")
        db.execute("CREATE UNIQUE INDEX preview_jobs_active_equivalent ON preview_jobs(equivalence_key) WHERE state IN "
                   "('queued','dispatching','dispatched','uncertain','running')")  # fmt: skip
    store = pj.SQLiteJobStore(path)
    job = _to_needs_operator(store)
    with sqlite3.connect(path) as db:  # even a direct insert bypassing submit is refused by the index
        row = db.execute("SELECT * FROM preview_jobs WHERE job_id=?", (job["job_id"],)).fetchone()
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(f"INSERT INTO preview_jobs VALUES({','.join('?' * len(row))})",
                       ("job-" + "1" * 32, "pr-" + "1" * 32, *row[2:]))  # fmt: skip


# ---------------------------------------------------------------------------------------------- 3. result before ack
class RunsFirst:
    """A mock GitHub whose workflow finishes inside the dispatch call, before the worker records acceptance."""

    def __init__(self, store, outcome=(200, {"workflow_run_id": 91, "html_url": "https://h/91"}), error=None):
        self.store, self.outcome, self.error, self.calls = store, outcome, error, []

    def __call__(self, method, url, headers, body):
        if method == "POST":
            inputs = json.loads(body)["inputs"]
            self.calls.append(inputs)
            pj.execute_job(self.store, inputs["job_id"], int(inputs["attempt"]), config(), sources=SOURCES)
            if self.error:
                raise self.error
            return self.outcome
        return 200, {"workflow_runs": [], "status": "completed", "conclusion": "success"}


@pytest.mark.parametrize(
    "outcome, error",
    [
        ((200, {"workflow_run_id": 91, "html_url": "https://h/91"}), None),
        ((204, None), None),
        (None, TimeoutError()),
        ((503, None), None),
    ],  # fmt: skip
)
def test_a_result_that_arrives_before_the_dispatch_response_is_kept(kind, outcome, error):
    _, _, open_store = kind
    store = open_store()
    _, job = submit(store)
    gh = RunsFirst(store, outcome, error)
    final = pj.dispatch_once(store, adapter(gh), "w", CFG, now=NOW)
    job = store.get(job["job_id"])
    assert (final, job["state"]) == ("complete", "complete")  # was run_succeeded_without_result at 2902e99
    assert json.loads(job["result_json"])["outcome"] == "preview_request_validated"
    assert gh.calls == [{"job_id": job["job_id"], "attempt": "1"}]
    pj.reconcile(store, adapter(gh), CFG, now=NOW + 5_000)  # a later reconciliation never discards it
    assert open_store().get(job["job_id"])["state"] == "complete"


def test_a_blocked_result_before_the_response_is_kept(kind):
    _, _, open_store = kind
    store = open_store()
    _, job = submit(store, selector="Completely Unknown Model")
    assert pj.dispatch_once(store, adapter(RunsFirst(store)), "w", CFG, now=NOW) == "blocked"
    assert store.get(job["job_id"])["reason"] == "resolution_pending_requires_hub_resolution"


def test_results_after_the_response_still_finish_the_job(kind):
    _, _, open_store = kind
    store = open_store()
    _, job = submit(store)
    pj.dispatch_once(store, adapter(Recorder()), "w", CFG, now=NOW)
    assert store.get(job["job_id"])["state"] == "running"
    assert pj.execute_job(store, job["job_id"], 1, config(), sources=SOURCES) == "complete"


def test_a_stale_attempt_cannot_overwrite_a_newer_result(kind):
    _, _, open_store = kind
    store = open_store()
    _, job = submit(store, max_attempts=2)
    pj.dispatch_once(store, adapter(Recorder(status=422)), "w", CFG, now=NOW)  # attempt 1 refused: requeued
    pj.dispatch_once(store, adapter(Recorder()), "w", CFG, now=NOW + 10)  # attempt 2 accepted
    with pytest.raises(ValueError, match="stale_attempt"):
        pj.execute_job(store, job["job_id"], 1, config(), sources=SOURCES)  # a late run from attempt 1
    assert store.get(job["job_id"])["state"] == "running" and store.get(job["job_id"])["result_json"] is None
    assert pj.execute_job(store, job["job_id"], 2, config(), sources=SOURCES) == "complete"
    with pytest.raises(ValueError, match="stale_attempt"):
        pj.execute_job(store, job["job_id"], 1, config(), sources=SOURCES)
    with pytest.raises(ValueError, match="attempt_completed"):  # a repeat run is refused before any builder call
        pj.execute_job(store, job["job_id"], 2, config(), sources=SOURCES)
    with pytest.raises(ValueError, match="result_recorded"):  # and a second result for the attempt never rewrites
        store.record_result(job["job_id"], 2, "blocked", dict(outcome="late_duplicate"))
    assert json.loads(store.get(job["job_id"])["result_json"])["attempt"] == 2
    for bad in (0, 3, "1", None):
        with pytest.raises(ValueError):
            pj.execute_job(store, job["job_id"], bad, config(), sources=SOURCES)


def test_a_lease_that_expires_with_a_result_pending_finishes_with_the_result(kind):
    _, _, open_store = kind
    store = open_store()
    _, job = submit(store)
    claimed, token = store.claim("crashing", lease_seconds=30, now=NOW)
    store.mark_sent(claimed["job_id"], token, now=NOW)
    pj.execute_job(store, job["job_id"], 1, config(), sources=SOURCES, now=NOW + 1)  # the run reported; the worker died
    assert store.claim("next", lease_seconds=30, now=NOW + 60) == (None, None)
    assert store.get(job["job_id"])["state"] == "complete"


def test_a_released_jobs_second_run_is_correlated_by_attempt(kind):
    """Run names carry the attempt, so the first attempt's run never makes the second look duplicated."""
    from test_preview_jobs import GitHub

    _, _, open_store = kind
    store = open_store()
    job = _to_needs_operator(store)
    gh = GitHub()
    gh.add_run(1, job["job_id"], attempt=1)  # attempt 1 did start a run after all, and it is stale now
    store.release(job["job_id"], "owner", "redispatch")
    pj.dispatch_once(store, adapter(gh), "w", CFG, now=NOW + 10)  # attempt 2 (204: correlate by name)
    gh.add_run(2, job["job_id"], attempt=2)
    pj.reconcile(store, adapter(gh), CFG, now=NOW + 20)
    job = store.get(job["job_id"])
    assert (job["state"], job["run_id"], job["attempts"]) == ("running", 2, 2)
    with pytest.raises(ValueError, match="stale_attempt"):  # attempt 1's run reporting late changes nothing
        pj.execute_job(store, job["job_id"], 1, config(), sources=SOURCES)
    assert pj.execute_job(store, job["job_id"], 2, config(), sources=SOURCES) == "complete"


# ---------------------------------------------------------------------------------------------- 4. stale reconciliation
class ReleasedDuringLookup:
    """Mock GitHub: while the reconciliation lookup for attempt 1 is outstanding, the operator releases the job and
    attempt 2 is dispatched (accepted, no run ID yet); the old lookup then returns attempt 1's run, which has
    completed successfully."""

    def __init__(self, store, job_id):
        self.store, self.job_id, self.lookups = store, job_id, 0

    def __call__(self, method, url, headers, body):
        if method == "POST":
            return 204, None
        if "/runs/" in url:  # a poll of run 111 (only reached if the stale run was attached)
            return 200, {"status": "completed", "conclusion": "success", "html_url": "https://h/111"}
        self.lookups += 1
        if self.lookups == 1:
            self.store.transition(self.job_id, ("uncertain",), "needs_operator", reason="operator_check")
            self.store.release(self.job_id, "owner", "checked GitHub")
            assert pj.dispatch_once(self.store, adapter(Recorder(status=204, payload={})), "w2", CFG) == "dispatched"
            title = pj.run_name(CFG["run_name_prefix"], self.job_id, 1)
            return 200, {"workflow_runs": [dict(id=111, display_title=title, status="completed", conclusion="success",
                                                html_url="https://h/111")]}  # fmt: skip
        return 200, {"workflow_runs": []}


def test_a_lookup_that_outlives_its_attempt_changes_nothing(kind):
    """Codex's ordering: attempt 1 uncertain -> lookup starts -> operator releases -> attempt 2 dispatched -> the
    old lookup returns attempt 1's run. At 01756c3 attempt 2 took run 111 and failed as
    run_succeeded_without_result."""
    _, _, open_store = kind
    store = open_store()
    _, job = submit(store)
    pj.dispatch_once(store, adapter(Recorder(error=TimeoutError())), "w", CFG)
    assert (store.get(job["job_id"])["state"], store.get(job["job_id"])["attempts"]) == ("uncertain", 1)
    changed = pj.reconcile(store, adapter(ReleasedDuringLookup(store, job["job_id"])), CFG)
    after = store.get(job["job_id"])
    assert changed == []  # the stale lookup reports no transition
    assert (after["state"], after["attempts"], after["run_id"], after["run_url"]) == ("dispatched", 2, None, None)
    assert after["reason"] != "run_succeeded_without_result"
    details = [json.loads(e[2]) for e in store.events(job["job_id"])]
    assert all(d.get("run_id") != 111 and d.get("reason") != "run_succeeded_without_result" for d in details)


def test_a_stale_known_run_poll_changes_nothing(kind):
    """A poll of attempt 1's correlated run that returns after the job moved to a new attempt and run."""
    _, _, open_store = kind
    store = open_store()
    _, job = submit(store)
    pj.dispatch_once(store, adapter(Recorder(payload={"workflow_run_id": 10})), "w", CFG)  # running, run 10
    jid = job["job_id"]

    def github(method, url, headers, body):
        if method == "GET" and url.endswith("/runs/10"):
            # While this poll is outstanding, the job is escalated, released and re-dispatched with run 20.
            store.transition(jid, ("running",), "needs_operator", reason="test_escalation")
            store.release(jid, "owner", "redispatch")
            pj.dispatch_once(store, adapter(Recorder(payload={"workflow_run_id": 20})), "w2", CFG)
            return 200, {"status": "completed", "conclusion": "failure", "html_url": "https://h/10"}
        return 200, {"workflow_runs": [], "status": "in_progress", "conclusion": None}

    assert pj.reconcile(store, adapter(github), CFG) == []
    after = store.get(jid)
    assert (after["state"], after["run_id"], after["attempts"]) == ("running", 20, 2)
    assert after["reason"] != "run_failure"


def test_current_attempt_reconciliation_still_works(kind):
    _, _, open_store = kind
    store = open_store()
    _, job = submit(store)
    pj.dispatch_once(store, adapter(Recorder(status=204, payload={})), "w", CFG)
    title = pj.run_name(CFG["run_name_prefix"], job["job_id"], 1)

    def github(method, url, headers, body):
        if "/runs/" in url:
            return 200, {"status": "completed", "conclusion": "failure", "html_url": "https://h/5"}
        return 200, {"workflow_runs": [dict(id=5, display_title=title, status="in_progress", conclusion=None,
                                            html_url="https://h/5")]}  # fmt: skip

    assert pj.reconcile(store, adapter(github), CFG) == [(job["job_id"], "running"), (job["job_id"], "failed")]
    assert (store.get(job["job_id"])["run_id"], store.get(job["job_id"])["reason"]) == (5, "run_failure")


# ---------------------------------------------------------------------------------------------- 5. execution claims
def test_execution_is_claimed_once_per_attempt(kind):
    import threading
    import time as _time

    _, _, open_store = kind
    store = open_store()
    _, job = submit(store)
    pj.dispatch_once(store, adapter(Recorder()), "w", CFG)  # running, attempt 1
    calls, errors = [], []

    def slow(request, job, attempt, **kw):
        calls.append(attempt)
        _time.sleep(0.5)
        return pj.validate_only(request, job, attempt, sources=SOURCES)

    def run():
        try:
            pj.execute_job(open_store(), job["job_id"], 1, config(), builder=slow)
        except ValueError as error:
            errors.append(str(error))

    threads = [threading.Thread(target=run) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(calls) == 1 and sorted(errors) == ["already_executing"] * 3
    assert store.get(job["job_id"])["state"] == "complete"
    with pytest.raises(ValueError, match="attempt_completed"):  # a redelivery after completion
        pj.execute_job(store, job["job_id"], 1, config(), builder=slow)
    with pytest.raises(ValueError, match="stale_attempt"):
        pj.execute_job(store, job["job_id"], 2, config(), builder=slow)
    assert len(calls) == 1


def test_an_abandoned_execution_claim_expires(kind):
    _, _, open_store = kind
    store = open_store()
    _, job = submit(store)
    pj.dispatch_once(store, adapter(Recorder()), "w", CFG)
    assert store.claim_execution(job["job_id"], 1, "crashed-run", lease_seconds=30, now=NOW)
    with pytest.raises(ValueError, match="already_executing"):
        store.claim_execution(job["job_id"], 1, "second-run", lease_seconds=30, now=NOW + 10)
    token = store.claim_execution(job["job_id"], 1, "second-run", lease_seconds=30, now=NOW + 31)
    assert token  # the crashed run's claim lapsed; the attempt may run once more


def test_results_before_ack_still_work_with_execution_claims(kind):
    _, _, open_store = kind
    store = open_store()
    _, job = submit(store)
    assert pj.dispatch_once(store, adapter(RunsFirst(store)), "w", CFG) == "complete"
