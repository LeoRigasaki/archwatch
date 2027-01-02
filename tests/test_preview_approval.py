"""Phase 6E.3: verified preview from a durable job and explicit owner approval bound to the exact artifact.

Blocker cases run offline on synthetic ledgers (no preview build). The approval cases use one real preview of the
registered Inkling 2 Mini ledger, built once per module through the signed /add walkthrough (marked ``evidence``).
Discord and GitHub Actions are mocks; nothing is published."""

import json
import shutil
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import evidence_ledger as ledgers  # noqa: E402
import preview_approval as pa  # noqa: E402
import preview_build as pb  # noqa: E402
import preview_jobs as pj  # noqa: E402
from test_discord_intake import SOURCES, Recorder, config  # noqa: E402
from test_packet_builder import synthetic  # noqa: E402
from test_preview_jobs import adapter, request_for, submit  # noqa: E402

CFG = pj.load_config()


# ---------------------------------------------------------------------------------------------- blockers
def synthetic_case(tmp_path, monkeypatch):
    """A synthetic checkpoint whose verified revision is catalogued, with a ledger under tmp_path."""
    monkeypatch.setattr(ledgers, "ROOT", tmp_path)
    ledger_path, ledger = synthetic(tmp_path)
    checkpoint = ledger["checkpoint"]
    repo, rev = checkpoint.split("@")
    sources = dict(SOURCES, catalog=dict(SOURCES["catalog"], **{repo: {rev}}))
    request = request_for(selector=repo)
    request["resolution"] = dict(request["resolution"], status="verified", checkpoint=repo, revision=rev,
                                 revision_status="verified_catalog")  # fmt: skip
    registry = {checkpoint: dict(path=str(ledger_path.relative_to(tmp_path)), sha256=pb.sha(ledger_path.read_bytes()),
                                 approved_by="test", reason="test")}  # fmt: skip
    return request, sources, registry, ledger_path


def build(tmp_path, request, sources, registry):
    return pb.build(request, {"job_id": "job-" + "a" * 32}, 1, sources=sources, registry=registry, preview=False,
                    root=tmp_path)  # fmt: skip


def test_a_registered_synthetic_ledger_reaches_generation(tmp_path, monkeypatch):
    request, sources, registry, _ = synthetic_case(tmp_path, monkeypatch)
    state, result = build(tmp_path, request, sources, registry)
    # The synthetic decoder is deliberately minimal: generation either succeeds or reports an exact blocker.
    assert (state, result["outcome"]) in {("complete", "preview_generated"), ("blocked", "generation_unsupported")}


def test_unregistered_ledger_is_a_blocker_not_a_registration(tmp_path, monkeypatch):
    request, sources, registry, _ = synthetic_case(tmp_path, monkeypatch)
    state, result = build(tmp_path, request, sources, {})
    assert (state, result["outcome"]) == ("blocked", "ledger_not_registered")
    assert "no owner-registered evidence ledger" in result["detail"]


def test_missing_evidence_is_a_blocker(tmp_path, monkeypatch):
    request, sources, registry, ledger_path = synthetic_case(tmp_path, monkeypatch)
    ledger = json.loads(ledger_path.read_text())
    victim = next(f for f in ledger["files"] if f["path"].endswith("cache_utils.py"))
    (tmp_path / victim["local"]).unlink()
    state, result = build(tmp_path, request, sources, registry)
    assert (state, result["outcome"]) == ("blocked", "evidence_missing") and "cache_utils" in result["detail"]


@pytest.mark.parametrize("tamper", ["registered_digest", "evidence_bytes"])
def test_untrusted_evidence_is_a_blocker(tmp_path, monkeypatch, tamper):
    request, sources, registry, ledger_path = synthetic_case(tmp_path, monkeypatch)
    if tamper == "registered_digest":
        next(iter(registry.values()))["sha256"] = "0" * 64
    else:
        ledger = json.loads(ledger_path.read_text())
        target = tmp_path / next(f for f in ledger["files"] if f["path"].endswith("modeling_toy.py"))["local"]
        target.write_text(target.read_text() + "\n# changed after collection\n")
    state, result = build(tmp_path, request, sources, registry)
    assert (state, result["outcome"]) == ("blocked", "evidence_untrusted")


def test_pending_and_unverified_revisions_are_blockers(tmp_path, monkeypatch):
    request, sources, registry, _ = synthetic_case(tmp_path, monkeypatch)
    pending = dict(request, resolution=dict(request["resolution"], status="pending", revision=None))
    assert build(tmp_path, pending, sources, registry)[1]["outcome"] == "resolution_pending"
    other = dict(request, resolution=dict(request["resolution"], revision="e" * 40))
    assert build(tmp_path, other, sources, registry)[1]["outcome"] == "revision_not_verified"


def test_a_blocker_reaches_status_through_the_job(tmp_path):
    store = pj.SQLiteJobStore(tmp_path / "jobs.sqlite")
    _, job = submit(store, selector="synthetic-lab/Toy-Alpha-7B")  # catalogued in SOURCES, no registered ledger
    pj.dispatch_once(store, adapter(Recorder()), "w", CFG)
    builder = lambda request, job, attempt, **kw: pb.build(request, job, attempt, sources=SOURCES, preview=False)  # noqa: E731
    assert pj.execute_job(store, job["job_id"], 1, config(), builder=builder) == "blocked"
    text = pj.describe(store.get(job["job_id"]))
    assert "blocked: ledger_not_registered" in text and "no owner-registered evidence ledger" in text


# ---------------------------------------------------------------------------------------------- approval
@pytest.fixture(scope="module")
def reviewed(tmp_path_factory):
    """One real preview of the registered Inkling ledger through signed /add, the worker and mocked Actions."""
    import preview_walkthrough as pw
    from evidence_status import MissingEvidence

    checkpoint = "thinkingmachines/Inkling-2-Mini"
    try:
        import packet_builder

        ledger = ROOT / next(e["path"] for k, e in packet_builder.registry().items() if k.startswith(checkpoint + "@"))
        packet_builder.load(ledger)
        pb.research_draft(next(k for k in packet_builder.registry() if k.startswith(checkpoint + "@")))
    except pb.Blocked as error:
        raise MissingEvidence(f"{error.code}: {error.detail}") from None
    store_path = tmp_path_factory.mktemp("jobs") / "jobs.sqlite"
    summary = pw.run(checkpoint, store_path, log=lambda *_: None, approve=False)
    assert summary["state"] == "complete", summary
    yield summary, pj.SQLiteJobStore(store_path), pw
    shutil.rmtree(ROOT / "build/jobs" / summary["job_id"], ignore_errors=True)
    shutil.rmtree(ROOT / "build/previews" / f"{summary['job_id']}-a1", ignore_errors=True)


def owner_config(pw):
    c = config()
    c.update(application_id=pw.APP, allowed_users=[pw.OWNER])
    return c


def args(result, **over):
    base = dict(revision=result["revision"], output_sha=result["output_sha256"][:12],
                preview_sha=result["preview_sha256"][:12])  # fmt: skip
    return base | over


@pytest.mark.evidence
def test_end_to_end_preview_is_real_and_identified(reviewed):
    summary, store, pw = reviewed
    r = summary["result"]
    assert (r["checkpoint"], r["revision"]) == (
        "thinkingmachines/Inkling-2-Mini",
        "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
    )
    assert r["trust"] == "registered" and r["preview_models"] == 49 and r["approved_records_identical"] is True
    assert pb.sha((ROOT / r["output"]).read_bytes()) == r["output_sha256"]
    assert pb.tree_digest(ROOT / r["preview"])[0] == r["preview_sha256"]
    text = pj.describe(store.get(summary["job_id"]))
    for key in ("output_sha256", "preview_sha256", "packet_sha256", "evidence_sha256"):
        assert r[key][:12] in text
    assert r["preview"] in text and "approve " + summary["job_id"] in text


@pytest.mark.evidence
def test_approval_after_the_preview_changed_is_refused(reviewed):
    summary, store, pw = reviewed
    r = summary["result"]
    site = ROOT / r["preview"]
    page = site / "reader.html"
    original = page.read_bytes()
    page.write_bytes(original + b"<!-- edited after review -->")
    try:
        with pytest.raises(pa.ApprovalRefused) as refused:
            pa.approve(store, summary["job_id"], pw.OWNER, intake_config=owner_config(pw), **args(r))
        assert refused.value.code == "preview_modified" and store.approval(summary["job_id"]) is None
    finally:
        page.write_bytes(original)
    output = ROOT / r["output"]
    yaml_text = output.read_bytes()
    output.write_bytes(yaml_text + b"# edited\n")
    try:
        with pytest.raises(pa.ApprovalRefused, match="preview_modified"):
            pa.approve(store, summary["job_id"], pw.OWNER, intake_config=owner_config(pw), **args(r))
    finally:
        output.write_bytes(yaml_text)


@pytest.mark.evidence
@pytest.mark.parametrize(
    "change, code",
    [
        (dict(revision="e" * 40), "revision_mismatch"),
        (dict(output_sha="0" * 12), "identifier_mismatch"),
        (dict(preview_sha="abc"), "identifier_mismatch"),
    ],
)
def test_mismatched_identifiers_are_refused(reviewed, change, code):
    summary, store, pw = reviewed
    with pytest.raises(pa.ApprovalRefused) as refused:
        pa.approve(
            store, summary["job_id"], pw.OWNER, intake_config=owner_config(pw), **args(summary["result"], **change)
        )
    assert refused.value.code == code


@pytest.mark.evidence
def test_stale_revision_or_changed_trust_root_is_refused(reviewed):
    summary, store, pw = reviewed
    r = summary["result"]
    import discord_intake
    import packet_builder

    sources = discord_intake.eligibility_sources()
    moved = dict(sources, catalog={k: ({"f" * 40} if k == r["checkpoint"] else v) for k, v in sources["catalog"].items()},
                 registry={})  # fmt: skip
    with pytest.raises(pa.ApprovalRefused, match="stale_revision"):
        pa.approve(store, summary["job_id"], pw.OWNER, intake_config=owner_config(pw), sources=moved, **args(r))
    registry = {k: dict(v, sha256="0" * 64) for k, v in packet_builder.registry().items()}
    with pytest.raises(pa.ApprovalRefused, match="stale_revision"):
        pa.approve(store, summary["job_id"], pw.OWNER, intake_config=owner_config(pw), registry=registry, **args(r))


@pytest.mark.evidence
def test_unauthorized_approval_is_refused(reviewed):
    summary, store, pw = reviewed
    for approver in ("999999999999999999", None, ""):
        with pytest.raises(pa.ApprovalRefused, match="unauthorized_approver"):
            pa.approve(store, summary["job_id"], approver, intake_config=owner_config(pw), **args(summary["result"]))
    empty = owner_config(pw)
    empty["allowed_users"] = []
    with pytest.raises(pa.ApprovalRefused, match="unauthorized_approver"):
        pa.approve(store, summary["job_id"], pw.OWNER, intake_config=empty, **args(summary["result"]))


@pytest.mark.evidence
def test_approval_is_explicit_idempotent_and_yields_a_bound_proposal(reviewed):
    summary, store, pw = reviewed
    r = summary["result"]
    results = []

    def approve():
        results.append(pa.approve(store, summary["job_id"], pw.OWNER, intake_config=owner_config(pw), **args(r)))

    threads = [threading.Thread(target=approve) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sum(created for _, created in results) == 1 and len({a["proposal"] for a, _ in results}) == 1
    again, created = pa.approve(store, summary["job_id"], pw.OWNER, intake_config=owner_config(pw), **args(r))
    assert created is False and again["proposal"] == results[0][0]["proposal"]
    proposal = json.loads((ROOT / again["proposal"]).read_text())
    assert proposal["status"] == "proposed_inactive" and proposal["head_branch"].endswith(r["revision"][:12])
    for key in ("revision", "ledger_sha256", "evidence_sha256", "packet_sha256", "output_sha256", "preview_sha256"):
        assert proposal["binding"][key] == r[key]
    assert proposal["changes"][0]["sha256"] == r["output_sha256"]
    assert "Approved by" in pj.describe(store.get(summary["job_id"]), store.approval(summary["job_id"]))
    events = [e[1] for e in store.events(summary["job_id"])]
    assert events.count("approved") == 1


def test_blocked_jobs_cannot_be_approved(tmp_path):
    store = pj.SQLiteJobStore(tmp_path / "jobs.sqlite")
    _, job = submit(store, selector="Completely Unknown Model")
    pj.dispatch_once(store, adapter(Recorder()), "w", CFG)
    pj.execute_job(store, job["job_id"], 1, config(), builder=pj.validate_only)
    c = config()
    with pytest.raises(pa.ApprovalRefused, match="not_reviewable"):
        pa.approve(store, job["job_id"], c["allowed_users"][0], revision="a" * 40, output_sha="a" * 12,
                   preview_sha="a" * 12, intake_config=c)  # fmt: skip
    with pytest.raises(pa.ApprovalRefused, match="unknown_job"):
        pa.approve(store, "job-" + "0" * 32, c["allowed_users"][0], revision="a" * 40, output_sha="a" * 12,
                   preview_sha="a" * 12, intake_config=c)  # fmt: skip


# ---------------------------------------------------------------------------------------------- audit fixes
OWNER_B = "200000000000000099"


def fresh_reviewable(summary, tmp_path):
    """A second reviewable job pointing at the same verified artifact (a new job ID, not yet approved)."""
    store = pj.SQLiteJobStore(tmp_path / "jobs.sqlite")
    _, job = submit(store, iid="555555555555557001", selector=summary["result"]["checkpoint"])
    pj.dispatch_once(store, adapter(Recorder()), "w", CFG)
    result = {k: v for k, v in summary["result"].items() if k not in ("state", "attempt")}
    store.record_result(job["job_id"], 1, "complete", result)
    return store, job["job_id"]


class Overlap:
    """Store proxy: owner B passes the pre-insert approval check, then waits until owner A has fully approved."""

    def __init__(self, store, b_checked, a_done):
        self.store, self.b_checked, self.a_done = store, b_checked, a_done

    def __getattr__(self, name):
        return getattr(self.store, name)

    def approval(self, job_id):
        found = self.store.approval(job_id)
        self.b_checked.set()
        assert self.a_done.wait(120)
        return found


@pytest.mark.evidence
def test_a_losing_concurrent_approval_never_rewrites_the_proposal(reviewed, tmp_path):
    summary, _, pw = reviewed
    store, job_id = fresh_reviewable(summary, tmp_path)
    cfg = owner_config(pw)
    cfg["allowed_users"] = [pw.OWNER, OWNER_B]
    r = summary["result"]
    b_checked, a_done, results = threading.Event(), threading.Event(), {}

    def owner_b():
        results["b"] = pa.approve(Overlap(store, b_checked, a_done), job_id, OWNER_B, intake_config=cfg, now=2000.0,
                                  **args(r))  # fmt: skip

    try:
        tb = threading.Thread(target=owner_b)
        tb.start()
        assert b_checked.wait(120)  # B has read "no approval yet"
        results["a"] = pa.approve(store, job_id, pw.OWNER, intake_config=cfg, now=1000.0, **args(r))
        a_done.set()
        tb.join(120)
        (_, a_created), (_, b_created) = results["a"], results["b"]
        assert (a_created, b_created) == (True, False)
        committed = store.approval(job_id)
        assert (committed["approver"], committed["created"]) == (pw.OWNER, 1000.0)
        proposal = json.loads((ROOT / committed["proposal"]).read_text())
        assert (proposal["approver"], proposal["approved_at"]) == (pw.OWNER, 1000.0)  # not owner B at 2000.0
        assert proposal["binding"]["output_sha256"] == committed["output_sha256"] == r["output_sha256"]
        assert proposal["binding"]["preview_sha256"] == committed["preview_sha256"] == r["preview_sha256"]
        body = (ROOT / committed["proposal"]).with_name("PR_BODY.md").read_text()
        assert pw.OWNER in body and OWNER_B not in body
        assert [e[1] for e in store.events(job_id)].count("approved") == 1
    finally:
        shutil.rmtree(ROOT / "build/jobs" / job_id, ignore_errors=True)


@pytest.mark.evidence
def test_redelivering_a_completed_attempt_never_touches_its_artifacts(reviewed):
    summary, store, pw = reviewed
    r = summary["result"]
    calls = []

    def destructive(request, job, attempt, **kw):  # what a rebuild would do first: clear the attempt folder
        calls.append(attempt)
        shutil.rmtree((ROOT / r["output"]).parent, ignore_errors=True)
        return "complete", dict(outcome="preview_ready")

    before = (pb.sha((ROOT / r["output"]).read_bytes()), pb.tree_digest(ROOT / r["preview"])[0])
    for attempt in (1, 2, 0):
        with pytest.raises(ValueError, match="attempt_completed|stale_attempt|invalid_attempt"):
            pj.execute_job(store, summary["job_id"], attempt, owner_config(pw), builder=destructive)
    assert calls == []  # at c9f7434 the builder ran before the duplicate was refused
    after = (pb.sha((ROOT / r["output"]).read_bytes()), pb.tree_digest(ROOT / r["preview"])[0])
    assert after == before == (r["output_sha256"], r["preview_sha256"])
