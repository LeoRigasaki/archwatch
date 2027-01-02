"""Explicit owner approval of one reviewed preview, bound to its exact artifact (Phase 6E.3).

``approve`` accepts an approval only when every identifier the owner reviewed still holds at approval time:

* the approver is an owner (``allowed_users`` in config/discord_intake.yaml; empty refuses everyone);
* the job finished with a reviewable preview (``preview_ready``) for its current dispatch attempt;
* the revision and the output and preview digests the owner supplies (full, or a prefix of at least 12 hex
  characters, as /status prints them) match the recorded result;
* the revision is still the verified one for the checkpoint, and the registered ledger is unchanged;
* the generated YAML still has its recorded digest and its lineage re-verifies against the registered ledger
  (which rebuilds the packet from the evidence);
* the preview folder's recomputed digest equals the recorded one.

A stale or modified artifact, a mismatched identifier or an unauthorized approver is refused with a reason code and
nothing is recorded. Repeating an approval of the same artifact returns the same approval and proposal. On approval a
revision-bound pull-request *proposal* is written locally from the committed approval record (``LocalProposer``); opening a real pull request is not
implemented in this phase and no publication happens.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "reader", ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


class ApprovalRefused(ValueError):
    def __init__(self, code, detail=""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


def _matches(given, recorded):
    return isinstance(given, str) and re.fullmatch(r"[0-9a-f]{12,64}", given) is not None and recorded.startswith(given)


class LocalProposer:
    """Writes build/jobs/<job>/proposal-a<attempt>/{proposal.json, PR_BODY.md} from the committed approval record.
    No GitHub call; pull requests stay inactive. The content depends only on the job result and the committed
    approval, so every caller writes identical bytes, atomically."""

    def __init__(self, intake_config, root=ROOT):
        self.config, self.root = intake_config, root

    def folder(self, job):
        return self.root / "build/jobs" / job["job_id"] / f"proposal-a{job['attempts']}"

    def path(self, job):
        return str((self.folder(job) / "proposal.json").relative_to(self.root))

    def export(self, job, result, approval):
        d = self.config["dispatch"]
        slug = result["checkpoint"].split("/", 1)[1].lower()
        rev = result["revision"]
        out = self.folder(job)
        out.mkdir(parents=True, exist_ok=True)
        proposal = dict(
            kind="archwatch.pr-proposal/1", status="proposed_inactive", repository=d["repository"],
            base_branch=d["ref"], base_commit=approval["base_commit"], head_branch=f"preview/{slug}-{rev[:12]}",
            title=f"Add reviewed preview of {result['checkpoint']} at {rev[:12]}",
            changes=[dict(action="add", path=f"reader/generated/{slug}@{rev[:12]}.yaml", source=result["output"],
                          sha256=approval["output_sha256"])],
            binding={k: result[k] for k in ("checkpoint", "revision", "ledger", "ledger_sha256", "evidence_sha256",
                                            "packet_sha256", "draft_sha256", "lineage_sha256")}
            | dict(output_sha256=approval["output_sha256"], preview_sha256=approval["preview_sha256"],
                   job_id=job["job_id"], attempt=approval["attempt"]),
            approver=approval["approver"], approved_at=approval["created"],
            note="Proposal only. Opening the pull request, merging and publication are separate, inactive steps.",
        )  # fmt: skip
        body = [f"# {proposal['title']}", "", f"Reviewed local preview approved by owner {approval['approver']}. "
                "Preview only until merged.", "", "| Identifier | Value |", "|---|---|"]  # fmt: skip
        body += [f"| {k} | `{v}` |" for k, v in sorted(proposal["binding"].items())]
        body += ["", f"Proposed file: `{proposal['changes'][0]['path']}` from `{result['output']}`."]
        _atomic(out / "proposal.json", json.dumps(proposal, indent=1, sort_keys=True) + "\n")
        _atomic(out / "PR_BODY.md", "\n".join(body) + "\n")
        return self.path(job)


def _atomic(path, text):
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _head(root):
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                              check=True).stdout.strip()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return None


def approve(store, job_id, approver, *, revision, output_sha, preview_sha, intake_config, sources=None,
            registry=None, proposer=None, now=None, root=ROOT):  # fmt: skip
    """Returns (approval, created). Raises ApprovalRefused with a reason code."""
    import arch_generate
    import discord_intake
    import preview_build
    import preview_jobs

    now = time.time() if now is None else now
    if not isinstance(approver, str) or approver not in intake_config["allowed_users"]:
        raise ApprovalRefused("unauthorized_approver")
    job = store.get(job_id) if isinstance(job_id, str) and preview_jobs.JOB_ID.fullmatch(job_id) else None
    if job is None:
        raise ApprovalRefused("unknown_job")
    result = json.loads(job["result_json"]) if job["result_json"] else {}
    if (
        job["state"] != "complete"
        or result.get("outcome") != "preview_ready"
        or job["result_attempt"] != job["attempts"]
    ):
        raise ApprovalRefused("not_reviewable", job["state"])
    if revision != result["revision"]:
        raise ApprovalRefused("revision_mismatch")
    if not _matches(output_sha, result["output_sha256"]) or not _matches(preview_sha, result["preview_sha256"]):
        raise ApprovalRefused("identifier_mismatch")
    # The revision and the evidence trust root, as they are now.
    request = dict(resolution=dict(status="verified", checkpoint=result["checkpoint"], revision=revision))
    try:
        preview_build.pin(request, sources or discord_intake.eligibility_sources())
        entry = preview_build.registered_ledger(result["checkpoint"], revision, registry)
    except preview_build.Blocked as blocked:
        raise ApprovalRefused("stale_revision", blocked.code) from None
    if entry["sha256"] != result["ledger_sha256"] or entry["path"] != result["ledger"]:
        raise ApprovalRefused("stale_revision", "registered ledger changed since the preview was built")
    # The artifact itself.
    output = root / result["output"]
    packet = output.parent / "packet/packet.yaml"
    if not output.is_file() or preview_build.sha(output.read_bytes()) != result["output_sha256"]:
        raise ApprovalRefused("preview_modified", "generated output changed")
    try:
        arch_generate.verify_lineage(output, packet, require_trusted=True)
    except (ValueError, OSError) as error:
        raise ApprovalRefused("preview_modified", f"lineage: {str(error)[:120]}") from None
    site = root / result["preview"]
    if not site.is_dir() or preview_build.tree_digest(site)[0] != result["preview_sha256"]:
        raise ApprovalRefused("preview_modified", "preview files changed")
    proposer = proposer or LocalProposer(intake_config, root)
    existing = store.approval(job_id)
    if existing and existing["attempt"] == job["attempts"]:
        if (existing["output_sha256"], existing["preview_sha256"]) != (
            result["output_sha256"],
            result["preview_sha256"],
        ):
            raise ApprovalRefused("approved_artifact_differs")
        proposer.export(job, result, existing)  # re-export from the committed record (identical bytes)
        return existing, False
    try:
        committed, created = store.record_approval(job_id, job["attempts"], result["output_sha256"],
                                                   result["preview_sha256"], approver, proposer.path(job),
                                                   base_commit=_head(root), now=now)  # fmt: skip
    except preview_jobs.Conflict as error:
        raise ApprovalRefused(str(error)) from None
    # Whoever wins the insert, the exported proposal describes the committed approval, never this caller's metadata.
    proposer.export(job, result, committed)
    return committed, created
