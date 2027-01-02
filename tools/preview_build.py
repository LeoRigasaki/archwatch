"""Build a verified, isolated preview for one durable preview job (Phase 6E.3).

The worker path the inactive Actions template runs through ``preview_jobs.py run-job``. Each stage reuses an existing
gate and stops with an exact blocker code rather than substituting, guessing or bypassing verification:

1. **Pin.** The job's stored request must carry a verified resolution (checkpoint and exact revision), and that
   revision must still be the one the released catalog or the trusted ledger registry lists. A pending selector
   needs Hub resolution, which this offline path does not perform: blocker ``resolution_pending``.
2. **Evidence.** The checkpoint must have a ledger in the owner-reviewed registry (config/trusted_ledgers.yaml);
   nothing is registered automatically (``ledger_not_registered``). The ledger's pinned evidence, collected earlier
   by the evidence collector, is read and every digest verified (``evidence_missing``, ``evidence_untrusted``).
3. **Packet.** tools/packet_builder.py builds the packet and manifest from that ledger, with the checkpoint's frozen
   research draft if config/preview_drafts.yaml pins one (untrusted input, bound by digest).
4. **Generation.** tools/arch_generate.py writes the Reader YAML; its lineage is verified against the registered
   ledger (``require_trusted``). Unsupported architectures stop as ``generation_unsupported``.
5. **Preview.** tools/arch_preview.py builds an isolated local preview (the approved release plus this entry, with
   replacement for an approved checkpoint) under build/previews/<job>-a<attempt>, with the preview gates intact.

The result records the checkpoint revision and the ledger, evidence, packet, draft, generated output, lineage and
preview digests, so the owner can identify the exact artifact under review. Everything is written under
build/jobs/<job_id>/attempt-<n>/ and build/previews/; nothing touches the approved catalog or site/.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "reader", ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

DRAFTS = ROOT / "config/preview_drafts.yaml"
JOBS_DIR = ROOT / "build/jobs"


class Blocked(Exception):
    def __init__(self, code, detail=""):
        super().__init__(code)
        self.code, self.detail = code, detail[:300]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tree_digest(folder):
    """SHA-256 over every file's relative path and content digest, in sorted order."""
    folder = Path(folder)
    rows = [
        f"{sha(p.read_bytes())}  {p.relative_to(folder).as_posix()}" for p in sorted(folder.rglob("*")) if p.is_file()
    ]
    return sha("\n".join(rows).encode()), len(rows)


def evidence_digest(manifest):
    return sha(json.dumps(manifest["files"], sort_keys=True).encode())


def research_draft(checkpoint, path=None):
    """The frozen research draft pinned for a checkpoint, or None. Verified by digest; never a model call."""
    data = yaml.safe_load(Path(path or DRAFTS).read_text()) or {}
    entry = (data.get("drafts") or {}).get(checkpoint)
    if entry is None:
        return None
    local = ROOT / entry["path"]
    if not local.is_file():
        raise Blocked("evidence_missing", f"research draft {entry['path']} is absent")
    if sha(local.read_bytes()) != entry["sha256"]:
        raise Blocked("evidence_untrusted", f"research draft {entry['path']} changed")
    return dict(path=entry["path"], sha256=entry["sha256"], origin="untrusted research draft")


def pin(request, sources):
    r = request["resolution"]
    if r["status"] != "verified" or not r["checkpoint"] or not r["revision"]:
        raise Blocked("resolution_pending", "the selector needs Hub resolution before a preview can be built")
    key = r["checkpoint"].casefold()
    known = {k.casefold(): set(v) if not isinstance(v, str) else {v} for k, v in sources["catalog"].items()}
    for k, v in sources["registry"].items():
        known.setdefault(k.casefold(), set()).update(v)
    if r["revision"] not in known.get(key, ()):
        raise Blocked("revision_not_verified", f"{r['checkpoint']}@{r['revision'][:12]} is not a verified revision")
    return r["checkpoint"], r["revision"]


def registered_ledger(checkpoint, revision, registry=None):
    import packet_builder

    entries = registry if registry is not None else packet_builder.registry()
    entry = entries.get(f"{checkpoint}@{revision}")
    if entry is None:
        raise Blocked("ledger_not_registered", f"no owner-registered evidence ledger for {checkpoint}@{revision[:12]}")
    return entry


def build(request, job, attempt, *, sources=None, registry=None, drafts=None, preview=True, root=ROOT):
    """Returns (state, result). ``state`` is ``complete`` with a reviewable preview, or ``blocked`` with a code."""
    import arch_generate
    import discord_intake
    import evidence_ledger
    import packet_builder
    from evidence_status import MissingEvidence

    job_id = job["job_id"]
    try:
        checkpoint, revision = pin(request, sources or discord_intake.eligibility_sources())
        entry = registered_ledger(checkpoint, revision, registry)
        ledger_path = root / entry["path"]
        if not ledger_path.is_file():
            raise Blocked("evidence_missing", f"registered ledger {entry['path']} is absent")
        if sha(ledger_path.read_bytes()) != entry["sha256"]:
            raise Blocked("evidence_untrusted", f"ledger {entry['path']} differs from its registered digest")
        try:
            _, _, _, _, missing = packet_builder.load(ledger_path, root)
        except MissingEvidence as error:
            raise Blocked("evidence_missing", str(error)) from None
        except (packet_builder.PacketError, evidence_ledger.LedgerError) as error:
            raise Blocked("evidence_untrusted", str(error)) from None
        if missing:
            raise Blocked("evidence_missing", f"{len(missing)} pinned files absent, first {missing[0]['path']}")
        draft = research_draft(f"{checkpoint}@{revision}", drafts)
        out = root / "build/jobs" / job_id / f"attempt-{attempt}"
        if out.exists():
            shutil.rmtree(out)
        try:
            packet, manifest, report = packet_builder.build(ledger_path, draft=draft, root=root)
        except MissingEvidence as error:
            raise Blocked("evidence_missing", str(error)) from None
        except (packet_builder.PacketError, evidence_ledger.LedgerError) as error:
            raise Blocked("evidence_untrusted", str(error)) from None
        if report["missing"] or report["unsupported"]:
            raise Blocked("evidence_incomplete", json.dumps(report["missing"] or report["unsupported"])[:300])
        packet_builder.write(out / "packet", packet, manifest, report)
        slug = checkpoint.split("/", 1)[1].lower()
        output = out / f"{slug}.yaml"
        try:
            arch_generate.main(out / "packet/packet.yaml", output)
        except (ValueError, KeyError, TypeError, AttributeError, IndexError, RecursionError) as error:
            raise Blocked("generation_unsupported", f"{type(error).__name__}: {error}") from None
        lineage = arch_generate.verify_lineage(output, out / "packet/packet.yaml", require_trusted=True)
        result = dict(
            outcome="preview_ready" if preview else "preview_generated", checkpoint=checkpoint, revision=revision,
            ledger=entry["path"], ledger_sha256=entry["sha256"], evidence_sha256=evidence_digest(manifest),
            packet_sha256=manifest["packet_sha256"], draft_sha256=(draft or {}).get("sha256"),
            output=str(output.relative_to(root)), output_sha256=sha(output.read_bytes()),
            lineage_sha256=sha(arch_generate.lineage_path(output).read_bytes()), trust=lineage["trust"],
        )  # fmt: skip
        if preview:
            result.update(build_preview(job_id, attempt, checkpoint, output, out / "packet/packet.yaml", sources, root))
        (out / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
        return "complete", result
    except Blocked as blocked:
        return "blocked", dict(outcome=blocked.code, detail=blocked.detail)


def build_preview(job_id, attempt, checkpoint, output, packet, sources, root=ROOT):
    """An isolated local preview: the approved release plus this entry (replacing an approved checkpoint)."""
    import arch_preview
    import discord_intake

    sources = sources or discord_intake.eligibility_sources()
    replace = checkpoint.casefold() in {k.casefold() for k in sources["catalog"]}
    name = f"{job_id}-a{attempt}"
    try:
        summary = arch_preview.build(name, [output], replace=replace, packets=[packet])
    except (ValueError, KeyError) as error:
        raise Blocked("preview_refused", f"{type(error).__name__}: {error}") from None
    site = root / "build/previews" / name / "site"
    digest, files = tree_digest(site)
    return dict(preview=str(site.relative_to(root)), preview_sha256=digest, preview_files=files,
                preview_mode="replace" if replace else "add", preview_models=summary["models"],
                approved_records_identical=summary["approved_records_identical"])  # fmt: skip
