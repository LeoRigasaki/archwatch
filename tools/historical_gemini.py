"""Replay the historical DeepSeek-V3.2 Gemini comparison from frozen responses only (Phase 6E.0).

Reads the digest-pinned drafts listed in tests/fixtures/historical/deepseek-v3.2-gemini.yaml and scores them with
the unchanged 6D.6 probes (tools/gemini_semantics.py): 14 revision-specific operations, 20 path/stage checks,
structural validity, the bounded local repair and the documented fusion allowance. No request is sent, no credential
is read and no draft is modified. Output is deterministic JSON plus a table.

Usage: python tools/historical_gemini.py [--json OUT]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PINS = ROOT / "tests/fixtures/historical/deepseek-v3.2-gemini.yaml"
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src"), str(ROOT / "reader")]

from evidence_status import MissingEvidence  # noqa: E402

OPERATIONS, STAGES = 14, 20


def coverage(result):
    if not result:
        return None
    return dict(operations=OPERATIONS - len(result["unconfirmed"]), stages=STAGES - len(result["missing_stages"]),
                unconfirmed=sorted(result["unconfirmed"]), missing_stages=sorted(map(str, result["missing_stages"])),
                fused_nodes=sorted(result.get("fused_nodes") or []), unresolved=len(result.get("unresolved") or []))  # fmt: skip


def replay(pins=PINS):
    from gemini_draft import evidence
    from gemini_review import reference
    from gemini_semantics import RULES, assess

    spec = yaml.safe_load(Path(pins).read_text())
    if len(RULES) != OPERATIONS:
        raise ValueError("the frozen probe set changed")
    fixture = ROOT / spec["fixture"]
    if not fixture.is_dir():
        raise MissingEvidence(f"{spec['fixture']} is absent")
    try:
        pin, config, source = evidence(fixture)
    except FileNotFoundError as error:  # the pinned source blob lives under cache/ (fetched evidence)
        raise MissingEvidence(f"{spec['fixture']}: {error.filename or error} is absent") from error
    if pin != spec["checkpoint"]:
        raise ValueError("fixture checkpoint differs from the pinned comparison")
    spans, edges = reference(pin)
    rows = []
    for d in spec["drafts"]:
        path = ROOT / d["path"]
        if not path.is_file():
            raise MissingEvidence(f"{d['path']} (frozen draft) is absent")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != d["sha256"]:
            raise ValueError(f"{d['path']} no longer matches its frozen digest")
        result = assess(raw, pin, config, source, spans, edges)
        rows.append(dict(label=d["label"], path=d["path"], structural=result["baseline"]["status"],
                         issues=len(result["baseline"].get("issues") or []), before=coverage(result.get("before")),
                         repairs=result.get("attempted"), after=coverage(result.get("after")),
                         after_structural=(result.get("recheck") or {}).get("status")))  # fmt: skip
    return dict(checkpoint=pin, operations=OPERATIONS, stage_checks=STAGES, drafts=rows)


def table(report):
    lines = ["| Draft | Structure | Operations | Stage checks | After repair | Fused |", "|---|---|---|---|---|---|"]
    for r in report["drafts"]:
        b, a = r["before"], r["after"]
        ops = f"{b['operations']}/{OPERATIONS}" if b else "—"
        st = f"{b['stages']}/{STAGES}" if b else "—"
        after = f"{a['operations']}/{OPERATIONS}, {a['stages']}/{STAGES} ({len(r['repairs'])} repairs)" if a else "—"
        fused = ", ".join(b["fused_nodes"]) if b and b["fused_nodes"] else "—"
        lines.append(f"| {r['label']} | {r['structural']} | {ops} | {st} | {after} | {fused} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    report = replay()
    if args.json:
        args.json.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(table(report))


if __name__ == "__main__":
    main()
