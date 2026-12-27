"""Pinned inputs for review-only qualification runs (popular-models wave 3).

Records: reader/checks/fixtures/qualification/<repo>.json, each checked against MANIFEST.json (sha256 of the record
and of the checkpoint's tests/fixtures/real MANIFEST.json) before use. Configuration and header inventory: the pinned
fixtures, read through tools/reader_candidate.py (stored files, or checksum-pinned sources for non-permissive
licences). Nothing here reads cache/ or build/, so a clean checkout has every input.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import reader_candidate as rc  # noqa: E402

FOLDER = ROOT / "reader" / "checks" / "fixtures" / "qualification"


class PinError(ValueError):
    pass


def manifest():
    return json.loads((FOLDER / "MANIFEST.json").read_text())


def record_path(mid: str) -> Path:
    return FOLDER / (mid.replace("/", "__") + ".json")


def record(mid: str) -> dict:
    """The pinned record, after its checksum and its checkpoint's fixture manifest checksum are verified."""
    rev = rc.QUALIFICATION[mid]
    entry = manifest()[record_path(mid).name]
    data = record_path(mid).read_bytes()
    if entry["checkpoint"] != f"{mid}@{rev}":
        raise PinError(f"{mid}: manifest names {entry['checkpoint']}, pinned revision is {rev}")
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise PinError(f"{mid}: record does not match its pinned sha256")
    fixture = (rc.folder(mid, rev) / "MANIFEST.json").read_bytes()
    if hashlib.sha256(fixture).hexdigest() != entry["fixture_manifest_sha256"]:
        raise PinError(f"{mid}: fixture MANIFEST.json does not match its pinned sha256")
    r = json.loads(data)
    if (r["id"], r["source_commit"]) != (mid, rev):
        raise PinError(f"{mid}: record is for {r['id']}@{r['source_commit']}")
    return r


def raw(mid: str):
    """(configuration, header inventory) from the pinned fixtures."""
    rev = rc.QUALIFICATION[mid]
    return rc.config(mid, rev), rc.headers(mid, rev)


def check_all() -> list[str]:
    """Every pinned qualification record and fixture verifies (problems listed, empty when all pass)."""
    problems = [p for p in rc.check_manifests() if any(p.startswith(m) for m in rc.QUALIFICATION)]
    if set(manifest()) != {record_path(m).name for m in rc.QUALIFICATION}:
        problems.append("qualification MANIFEST.json does not list exactly the QUALIFICATION checkpoints")
    for mid in rc.QUALIFICATION:
        try:
            record(mid)
            raw(mid)
        except (PinError, FileNotFoundError, ValueError) as e:
            problems.append(str(e))
    return problems
