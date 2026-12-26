"""Shared admission and independent shape checks for all popular checkpoints."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "checks"), str(ROOT.parent / "tools")]
import gqa_oracle as gqa  # noqa: E402
import mla_moe_oracle as mla  # noqa: E402
import reader_candidate as rc  # noqa: E402
from graph_inputs import compiled, record  # noqa: E402

from graph_evidence import check_graph_evidence  # noqa: E402
from semantics import cache_bytes, validate  # noqa: E402
from specgen import generate  # noqa: E402

pytestmark = pytest.mark.parametrize("mid", sorted(rc.POPULAR))


def test_pinned(mid):
    r = record(mid)
    assert r["source_commit"] == rc.POPULAR[mid]
    if mid in mla.LAYOUTS:
        assert r["review_queue"] == []


def test_admission(mid):
    spec = generate(record(mid))
    entry = spec["models"][0]
    g, p, facts, cache = compiled({mid: spec}, mid)
    validate(mid, g, p, facts, cache)
    check_graph_evidence(mid, entry["revision"], p, entry["graph"]["evidence"])
    if mid in gqa.LAYOUTS:
        assert cache["runtimes"][0]["grow"] == cache_bytes(p)["kv"]


def test_independent_headers(mid):
    rev = rc.POPULAR[mid]
    try:
        cfg = rc.config(mid, rev)
    except FileNotFoundError as exc:
        pytest.skip(f"needs the checksum-pinned evidence: {exc}")
    headers = rc.headers(mid, rev)
    if mid in gqa.LAYOUTS:
        r = gqa.compare(cfg, headers, gqa.LAYOUTS[mid])
        assert r["totals"]["total"] == record(mid)["published"]["params_total"]
    else:
        r = mla.compare(cfg, headers, *mla.LAYOUTS[mid])
    assert r["matches"], (mid, r["missing"], r["unexpected"], r["mismatched"])
