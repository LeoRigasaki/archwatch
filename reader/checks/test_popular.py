"""Popular-models wave 1: DeepSeek-R1, DeepSeek-V3 and Kimi-K2-Instruct through the existing MLA/MoE mechanisms.

Their shipped modeling code is reused from the reviewed checkpoints only because the bytes are identical (sha256
from the pinned fixtures); every other claim rests on each checkpoint's own pinned config, card and headers.
"""

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path[:0] = [str(ROOT), str(ROOT / "checks"), str(REPO / "tools")]
import reader_candidate as rc  # noqa: E402
import yaml  # noqa: E402
from mla_moe_oracle import LAYOUTS, compare  # noqa: E402

from catalog import load_catalog, stack  # noqa: E402
from graph import compile_graph, load_library  # noqa: E402
from graph_evidence import check_graph_evidence, select  # noqa: E402
from semantics import validate  # noqa: E402
from specgen import dump, generate  # noqa: E402

FIX = ROOT / "checks" / "fixtures" / "popular"
REGISTRY = yaml.safe_load((ROOT / "evidence" / "implementations.yaml").read_text())["implementations"]
WAVE1 = ["deepseek-ai/DeepSeek-R1", "deepseek-ai/DeepSeek-V3", "moonshotai/Kimi-K2-Instruct"]


def record(mid):
    return json.loads((FIX / (mid.replace("/", "__") + ".json")).read_text())


@pytest.fixture(scope="module")
def specs():
    return {mid: generate(record(mid)) for mid in WAVE1}


def sources(mid, rev):
    return json.loads((rc.folder(mid, rev) / "sources.json").read_text())


@pytest.mark.parametrize("mid", WAVE1)
def test_records_are_pinned_and_clean(mid):
    r = record(mid)
    assert r["source_commit"] == rc.POPULAR[mid] and r["review_queue"] == []


@pytest.mark.parametrize("mid", WAVE1)
def test_shipped_code_is_byte_identical_to_the_reviewed_checkpoint(mid):
    rev = rc.POPULAR[mid]
    entry = next(e for e in REGISTRY.values() if e["applies_to"].get("checkpoint") == f"{mid}@{rev}")
    same = REGISTRY[entry["same_bytes_as"]]
    ref_mid, ref_rev = same["applies_to"]["checkpoint"].split("@")
    mine = rc.read_file(mid, rev, "modeling_deepseek.py")
    theirs = rc.read_file(ref_mid, ref_rev, "modeling_deepseek.py")
    assert mine == theirs  # bytes, verified against both pinned checksums by read_file
    assert entry["lines"] == same["lines"] and entry["facts"] == same["facts"]
    assert f"/{mid}/blob/{rev}/modeling_deepseek.py" in entry["url"]  # cites its own pinned file


@pytest.mark.parametrize("mid", WAVE1)
def test_evidence_selects_the_checkpoints_own_files(mid):
    rev = rc.POPULAR[mid]
    sel = select(mid, rev, stack(copy.deepcopy(generate(record(mid))["models"][0]["architecture"])))
    assert f"/{mid}/blob/{rev}/" in sel["entries"]["reference"]["url"]
    assert sel["checkpoint"]["checkpoint"] == f"{mid}@{rev}"


@pytest.mark.parametrize("mid", WAVE1)
def test_specification_passes_schema_semantic_and_evidence(specs, mid):
    entry = specs[mid]["models"][0]
    p = stack(copy.deepcopy(entry["architecture"]))
    p.setdefault("config_file", "config.json")
    concepts = {
        **yaml.safe_load(Path(ROOT / "catalog" / "archwatch.yaml").read_text())["concepts"],
        **(specs[mid].get("concepts") or {}),
    }
    g, derived = compile_graph(entry["graph"], p, concepts=concepts, library=load_library(), model_id=mid)
    validate(mid, g, p, select(mid, entry["revision"], p)["facts"], derived["cache"])
    check_graph_evidence(mid, entry["revision"], p, entry["graph"]["evidence"])


@pytest.mark.parametrize("mid", WAVE1)
def test_tensor_oracle_matches_the_raw_headers(mid):
    rev = rc.POPULAR[mid]
    try:
        cfg = rc.config(mid, rev)
    except FileNotFoundError as e:
        pytest.skip(f"needs the checksum-pinned evidence: {e}")
    r = compare(cfg, rc.headers(mid, rev), *LAYOUTS[mid])
    assert r["matches"], (mid, r["missing"], r["unexpected"], r["mismatched"])


CONTEXT = {
    "deepseek-ai/DeepSeek-R1": (163840, "128K", "L93"),
    "deepseek-ai/DeepSeek-V3": (163840, "128K", "L100, L165"),
    "moonshotai/Kimi-K2-Instruct": (131072, "128K", "L82"),
}


@pytest.mark.parametrize("mid", WAVE1)
def test_context_wording_is_on_the_cited_card_lines(mid):
    configured, wording, lines = CONTEXT[mid]
    rev = rc.POPULAR[mid]
    try:
        card = rc.read_file(mid, rev, "README.md").decode().splitlines()
        cfg = rc.config(mid, rev)
    except FileNotFoundError as e:
        pytest.skip(f"needs the checksum-pinned evidence: {e}")
    assert cfg["max_position_embeddings"] == configured
    for ref in lines.split(", "):
        assert wording in card[int(ref[1:]) - 1], (mid, ref)


def test_the_popular_candidate_adds_three_unique_models(tmp_path, specs):
    paths = []
    for mid, doc in specs.items():
        p = tmp_path / (mid.replace("/", "__") + ".yaml")
        p.write_text(dump(doc))
        paths.append(p)
    data, diagrams = load_catalog(extra=paths)
    ids = [m["id"] for m in data["models"]]
    assert len(ids) == len(set(ids)) == 28 and set(WAVE1) <= set(ids)
    views = {m["id"]: m for m in data["models"]}
    assert views["deepseek-ai/DeepSeek-R1"]["context_detail"]["advertised"]["wording"] == "128K"
    assert views["moonshotai/Kimi-K2-Instruct"]["params"]["total"] == 1_026_408_232_448
