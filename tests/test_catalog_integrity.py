"""Phase 6A catalog cleanup: exact membership, exclusions that fail closed and colours that never shift."""

import csv
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
READER = ROOT / "reader"
sys.path[:0] = [str(READER), str(ROOT / "tools")]

import reader_verify  # noqa: E402

import release_policy  # noqa: E402
from build import build  # noqa: E402
from integrated.render import PALETTE, model_colours, palette, shades  # noqa: E402

EXCLUDED = {
    "Aleph-Alpha/Bienenelfe-Mini",
    "PaddlePaddle/PaddleOCR-VL-1.8",
    "RecursiveSI/flint-v1.1",
    "baidu/Unlimited-SVG",
    "microsoft/Aion-1.0-Instruct-2.3B",
    "openbmb/MiniCPM5-15B-A2.5B",
}


def baseline_52():
    """The approved 52-model membership, as recorded by the Phase 6A audit snapshot at 82ba165."""
    with (ROOT / "docs/architecture-coverage.csv").open() as f:
        return [row["model"] for row in csv.DictReader(f)]


def release():
    return json.loads((READER / "release.json").read_text())


def registry():
    return json.loads(PALETTE.read_text())


def test_release_is_the_approved_6a_set_plus_reviewed_additions():
    old, rel = baseline_52(), release()
    assert len(old) == len(set(old)) == 52
    assert set(rel["excluded"]) == EXCLUDED <= set(old)
    assert rel["models"] == sorted(
        (set(old) - EXCLUDED) | {"deepseek-ai/DeepSeek-V3.2", "Qwen/Qwen4-35B-A3B", "thinkingmachines/Inkling-2-Mini"}
    )


def test_exclusions_are_exact_ids_with_reasons():
    for mid, entry in release()["excluded"].items():
        assert re.fullmatch(r"[\w.-]+/[\w.-]+", mid)  # an exact repository ID, never a publisher or pattern
        assert entry["reason"] and entry["decided"] == "2026-12-28" and entry["phase"] == "6A"
    publishers = {m.split("/")[0] for m in release()["models"]}
    assert "microsoft" in publishers  # Mage-VL and phi models stay: the Aion exclusion is not a publisher ban


def test_catalog_sources_hold_no_excluded_model():
    base = yaml.safe_load((READER / "catalog/archwatch.yaml").read_text())
    assert not EXCLUDED & {m["id"] for m in base["models"]}
    text = "\n".join(p.read_text() for p in [READER / "catalog/archwatch.yaml", READER / "hybrid.py"])
    assert not any(mid in text for mid in EXCLUDED)
    if (ROOT / "data/models").exists():  # historical records stay; they are not catalog inputs
        assert all((ROOT / "data/models" / (mid.replace("/", "__") + ".json")).exists() for mid in EXCLUDED)


def test_excluded_model_cannot_enter_a_catalog(tmp_path):
    from catalog import load_catalog

    extra = tmp_path / "zz.yaml"
    extra.write_text(yaml.safe_dump({"version": 2, "models": [{"id": "RecursiveSI/flint-v1.1", "revision": "0" * 40}]}))
    for mode in ({}, {"qualification": True}, {"production": True}):
        with pytest.raises(ValueError, match="excluded by catalog policy"):
            load_catalog(READER / "catalog/archwatch.yaml", [extra], **mode)


def test_release_membership_is_exact():
    ids = release()["models"]
    release_policy.check_membership(ids)
    release_policy.check_membership(reversed(ids))  # order is not membership
    for bad in (
        ids[:-1],  # a model went missing
        ids + ["Qwen/Qwen3-8B"],  # an unreviewed model was added
        ids + [ids[0]],  # a duplicate
        ids[1:] + ["baidu/Unlimited-SVG"],  # an excluded model replaced a reviewed one
    ):
        with pytest.raises(ValueError):
            release_policy.check_membership(bad)


def test_discovery_and_archive_skip_excluded_ids():
    import discovery

    assert all(discovery.excluded_by_decision(mid) for mid in EXCLUDED)
    assert discovery.excluded_by_decision("Qwen/Qwen3-8B") is None
    spec = importlib.util.spec_from_file_location("archive_for_catalog_test", ROOT / "reference_pages.py")
    pages = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pages)
    published, held, _ = pages.inventory()
    assert not EXCLUDED & (set(published) | set(held))


def test_retained_colours_match_the_approved_release():
    approved = json.loads((ROOT / "tests/fixtures/palette-52.json").read_text())
    ids = release()["models"]
    reg = registry()
    assert sorted(reg["models"]) == ids
    approved["deepseek-ai/DeepSeek-V3.2"] = shades(52, reg["generator"])
    approved["Qwen/Qwen4-35B-A3B"] = shades(53, reg["generator"])
    approved["thinkingmachines/Inkling-2-Mini"] = shades(54, reg["generator"])
    assert model_colours(ids) == {m: approved[m] for m in ids}
    assert reg["models"]["deepseek-ai/DeepSeek-R1"]["palette"] == ["#ffe8de", "#ffae92", "#f27655", "#ab3a22"]
    assert reg["models"]["moonshotai/Kimi-K2-Base"]["palette"] == ["#d7f9ea", "#83deba", "#31b78c", "#057153"]
    for mid, entry in reg["models"].items():  # each recorded colour is still what its index generates
        if not entry.get("override"):
            assert entry["palette"] == shades(entry["index"], reg["generator"]), mid


def test_colours_survive_additions_and_removals():
    ids = release()["models"]
    before = model_colours(ids)
    grown = model_colours(ids + ["new/Model-A", "new/Model-B"])
    assert {m: grown[m] for m in ids} == before
    used = {e["index"] for e in registry()["models"].values()} | set(registry()["retired"].values())
    assert grown["new/Model-A"] == shades(55, registry()["generator"]) and 55 not in used  # retired never reused
    assert model_colours(["new/Model-B", "new/Model-A"]) == {m: grown[m] for m in ["new/Model-B", "new/Model-A"]}
    shrunk = model_colours(ids[::3])
    assert shrunk == {m: before[m] for m in ids[::3]}
    assert palette([{"id": m} for m in ids]).startswith("const modelPalette=")


def test_duplicate_colours_and_indices_are_rejected():
    reg = registry()
    dup = json.loads(json.dumps(reg))
    first, second = list(dup["models"])[:2]
    dup["models"][second]["palette"] = dup["models"][first]["palette"]
    with pytest.raises(ValueError, match="Duplicate model colour"):
        model_colours([first, second], dup)
    reuse = json.loads(json.dumps(reg))
    reuse["models"][second]["index"] = reuse["models"][first]["index"]
    with pytest.raises(ValueError, match="reuses an index"):
        model_colours([first], reuse)
    with pytest.raises(ValueError, match="Duplicate Reader model"):
        model_colours([first, first])


def test_checks_derive_catalog_size_from_the_release():
    for path in ["tools/check_release.py", "tools/check_diagram_parity.py", "tools/coverage_audit.py"]:
        text = (ROOT / path).read_text()
        assert not re.search(r"\b52\b", text), path
    render = (READER / "integrated/render.py").read_text()
    assert not re.search(r"\b52\b", render) and "palette52" not in (READER / "diagram/app.js").read_text()


def test_standalone_reader_matches_offline_approval(tmp_path):
    page = tmp_path / "standalone.html"
    build(page)
    assert hashlib.sha256(page.read_bytes()).hexdigest() == reader_verify.APPROVED_SHA
