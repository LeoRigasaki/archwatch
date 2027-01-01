"""Phase 6E.0: preview parameter resolution (L5), supplementary vision RoPE (9C), cache runtime provenance (9E) and
the historical Gemini replay. Offline."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "reader"), str(ROOT / "src")]
import preview_params as pp  # noqa: E402

MAPPING = {
    "window_tokens": dict(meaning="tokens a local layer attends to", type="int",
                          sources=["text_config.local_span", "local_span"]),
    "stream_count": dict(meaning="residual streams", type="int", sources=["text_config.hc_count"]),
    "gate_scale": dict(meaning="router scale", type="float", sources=["router.scale"]),
}  # fmt: skip


def test_new_model_fields_come_from_explicit_mappings_with_provenance():
    """A synthetic new model whose config names nothing like the Reader fields."""
    config = {"text_config": {"local_span": 512, "hc_count": 4}, "router": {"scale": 2.5}}
    params, provenance, _ = pp.resolve({"hidden_size": 64}, config, mapping=MAPPING)
    assert params == {"hidden_size": 64, "window_tokens": 512, "stream_count": 4, "gate_scale": 2.5}
    assert provenance == {"hidden_size": "generated", "window_tokens": "config:text_config.local_span",
                          "stream_count": "config:text_config.hc_count", "gate_scale": "config:router.scale"}  # fmt: skip


def test_names_alone_never_resolve_a_field():
    config = {"window_tokens": 512, "text_config": {"stream_count": 4}}  # field names, not mapped sources
    params, _, _ = pp.resolve({}, config, mapping=MAPPING)
    assert params == {}
    with pytest.raises(pp.ParameterError, match="unresolved required preview fields: stream_count, window_tokens"):
        pp.resolve({}, config, mapping=MAPPING, required=["window_tokens", "stream_count"])


def test_replacement_requires_the_approved_field_names_but_never_their_values():
    config = {"text_config": {"local_span": 128, "hc_count": 2}}
    approved_names = {"hidden_size", "window_tokens", "stream_count", "block_shapes"}  # only names are passed in
    params, provenance, unmapped = pp.resolve({"hidden_size": 32}, config, mapping=MAPPING, required=approved_names)
    assert params["window_tokens"] == 128 and provenance["stream_count"] == "config:text_config.hc_count"
    assert unmapped == ["block_shapes"] and "block_shapes" not in params  # reported, never guessed


@pytest.mark.parametrize(
    "params, config, error",
    [
        ({}, {"text_config": {"local_span": 512}, "local_span": 256}, "aliases disagree"),
        ({"window_tokens": 100}, {"text_config": {"local_span": 512}}, "computed 100"),
        ({}, {"text_config": {"local_span": "512"}}, "expected int"),
        ({}, {"text_config": {"local_span": True}}, "expected int"),
        ({}, {"router": {"scale": "high"}}, "expected float"),
    ],
)
def test_conflicts_and_type_mismatches_are_refused(params, config, error):
    with pytest.raises(pp.ParameterError, match=error):
        pp.resolve(params, config, mapping=MAPPING)


def test_computed_values_are_preserved_when_the_config_agrees():
    params, provenance, _ = pp.resolve({"window_tokens": 512}, {"text_config": {"local_span": 512}}, mapping=MAPPING)
    assert params == {"window_tokens": 512} and provenance["window_tokens"] == "generated"


def test_shipped_mapping_is_explicit_and_typed():
    mapping = pp.load()
    assert mapping and all(f["sources"] and f["meaning"] and f["type"] in pp.TYPES for f in mapping.values())


def test_supplementary_vision_rope_is_versioned_and_derived_from_code():
    import arch_eval

    g = arch_eval.Graph("t")
    g.add("v/qk", file="vision.py", scope={"vision"}, types={"projection"})
    ops = {"vision.py": [(10, 12, "rope", None, ())]}
    missing = arch_eval.supplementary_vision_rope(g, ops)
    assert missing["result"] == "fail" and missing["code_sites"] == ["vision.py:10-12"]
    g.add("v/rope", file="vision.py", scope={"vision"}, types={"rope"})
    assert arch_eval.supplementary_vision_rope(g, ops)["result"] == "pass"
    assert arch_eval.supplementary_vision_rope(g, {})["required"] is False  # no rotary in pinned code: no demand
    assert missing["version"] == arch_eval.SUPPLEMENTARY_VERSION


def test_cache_runtime_names_the_pinned_implementation_or_unknown():
    import arch_generate

    class Src:
        where = {"Root": "m.py"}

    rt = arch_generate.cache_runtime(Src(), "Root", {"m.py": "https://x/m.py"}, {"m.py": "m.py · abc1234"},
                                     {"rows": [{"source": "buffer"}]})  # fmt: skip
    assert rt["implementation"] == "m.py · abc1234" and rt["basis"] == ["buffer"]
    assert rt["other_runtimes"].startswith("unknown")
    assert arch_generate.cache_runtime(Src(), "Other", {}, {}, None)["implementation"] is None


@pytest.mark.evidence
@pytest.mark.research_replay
def test_historical_deepseek_gemini_comparison_reproduces():
    """PHASES.md: Lite 8–12 of 14 unconfirmed; Flash 14/14 and 16/20 → 20/20 after three repairs; Hydrogen
    14/14 and 20/20 with the fusion allowance. Frozen drafts only."""
    import historical_gemini

    report = historical_gemini.replay()
    rows = {r["label"]: r for r in report["drafts"]}
    flash, hydrogen = rows["Gemini 3.8 Flash"], rows["Gemini 4 Hydrogen"]
    assert (flash["before"]["operations"], flash["before"]["stages"]) == (14, 16)
    assert (flash["after"]["operations"], flash["after"]["stages"], len(flash["repairs"])) == (14, 20, 3)
    assert (hydrogen["before"]["operations"], hydrogen["before"]["stages"]) == (14, 20)
    assert hydrogen["before"]["fused_nodes"] and hydrogen["structural"] == "structurally_valid"
    lite = [r for k, r in rows.items() if "Lite" in k]
    assert sorted(14 - r["before"]["operations"] for r in lite) == [8, 10, 12]
    assert [r["before"]["stages"] for r in lite] == [2, 2, 4]
    assert rows["Gemini 3.6 (schema trial)"]["structural"] == "rejected"
    assert json.dumps(report) == json.dumps(historical_gemini.replay())  # deterministic


def test_preview_refuses_generated_output_without_manifest_or_lineage(tmp_path):
    """6E.0.1: no compatibility path admits an unbound file; legacy replay is explicit and pinned-only."""
    import arch_preview

    doc = tmp_path / "gen.yaml"
    doc.write_text("version: 2\nmodels:\n- id: synthetic-lab/Unbound\n  revision: " + "a" * 40 + "\n")
    packet = tmp_path / "packet.yaml"
    packet.write_text("checkpoint: synthetic-lab/Unbound@" + "a" * 40 + "\n")
    with pytest.raises(ValueError, match="pass its builder packet"):
        arch_preview.checked_input(doc)
    with pytest.raises(ValueError, match="no manifest.json"):
        arch_preview.checked_input(doc, packet)
    with pytest.raises(ValueError, match="legacy replay is not available"):
        arch_preview.checked_input(doc, packet, legacy_replay=True)
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(Exception):  # an empty or foreign manifest never verifies
        arch_preview.checked_input(doc, packet)


@pytest.mark.evidence
def test_preview_refuses_a_real_entry_once_its_lineage_is_removed(tmp_path):
    import shutil

    import arch_preview
    import packet_builder as pb
    import yaml
    from evidence_status import MissingEvidence

    cases = yaml.safe_load((ROOT / "tests/fixtures/ledgers/cases.yaml").read_text())
    case = cases["inkling-2-mini"]
    pb.load(ROOT / case["ledger"])
    if not (ROOT / case["draft"]).is_file():
        raise MissingEvidence(case["draft"])
    import arch_generate

    draft = dict(path=case["draft"], sha256=pb.sha((ROOT / case["draft"]).read_bytes()), origin="untrusted")
    pb.write(tmp_path / "p", *pb.build(ROOT / case["ledger"], draft=draft))
    arch_generate.main(tmp_path / "p/packet.yaml", tmp_path / "p/out.yaml")
    bare = tmp_path / "bare"
    bare.mkdir()
    for name in ("out.yaml", "out.provenance.json", "packet.yaml"):
        shutil.copy(tmp_path / "p" / name, bare / name)
    with pytest.raises(ValueError, match="no manifest.json"):
        arch_preview.checked_input(bare / "out.yaml", bare / "packet.yaml")
    shutil.copy(tmp_path / "p/manifest.json", bare / "manifest.json")
    with pytest.raises(ValueError, match="no lineage record"):
        arch_preview.checked_input(bare / "out.yaml", bare / "packet.yaml")
