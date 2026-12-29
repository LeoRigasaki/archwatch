"""Pinned replay is evidence of equivalence only. Review holds must survive."""

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "reader"), str(ROOT / "tools")]
import replay_adapters as a  # noqa: E402


@pytest.mark.parametrize(
    "mid,layers,experts,top_k,total",
    [
        (a.DEEP, 27, 64, 6, 15706484224),
        (a.QWEN, 48, 128, 8, 30532122624),
        (a.GEMMA, 30, 128, 8, 25805936206),
        (a.NEXT, 48, 512, 10, 79674391296),
        (a.KIMI, 93, 896, 16, 2779931837184),
    ],
)
def test_replay_and_reject(mid, layers, experts, top_k, total):
    manifest = a.import_candidate(mid)
    decoder = manifest["components"][0]
    kinds, fields = a.project(manifest)
    assert len(kinds) == layers
    assert (fields["moe_num_experts"], fields["moe_active_experts"], fields["params_total"]) == (experts, top_k, total)
    doc = a.compile_replay(yaml.safe_dump(manifest))
    entry = doc["models"][0]
    assert entry["id"] == mid
    assert a.catalog.stack(entry["architecture"])["layer_types"] == kinds
    ops = a.common.unique(decoder["operations"])
    if mid in (a.NEXT, a.KIMI):
        assert manifest["review"]["status"] == "held"
        with pytest.raises(ValueError, match="not ready"):
            a.common.validate(manifest, {})
    if mid == a.DEEP:
        assert entry["replaces"] == entry["revision"]
        assert fields["dense_layers"] == 1 and fields["mla_kv_lora_rank"] == 512
        assert decoder["schedule"][0]["repeat"] == 1
        ops["full_attention_mla"]["dimensions"]["mla_kv_lora_rank"] = 256
    elif mid == a.QWEN:
        assert fields["num_kv_heads"] == 4
        ops["full_attention_experts"]["dimensions"]["moe_active_experts"] = 7
    elif mid == a.GEMMA:
        assert a.release_policy.approved(entry)
        assert kinds == (["sliding_attention"] * 5 + ["full_attention"]) * 5
        assert (fields["head_dim"], fields["global_head_dim"]) == (256, 512)
        decoder["schedule"].reverse()
    elif mid == a.NEXT:
        assert a.release_policy.approved(entry)
        assert kinds == (["linear_attention"] * 3 + ["full_attention"]) * 12
        assert fields["params_mtp"] == 1650471424
        ops["linear_attention"]["dimensions"]["linear_value_head_dim"] = 64
    else:
        assert doc["version"] == 1
        assert kinds == (["kda_linear"] * 3 + ["full_attention_mla"]) * 23 + ["full_attention_mla"]
        manifest["review"] = dict(status="ready_for_review", holds=[])
    a.common.VALIDATOR.validate(manifest)
    with pytest.raises(ValueError, match="differs from pinned evidence"):
        a.compile_replay(yaml.safe_dump(manifest))


def test_duplicate_replacement_and_exception(monkeypatch):
    m = a.import_candidate(a.DEEP)
    with pytest.raises(ValueError, match="Duplicate candidate"):
        a.common.check_batch([m, m], {a.DEEP: m["checkpoint"]["revision"]})
    m = a.import_candidate(a.GEMMA)
    monkeypatch.setattr(a.release_policy, "approved", lambda entry: False)
    with pytest.raises(ValueError, match="Stale qualification"):
        a.compile_replay(yaml.safe_dump(m))


def test_unreviewed_model_and_stale_inventory(monkeypatch):
    m = a.import_candidate(a.QWEN)
    m["checkpoint"]["repo"] = "other/unknown"
    with pytest.raises(ValueError, match="Outside reviewed"):
        a.compile_replay(yaml.safe_dump(m))
    data = a.audit.inputs
    monkeypatch.setattr(a.audit, "inputs", lambda *args: (*data(*args)[:-1], "0" * 64))
    with pytest.raises(ValueError, match="stale evidence"):
        a.import_candidate(a.QWEN)


def test_second_replacement():
    manifest = a.import_candidate(a.QWEN_BASE)
    checkpoint = manifest["checkpoint"]
    assert checkpoint["replaces"] == checkpoint["revision"]
    assert manifest["review"]["status"] == "held"
    kinds, fields = a.project(manifest)
    assert kinds == (["linear_attention"] * 3 + ["full_attention"]) * 6
    assert fields["params_total"] == 852985920 and fields["params_mtp"] == 20452864
    entry = a.compile_replay(yaml.safe_dump(manifest))["models"][0]
    assert a.release_policy.approved(entry)
    checkpoint["replaces"] = "0" * 40
    with pytest.raises(ValueError):
        a.compile_replay(yaml.safe_dump(manifest))


@pytest.mark.parametrize(
    "mid",
    [
        "nvidia/Nemotron-H-8B-Base-8K",
        "LiquidAI/LFM2.5-24B-A2B-Base",
        "google/gemma-4-E2B-it",
        "mistralai/Mistral-Large-3-675B-Base-2512",
        "LiquidAI/LFM3-1.7B-Base",
    ],
)
def test_additional_layouts(mid):
    manifest = a.import_candidate(mid)
    decoder = manifest["components"][0]
    kinds, fields = a.project(manifest)
    if "Nemotron" in mid:
        assert set(kinds) == {"mlp", "mamba2", "full_attention"}
        assert all(len(pair) == 1 for g in decoder["schedule"] for pair in g["pattern"])
    elif "LFM2" in mid:
        assert fields["dense_layers"] == 2
    elif "gemma" in mid:
        assert len({o["dimensions"]["intermediate"] for o in decoder["operations"] if o["mechanism"] == "dense"}) == 2
    elif "Mistral" in mid:
        assert fields["dense_layers"] == 3 and fields["moe_num_experts"] == 128
    else:
        assert "short_conv" in kinds
    entry = a.compile_replay(yaml.safe_dump(manifest))["models"][0]
    if a.ROUTES[mid] == "qualification":
        assert entry["id"] == mid and a.release_policy.approved(entry)
    else:
        assert entry == a.common.unique(a.base_catalog()["models"])[mid]


@pytest.fixture
def public_manifest():
    return a.import_candidate(a.QWEN)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("counts.embedding", 10**18, "Impossible"),
        ("counts.active", 10**18, "Impossible"),
        ("counts.mtp", 1, "MTP"),
        ("counts.evidence", ["config"], "Missing inventory"),
        ("evidence.1.revision", "0" * 40, "checkpoint"),
        ("evidence.1.source", "other/checkpoint", "checkpoint"),
        ("evidence.1.claims", ["/counts"], "Missing operation evidence"),
        ("components.0.operations.0.mechanism", "unreviewed", "Unsupported mechanism"),
        ("components.0.operations.0.id", "input", "Ambiguous"),
        ("components.0.operations.0.inputs", ["input", "input"], "Duplicate operation"),
        ("components.0.schedule.0.pattern.0", ["full_attention"], "Unscheduled"),
        ("components.0.schedule.0.pattern.0", ["full_attention_experts", "full_attention"], "Out-of-order"),
        ("components.0.layers", 10001, "Invalid component depth"),
        ("components.0.role", "auxiliary", "drawn decoder"),
        ("components.1.scope", "counted_only", "drawn decoder"),
        ("components.0.operations.1.dimensions.moe_active_experts", 1, "pinned evidence"),
        ("adapter", "unknown", "pinned evidence"),
        ("review.status", "rejected", "not ready"),
        ("checkpoint.repo", a.QWEN + "\n", "Outside reviewed"),
    ],
)
def test_shadow_rejections(public_manifest, field, value, message):
    target = public_manifest
    *path, key = field.split(".")
    for step in path:
        target = target[int(step) if step.isdigit() else step]
    target[int(key) if key.isdigit() else key] = value
    with pytest.raises(ValueError, match=message):
        a.compile_replay(yaml.safe_dump(public_manifest))


@pytest.mark.parametrize(
    "bad",
    [
        "v: &cycle [*cycle]",
        "v: .inf",
        "v: .nan",
        "v: 2026-01-01",
        "v: {1: 2}",
        "v: {<<: {field: 1}}",
        "v: {field: 1, field: 2}",
        "[" * 40 + "1" + "]" * 40,
        " " * 2000001,
    ],
)
def test_yaml_boundaries(bad):
    with pytest.raises(ValueError):
        a.compile_replay(bad)


def test_batch_boundaries(public_manifest):
    excluded = next(iter(a.release_policy.excluded()))
    public_manifest["checkpoint"]["repo"] = excluded
    with pytest.raises(ValueError, match="excluded"):
        a.common.check_batch([public_manifest], {})
    with pytest.raises(ValueError, match="membership"):
        a.release_policy.check_membership([a.QWEN])


def test_subset_and_mutation_gate(monkeypatch):
    import check_candidate_import as verify

    monkeypatch.setattr(a.release_policy, "check_membership", lambda ids: pytest.fail("subset invoked release"))
    verify.check_subset([a.QWEN])
    for ids in ([], [a.QWEN, a.QWEN], ["unsupported/repo"]):
        with pytest.raises(ValueError):
            verify.check_subset(ids)
    monkeypatch.setattr(a, "compile_replay", lambda text: {"models": [{"id": a.QWEN}]})
    with pytest.raises(ValueError, match="Accepted changed"):
        verify.check_subset([a.QWEN])


def test_unrelated_error_is_not_rejection(monkeypatch):
    import check_candidate_import as verify

    compile_spec = a.compile_replay

    def fail_second(text):
        result = compile_spec(text)
        monkeypatch.setattr(a, "snapshot", lambda mid: (_ for _ in ()).throw(ValueError("unrelated")))
        return result

    monkeypatch.setattr(a, "compile_replay", fail_second)
    with pytest.raises(ValueError, match="unrelated"):
        verify.verify_checkpoint(a.QWEN)
