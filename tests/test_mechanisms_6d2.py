"""Phase 6D.2: the shared mechanism registry (config/mechanisms.yaml) and the discovery defects it fixes."""

import copy
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "reader")]

from archwatch import calc, extract, mechanisms, publication, selection, verify  # noqa: E402

KINDS = mechanisms.layer_kinds()

# The vocabularies as they were hand-kept before 6D.2. Deriving them from the registry must not change them.
BEFORE_MIXERS = {
    "full_attention", "sliding_attention", "full_attention_mla", "gated_dsa_mla", "indexed_mla",
    "indexed_mla_shared_index", "qwen_sparse_attention", "compressed_attention", "short_conv", "kda_linear", "mamba2",
    "linear_attention", "gated_delta_net",
}  # fmt: skip
BEFORE_WEIGHT_KINDS = {
    "compressed_attention": "compressed_attention", "gated_delta_net": "linear_delta", "qwen_sparse_attention": "qsa",
    "indexed_mla": "dsa_mla", "indexed_mla_shared_index": "mla", "linear_attention": "linear_delta",
    "mamba2": "mamba2", "mlp": "mlp", "moe": "moe", "kda_linear": "linear_delta", "gated_dsa_mla": "dsa_mla",
    "full_attention_mla": "mla", "short_conv": "short_conv", "full_attention": "attention",
    "sliding_attention": "attention",
}  # fmt: skip
BEFORE_CONCEPTS = 26


# ---------------------------------------------------------------- the registry itself


def test_derived_vocabularies_are_unchanged():
    assert selection.KNOWN_MIXERS == BEFORE_MIXERS and selection.BLOCK_KINDS == {"mlp", "moe"}
    assert verify.TO_WEIGHT_KIND == BEFORE_WEIGHT_KINDS
    assert len(selection.TOKEN_CONCEPTS) == BEFORE_CONCEPTS and selection.TOKEN_CONCEPTS["mixer:gated_dsa_mla"] == "dsa"
    assert selection.TOKEN_CONCEPTS == mechanisms.token_concepts()


def _pop_feature_concept(r):
    r["features"]["attention:MLA"].pop("concept")


@pytest.mark.parametrize(
    "mutate,message",
    [
        (lambda r: r["layer_kinds"]["mamba2"]["aliases"].append("conv"), "names both"),
        (lambda r: r["layer_kinds"]["mamba2"]["aliases"].append("x"), None),  # control: a new alias is fine
        (lambda r: r["layer_kinds"]["mamba2"]["operations"].append("teleport"), "unregistered operations"),
        (lambda r: r["layer_kinds"]["mamba2"].pop("memory"), r"is missing \['memory'\]"),
        (lambda r: r["layer_kinds"]["mamba2"].update(colour="red"), "unexpected fields"),
        (lambda r: r["layer_kinds"]["mamba2"].update(role="other"), "has role"),
        (lambda r: r["layer_kinds"]["mamba2"].update(aliases="conv2"), "must be a list of names"),
        (lambda r: r["layer_kinds"]["mamba2"].update(config=["a", "a"]), "repeats a name"),
        (lambda r: r["layer_kinds"]["mamba2"].update(operations=[]), "must not be empty"),
        (lambda r: r["layer_kinds"]["mamba2"].update(memory=7), "must be null or a name"),
        (lambda r: r["layer_kinds"]["mamba2"].update(diagram=["svg:mamba"]), "malformed diagram"),
        (lambda r: r["layer_kinds"]["mlp"].update(operations=["feed_forward"]), None),  # all supported, capable
        (lambda r: r["layer_kinds"]["moe"].update(operations=["routed_experts"]), "no \\['diagram'\\] capability"),
        (lambda r: r["layer_kinds"].update(Bad={**r["layer_kinds"]["mlp"], "aliases": []}), "lower-case name"),
        (lambda r: r["model_type_aliases"].update(qwen4_exp="qwen5"), "must not chain"),
        (lambda r: r["model_type_aliases"].update(qwen9="qwen9"), "to itself"),
        (lambda r: r["model_type_aliases"].update(qwen9=None), "must map model type names"),
        (lambda r: r["operations"]["mla"].update(stray=None), "unexpected fields"),
        (lambda r: r["operations"]["mla"].update(supported="yes"), "true or false"),
        (lambda r: r["operations"]["output_gate"].pop("note"), "must say why"),
        (lambda r: r["operations"].update(teleport={"supported": True}), "belong to no layer kind"),
        (lambda r: r["serialized_defaults"]["top_k"].update(kind="vibes"), "has kind"),
        (lambda r: r["serialized_defaults"]["top_k"].pop("default"), "is missing"),
        (lambda r: r["serialized_defaults"]["top_k"].update(default=[50]), "scalar default"),
        (lambda r: r["features"]["attention:MLA"].update(facts="kv_lora_rank"), "must be a list of names"),
        (lambda r: r["features"]["attention:MLA"].update(weight=1), "unexpected fields"),
        (_pop_feature_concept, "must define concept"),
        (lambda r: r["text_variants"].append("qwen4_exp"), "ending in _text"),
        (lambda r: r["text_variants"].append("qwen4_moe_text"), "ending in _text"),  # an alias, not canonical
        (lambda r: r.update(version=2), "unsupported version"),
        (lambda r: r.update(version="1"), "unsupported version"),
        (lambda r: r.update(extras={}), "unexpected fields \\['extras'\\]"),
        (lambda r: r.pop("features"), "is missing \\['features'\\]"),
        (lambda r: r.update(operations={}), "non-empty mapping"),
    ],
)
def test_malformed_registries_are_refused(tmp_path, mutate, message):
    data = yaml.safe_load(mechanisms.REGISTRY.read_text())
    mutate(data)
    path = tmp_path / "mechanisms.yaml"
    path.write_text(yaml.safe_dump(data))
    if message is None:
        assert mechanisms.registry.__wrapped__(path)
        return
    with pytest.raises(ValueError, match=message):
        mechanisms.registry.__wrapped__(path)


def test_duplicate_keys_are_refused_at_the_top_level(tmp_path):
    path = tmp_path / "mechanisms.yaml"
    path.write_text(mechanisms.REGISTRY.read_text() + "\nmodel_type_aliases: {}\n")
    with pytest.raises(ValueError, match="duplicate key"):
        mechanisms.registry.__wrapped__(path)


@pytest.mark.parametrize(
    "old,new",
    [
        ("  qwen4_moe: qwen4_exp\n", "  qwen4_moe: qwen4_exp\n  qwen4_moe: qwen3_moe\n"),  # inside a mapping
        ("    role: mixer\n", "    role: mixer\n    role: block\n"),  # inside a layer kind
        ("  mla: {supported: true}", "  mla: {supported: true, supported: false}"),  # inside a flow mapping
    ],
)
def test_duplicate_keys_are_refused_at_every_depth(tmp_path, old, new):
    text = mechanisms.REGISTRY.read_text()
    assert old in text
    path = tmp_path / "mechanisms.yaml"
    path.write_text(text.replace(old, new, 1))
    with pytest.raises(ValueError, match="duplicate key"):
        mechanisms.registry.__wrapped__(path)


def test_the_shipped_registry_has_no_duplicate_keys():
    assert mechanisms.registry.__wrapped__(mechanisms.REGISTRY) == yaml.safe_load(mechanisms.REGISTRY.read_text())


def test_both_qwen4_aliases_keep_their_holds():
    for reported, canonical in (("qwen4_moe", "qwen4_exp"), ("qwen4_moe_text", "qwen4_exp_text")):
        assert mechanisms.model_type(reported) == canonical
        assert publication.held({"model_type": reported}) is not None, reported
        assert publication.plain_hold({"model_type": reported}) == publication.plain_hold({"model_type": "qwen4_exp"})
        assert publication.held({"model_type": canonical}) is not None, canonical
    for variant in mechanisms.registry()["text_variants"]:  # every text-only variant inherits its family's hold
        assert publication.held({"model_type": variant}) == publication.held(
            {"model_type": variant.removesuffix("_text")}).replace(variant.removesuffix("_text"), variant, 1)  # fmt: skip
    for released in ("qwen3_5_moe_text", "gemma3_text", "qwen3", "llama"):  # released types stay unheld
        assert publication.held({"model_type": released}) is None, released


def test_aliases_resolve_to_one_kind():
    assert mechanisms.canonical("conv") == "short_conv" and mechanisms.canonical("indexed_attention") == "indexed_mla"
    assert mechanisms.canonical("deepseek_sparse_attention") == "indexed_mla"
    assert mechanisms.canonical("full_attention") == "full_attention" and mechanisms.canonical("nonsense") is None


# ---------------------------------------------------------------- capabilities against the code that implements them


def values_for(kind):
    return dict(
        layer_type_counts={kind: 2}, num_layers=2, hidden_size=64, num_attention_heads=4, num_kv_heads=2, head_dim=16,
        sliding_window=8, mla_kv_lora_rank=32, mla_qk_rope_head_dim=8, v_head_dim=16, dsa_index_head_dim=16,
        linear_attn_num_heads=4, linear_attn_head_dim=16, linear_attn_conv_kernel=4, short_conv_kernel=3,
        mamba_num_heads=4, mamba_head_dim=16, mamba_state_size=8, mamba_groups=1, mamba_conv_kernel=4,
        mamba_conv_channels=96, context_length=128,
    )  # fmt: skip


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_memory_capability_matches_the_cache_calculator(kind):
    rows = calc.cache_model(values_for(kind))["breakdown"]
    has_rule = all(r["grows_per_token_bytes"] is not None for r in rows)
    assert has_rule == (KINDS[kind]["memory"] is not None), kind


def test_diagram_capabilities_exist_in_the_renderer():
    library = yaml.load((ROOT / "reader/catalog/mechanisms.yaml").read_text(), Loader=_Permissive)["mechanisms"]
    hybrid_blocks = set(yaml.load((ROOT / "reader/catalog/hybrid-blocks.yaml").read_text(), Loader=_Permissive))
    import catalog

    base = yaml.load(catalog.CATALOG.read_bytes(), Loader=catalog.CatalogLoader)["models"]
    drawn = {k for m in base for g in m["architecture"]["schedule"] for k in g["pattern"]}
    for kind, entry in KINDS.items():
        for cap in entry["diagram"]:
            source, _, name = cap.partition(":")
            if source == "graph":
                assert name in library, (kind, cap)
            elif source == "hybrid":
                assert name in hybrid_blocks | {"delta_recurrence"}, (kind, cap)
            else:
                assert cap == "specialised" and kind in drawn, (kind, cap)


class _Permissive(yaml.SafeLoader):
    pass


_Permissive.add_multi_constructor("", lambda loader, suffix, node: None)


def test_candidate_v1_capabilities_match_the_importer():
    import replay_adapters

    import candidate_import

    f = dict(
        hidden_size=64, num_attention_heads=4, num_kv_heads=2, head_dim=16, attention_type="GQA", sliding_window=8,
        mla_kv_lora_rank=32, mla_qk_rope_head_dim=8, v_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=16, linear_value_head_dim=16, linear_attn_conv_kernel=4, linear_attn_num_heads=4,
        linear_attn_head_dim=16,
    )  # fmt: skip
    for kind, entry in KINDS.items():
        assert set(entry["candidate_v1"]) <= candidate_import.MECHANISMS, kind
        if entry["candidate_v1"]:
            assert replay_adapters.mixer(kind, f, {})["mechanism"] in entry["candidate_v1"], kind


def test_operation_support_is_consistent_with_capabilities():
    ops = mechanisms.registry()["operations"]
    used = {op for e in KINDS.values() for op in e["operations"]}
    assert used == set(ops)  # no orphan operations
    for kind, entry in KINDS.items():
        if all(ops[o]["supported"] for o in entry["operations"]):
            assert not mechanisms.capabilities(kind)["missing"], kind
        if mechanisms.capabilities(kind)["missing"]:
            assert any(not ops[o]["supported"] for o in entry["operations"]), kind


def test_every_released_layer_kind_is_registered():
    import benchmark_7a

    try:
        models = benchmark_7a.read_models(ROOT / "site")
    except (FileNotFoundError, ValueError):
        pytest.skip("no reviewed release in site/")
    kinds = {k for m in models.values() for k in m["layers"]}
    assert all(mechanisms.canonical(k) for k in kinds), kinds - set(KINDS)


# ---------------------------------------------------------------- DeepSeek-V3.2, the continuous acceptance case


def test_deepseek_v32_indexed_mla_is_supported_after_6d5():
    """6D.2 reduced DeepSeek-V3.2 to three missing operations; 6D.5 implemented them (drawn, cached, counted)."""
    facts = {"mla_kv_lora_rank": 512, "dsa_index_topk": 2048, "dsa_index_num_heads": 64, "dsa_index_head_dim": 128}
    view = mechanisms.assess(["indexed_mla"], facts)
    assert view["missing_operations"] == {} and view["missing_capabilities"] == {} and view["unregistered"] == []
    assert (view["capability"], view["evidence"]) == ("supported", "unchecked")  # facts present, one source each
    ops = mechanisms.registry()["operations"]
    assert all(ops[o]["supported"] for o in ("lightning_indexer", "topk_select", "sparse_attend"))
    # Neighbouring designs stay unsupported: their other operations are not implemented.
    assert set(mechanisms.assess(["gated_dsa_mla"])["missing_operations"]) == {"output_gate"}
    assert set(mechanisms.assess(["compressed_attention"])["missing_operations"]) == {"kv_compressor"}
    assert set(mechanisms.assess(["indexed_mla_shared_index"])["missing_operations"]) == {"reused_topk_selection"}
    assert mechanisms.assess(["full_attention_mla"])["missing_operations"] == {}


MLA = {"num_attention_heads": 128, "mla_kv_lora_rank": 512, "mla_qk_rope_head_dim": 64}


@pytest.mark.parametrize("facts,checks,evidence", [
    ({}, {}, "incomplete"),  # Codex's reproduction: supported MLA with no config facts
    (dict(MLA, num_attention_heads=None), {}, "incomplete"),
    (MLA, {}, "unchecked"),
    (MLA, dict.fromkeys(MLA, "single source"), "unchecked"),
    (MLA, dict(dict.fromkeys(MLA, "verified"), mla_kv_lora_rank="single source"), "unchecked"),
    (MLA, dict.fromkeys(MLA, "verified"), "verified"),
    (MLA, dict(dict.fromkeys(MLA, "verified"), mla_kv_lora_rank="conflict"), "conflicting"),
    ({}, {"mla_kv_lora_rank": "conflict"}, "conflicting"),  # conflict outranks missing
])  # fmt: skip
def test_capability_and_evidence_are_reported_separately(facts, checks, evidence):
    view = mechanisms.assess(["full_attention_mla"], facts, checks)
    assert view["capability"] == "supported" and view["evidence"] == evidence
    assert view["layer_kinds"]["full_attention_mla"]["evidence"] == evidence


def _record(facts, checks, kinds=("full_attention_mla",)):
    facts = dict(facts, layer_types=list(kinds))
    return {
        "facts": {k: {"value": v, "evidence": "config:x"} for k, v in facts.items()},
        "checks": [{"field": f, "status": s, "published": True} for f, s in checks.items()],
    }


@pytest.mark.parametrize("facts,checks,status", [
    ({}, {}, "evidence_incomplete"),
    (MLA, {}, "unchecked"),
    (MLA, dict.fromkeys(MLA, "verified"), "verified"),
    (MLA, dict(dict.fromkeys(MLA, "verified"), num_attention_heads="conflict"), "conflicting"),
])  # fmt: skip
def test_the_registry_stage_never_claims_success_without_evidence(facts, checks, status):
    import onboard

    record = _record(facts, checks)
    analysis = {"layer_kinds": ["full_attention_mla"], "verified_fields": [], "unchecked_claims": []}
    st = onboard.registry_stage(record, analysis)
    assert st["status"] == status and st["capability"] == "supported"
    assert st["status"] != "passed", "the registry stage has no bare pass: it says what was established"
    if status in ("evidence_incomplete", "conflicting"):
        assert st["error"] and ("missing evidence" in st["error"] or "conflicting evidence" in st["error"])
    else:
        assert st["error"] is None


def test_an_unsupported_mechanism_still_reports_its_evidence():
    import onboard

    record = _record({}, {}, kinds=("compressed_attention",))
    st = onboard.registry_stage(
        record, {"layer_kinds": ["compressed_attention"], "verified_fields": [], "unchecked_claims": []}
    )
    assert (st["status"], st["capability"], st["evidence"]) == ("unsupported", "unsupported", "incomplete")
    assert (
        "missing operation kv_compressor" in st["error"] and "missing evidence for num_attention_heads" in st["error"]
    )


def test_no_layer_kinds_is_never_a_success():
    import onboard

    st = onboard.registry_stage(
        _record({}, {}, kinds=()), {"layer_kinds": [], "verified_fields": [], "unchecked_claims": []}
    )
    assert st["status"] == "unsupported" and "no layer kinds reported" in st["error"]


def test_the_trace_reports_the_registry_view():
    import onboard

    report, _ = onboard.trace("deepseek-ai/DeepSeek-V3.2", "a7e62ac04ecb2c0a54d736dc46601c5606cf10a6")
    reg = report["stages"]["registry"]
    assert (reg["capability"], reg["evidence"]) == ("supported", "unchecked")
    assert reg["layer_kinds"]["indexed_mla"]["config_evidence"] == dict.fromkeys(
        ["mla_kv_lora_rank", "dsa_index_topk", "dsa_index_num_heads", "dsa_index_head_dim"], "unchecked")  # fmt: skip
    assert reg["status"] == "unchecked" and report["missing_operations"] == {}
    assert (
        "dsa_index_key_width" in reg["retained_verified_facts"] and "dsa_index_topk" in reg["retained_unchecked_facts"]
    )
    assert not any(b.startswith("registry:") for b in report["blockers"])
    assert report["stages"]["analysis"]["unconsumed_structural_keys"] == ["ep_size", "moe_layer_freq"]


def test_unregistered_layer_kinds_are_named():
    view = mechanisms.assess(["looped_mixer", "full_attention"])
    assert view["unregistered"] == ["looped_mixer"]


# ---------------------------------------------------------------- the documented discovery defects


def fingerprint(config):
    ext = selection.extract_config(config, "config.json")
    return selection.fingerprint(ext["values"], ext["evidence"])["tokens"]


BASE = dict(model_type="deepseek_v3", num_hidden_layers=2, hidden_size=64, num_attention_heads=4,
            num_key_value_heads=4, vocab_size=100, kv_lora_rank=16, qk_rope_head_dim=8, qk_nope_head_dim=8,
            v_head_dim=8, intermediate_size=128, max_position_embeddings=4096, rope_theta=10000.0)  # fmt: skip


def test_yarn_is_recognised_in_the_legacy_rope_scaling_form():
    legacy = dict(BASE, rope_scaling={"type": "yarn", "factor": 40, "original_max_position_embeddings": 4096})
    modern = dict(BASE, rope_scaling={"rope_type": "yarn", "factor": 40, "original_max_position_embeddings": 4096})
    for config in (legacy, modern):
        tokens = fingerprint(config)
        assert "position:rope-yarn" in tokens and "position:rope-default" not in tokens
    assert "position:rope-default" in fingerprint(BASE)


def test_a_vision_tower_is_recognised_from_any_vision_fact():
    values = {"vision_encoder_layers": None, "vision_hidden_size": 1152, "vision_patch_size": 16}
    assert "modality:vision-encoder" in selection.fingerprint(values)["tokens"]
    assert "modality:vision-encoder" not in selection.fingerprint({"vision_encoder_layers": None})["tokens"]


def fp(tokens, **dims):
    keys = ("num_layers", "hidden_size", "num_attention_heads", "num_kv_heads", "head_dim", "moe_num_experts",
            "moe_active_experts", "sliding_window", "vocab_size", "context_length")  # fmt: skip
    return {"tokens": dict.fromkeys(tokens, "x"), "dims": {k: dims.get(k) for k in keys}, "schedule": []}


def item(f):
    return {"fingerprint": f, "status": ["displayed"], "family": "x"}


def test_nearest_weighs_dimensions_not_only_tokens():
    # Kimi-K2.5 against Kimi-K2 (same dimensions, no vision token) and Mistral-Large-3 (same tokens, other sizes).
    tokens = ["attention:MLA", "ffn:moe", "ffn:moe-shared-experts", "ffn:dense-prefix", "modality:vision-encoder"]
    k25 = fp(tokens, num_layers=61, hidden_size=7168, num_attention_heads=64, num_kv_heads=64, head_dim=192,
             moe_num_experts=384, moe_active_experts=8, vocab_size=163840, context_length=262144)  # fmt: skip
    k2 = fp(tokens[:-1], num_layers=61, hidden_size=7168, num_attention_heads=64, num_kv_heads=64, head_dim=192,
            moe_num_experts=384, moe_active_experts=8, vocab_size=163840, context_length=131072)  # fmt: skip
    ml3 = fp(tokens, num_layers=61, hidden_size=7168, num_attention_heads=128, num_kv_heads=128, head_dim=192,
             moe_num_experts=128, moe_active_experts=4, vocab_size=131072, context_length=294912)  # fmt: skip
    near = selection.nearest(k25, {"moonshotai/Kimi-K2-Instruct": item(k2), "mistralai/Mistral-Large-3": item(ml3)})
    assert near["id"] == "moonshotai/Kimi-K2-Instruct" and near["dimension_agreement"] == round(8 / 9, 3)


def test_nearest_never_matches_the_candidate_itself():
    f = fp(["attention:MLA"], hidden_size=1)
    catalog = {"mistralai/Mistral-Large-4": item(f), "mistralai/Other": item(fp(["attention:GQA"], hidden_size=1))}
    assert selection.nearest(f, catalog, exclude="mistralai/mistral-large-4")["id"] == "mistralai/Other"


def test_assess_excludes_the_candidate_from_its_own_nearest(monkeypatch):
    seen = {}

    def spy(f, catalog, exclude=None):
        seen["exclude"] = exclude
        raise RuntimeError("stop after nearest")

    monkeypatch.setattr(selection, "nearest", spy)
    candidate = {
        "id": "org/Model-1B",
        "info": {"files": []},
        "extraction": selection.extract_config(BASE, "config.json"),
    }
    policy = selection.load_policy(ROOT / "config/selection.yaml")
    from archwatch import watcher

    with pytest.raises(RuntimeError, match="stop after nearest"):
        selection.assess(candidate, {}, {}, policy, watcher.load_policy(ROOT / "config/watcher.yaml"))
    assert seen["exclude"] == "org/Model-1B"


def test_qwen4_keeps_its_hold_and_layer_rules_through_the_alias():
    assert publication.held({"model_type": "qwen4_moe"}).startswith("model_type qwen4_moe: Qwen sparse attention")
    assert publication.plain_hold({"model_type": "qwen4_moe"}) == publication.plain_hold({"model_type": "qwen4_exp"})
    assert publication.held({"model_type": "qwen3_moe"}) is None
    text = dict(model_type="qwen4_moe_text", num_hidden_layers=4, hidden_size=64, num_attention_heads=4,
                num_key_value_heads=2, vocab_size=100, layer_types=["linear_attention"] * 3 + ["full_attention"])  # fmt: skip
    kinds, _, _ = extract._layer_types(text, "", 4)
    assert kinds == ["gated_delta_net"] * 3 + ["qwen_sparse_attention"]


def test_serialized_defaults_are_not_structure():
    plain = dict(BASE)
    noisy = dict(BASE, do_sample=False, num_beams=1, max_length=20, top_k=50, chunk_size_feed_forward=0,
                 add_cross_attention=False, cross_attention_hidden_size=None, is_decoder=False)  # fmt: skip
    assert selection.config_identity(plain) == selection.config_identity(noisy)
    assert selection.config_identity(dict(BASE, text_config={"hidden_size": 8})) == selection.config_identity(
        dict(BASE, text_config={"hidden_size": 8, "do_sample": False, "top_k": 50}))  # fmt: skip
    assert selection.config_identity(plain) != selection.config_identity(dict(BASE, moe_layer_freq=2))
    config = dict(BASE, do_sample=False, top_k=8, router={"top_k": 50}, text_config={"num_beams": 1})
    classify = lambda k: mechanisms.classify_config_key(k, selection.structural_noise, config)  # noqa: E731
    assert (classify("do_sample"), classify("initializer_range"), classify("moe_layer_freq")) == (
        "default", "noise", "structural")  # fmt: skip
    assert classify("text_config.num_beams") == "default"
    assert classify("top_k") == "structural", "a non-default value is never assumed harmless"
    assert classify("router.top_k") == "structural", "a router's top_k is not a generation default"
    assert mechanisms.classify_config_key("do_sample", selection.structural_noise) == "structural", "value unknown"


# Codex's reproductions: each pair is a real architectural difference that identity must keep.
DIFFERENT = [
    (dict(BASE, router={"top_k": 2}), dict(BASE, router={"top_k": 8})),
    (dict(BASE, add_cross_attention=False), dict(BASE, add_cross_attention=True, cross_attention_hidden_size=2048)),
    (dict(BASE), dict(BASE, add_cross_attention=True)),
    (dict(BASE), dict(BASE, is_decoder=True)),
    (dict(BASE), dict(BASE, chunk_size_feed_forward=64)),
    (dict(BASE, top_k=50), dict(BASE, top_k=8)),
    (dict(BASE, add_cross_attention=False), dict(BASE, add_cross_attention=0)),  # 0 is not the serialized False
    (dict(BASE, attention={"num_beams": 1}), dict(BASE, attention={"num_beams": 4})),
    (dict(BASE, text_config={"top_k": 50}), dict(BASE, text_config={"top_k": 8})),
]


@pytest.mark.parametrize("a,b", DIFFERENT)
def test_architecture_changes_change_config_identity(a, b):
    assert selection.config_identity(a) != selection.config_identity(b)


def test_nested_settings_named_like_defaults_are_kept():
    stripped = mechanisms.strip_serialized_defaults(
        {"do_sample": False, "router": {"top_k": 50, "do_sample": False}, "text_config": {"do_sample": False}}
    )
    assert stripped == {"router": {"top_k": 50, "do_sample": False}, "text_config": {}}


def _toy(repo, sha, **extra):
    from test_selection import cand

    return cand(repo, ["full_attention"] * 2, sha=sha, **extra)


@pytest.mark.parametrize("before,after", [
    ({"router": {"top_k": 2}}, {"router": {"top_k": 8}}),
    ({"add_cross_attention": False}, {"add_cross_attention": True, "cross_attention_hidden_size": 2048}),
])  # fmt: skip
def test_discovery_sees_the_new_revision_as_a_changed_architecture(before, after):
    from test_selection import assess, entry

    old = assess(_toy("lab/Toy-1B", "a" * 40, **before))
    catalog = {"lab/Toy-1B": dict(entry("lab/Toy-1B", old["fingerprint"], revision="a" * 40),
                                  identity=old["identity"])}  # fmt: skip
    same = assess(_toy("lab/Toy-1B", "b" * 40, **before), catalog)
    changed = assess(_toy("lab/Toy-1B", "b" * 40, **after), catalog)
    assert "catalogued repository: new revision with an unchanged architecture" in same["flags"]
    assert "catalogued repository: new revision with an unchanged architecture" not in changed["flags"]
    assert "evolution" in changed["reasons"]
    assert selection.redundancy([old, changed], {}) == {}, "distinct architectures are never de-duplicated"
    harmless = assess(_toy("lab/Toy-1B", "b" * 40, do_sample=False, num_beams=1, **before), catalog)
    assert "catalogued repository: new revision with an unchanged architecture" in harmless["flags"]


def test_a_registry_alias_never_hides_a_hold(tmp_path):
    holds = yaml.safe_load(publication.HOLDS_FILE.read_text())["holds"]["model_types"]
    for reported, canonical in mechanisms.registry()["model_type_aliases"].items():
        if canonical in holds:
            assert publication.held({"model_type": reported}), reported
    assert json.dumps(copy.deepcopy(holds))  # holds are data, unchanged by the registry


def test_snapshot_labels_do_not_enable_new_compositions():
    for kind in KINDS.values():
        for label in kind["aliases"]:
            if "__" in label or "+" in label:
                report = mechanisms.assess([label])
                assert report["capability"] == "unsupported"
                assert "reviewed_graph" in report["missing_capabilities"][label]
