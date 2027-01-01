"""Phase 6D.4: admission of unseen checkpoints by registered mechanisms, on synthetic fixtures and approved models.

Every synthetic checkpoint (tests/synthetic_models.py) runs the real pinning format, evidence collector, ledger,
trace, composition gates, family compiler, specification generator and candidate-v1 importer. Only the network is
replaced, by a fake that serves the synthetic files.
"""

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "reader"), str(ROOT / "tests")]

import claim_sources as ce  # noqa: E402
import compose  # noqa: E402
import onboard  # noqa: E402
import reader_candidate as rc  # noqa: E402
import synthetic_models as sm  # noqa: E402

import admission  # noqa: E402
import candidate_import  # noqa: E402
import graph_evidence  # noqa: E402

DOWNLOADS = rc.DOWNLOADS  # the project cache, for integration checks on approved models
from archwatch import mechanisms  # noqa: E402

V32 = ("deepseek-ai/DeepSeek-V3.2", "a7e62ac04ecb2c0a54d736dc46601c5606cf10a6")
V3 = ("deepseek-ai/DeepSeek-V3", "e815299b0bcbac849fa540c768ef21845365c9eb")
QWEN_06 = ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd")


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    """A synthetic candidate root and download cache; folder lookups (importer round trips) see it too."""
    import gemini_trials

    mp = pytest.MonkeyPatch()
    mp.delenv("GEMINI_API_KEY", raising=False)
    mp.setattr(gemini_trials, "HTTPSConnection", lambda *a, **k: pytest.fail("known composition invoked provider"))
    root = tmp_path_factory.mktemp("synthetic")
    mp.setattr(rc, "DOWNLOADS", root / "cache")
    mp.setattr(onboard, "FIXTURE_ROOTS", (root / "candidates", *onboard.FIXTURE_ROOTS))
    yield root / "candidates"
    mp.undo()


@pytest.fixture(scope="module")
def positives(lab):
    built = {
        "plain": sm.build(lab, "toy-gqa"),  # unseen ID, unseen model type, harmless defaults
        "qk": sm.build(lab, "toy-qk", model_type="toy_qk", qk_norm=True),
        "defaults": sm.build(
            lab,
            "toy-defaults",
            model_type="toy_defaults",
            config={
                "do_sample": False,
                "num_beams": 1,
                "top_k": 50,
                "pretraining_tp": 1,
                "use_sliding_window": False,
                "max_window_layers": 3,
            },
        ),  # fmt: skip
        "no_flags": sm.build(
            lab,
            "toy-noflags",
            model_type="toy_noflags",
            drop=("attention_bias", "mlp_bias"),
            modeling_text=sm.modeling().replace("bias=config.attention_bias", "bias=False"),
        ),  # fmt: skip
    }
    return {k: (s, compose.compose(s.mid, s.rev, folder=s.folder)) for k, s in built.items()}


def refused(lab, name, **kw):
    s = sm.build(lab, name, **kw)
    return s, compose.compose(s.mid, s.rev, folder=s.folder)


# ---------------------------------------------------------------- positive cases


@pytest.mark.parametrize("key,composition", [("plain", "gqa_dense"), ("qk", "gqa_dense_qk_norm"),
                                             ("defaults", "gqa_dense"), ("no_flags", "gqa_dense")])  # fmt: skip
def test_unseen_checkpoints_compose_from_registered_mechanisms(positives, key, composition):
    s, r = positives[key]
    assert r["status"] == "composed", r.get("reasons")
    assert r["composition"] == composition
    entry = r["specification"]["models"][0]
    assert (entry["id"], entry["revision"]) == (s.mid, s.rev) and r["specification"]["version"] == 2
    assert r["manifest"]["adapter"] == compose.ADAPTER and r["manifest"]["review"]["status"] == "ready_for_review"
    ((_, ref),) = r["reference"].items()
    assert ref["url"].startswith(f"https://github.com/huggingface/transformers/blob/{sm.TRANSFORMERS_SHA}/")
    assert ref["applies_to"] == {"checkpoint": f"{s.mid}@{s.rev}"}
    assert "static parse" in ref["title"] and "not reviewed" in ref["title"]


def test_no_model_type_adapter_was_needed(positives):
    s, r = positives["plain"]
    assert s.config["model_type"] not in admission.FAMILIES
    _, record = onboard.trace(s.mid, s.rev, folder=s.folder)
    with pytest.raises(ValueError, match="Needs a reviewed model-family adapter"):
        admission.compile_record(record, {"models": []})
    p = admission.render_values(record)
    p["config_file"] = "config.json"
    with pytest.raises(ValueError, match="Needs a reviewed model-family adapter"):
        admission.compile_gqa(record, p, {"models": []})  # the reviewed adapter is unchanged without a composition
    assert r["status"] == "composed"


def test_every_structural_property_is_established(positives):
    _, r = positives["qk"]
    props = r["properties"]
    assert set(props) == set(mechanisms.registry()["compositions"]["gqa_dense_qk_norm"]["properties"])
    assert all(v["status"] == "established" for v in props.values())
    assert set(props["activation"]["evidence"]) == {"config", "implementation"}
    assert set(props["normalization"]["evidence"]) >= {"tensors", "implementation"}
    assert set(props["cache"]["evidence"]) == {"implementation", "derived"}
    assert (
        "2 (K and V) x 2 bytes x 2 heads x 16 x 3 layers = 384 bytes per token" in props["cache"]["evidence"]["derived"]
    )
    statics = [v["evidence"]["implementation"] for v in props.values() if "implementation" in v["evidence"]]
    assert statics and all("static parse" in text for text in statics)
    _, plain = positives["no_flags"]
    assert set(plain["properties"]["biases"]["evidence"]) == {"tensors", "implementation"}  # literal bias=False


def test_line_anchors_come_from_the_validated_forward_path(positives):
    _, r = positives["qk"]
    lines = next(iter(r["reference"].values()))["lines"]
    text = sm.modeling(qk_norm=True).splitlines()
    at = lambda anchor: text[int(lines[anchor][1:]) - 1]  # noqa: E731
    assert "self.q_proj" in at("gqa.q") and "self.q_norm" in at("gqa.q_norm")
    assert "apply_rotary_pos_emb" in at("gqa.q_rope") and "cache.update" in at("gqa.cache")
    assert "self.o_proj" in at("gqa.o") and "act_fn" in at("swiglu.act")
    assert r["implementation"]["chain"] == "ToyForCausalLM → ToyModel → ToyDecoderLayer → ToyAttention and ToyMLP"


def test_composition_is_deterministic(positives):
    s, r = positives["plain"]
    again = compose.compose(s.mid, s.rev, folder=s.folder)
    assert again["yaml"] == r["yaml"]
    assert candidate_import.canonical(again["manifest"]) == candidate_import.canonical(r["manifest"])


@pytest.mark.parametrize("key", ["plain", "qk"])
def test_the_importer_accepts_only_the_rederived_manifest(positives, key):
    _, r = positives[key]
    assert candidate_import.compile_candidate(yaml.safe_dump(r["manifest"], sort_keys=False)) == r["specification"]


def test_the_trace_reports_the_composition(positives):
    s, _ = positives["plain"]
    report, _ = onboard.trace(s.mid, s.rev, folder=s.folder)
    stage = report["stages"]["composition"]
    assert stage["status"] == "composed" and stage["composition"] == "gqa_dense" and stage["error"] is None
    assert report["stages"]["admission"]["status"] == "unsupported"  # the reviewed route still refuses it


# ---------------------------------------------------------------- negative cases: structure and configuration


def add_bias(inv):
    for name in [k for k in inv if k.endswith("self_attn.q_proj.weight")]:
        inv[name.replace(".weight", ".bias")] = {"dtype": "BF16", "shape": [inv[name]["shape"][0]]}


def full_width_norms(inv):
    for i in range(3):
        inv[f"model.layers.{i}.self_attn.q_norm.weight"] = {"dtype": "BF16", "shape": [64]}
        inv[f"model.layers.{i}.self_attn.k_norm.weight"] = {"dtype": "BF16", "shape": [32]}


def rename_post_norm(inv):
    for i in range(3):
        inv[f"model.layers.{i}.post_feedforward_layernorm.weight"] = inv.pop(f"model.layers.{i}.input_layernorm.weight")


def wrong_ffn(inv):
    for k in [k for k in inv if k.endswith("mlp.up_proj.weight")]:
        inv[k]["shape"] = [96, 64]


@pytest.mark.parametrize("name,kw,fragment", [
    ("bias", dict(config={"attention_bias": True}, mutate=add_bias), "self_attn.q_proj.bias [64] is not in composition"),
    ("norm-dims", dict(model_type="toy_qk", qk_norm=True, mutate=full_width_norms), "head_dim"),
    ("norm-place", dict(mutate=rename_post_norm), "post_feedforward_layernorm.weight [64] is not in"),
    ("tied", dict(config={"tie_word_embeddings": True}), "tied_embeddings is True"),
    ("scaling", dict(config={"embedding_multiplier": 12.0}), "configuration key embedding_multiplier is not recognised"),
    ("sliding", dict(config={"sliding_window": 128, "use_sliding_window": True}), "sliding_window is 128"),
    ("unknown-key", dict(config={"shared_layer_groups": 2}), "configuration key shared_layer_groups is not recognised"),
    ("rope-scaling", dict(config={"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}), "rope has"),
    ("mlp-bias-on", dict(config={"mlp_bias": True}), "mlp_bias is True"),
    ("wrong-ffn", dict(mutate=wrong_ffn), "up_proj"),
])  # fmt: skip
def test_structure_and_configuration_differences_are_refused(lab, name, kw, fragment):
    _, r = refused(lab, f"toy-{name}", **kw)
    assert r["status"] == "refused" and r["gate"] in ("composition", "evidence"), r
    assert fragment in "; ".join(r["reasons"]), r["reasons"]
    assert "specification" not in r and "manifest" not in r


# ---------------------------------------------------------------- negative cases: tensor evidence


def drop_layer_tensor(inv):
    del inv["model.layers.1.self_attn.k_proj.weight"]


def contradict_heads(inv):
    for k in [k for k in inv if k.endswith("self_attn.q_proj.weight")]:
        inv[k]["shape"] = [96, 64]


def drop_layer(inv):
    for k in [k for k in inv if k.startswith("model.layers.2.")]:
        del inv[k]


@pytest.mark.parametrize("name,kw", [
    ("missing-tensor", dict(mutate=drop_layer_tensor)),
    ("missing-layer", dict(mutate=drop_layer)),
    ("schedule", dict(config={"layer_types": ["full_attention", "sliding_attention", "full_attention"]})),
])  # fmt: skip
def test_missing_or_contradictory_tensor_evidence_never_composes(lab, name, kw):
    _, r = refused(lab, f"toy-{name}", **kw)
    assert r["status"] == "refused" and r["gate"] in ("evidence", "composition"), r
    assert "specification" not in r


def test_contradictory_heads_conflict_in_the_ledger(lab):
    s, r = refused(lab, "toy-heads", mutate=contradict_heads)
    assert r["status"] == "refused" and "specification" not in r
    report, _ = onboard.trace(s.mid, s.rev, folder=s.folder)
    assert report["stages"]["claims"]["status"] == "conflicting"
    assert r["gate"] == "evidence" and "conflicting" in r["reasons"][0]


# ---------------------------------------------------------------- negative cases: implementation evidence


@pytest.mark.parametrize("variant,fragment", [
    ("no_cache", "never calls cache.update"),
    ("cache_before_rope", "never calls cache.update after apply_rotary_pos_emb"),
    ("output_before_cache", "never calls self.o_proj after cache.update"),
    ("projection_in_helper", "never calls self.q_proj"),
    ("post_norm", "ToyDecoderLayer.forward never calls self.self_attn after input_layernorm"),
    ("no_residual", "makes 0 residual additions"),
    ("extra_norm", "builds modules the composition does not have: ['k_norm', 'q_norm']"),
])  # fmt: skip
def test_wrong_implementation_call_sites_are_refused(lab, variant, fragment):
    _, r = refused(lab, f"toy-impl-{variant.replace('_', '-')}", variant=variant)
    assert r["status"] == "refused" and r["gate"] == "reference", r
    assert any(fragment in x for x in r["reasons"]), r["reasons"]


def test_a_missing_implementation_is_refused(lab):
    _, r = refused(lab, "toy-no-impl", modeling_text=None)
    assert r["gate"] == "reference" and "no pinned Transformers implementation" in r["reasons"][0]


def test_call_sites_outside_the_forward_path_are_never_cited(lab):
    text = sm.modeling() + (
        "\n\nclass ToyHelper(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return cache.update(self.q_proj(x), self.o_proj(x), 0)\n"
    )
    _, r = refused(lab, "toy-decoy", modeling_text=text)
    assert r["status"] == "composed", r.get("reasons")
    first_decoy_line = len(sm.modeling().splitlines()) + 1
    assert all(int(v[1:]) < first_decoy_line for v in next(iter(r["reference"].values()))["lines"].values())


def test_the_implementation_must_resolve_one_execution_path(lab):
    text = sm.modeling() + (
        "\n\nclass ToyOtherForCausalLM(nn.Module):\n    def __init__(self, config):\n"
        "        self.model = ToyModel(config)\n        self.lm_head = nn.Linear(1, 1)\n"
    )
    _, r = refused(lab, "toy-two-heads", modeling_text=text)
    assert r["gate"] == "reference" and "2 classes build" in r["reasons"][0]


# ---------------------------------------------------------------- property evidence


def test_contradicted_or_missing_properties_are_refused(positives):
    s, _ = positives["plain"]
    report, record = onboard.trace(s.mid, s.rev, folder=s.folder)
    comp = mechanisms.registry()["compositions"]["gqa_dense"]
    _, _, _, impl = compose.implementation_gate(record, ce.load(s.mid, s.rev, s.folder), comp)
    gate = lambda cfg: compose.property_gate(record, cfg, report["ledger"], impl, comp)  # noqa: E731
    with pytest.raises(compose.Refused, match="activation is conflicting"):
        gate({**s.config, "hidden_act": "gelu"})
    with pytest.raises(compose.Refused, match="rope is missing"):
        gate({k: v for k, v in s.config.items() if k != "rope_theta"})
    with pytest.raises(compose.Refused, match="embedding_tying is conflicting"):
        gate({**s.config, "tie_word_embeddings": True})
    with pytest.raises(compose.Refused, match="biases is conflicting"):
        gate({**s.config, "attention_bias": True})
    with pytest.raises(compose.Refused, match="biases is missing"):
        gate({k: v for k, v in s.config.items() if k not in ("attention_bias", "mlp_bias")})
    assert gate(s.config)["residual"]["status"] == "established"


def test_weak_evidence_never_composes():
    ledger = {"claims": {"hidden_size": {"status": "single_source"}, "head_dim": {"status": "verified"}}}
    comp = mechanisms.registry()["compositions"]["gqa_dense"]
    with pytest.raises(compose.Refused) as refusal:
        compose.evidence_gate({"claims": {"status": "collected"}}, ledger, comp)
    assert any(r.startswith("hidden_size is single_source") for r in refusal.value.reasons)
    assert any(r.startswith("num_layers is missing") for r in refusal.value.reasons)
    with pytest.raises(compose.Refused, match="claims stage is not_collected"):
        compose.evidence_gate({"claims": {"status": "not_collected"}}, None)


def test_unsupported_operations_are_refused_with_their_names(positives):
    s, _ = positives["plain"]
    _, record = onboard.trace(s.mid, s.rev, folder=s.folder)
    stage = onboard.registry_stage(record, {"layer_kinds": ["mamba2"], "verified_fields": [], "unchecked_claims": []})
    with pytest.raises(compose.Refused) as refusal:
        compose.registry_gate({"registry": stage})
    assert refusal.value.gate == "registry" and "missing operation selective_state_space" in refusal.value.reasons[0]


def test_ambiguous_compositions_are_refused(positives, monkeypatch):
    s, _ = positives["plain"]
    _, record = onboard.trace(s.mid, s.rev, folder=s.folder)
    real = mechanisms.registry()
    twin = copy.deepcopy(real)
    twin["compositions"]["gqa_dense_twin"] = copy.deepcopy(real["compositions"]["gqa_dense"])
    monkeypatch.setattr(mechanisms, "registry", lambda *a: twin)
    with pytest.raises(compose.Refused, match="ambiguous"):
        compose.composition_gate(record, s.config)


# ---------------------------------------------------------------- manifests and checksums


def decoder(c):
    return next(x for x in c["components"] if x["role"] == "decoder")


@pytest.mark.parametrize("change,error,match", [
    (lambda c: decoder(c)["operations"][0]["dimensions"].update(hidden=65), candidate_import.EvidenceMismatch, "differs"),
    (lambda c: decoder(c)["operations"][0]["attributes"].update(rope_theta=500000.0), candidate_import.EvidenceMismatch, "differs"),
    (lambda c: c["counts"].update(total=c["counts"]["total"] + 1), ValueError, None),
    (lambda c: c["checkpoint"].update(revision="0" * 40), ValueError, None),
    (lambda c: c.update(extra=1), Exception, None),
    (lambda c: decoder(c)["operations"][0].update(mechanism="teleport"), ValueError, "Unsupported mechanism"),
    (lambda c: c["review"].update(status="held", holds=["x"]), ValueError, "not ready"),
    (lambda c: c["evidence"][0].update(sha256="0" * 64), candidate_import.EvidenceMismatch, "differs"),
    (lambda c: c.update(adapter="llama-dense-gqa-v1"), Exception, None),  # routed to the Llama pilot, which refuses
    (lambda c: c.update(adapter="made-up-v1"), ValueError, "Unsupported adapter"),
])  # fmt: skip
def test_edited_manifests_are_refused(positives, change, error, match):
    candidate = copy.deepcopy(positives["plain"][1]["manifest"])
    change(candidate)
    with pytest.raises(error, match=match):
        candidate_import.compile_candidate(yaml.safe_dump(candidate, sort_keys=False))


def test_unsafe_yaml_is_refused(positives):
    text = yaml.safe_dump(positives["plain"][1]["manifest"], sort_keys=False)
    with pytest.raises(ValueError, match="merges"):
        candidate_import.compile_candidate("base: &b {x: 1}\nother:\n  <<: *b\n" + text)
    with pytest.raises(ValueError):
        candidate_import.compile_candidate(text.replace("rope_theta: 10000.0", "rope_theta: .nan", 1))


def test_a_tampered_evidence_checksum_is_refused(lab):
    s = sm.build(lab, "toy-tamper")
    (s.folder / "README.md").write_text("changed after pinning\n")
    r = compose.compose(s.mid, s.rev, folder=s.folder)
    assert r["status"] == "refused" and "MANIFEST" in "; ".join(r["reasons"])


# ---------------------------------------------------------------- approved models and holds (integration)


def test_approved_and_held_checkpoints_keep_their_routes(monkeypatch):
    monkeypatch.setattr(rc, "DOWNLOADS", DOWNLOADS)
    released = compose.compose(*QWEN_06)
    assert released["status"] == "refused" and released["gate"] == "identity"
    assert compose.compose(*V3)["gate"] == "identity"
    held = compose.compose(*V32)
    assert held["status"] == "refused" and held["gate"] == "identity"
    with pytest.raises(compose.Refused, match="duplicate ID"):
        compose.identity_gate("qwen/QWEN3-0.6B-base")


# ---------------------------------------------------------------- the registry and production stay unchanged


@pytest.mark.parametrize("change,message", [
    (lambda c: c["gqa_dense"].update(compiler="mla"), "unknown compiler"),
    (lambda c: c["gqa_dense"].update(layer_kind="moe"), "registered mixer"),
    (lambda c: c["gqa_dense"]["mixer"].update({"x.weight": ["hidden_size / 2"]}), "only fact names"),
    (lambda c: c["gqa_dense"]["mixer"].update({"x.weight": ["rope_dim"]}), "not listed in facts"),
    (lambda c: c["gqa_dense"]["config"]["harmless"].append("mlp_bias"), "both harmless and value-constrained"),
    (lambda c: c["gqa_dense"]["anchors"].update({"gqa.q": "attention.q_norm"}), "not in the forward order"),
    (lambda c: c["gqa_dense"]["anchors"].update({"gqa.q": "q_proj"}), "not in the forward order"),
    (lambda c: c["gqa_dense"].pop("anchors"), "is missing"),
    (lambda c: c["gqa_dense"]["implementation"].pop("mlp"), "is missing"),
    (lambda c: c["gqa_dense"]["implementation"]["attention"]["builds"].update(q_proj="role:teleport"), "unknown role"),
    (lambda c: c["gqa_dense"]["implementation"]["decoder_layer"].update(residual_adds=-1), "non-negative"),
    (lambda c: c["gqa_dense"]["properties"].append("vibes"), "unknown properties"),
    (lambda c: c["gqa_dense"]["cache"].update(call="attention.o_proj.update"), "not in the forward order"),
])  # fmt: skip
def test_malformed_compositions_are_refused(tmp_path, change, message):
    data = yaml.safe_load(mechanisms.REGISTRY.read_text())
    change(data["compositions"])
    path = tmp_path / "mechanisms.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=message):
        mechanisms.registry.__wrapped__(path)


def test_composition_never_edits_production_registries(positives):
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    before = {p: sha(p) for p in sorted((ROOT / "reader/evidence").rglob("*.yaml"))}
    catalog = sha(ROOT / "reader/catalog/archwatch.yaml")
    s, _ = positives["qk"]
    compose.compose(s.mid, s.rev, folder=s.folder)
    assert {p: sha(p) for p in sorted((ROOT / "reader/evidence").rglob("*.yaml"))} == before
    assert sha(ROOT / "reader/catalog/archwatch.yaml") == catalog
    assert graph_evidence.ROOT == ROOT / "reader/evidence"


# ---------------------------------------------------------------- isolated preview (synthetic, tool-owned)


def test_isolated_preview_keeps_every_approved_model_and_colour(positives, tmp_path, monkeypatch):
    import preview_dirs

    monkeypatch.setattr(preview_dirs, "PREVIEW_ROOT", tmp_path / "previews")
    s, _ = positives["plain"]
    summary = compose.preview([(s.mid, s.rev)], "synthetic")
    out = tmp_path / "previews" / "synthetic"
    assert summary["approved_models"] == 49 and summary["models_in_preview"] == 50
    assert summary["approved_outputs_identical"] and set(summary["composed"]) == {s.mid}
    assert preview_dirs.owned(out, "synthetic") and (out / "site/index.html").exists()
    assert s.mid in (out / "site/compare.html").read_text()
    assert json.loads((out / "preview.json").read_text()) == summary
