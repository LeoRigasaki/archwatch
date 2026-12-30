"""Phase 6D.5: indexed MLA (DeepSeek sparse attention) for DeepSeek-V3.2, on its pinned evidence.

Every reference number is recomputed here from the pinned tensor headers and configuration, never copied from the
implementation. Mutations are made to copies of the real record or specification and run through the real
admission, specification, graph and semantic checks.
"""

import copy
import gzip
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "reader")]

import onboard  # noqa: E402

import admission  # noqa: E402
import catalog  # noqa: E402
import graph_evidence  # noqa: E402
import semantics  # noqa: E402
import specgen  # noqa: E402
from archwatch import calc, mechanisms, publication  # noqa: E402

V32 = ("deepseek-ai/DeepSeek-V3.2", "a7e62ac04ecb2c0a54d736dc46601c5606cf10a6")
FOLDER = ROOT / "tests/fixtures/candidates" / f"deepseek-ai__DeepSeek-V3.2@{V32[1]}"


@pytest.fixture(scope="module")
def record():
    report, rec = onboard.trace(*V32)
    assert rec is not None, report["blockers"]
    return rec


@pytest.fixture(scope="module")
def spec(record):
    return specgen.generate(record, qualification=True)


@pytest.fixture(scope="module")
def compiled(spec, tmp_path_factory):
    path = tmp_path_factory.mktemp("spec") / "deepseek-ai__DeepSeek-V3.2.yaml"
    path.write_text(specgen.dump(spec))
    data, diagrams = catalog.load_catalog(extra=[path], qualification=True)
    return path, next(m for m in data["models"] if m["id"] == V32[0]), data


def inventory():
    return json.loads(gzip.decompress((FOLDER / "tensors.json.gz").read_bytes()))


def config():
    return json.loads((FOLDER / "config.json").read_text())


# ---------------------------------------------------------------- parameter reconciliation, from the headers


def test_parameters_reconcile_independently_from_the_headers(record):
    cfg, inv = config(), {k: v for k, v in inventory().items() if not k.endswith("_scale_inv")}
    n, experts, active_k = cfg["num_hidden_layers"], cfg["n_routed_experts"], cfg["num_experts_per_tok"]
    layer = lambda k: int(m.group(1)) if (m := re.match(r"model\.layers\.(\d+)\.", k)) else None  # noqa: E731
    main = sum(math.prod(v["shape"]) for k, v in inv.items() if layer(k) is None or layer(k) < n)
    mtp = sum(math.prod(v["shape"]) for k, v in inv.items() if layer(k) is not None and layer(k) >= n)
    indexer = {}
    for k, v in inv.items():
        if ".self_attn.indexer." in k:
            indexer[layer(k)] = indexer.get(layer(k), 0) + math.prod(v["shape"])
    expert0 = sum(math.prod(v["shape"]) for k, v in inv.items() if layer(k) is not None and layer(k) < n
                  and ".mlp.experts.0." in k)  # fmt: skip
    active = main - (experts - active_k) * expert0 - math.prod(inv["model.embed_tokens.weight"]["shape"])
    assert (main, mtp, main + mtp, active) == (671_877_944_064, 13_477_385_728, 685_355_329_792, 37_477_143_296)
    assert {v for k, v in indexer.items() if k < n} == {13_959_424} and sum(1 for k in indexer if k < n) == 61
    assert sum(v for k, v in indexer.items() if k < n) == 851_524_864 and indexer[n] == 13_959_424  # MTP has one too
    p = record["published"]
    assert (p["params_total"], p["params_mtp"], p["params_active"]) == (main, mtp, active)
    # The admission layout predicts the same totals from the published dimensions alone.
    _, comp, summary, total, predicted_active = admission.mla_moe_layout(p, admission.FAMILY_RULES["deepseek_v32"])
    assert (total, comp["auxiliary"], predicted_active) == (main, mtp, active)
    assert summary == p["weight_header_summary"]


def test_the_indexer_is_the_only_difference_from_deepseek_v3(record):
    p = record["published"]
    rules = admission.FAMILY_RULES
    blocks32, comp32, *_ = admission.mla_moe_layout(p, rules["deepseek_v32"])
    plain = {k: v for k, v in p.items() if not k.startswith("dsa_")}
    blocks3, comp3, *_ = admission.mla_moe_layout(plain, rules["deepseek_v3"])
    t32, t3 = blocks32["mixers"]["indexed_mla"]["tensors"], blocks3["mixers"]["full_attention_mla"]["tensors"]
    assert set(t32) - set(t3) == {f"self_attn.indexer.{x}" for x in
                                  ("wq_b.weight", "wk.weight", "k_norm.weight", "k_norm.bias", "weights_proj.weight")}  # fmt: skip
    assert comp32["attention_or_linear_mixer"] - comp3["attention_or_linear_mixer"] == 61 * 13_959_424


# ---------------------------------------------------------------- memory


def values(**extra):
    return dict(layer_type_counts={"indexed_mla": 61}, mla_kv_lora_rank=512, mla_qk_rope_head_dim=64,
                dsa_index_head_dim=128, **extra)  # fmt: skip


def test_indexed_mla_memory_states_both_representations():
    row = calc.cache_model(values(dsa_index_key_scale_block=128))["breakdown"][0]
    assert row["grows_per_token_bytes"] == 61 * 2 * (512 + 64 + 128) == 85_888
    assert row["grows_per_token_bytes_low"] == 61 * (2 * (512 + 64) + 128 + 4) == 78_324
    assert "not persistent" in row["workspace"]
    plain = calc.cache_model(dict(layer_type_counts={"full_attention_mla": 61}, mla_kv_lora_rank=512,
                                  mla_qk_rope_head_dim=64))["breakdown"][0]  # fmt: skip
    assert plain["grows_per_token_bytes"] == 70_272 < 78_324  # never the plain MLA figure


def test_an_unknown_scale_block_is_never_guessed():
    result = calc.cache_model(values())
    row = result["breakdown"][0]
    assert row["grows_per_token_bytes_low"] == row["grows_per_token_bytes"] == 85_888
    assert any("not established" in a for a in result["assumptions"])


@pytest.mark.parametrize("block", [0, -128, 96, "128", None])
def test_invalid_scale_storage_assumptions_are_refused(record, block):
    p = dict(record["published"], dsa_index_key_scale_block=block)
    with pytest.raises(ValueError, match="scale block must divide"):
        admission.mla_cache_bytes(p, indexed=True)


def test_cache_grows_with_context_even_beyond_topk(compiled):
    _, model, _ = compiled
    runtimes = {r["representation"]: r["grow"] for r in model["cache"]["runtimes"]}
    assert runtimes == {"mla_latent_dsa_fp8": 78_324, "mla_latent_dsa_bf16": 85_888}
    assert model["cache"]["grow"] == 78_324  # the official reference representation is shown first
    for tokens in (1, 100, 2_048, 163_840):  # a context shorter than top-k caches every token all the same
        assert tokens * runtimes["mla_latent_dsa_fp8"] == tokens * (2 * 576 + 128 + 4) * 61


def test_the_spec_never_offers_plain_mla_caches(spec, record):
    cache = spec["models"][0]["graph"]["cache"]
    reps = {r["representation"] for r in cache["runtimes"]}
    assert reps == {"mla_latent_dsa_fp8", "mla_latent_dsa_bf16"} and not reps & {"mla_latent", "expanded_kv"}
    p = dict(record["published"], dsa_index_key_scale_block=128)
    assert set(semantics.cache_bytes(p)) == reps


# ---------------------------------------------------------------- specification and reader


def test_the_specification_draws_the_indexer(spec, compiled):
    entry = spec["models"][0]
    (attention,) = entry["graph"]["attention"]
    assert attention["mechanism"] == "mla" and attention["features"] == ["yarn", "lightning_indexer"]
    assert attention["tensors"] == "mixers.indexed_mla" and spec["kinds"] == {"indexed_mla": "DSA"}
    assert entry["qualification"] is True
    _, model, data = compiled
    assert data["kinds"]["indexed_mla"] == "DSA" and model["layers"] == ["indexed_mla"] * 61
    assert model["params"]["total"] == 671_877_944_064 and model["params"]["mtp"] == 13_477_385_728


def test_the_reader_cites_the_pinned_reference_for_each_indexer_step(compiled):
    path, _, _ = compiled
    _, diagrams = catalog.load_catalog(extra=[path], qualification=True)
    d = next(x for x in diagrams["models"] if x["id"] == V32[0])
    nodes = {n["n"]: n for n in d["graph"]["sections"]["attention:0"]["nodes"]}
    for label in ("Head weights", "Indexer queries", "Indexer key", "Key LayerNorm", "Index key cache",
                  "Index scores", "Top-k tokens", "Sparse attention"):  # fmt: skip
        cite = nodes[label]["cite"]
        assert cite["url"].endswith(f"{V32[1]}/inference/model.py") and cite["lines"].startswith("L"), label
    selection = nodes["Top-k tokens"]["d"]
    assert "own position" in selection and "up to 2,048" in selection and "keep them all" in selection
    assert "ReLU" in nodes["Index scores"]["d"] and "current" in nodes["Index scores"]["d"]
    sparse = nodes["Sparse attention"]["d"]
    assert "every visible position" in sparse and "stops growing" not in sparse
    cache = nodes["KV cache"]["d"]
    assert "FP8" in cache and "16 bits" in cache and "after expansion" not in cache
    assert "up to 2,048" in nodes["Top-k tokens"]["s"]
    routed = {node["id"]: node for section in d["graph"]["sections"].values() for node in section["nodes"]}
    assert routed["wsum"]["cite"]["lines"] == "L800"
    assert routed["shared_expert"]["cite"]["lines"] == "L801"
    assert "from 4 groups" in routed["topk"]["s"]


def test_approved_record_reproduces_the_reviewed_graph(record):
    assert not publication.held(record["published"])
    released = json.loads((ROOT / "reader/release.json").read_text())
    assert V32[0] in released["models"]
    pinned = json.loads((ROOT / "reader/approved/deepseek-ai__DeepSeek-V3.2.json").read_text())
    assert pinned["source_commit"] == V32[1]
    assert specgen.generate(record) == specgen.generate(pinned)


# ---------------------------------------------------------------- DSA is never downgraded to plain MLA


def edited(path, tmp_path, change):
    doc = yaml.safe_load(path.read_text())
    change(doc)
    out = tmp_path / path.name
    out.write_text(yaml.safe_dump(doc, sort_keys=False))
    return out


@pytest.mark.parametrize("change,message", [
    (lambda d: d["models"][0]["graph"]["attention"][0].update(features=["yarn"]), "layer|indexed_mla|mla"),
    (lambda d: d["models"][0]["graph"]["cache"]["runtimes"].__setitem__(0, {"representation": "mla_latent",
     "used_by": "x", "evidence": "reference"}), "mla_latent"),  # fmt: skip
    (lambda d: d["models"][0]["graph"]["cache"]["expect"].update(mla_latent_dsa_fp8=70_272), "incorrect cache"),
])  # fmt: skip
def test_an_edited_specification_cannot_draw_dsa_as_plain_mla(compiled, tmp_path, change, message):
    path, _, _ = compiled
    with pytest.raises(Exception, match=message):
        catalog.load_catalog(extra=[edited(path, tmp_path, change)], qualification=True)


def test_a_specification_without_its_layer_kind_label_does_not_build(compiled, tmp_path):
    import build

    path, _, _ = compiled
    data, diagrams = catalog.load_catalog(extra=[edited(path, tmp_path, lambda d: d.pop("kinds"))], qualification=True)
    with pytest.raises(ValueError, match="Unsupported mechanisms"):
        build.validate(data, diagrams)


def test_an_indexed_layer_always_proposes_the_indexer(record):
    _, drawing = admission.compile_record(record, catalog.load_catalog()[1], qualification=True)
    graph = specgen.propose_graph(dict(drawing["p"]), mtp_drawn=False)
    assert "lightning_indexer" in graph["attention"][0]["features"]


# ---------------------------------------------------------------- malformed and contradictory evidence


def checked(record, **changes):
    p = copy.deepcopy(record["published"])
    p.update(changes)
    admission.check_mla_moe(record, p, admission.FAMILY_RULES["deepseek_v32"])


def drop_indexer(p, name):
    p = copy.deepcopy(p)
    del p["block_shapes"]["mixers"]["indexed_mla"]["tensors"][f"self_attn.indexer.{name}"]
    return p["block_shapes"]


@pytest.mark.parametrize("changes,message", [
    (dict(dsa_index_topk=163_840), "Top-k must select fewer"),
    (dict(dsa_index_topk=0), "Indexer dimensions"),
    (dict(dsa_index_topk=-1), "Indexer dimensions"),
    (dict(dsa_index_topk=2048.0), "Indexer dimensions"),
    (dict(dsa_index_head_dim=64), "non-rotary part"),
    (dict(dsa_index_key_width=96), "Indexer key width"),
    (dict(dsa_index_num_heads=32), "tensor shapes or operations differ"),
    (dict(mla_q_lora_rank=None), "query latent is required"),
    (dict(layer_types=["full_attention_mla"] * 61), "Unsupported layer schedule"),
    (dict(layer_pattern_per_layer=["mla"] * 61), "Unsupported layer schedule"),
])  # fmt: skip
def test_invalid_or_inconsistent_indexer_values_are_refused(record, changes, message):
    with pytest.raises(ValueError, match=message):
        checked(record, **changes)


@pytest.mark.parametrize("tensor", ["wq_b.weight", "wk.weight", "k_norm.bias", "weights_proj.weight"])
def test_missing_indexer_tensors_are_refused(record, tensor):
    with pytest.raises(ValueError, match="tensor shapes or operations differ"):
        checked(record, block_shapes=drop_indexer(record["published"], tensor))


def test_indexer_fields_on_a_plain_mla_checkpoint_are_refused(record):
    p = dict(record["published"], layer_types=["full_attention_mla"] * 61, layer_pattern_per_layer=["mla"] * 61)
    with pytest.raises(ValueError, match="Indexer dimensions on a plain MLA checkpoint"):
        admission.check_mla_moe(record, p, admission.FAMILY_RULES["deepseek_v3"])


def test_missing_implementation_evidence_is_refused(record, tmp_path, monkeypatch):
    import shutil

    overlay = tmp_path / "evidence"
    shutil.copytree(graph_evidence.ROOT, overlay)
    impl = yaml.safe_load((overlay / "implementations.yaml").read_text())
    del impl["implementations"]["deepseek-v3.2-shipped@a7e62ac"]["facts"]["dsa_index_key_scale_block"]
    (overlay / "implementations.yaml").write_text(yaml.safe_dump(impl, sort_keys=False))
    monkeypatch.setattr(graph_evidence, "ROOT", overlay)
    with pytest.raises(Exception, match="dsa_index_key_scale_block"):
        specgen.generate(record, qualification=True)


def test_an_undrawn_mtp_layer_needs_its_cited_fact(compiled, tmp_path, monkeypatch):
    import shutil

    path, _, _ = compiled
    overlay = tmp_path / "evidence"
    shutil.copytree(graph_evidence.ROOT, overlay)
    impl = yaml.safe_load((overlay / "implementations.yaml").read_text())
    del impl["implementations"]["deepseek-v3.2-shipped@a7e62ac"]["facts"]["mtp_wiring"]
    (overlay / "implementations.yaml").write_text(yaml.safe_dump(impl, sort_keys=False))
    monkeypatch.setattr(graph_evidence, "ROOT", overlay)
    with pytest.raises(Exception, match="MTP drawn=False"):
        catalog.load_catalog(extra=[path], qualification=True)


def test_a_differing_cache_representation_must_be_backed_by_its_runtime(compiled, tmp_path, monkeypatch):
    import shutil

    path, _, _ = compiled
    overlay = tmp_path / "evidence"
    shutil.copytree(graph_evidence.ROOT, overlay)
    runtimes = yaml.safe_load((overlay / "runtimes.yaml").read_text())
    del runtimes["runtimes"]["transformers-deepseek_v32@312d00a"]
    (overlay / "runtimes.yaml").write_text(yaml.safe_dump(runtimes, sort_keys=False))
    monkeypatch.setattr(graph_evidence, "ROOT", overlay)
    with pytest.raises(Exception, match="runtime|mla_latent_dsa_bf16"):
        catalog.load_catalog(extra=[path], qualification=True)


# ---------------------------------------------------------------- unsupported variants stay unsupported


def test_unsupported_variants_are_not_claimed():
    ops = mechanisms.registry()["operations"]
    assert not ops["output_gate"]["supported"] and not ops["kv_compressor"]["supported"]
    assert not ops["reused_topk_selection"]["supported"]
    lib = yaml.safe_load((ROOT / "reader/catalog/mechanisms.yaml").read_text())
    assert lib["mechanisms"]["mla"]["features"]["lightning_indexer"]["variants"] == ["q_lora"]
    assert "deepseek_v32" in admission.FAMILY_RULES and "glm_moe_dsa" not in admission.FAMILY_RULES


def test_the_evidence_registries_cite_the_pinned_files():
    impl = yaml.safe_load((ROOT / "reader/evidence/implementations.yaml").read_text())["implementations"]
    entry = impl["deepseek-v3.2-shipped@a7e62ac"]
    assert entry["applies_to"] == {"checkpoint": f"{V32[0]}@{V32[1]}"} and V32[1] in entry["url"]
    index = json.loads((FOLDER / "evidence.json").read_text())
    model = next(s for s in index["sources"] if s["repo"] == V32[0] and s["path"] == "inference/model.py")
    assert model["revision"] == V32[1] and len(model["sha256"]) == 64
    scan = model["scan"]["structure"]
    assert "Indexer" in scan and {"wq_b", "wk", "k_norm", "weights_proj"} <= set(scan["Indexer"]["builds"])
    calls = [c["qualified"] for c in scan["Indexer"]["methods"]["forward"]["calls"]]
    assert calls.index("self.wq_b") < calls.index("fp8_index") and calls.index("self.k_norm") < calls.index("fp8_index")
    assert hashlib.sha256((FOLDER / "config.json").read_bytes()).hexdigest() in json.dumps(index)


# ---------------------------------------------------------------- wrong edges in the drawn indexer


def rewired(tmp_path, monkeypatch, old, new):
    """A copy of the mechanism library with one indexer edge or attribute changed, used for the next compile."""
    import graph

    text = graph.LIBRARY.read_text()
    assert text.count(old) == 1, old
    path = tmp_path / "mechanisms.yaml"
    path.write_text(text.replace(old, new))
    monkeypatch.setattr(graph.load_library, "__defaults__", (path,))


@pytest.mark.parametrize("old,new,message", [
    ('from: [{node: q_norm, label: "{q_rank}"}]\n              example: {id: head_expand',
     'from: [{input: true}]\n              example: {id: head_expand', "normalized MLA query latent"),
    ("from: [{node: index_q_rope, label: Q}, {node: index_cache, label: \"keys · {index_dim}\"}, {node: index_weights, label: weights}]",
     "from: [{node: index_q_rope, label: Q}, {node: index_weights, label: weights}, {node: index_k_rope}]", "cached keys|disconnected operations \\['index_cache'\\]"),
    ("attrs: {k: topk, mask: causal}", "attrs: {k: index_heads, mask: causal}", "keeps the top 2048"),
    ("attrs: {mask: causal_topk, selected: topk}", "attrs: {mask: causal, selected: topk}", "top-k positions"),
    ("op: layernorm\n              tensor: self_attn.indexer.k_norm.weight",
     "op: rmsnorm\n              tensor: self_attn.indexer.k_norm.weight", "LayerNorm"),
])  # fmt: skip
def test_wrong_indexer_edges_are_refused(compiled, tmp_path, monkeypatch, old, new, message):
    path, _, _ = compiled
    rewired(tmp_path, monkeypatch, old, new)
    with pytest.raises(Exception, match=message):
        catalog.load_catalog(extra=[path], qualification=True)
