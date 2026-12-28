"""Graph spec v1: YAML-described models, the mechanism library, the compiler's validation and corruption tests.

Expected values come from the pinned sources directly (tests/fixtures/real: config.json and safetensors headers),
never from the graph under test. The synthetic fixture (checks/synthetic.py) is labelled as such and only proves
that a second specification reuses the same mechanisms.
"""

import copy
import gzip
import json
import sys
from math import prod
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "checks"))
from synthetic import synthetic_doc  # noqa: E402

from build import diagram_source, render  # noqa: E402
from catalog import load_catalog  # noqa: E402
from graph import GraphError, check_flow, check_mechanism, compile_graph, load_library  # noqa: E402
from specgen import dump, generate  # noqa: E402

GLM = "zai-org/GLM-4.7-Flash"
REAL = ROOT.parent / "tests/fixtures/real/zai-org__GLM-4.7-Flash@7dd20894a642a0aa287e9827cb1a1f7f91386b67"
CONFIG = json.loads((REAL / "config.json").read_text())
HEADERS = json.loads(gzip.decompress((REAL / "tensors.json.gz").read_bytes()))


@pytest.fixture(scope="module")
def glm_doc():
    record = json.loads((ROOT / "checks/fixtures/zai-org__GLM-4.7-Flash.json").read_text())
    return generate(record)


def load(tmp_path, *docs):
    paths = []
    for i, doc in enumerate(docs):
        path = tmp_path / f"extra{i}.yaml"
        path.write_text(dump(doc))
        paths.append(path)
    return load_catalog(extra=paths)


def glm(tmp_path, doc, *more):
    data, diagrams = load(tmp_path, doc, *more)
    return next(m for m in data["models"] if m["id"] == GLM), next(d for d in diagrams["models"] if d["id"] == GLM)


def compile_entry(doc, library=None, concepts=None):
    entry = doc["models"][0]
    from catalog import stack

    p = stack(entry["architecture"])
    known = set(load_catalog()[1]["tags"]) | set(doc.get("concepts") or {}) | {"mtp"}
    return compile_graph(entry["graph"], p, concepts=concepts or known, library=library, model_id=entry["id"])


def node(drawing, section, label):
    return next(n for n in drawing["graph"]["sections"][section]["nodes"] if n["n"] == label)


# --- The candidate is built from YAML, and its values match the pinned sources ------------------------------


def test_glm_builds_from_generated_yaml_and_matches_the_pinned_sources(tmp_path, glm_doc):
    model, drawing = glm(tmp_path, glm_doc)
    c = CONFIG
    n, h, heads = c["num_hidden_layers"], c["hidden_size"], c["num_attention_heads"]
    qk, rope = c["qk_nope_head_dim"] + c["qk_rope_head_dim"], c["qk_rope_head_dim"]
    g = drawing["graph"]
    # Schedule: first_k_dense_replace dense layers, then MoE; all layers MLA.
    assert g["layers"] == [["attention:0", "ffn:0"]] * c["first_k_dense_replace"] + [["attention:0", "ffn:1"]] * (
        n - c["first_k_dense_replace"]
    )
    assert drawing["dense"] == c["first_k_dense_replace"] == 1 and n == 47
    assert g["sections"]["ffn:0"]["mechanism"] == "swiglu" and g["sections"]["ffn:1"]["mechanism"] == "moe"
    # MLA dimensions against config and headers.
    q_a, q_b, kv_a, kv_b, o = (
        HEADERS[f"model.layers.1.self_attn.{t}.weight"]["shape"]
        for t in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj")
    )
    assert node(drawing, "attention:0", "Query latent")["s"] == f"{h:,} → {c['q_lora_rank']:,}" and q_a == [
        c["q_lora_rank"],
        h,
    ]
    assert node(drawing, "attention:0", "Query heads")["s"] == f"{c['q_lora_rank']:,} → {heads} × {qk}" and q_b == [
        heads * qk,
        c["q_lora_rank"],
    ]
    assert (
        node(drawing, "attention:0", "Latent KV")["s"] == f"{h:,} → {c['kv_lora_rank']:,} + {rope}"
        and kv_a[0] == c["kv_lora_rank"] + rope
    )
    assert (
        node(drawing, "attention:0", "Expand K, V")["s"]
        == f"{c['kv_lora_rank']:,} → {heads} × ({c['qk_nope_head_dim']} + {c['v_head_dim']})"
    )
    assert kv_b == [heads * (c["qk_nope_head_dim"] + c["v_head_dim"]), c["kv_lora_rank"]] and o == [
        h,
        heads * c["v_head_dim"],
    ]
    # MoE: sigmoid routing settings and widths from config; bias tensor dtype from headers.
    assert (
        node(drawing, "ffn:1", f"Top-{c['num_experts_per_tok']}")["s"]
        == f"{c['num_experts_per_tok']} of {c['n_routed_experts']} · 1 group"
    )
    assert node(drawing, "ffn:1", f"× {c['routed_scaling_factor']}")
    assert (
        node(drawing, "ffn:1", "Experts")["s"]
        == f"{c['num_experts_per_tok']} of {c['n_routed_experts']} · SwiGLU {c['moe_intermediate_size']:,}"
    )
    assert HEADERS["model.layers.1.mlp.gate.e_score_correction_bias"]["dtype"] == "F32"
    assert node(drawing, "ffn:0", "Gate proj")["s"] == f"{h:,} → {c['intermediate_size']:,}"
    # Router examples carry the config routing settings.
    assert node(drawing, "ffn:1", "Sigmoid")["example"]["args"] == {
        "k": 4,
        "experts": 64,
        "norm": c["norm_topk_prob"],
        "scale": c["routed_scaling_factor"],
        "scoring": "sigmoid",
        "uses_bias": 1,
        "n_group": c["n_group"],
        "topk_group": c["topk_group"],
    }
    # Caches: 16-bit, per token, across the 47 main layers, from config only.
    latent, expanded = 2 * (c["kv_lora_rank"] + rope) * n, 2 * heads * (qk + c["v_head_dim"]) * n
    assert (latent, expanded) == (54_144, 962_560)
    assert [r["grow"] for r in model["cache"]["runtimes"]] == [latent, expanded] and model["cache"]["grow"] == latent
    # Parameters by counting convention 2, from headers.
    mtp = sum(prod(t["shape"]) for k, t in HEADERS.items() if k.startswith(f"model.layers.{n}."))
    stored = sum(prod(t["shape"]) for t in HEADERS.values())
    assert model["params"]["mtp"] == mtp == 1_278_094_656 and model["params"]["total"] == stored - mtp
    # Rendered through the shared renderer; the approved Reader has none of it.
    html = render(*load(tmp_path, glm_doc))
    plain = render(*load_catalog())
    assert "graphArt" in html and "Runtime cache" in html and "graphArt" not in plain and "Runtime cache" not in plain


def test_mtp_shapes_and_runtime_conventions_are_kept_apart(tmp_path, glm_doc):
    _, drawing = glm(tmp_path, glm_doc)
    out = {n["n"]: n for n in drawing["graph"]["sections"]["output"]["nodes"]}
    h, V, n = CONFIG["hidden_size"], CONFIG["vocab_size"], CONFIG["num_hidden_layers"]
    assert (
        HEADERS[f"model.layers.{n}.eh_proj.weight"]["shape"] == [h, 2 * h]
        and out["Project"]["s"] == f"{2 * h:,} → {h:,}"
    )
    assert out["Project"]["cite"]["key"] == "headers" and "qualified" not in out["Project"]
    for label in ("hnorm", "Concat"):
        assert out[label]["cite"]["key"] == "runtime" and out[label]["qualified"], label
    assert "[enorm(e), hnorm(h)]" in out["Concat"]["d"] and out["Concat"]["cite"]["lines"].endswith(
        "glm4_moe_lite_mtp.py L149–153"
    )
    assert all(
        out[x].get("optional")
        for x in ("Embed t+1", "enorm", "hnorm", "Concat", "Project", "MTP layer", "MTP head", "Verify")
    )
    main = ("Final norm", "Output projection", "Next token", "Append")
    assert not any(out[x].get("optional") for x in main) and out["Append"]["loop"]
    # The MTP hidden state is the final-norm output, never the logits; the main path is drawn alongside.
    assert [e["n"] for e in out["hnorm"]["from"]] == ["Final norm"]
    assert [e["n"] for e in out["Output projection"]["from"]] == ["Final norm"]
    assert out["Embed t+1"]["s"] == f"{V:,} × {h:,}"


# --- Library and compiler validation --------------------------------------------------------------------------


def library():
    return copy.deepcopy(load_library())


def mla_nodes(lib):
    return {n["id"]: n for n in lib["mechanisms"]["mla"]["nodes"]}


@pytest.mark.parametrize(
    ("name", "edit", "message"),
    [
        ("duplicate node", lambda m: m["nodes"].append(copy.deepcopy(m["nodes"][0])), "duplicate node identifiers"),
        (
            "invalid endpoint",
            lambda m: m["nodes"][1]["from"].__setitem__(0, {"node": "nowhere"}),
            "invalid connection endpoint",
        ),
        ("missing inputs", lambda m: m["nodes"][1].pop("from"), "missing required inputs"),
        (
            "required input count",
            lambda m: next(n for n in m["nodes"] if n["id"] == "cache")["from"].pop(),
            "needs 2 inputs",
        ),
        (
            "disconnected",
            lambda m: m["nodes"].append(
                {"id": "orphan", "label": "Orphan", "icon": "out", "at": [3, 0], "from": [{"input": True}]}
            ),
            "disconnected operations",
        ),
        ("cycle", lambda m: m["nodes"][0]["from"].append({"node": "o"}), "unintended cycle"),
        ("unknown example", lambda m: m["nodes"][0].__setitem__("example", {"id": "magic"}), "unknown example"),
        ("unsupported operation", lambda m: m["nodes"][0].__setitem__("icon", "teleport"), "unknown icon"),
        ("bad route", lambda m: m["nodes"][1]["from"][0].__setitem__("route", "sideways"), "unsupported route"),
    ],
)
def test_library_validation(name, edit, message):
    lib = library()
    edit(lib["mechanisms"]["mla"])
    with pytest.raises(GraphError, match=message):
        check_mechanism(lib, "mla", lib["mechanisms"]["mla"])


def test_loops_are_explicit_not_cycles():
    nodes = [
        {"id": "a", "at": [0, 0], "from": [{"input": True}]},
        {"id": "b", "at": [0, 1], "from": [{"node": "a"}], "loop": "next pass"},
    ]
    check_flow("loop", nodes)  # a decoding loop is declared on the node
    nodes[0]["from"].append({"node": "b"})
    with pytest.raises(GraphError, match="unintended cycle"):
        check_flow("loop", nodes)


def corrupt(doc, edit):
    doc = copy.deepcopy(doc)
    edit(doc["models"][0])
    return doc


def arch(e):
    return e["architecture"]


def mla_tensors(e):
    return e["architecture"]["block_shapes"]["mixers"]["full_attention_mla"]["tensors"]


@pytest.mark.parametrize(
    ("name", "edit", "message"),
    [
        (
            "unknown mechanism",
            lambda e: e["graph"]["ffn"][1].__setitem__("mechanism", "flash_moe"),
            "unknown mechanism",
        ),
        (
            "unsupported variant",
            lambda e: e["graph"]["attention"][0].__setitem__("variant", "grouped_query"),
            "unsupported variant",
        ),
        (
            "wrong query projection variant",
            lambda e: e["graph"]["attention"][0].__setitem__("variant", "direct_query"),
            "missing tensor self_attn.q_proj.weight",
        ),
        (
            "unsupported feature",
            lambda e: e["graph"]["attention"][0].__setitem__("features", ["sliding_window"]),
            "unsupported feature",
        ),
        (
            "grouped routing on an ungrouped model",
            lambda e: e["graph"]["ffn"][1].__setitem__("variant", "sigmoid_noaux_tc_grouped"),
            "n_group",
        ),
        (
            "softmax routing on a sigmoid model",
            lambda e: e["graph"]["ffn"][1].__setitem__("variant", "softmax_topk_norm"),
            "scoring",
        ),
        (
            "unresolved dimension",
            lambda e: e["graph"]["ffn"][0]["bind"].__setitem__("width", "missing_width"),
            "unresolved dimension reference",
        ),
        (
            "changed tensor dimension",
            lambda e: mla_tensors(e).__setitem__("self_attn.q_b_proj.weight", [5120, 640]),
            "incompatible tensor dimensions",
        ),
        (
            "reversed projection",
            lambda e: mla_tensors(e).__setitem__("self_attn.o_proj.weight", [5120, 2048]),
            "incompatible tensor dimensions",
        ),
        ("unnormalized routing", lambda e: arch(e)["moe_routing"].__setitem__("norm_topk_prob", False), "norm"),
        ("other routing method", lambda e: arch(e)["moe_routing"].__setitem__("topk_method", "greedy"), "topk_method"),
        ("grouped routing", lambda e: arch(e)["moe_routing"].__setitem__("topk_group", 2), "n_group"),
        ("no shared expert", lambda e: arch(e).__setitem__("moe_shared_experts", 0), "shared"),
        ("schedule gap", lambda e: e["graph"]["attention"][0].__setitem__("layers", [2, 47]), "layer schedule"),
        (
            "MoE before the dense layer ends",
            lambda e: (
                e["graph"]["ffn"][0].__setitem__("layers", [1, 2]),
                e["graph"]["ffn"][1].__setitem__("layers", [3, 47]),
            ),
            "tensor block covers",
        ),
        ("dense layer count", lambda e: arch(e).__setitem__("dense_layers", 2), "must start after"),
        (
            "cache expectation",
            lambda e: e["graph"]["cache"]["expect"].__setitem__("expanded_kv", 54144),
            "incorrect cache calculation",
        ),
        ("cached width", lambda e: arch(e).__setitem__("mla_cached_width_per_token", 512), "latent_out"),
        ("missing evidence", lambda e: e["graph"]["evidence"].pop("reference"), "missing required evidence"),
        (
            "unpinned evidence",
            lambda e: e["graph"]["evidence"]["config"].__setitem__(
                "url", "https://huggingface.co/x/blob/main/config.json"
            ),
            "pinned",
        ),
        (
            "synthetic evidence on a real model",
            lambda e: e["graph"]["evidence"]["config"].__setitem__("kind", "synthetic"),
            "reserved",
        ),
        ("MTP count", lambda e: arch(e).__setitem__("params_mtp", 1_278_094_655), "params"),
        ("unknown graph key", lambda e: e["graph"].__setitem__("shortcut", True), "unknown keys"),
    ],
)
def test_corrupted_candidate_specifications_are_rejected(tmp_path, glm_doc, name, edit, message):
    with pytest.raises((GraphError, ValueError), match=message):
        load(tmp_path, corrupt(glm_doc, edit))


def test_changing_the_layer_schedule_in_the_architecture_is_rejected(tmp_path, glm_doc):
    def edit(e):
        arch(e)["schedule"] = [
            {"repeat": 46, "pattern": ["full_attention_mla"]},
            {"repeat": 1, "pattern": ["full_attention"]},
        ]

    with pytest.raises(ValueError):
        load(tmp_path, corrupt(glm_doc, edit))


@pytest.mark.parametrize(
    ("name", "edit", "message"),
    [
        (
            "remove a required connection",
            lambda lib: next(n for n in lib["mechanisms"]["mla"]["nodes"] if n["id"] == "attend")["from"].pop(),
            "needs 3 inputs",
        ),
        (
            "remove the shared expert path",
            lambda lib: lib["mechanisms"]["moe"]["nodes"].__setitem__(
                slice(None), [n for n in lib["mechanisms"]["moe"]["nodes"] if n["id"] != "shared_expert"]
            ),
            "invalid connection endpoint",
        ),
        (
            "wrong cache formula",
            lambda lib: lib["mechanisms"]["mla"]["caches"]["expanded_kv"].__setitem__("per_layer", "latent_out"),
            "incorrect cache calculation",
        ),
        (
            "reversed tensor in the library",
            lambda lib: lib["mechanisms"]["swiglu"]["tensors"].__setitem__("mlp.down_proj.weight", ["width", "hidden"]),
            "incompatible tensor dimensions",
        ),
    ],
)
def test_corrupted_mechanism_definitions_are_rejected(glm_doc, name, edit, message):
    lib = library()
    edit(lib)
    with pytest.raises(GraphError, match=message):
        for mech_name, mech in lib["mechanisms"].items():
            check_mechanism(lib, mech_name, mech)
        compile_entry(glm_doc, library=lib)


def test_library_holds_no_model_facts():
    text = (ROOT / "catalog/mechanisms.yaml").read_text().split("\nmechanisms:")[1]
    for word in ("GLM", "vLLM", "SGLang", "Transformers", "glm4", "2048", "1536", "154880", "1.8"):
        assert word not in text, word


def test_examples_and_renderer_share_one_registry():
    import re

    js = (ROOT / "diagram/graph.js").read_text()
    implemented = set(re.findall(r"^ '?([a-z_.]+)'?:\(?c", js, re.M))
    assert implemented == set(load_library()["examples"])
    assert not re.search(r"glm|GLM|model_type|zai-org", js)


# --- Reusability (synthetic fixture) ---------------------------------------------------------------------


def test_a_second_specification_reuses_the_same_mechanisms(tmp_path, glm_doc):
    data, diagrams = load(tmp_path, glm_doc, synthetic_doc(glm_doc))
    syn = next(d for d in diagrams["models"] if d["id"] == "synthetic/mla-moe-test")
    real = next(d for d in diagrams["models"] if d["id"] == GLM)
    assert {k: s["mechanism"] for k, s in syn["graph"]["sections"].items()} == {
        k: s["mechanism"] for k, s in real["graph"]["sections"].items()
    }
    assert node(syn, "attention:0", "Query latent")["s"] == "1,024 → 384" and node(syn, "ffn:1", "Top-2")
    assert syn["dense"] == 2 and syn["graph"]["layers"][2] == ["attention:0", "ffn:1"]
    assert all(
        n["cite"]["title"].startswith("SYNTHETIC")
        for sec in syn["graph"]["sections"].values()
        for n in sec["nodes"]
        if "cite" in n
    )
    model = next(m for m in data["models"] if m["id"] == "synthetic/mla-moe-test")
    assert [r["grow"] for r in model["cache"]["runtimes"]] == [2 * (256 + 32) * 12, 2 * 16 * (128 + 128) * 12]
    edges = lambda d, s: {(e["n"], n["n"]) for n in d["graph"]["sections"][s]["nodes"] for e in n.get("from", [])}  # noqa: E731
    assert edges(syn, "attention:0") == edges(real, "attention:0")


def test_changing_verified_dimensions_changes_the_diagram(tmp_path, glm_doc):
    before = load(tmp_path, glm_doc, synthetic_doc(glm_doc))[1]
    after = load(tmp_path, glm_doc, synthetic_doc(glm_doc, hidden=1536, q_rank=512, experts=48))[1]
    pick = lambda d: next(m for m in d["models"] if m["id"] == "synthetic/mla-moe-test")  # noqa: E731
    assert node(pick(before), "attention:0", "Query latent")["s"] == "1,024 → 384"
    assert node(pick(after), "attention:0", "Query latent")["s"] == "1,536 → 512"
    assert (
        node(pick(after), "ffn:1", "Router")["s"] == "48 logits"
        and node(pick(before), "ffn:1", "Router")["s"] == "32 logits"
    )
    # An inconsistent change (dimension without matching tensors) is refused, not drawn.
    broken = synthetic_doc(glm_doc)
    broken["models"][0]["architecture"]["hidden_size"] = 2048
    with pytest.raises(GraphError):
        load(tmp_path, glm_doc, broken)


def test_synthetic_evidence_is_never_accepted_for_real_ids(tmp_path, glm_doc):
    doc = synthetic_doc(glm_doc)
    doc["models"][0]["id"] = "someone/real-model"
    with pytest.raises(GraphError, match="reserved"):
        load(tmp_path, glm_doc, doc)


def test_generated_yaml_round_trips(glm_doc):
    assert yaml.safe_load(dump(glm_doc)) == glm_doc


# --- Multiple block inputs, branch templates, variant-scoped features, cross-layer KV references ----------------


@pytest.mark.parametrize(
    ("mechanism", "name", "edit", "message"),
    [
        (
            "parallel_moe",
            "undeclared named input",
            lambda m: m["nodes"][6]["from"].__setitem__(0, {"input": "elsewhere"}),
            "undeclared input",
        ),
        (
            "parallel_moe",
            "unknown input source",
            lambda m: m["inputs"]["residual"].__setitem__("source", "anywhere"),
            "needs a source",
        ),
        ("per_layer_input", "input with no consumer", lambda m: m["nodes"][2]["from"].pop(), "needs 2 inputs"),
        (
            "gemma4_attention",
            "feature on a variant it does not apply to",
            lambda m: m["features"]["kv_reuse"]["variants"].append("global_k_eq_v"),
            "drops unknown tensor",
        ),
        (
            "gemma4_attention",
            "unknown sharing rule",
            lambda m: m["features"]["kv_store"].__setitem__("kv_store", "nearest"),
            "unknown sharing rule",
        ),
    ],
)
def test_new_library_structures_are_validated(mechanism, name, edit, message):
    lib = library()
    edit(lib["mechanisms"][mechanism])
    with pytest.raises(GraphError, match=message):
        check_mechanism(lib, mechanism, lib["mechanisms"][mechanism])


def test_feature_outside_its_variants_is_refused():
    from graph import resolve

    with pytest.raises(GraphError, match="does not apply to variant"):
        resolve(library(), "gemma4_attention", "global_k_eq_v", ["kv_reuse"])


def test_kv_sharing_rule_names_the_last_earlier_producer_of_each_type():
    from graph import kv_sharing

    types = ["sliding_attention"] * 4 + ["full_attention"] + ["sliding_attention"] * 4 + ["full_attention"]
    share = kv_sharing({"layer_types": types, "kv_shared_layer_count": 4})
    # 0-based: layers 6–8 (sliding) read layer 5, the last earlier sliding layer; layer 9 (global) reads layer 4.
    assert share["source"] == {6: 5, 7: 5, 8: 5, 9: 4}
    assert share["consumers"] == {5: [6, 7, 8], 4: [9]}
    assert kv_sharing({"layer_types": types, "kv_shared_layer_count": 10}) is None  # no producer: never guessed
    assert kv_sharing({"layer_types": types}) is None


def test_template_branches_must_start_with_attention_and_ffn(glm_doc):
    lib = library()
    lib["layers"][glm_doc["models"][0]["graph"]["layer"]]["branches"] = [{"slot": "ffn"}, {"slot": "attention"}]
    with pytest.raises(GraphError, match="unsupported branches"):
        compile_entry(glm_doc, library=lib)


@pytest.mark.parametrize("primary", [False, True])
@pytest.mark.parametrize("marked,review", [(False, False), (False, True), (True, False)])
def test_catalog_rechecks_publication_policy(tmp_path, primary, marked, review):
    entry = {"id": "test/held", "architecture": {"model_type": "gemma4"}}
    if marked:
        entry["qualification"] = True
    path = tmp_path / "held.yaml"
    path.write_text(yaml.safe_dump({"version": 2, "models": [entry], "concepts": {}}))
    with pytest.raises(ValueError, match="publication hold|qualification preview"):
        load_catalog(qualification=review, **({"path": path} if primary else {"extra": [path]}))


@pytest.mark.parametrize("count", [0, 2])
def test_glyph_slot_must_be_unique(tmp_path, count):
    (tmp_path / "app.js").write_text("// @include glyph-icon.js\n" * count)
    with pytest.raises(ValueError, match="exactly one"):
        diagram_source("app", tmp_path)


def test_glyph_slot_rejects_undeclared_files(tmp_path):
    (tmp_path / "draw.js").write_text("// @include unexpected.js\n")
    with pytest.raises(ValueError, match="Undeclared"):
        diagram_source("draw", tmp_path)
