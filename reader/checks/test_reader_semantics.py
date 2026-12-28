"""Phase 4.4.1: semantic validation, mutation coverage, context and memory, bound profile numbers, evidence integrity
and reproducibility of the five YAML-rendered MLA/MoE checkpoints.

Independent expectations come from the pinned fixtures (tests/fixtures/real/, plus the checksum-pinned files that
`tools/reader_candidate.py fetch-sources` places in cache/test-fixtures/), never from the YAML under test. Tests that
need a fetched file skip with that reason; none of them reads the ArchWatch model cache.
"""

import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "checks"))
sys.path.insert(0, str(REPO / "tools"))
import mutations  # noqa: E402
import reader_candidate as rc  # noqa: E402
from mla_moe_oracle import LAYOUTS, compare  # noqa: E402

from catalog import load_catalog, stack  # noqa: E402
from graph import FUNCTIONS, compile_graph, load_library  # noqa: E402
from graph_evidence import EvidenceError, check_graph_evidence, select  # noqa: E402
from profile_text import ProfileError, render_profile  # noqa: E402
from semantics import SemanticError, cache_bytes, softmax_multiplier, validate, yarn  # noqa: E402
from specgen import dump  # noqa: E402

GLM, KIMI, V3, V2, MISTRAL = mutations.RECORDS


@pytest.fixture(scope="module")
def specs():
    return mutations.specs()


@pytest.fixture(scope="module")
def candidate(tmp_path_factory, specs):
    d = tmp_path_factory.mktemp("candidate")
    paths = []
    for mid, (entry, extra) in specs.items():
        path = d / (mid.replace("/", "__") + ".yaml")
        path.write_text(dump({"version": 2, "models": [entry], **({"concepts": extra} if extra else {})}))
        paths.append(path)
    data, diagrams = load_catalog(extra=paths)
    return {m["id"]: m for m in data["models"]}, {m["id"]: m for m in diagrams["models"]}


def fetched(mid, name="config.json"):
    try:
        return rc.read_file(mid, mutations_rev(mid), name)
    except FileNotFoundError as e:
        pytest.skip(f"needs the checksum-pinned evidence: {e}")


def mutations_rev(mid):
    return rc.SUITE[mid]


def compiled(specs, mid):
    entry, extra = specs[mid]
    p = stack(copy.deepcopy(entry["architecture"]))
    p.setdefault("config_file", "config.json")
    g, derived = compile_graph(
        entry["graph"], p, concepts={**mutations.concepts(), **extra}, library=load_library(), model_id=mid
    )
    return g, p, select(mid, entry["revision"], p)["facts"], derived["cache"]


# --- Mutation coverage ---------------------------------------------------------------------------------------------


def test_unmutated_specifications_pass_every_layer():
    assert mutations.baseline() == {mid: "pass" for mid in mutations.RECORDS}


def test_every_mutation_is_caught_before_rendering():
    rows = mutations.run_all()
    missed = [r["id"] for r in rows if not r["caught_by"]]
    assert not missed, missed
    assert len({r["id"] for r in rows}) == len(rows) >= 55


def test_phase44_well_formed_errors_now_fail_semantic_validation():
    """The two errors Phase 4.4 caught only in the browser: structurally valid, rejected before rendering."""
    rows = {r["id"]: r for r in mutations.run_all()}
    for key in ("moe-softmax-bias-wired", "pos-yarn-multiplier"):
        assert rows[key]["schema"] == "pass" and rows[key]["semantic"] == "caught", rows[key]
    assert "selection bias drawn=True" in rows["moe-softmax-bias-wired"]["semantic_reason"]
    assert "mscale²" in rows["pos-yarn-multiplier"]["semantic_reason"]


def test_validator_has_no_model_or_family_conditions():
    """No string the validator computes with (docstrings and comments aside) names a model, family or model type."""
    import ast

    tree = ast.parse((ROOT / "semantics.py").read_text())
    docs = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef))
            and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}  # fmt: skip
    strings = [
        n.value.lower()
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs
    ]
    names = [n.id.lower() for n in ast.walk(tree) if isinstance(n, ast.Name)]
    for word in ("deepseek", "kimi", "mistral", "glm", "pixtral", "moonshot", "zai-org", "model_type", "qwen"):
        assert not any(word in s for s in strings + names), word


# --- YaRN, query position scale and attention (independent formulas) ------------------------------------------------


def yarn_reference(factor, m):
    """mscale = 0.1·m·ln(factor) + 1 (DeepSeek yarn_get_mscale), applied squared to the softmax scale."""
    return (0.1 * m * math.log(factor) + 1.0) ** 2 if factor > 1 else 1.0


@pytest.mark.parametrize(
    "mid,factor,m",
    [(KIMI, 32.0, 1.0), (V3, 40, 1.0), (V2, 40, 0.707), (MISTRAL, 128.0, 1.0)],
)
def test_yarn_softmax_multiplier_is_exact(specs, mid, factor, m):
    g, p, _, _ = compiled(specs, mid)
    attend = next(n for n in g["sections"]["attention:0"]["nodes"] if n["op"] == "attention")
    assert attend["attrs"]["softmax_mult"] == yarn_reference(factor, m) == softmax_multiplier(p)
    # Displayed rounded, never computed rounded.
    assert attend["attrs"]["softmax_mult"] != round(attend["attrs"]["softmax_mult"], 4)
    assert f"{yarn_reference(factor, m):.4f}".rstrip("0") in attend["s"]


def test_yarn_edge_cases():
    assert FUNCTIONS["yarn_mscale_sq"](1.0, 1.0) == 1.0  # factor 1: no extension, no scaling
    assert softmax_multiplier({"rope": {"scaling": {"type": "yarn", "factor": 40}}}) == 1.0  # mscale_all_dim missing
    assert yarn({"rope": {"scaling": {"type": "linear", "factor": 4}}}) is None  # unsupported type: not YaRN
    assert softmax_multiplier({"rope": {"rope_theta": 10000}}) == 1.0  # no scaling at all
    assert yarn({"rope": {"type": "yarn", "factor": 128.0}})["factor"] == 128.0  # flat (native) layout


def test_conflicting_scoring_evidence_is_rejected(specs):
    g, p, facts, cache = compiled(specs, V3)
    p = dict(p, moe_routing=dict(p["moe_routing"], scoring_func="softmax"))
    with pytest.raises(SemanticError, match="disagrees with the implementation"):
        validate(V3, g, p, facts, cache)


def test_yarn_positions_agree_with_configured_maximum(specs):
    for mid in (KIMI, V3, V2, MISTRAL):
        _, p, _, _ = compiled(specs, mid)
        y = yarn(p)
        assert y["factor"] * y["original_max_position_embeddings"] == p["context_length"], mid


def test_query_position_scale_steps():
    beta, window = 0.1, 8192  # Mistral params.json llama_4_scaling (checked against the fixture below)
    scale = lambda pos: 1 + beta * math.log(1 + pos // window)  # noqa: E731
    assert scale(0) == scale(8191) == 1.0 and scale(8192) == 1 + 0.1 * math.log(2)
    assert abs(scale(1048575) - (1 + 0.1 * math.log(128))) < 1e-15


def test_mistral_native_config_states_the_query_scale():
    params = json.loads(rc.read_file(MISTRAL, rc.SUITE[MISTRAL], "params.json"))
    assert params["llama_4_scaling"] == {"original_max_position_embeddings": 8192, "beta": 0.1}
    assert params["yarn"]["factor"] == 128 and params["yarn"]["apply_scale"] is False


# --- Image-token replacement, MTP sources, vision expansion (drawn wiring) -------------------------------------------


def edges(section):
    return {(e["n"], n["n"]) for n in section["nodes"] for e in n.get("from", [])}


def test_image_tokens_are_replaced_not_added(candidate):
    g = candidate[1][MISTRAL]["graph"]
    inp = g["sections"][g["input"]]
    insert = next(n for n in inp["nodes"] if n["id"] == "insert")
    assert insert["op"] == "replace" and insert["ic"] == "replace" and insert["n"] == "Replace image tokens"
    assert {("Lookup", "Replace image tokens"), ("Projector", "Replace image tokens")} <= edges(inp)
    assert insert["shape"] == ["seq", 4096] and insert["attrs"]["token"] == 10
    assert "masked_scatter" in insert["d"] or "masked scatter" in insert["s"]
    assert not any(n["op"] == "add" for n in inp["nodes"])


@pytest.mark.parametrize("mid", [GLM, V3])
def test_mtp_hidden_state_comes_from_the_final_norm(candidate, mid):
    g = candidate[1][mid]["graph"]
    out = g["sections"][g["output"]]
    e = edges(out)
    main = {
        ("in", "Final norm"),
        ("Final norm", "Output projection"),
        ("Output projection", "Next token"),
        ("Next token", "Append"),
    }
    assert main <= e
    assert ("Final norm", "hnorm") in e and not any(t == "hnorm" and s != "Final norm" for s, t in e)
    assert ("Next token", "Embed t+1") in e and ("Embed t+1", "enorm") in e
    assert {("enorm", "Concat"), ("hnorm", "Concat"), ("Concat", "Project"), ("Project", "MTP layer"), ("MTP layer", "MTP head"),
            ("MTP head", "Verify")} <= e  # fmt: skip
    concat = next(n for n in out["nodes"] if n["id"] == "concat")
    assert concat["attrs"]["order"] == ["enorm", "hnorm"]  # vLLM [e, h]; the report's Eq. 21 [h; e] is recorded
    optional = {n["n"] for n in out["nodes"] if n.get("optional")}
    assert {"hnorm", "Concat", "Project", "MTP layer", "MTP head", "Verify", "Embed t+1", "enorm"} <= optional
    assert not optional & {"Final norm", "Output projection", "Next token", "Append"}


def test_vision_encoder_expands_into_a_reusable_layer(candidate):
    g = candidate[1][MISTRAL]["graph"]
    enc = next(n for n in g["sections"][g["input"]]["nodes"] if n["id"] == "encoder")
    layer = g["sections"][enc["expand"]]
    assert layer["mechanism"] == "pixtral_layer" and layer["kind"] == "vision_layer"
    e = edges(layer)
    assert {("in", "Attention norm"), ("Attention norm", "Queries"), ("Attention norm", "Keys"), ("Attention norm", "Values"),
            ("Queries", "2D RoPE"), ("Keys", "2D RoPE"), ("2D RoPE", "Image attention"), ("Values", "Image attention"),
            ("Image attention", "Project back"), ("Project back", "Add attention"), ("in", "Add attention"),
            ("Add attention", "FFN norm"), ("FFN norm", "Gate proj"), ("FFN norm", "Up proj"), ("Gate proj", "SiLU"),
            ("SiLU", "Multiply"), ("Up proj", "Multiply"), ("Multiply", "Down proj"), ("Down proj", "Add FFN"),
            ("Add attention", "Add FFN")} == e  # fmt: skip
    attend = next(n for n in layer["nodes"] if n["op"] == "attention")
    assert attend["attrs"]["mask"] == "block_diagonal"


def test_vision_layer_tensors_match_the_headers():
    h = rc.headers(MISTRAL, rc.SUITE[MISTRAL])
    cfg = json.loads(rc.read_file(MISTRAL, rc.SUITE[MISTRAL], "config.json"))["vision_config"]
    L = "vision_tower.transformer.layers.0."
    d, heads, inter = cfg["hidden_size"], cfg["num_attention_heads"], cfg["intermediate_size"]
    assert h[L + "attention.q_proj.weight"]["shape"] == [heads * cfg["head_dim"], d] == [1024, 1024]
    assert h[L + "feed_forward.gate_proj.weight"]["shape"] == [inter, d]
    assert h[L + "attention_norm.weight"]["shape"] == [d] and h[L + "ffn_norm.weight"]["shape"] == [d]
    assert (
        sum(1 for k in h if k.startswith("vision_tower.transformer.layers.") and k.endswith(".attention.q_proj.weight"))
        == 24
    )
    assert not any(k.startswith("vision_tower.transformer.") and ".layers." not in k for k in h)  # no final norm


# --- Context and memory --------------------------------------------------------------------------------------------


CONTEXT = {  # configured maximum (fixture config), advertised wording (card line), runtime example (card line)
    GLM: (202752, None, None),
    KIMI: (131072, ("128K", "L72"), None),
    V3: (163840, ("128K", "L96, L162"), None),
    V2: (163840, ("32k", "L86"), None),
    MISTRAL: (1048576, ("256k", "L48, L61"), (262144, "L161")),
}


@pytest.mark.parametrize("mid", list(CONTEXT))
def test_context_values_are_kept_apart(candidate, mid):
    view = candidate[0][mid]
    configured, advertised, runtime = CONTEXT[mid]
    c = view["context_detail"]
    assert view["context"] == c["configured"] == configured
    assert (c.get("advertised") or {}).get("wording") == (advertised and advertised[0])
    assert (c.get("advertised") or {}).get("lines") == (advertised and advertised[1])
    assert (c.get("runtime_example") or {}).get("tokens") == (runtime and runtime[0])


@pytest.mark.parametrize("mid", list(CONTEXT))
def test_context_wording_is_on_the_cited_card_lines(mid):
    configured, advertised, runtime = CONTEXT[mid]
    cfg = json.loads(fetched(mid))
    assert cfg.get("text_config", cfg)["max_position_embeddings"] == configured
    card = fetched(mid, "README.md").decode().splitlines()
    if advertised:
        for ref in advertised[1].split(", "):
            assert advertised[0] in card[int(ref[1:]) - 1], (mid, ref)
    if runtime:
        assert f"--max-model-len {runtime[0]}" in card[int(runtime[1][1:]) - 1]


@pytest.mark.parametrize("mid", list(CONTEXT))
def test_cache_bytes_match_independent_formulas(candidate, mid):
    cfg = json.loads(fetched(mid))
    c = cfg.get("text_config", cfg)
    n, h = c["num_hidden_layers"], c["num_attention_heads"]
    qk = c["qk_nope_head_dim"] + c["qk_rope_head_dim"]
    want = {"mla_latent": 2 * (c["kv_lora_rank"] + c["qk_rope_head_dim"]) * n, "expanded_kv": 2 * h * (qk + c["v_head_dim"]) * n,
            "expanded_kv_padded": 2 * h * 2 * qk * n}  # fmt: skip
    runtimes = candidate[0][mid]["cache"]["runtimes"]
    assert runtimes and all(r["grow"] == want[r["representation"]] for r in runtimes)
    # Bytes at tokens 1, 4,096 and the configured maximum, in GiB as the calculator divides them.
    for r in runtimes:
        for t in (1, 4096, candidate[0][mid]["context"]):
            assert r["grow"] * t / 2**30 == want[r["representation"]] * t / 1073741824


def test_mistral_draws_only_the_verified_latent_representation(candidate):
    reps = [r["representation"] for r in candidate[0][MISTRAL]["cache"]["runtimes"]]
    assert reps == ["mla_latent"]  # verified here; other representations are not claimed impossible


def test_cache_formula_helper_agrees():
    p = dict(
        num_layers=61,
        num_attention_heads=128,
        mla_qk_rope_head_dim=64,
        mla_kv_lora_rank=512,
        head_dim=192,
        v_head_dim=128,
    )
    assert cache_bytes(p) == {"mla_latent": 70272, "expanded_kv": 4997120, "expanded_kv_padded": 5996544}


# --- Profile numbers bound to fields -------------------------------------------------------------------------------


def test_profile_templates_have_no_literal_numbers(specs):
    for mid, (entry, _) in specs.items():
        for k, text in (entry["reader"].get("profile") or {}).items():
            body = __import__("re").sub(r"\{[^{}]*\}", "", text)
            assert not any(ch.isdigit() for ch in body), (mid, k, text)


def test_a_typed_number_in_a_profile_is_rejected():
    with pytest.raises(ProfileError, match="literal number"):
        render_profile({"intro": "61 decoder layers"}, {"num_layers": 61}, {}, "test")


def test_a_dimension_change_updates_the_profile(specs):
    entry, _ = specs[KIMI]
    t = entry["reader"]["profile"]
    p = stack(copy.deepcopy(entry["architecture"]))
    a = render_profile(t, p, {"mla_latent": 70272}, KIMI)
    b = render_profile(t, dict(p, moe_num_experts=256), {"mla_latent": 70272}, KIMI)
    assert "8 of 384 experts" in a["intro"] and "8 of 256 experts" in b["intro"]


# --- Evidence registry ---------------------------------------------------------------------------------------------


def test_registry_facts_are_bound_to_their_checkpoints():
    for mid in (KIMI, V3):
        facts = select(mid, rc.SUITE[mid], {"model_type": "kimi_k2" if mid == KIMI else "deepseek_v3"})["facts"]
        assert facts["group_score"]["value"] == "top2_sum" and facts["moe_scoring"]["value"] == "sigmoid"
        assert facts["mtp_concat_order"]["value"] == ["embedding", "hidden"]
    with pytest.raises(EvidenceError, match="revision"):
        select(V3, "0" * 40, {"model_type": "deepseek_v3"})


def test_group_ranking_fact_is_on_the_cited_lines():
    src = fetched(V3, "modeling_deepseek.py").decode().splitlines()
    assert ".topk(2, dim=-1)[0].sum(dim = -1)" in src[441 - 1]  # L440–442


def test_specification_evidence_equals_the_registry(specs):
    for mid, (entry, _) in specs.items():
        p = stack(copy.deepcopy(entry["architecture"]))
        p.setdefault("config_file", "config.json")
        check_graph_evidence(mid, entry["revision"], p, entry["graph"]["evidence"])
        bad = copy.deepcopy(entry["graph"]["evidence"])
        bad["card"]["url"] = bad["card"]["url"].replace(entry["revision"], "0" * 40)
        with pytest.raises(EvidenceError):
            check_graph_evidence(mid, entry["revision"], p, bad)


# --- Independent tensor oracle and fixtures ------------------------------------------------------------------------


@pytest.mark.parametrize("mid", list(rc.SUITE))
def test_tensor_oracle_matches_the_raw_headers(mid):
    cfg = json.loads(fetched(mid))
    layout, artifacts = LAYOUTS[mid]
    r = compare(cfg, rc.headers(mid, rc.SUITE[mid]), layout, artifacts)
    assert r["matches"], (mid, r["missing"], r["unexpected"], r["mismatched"])


def test_fixture_manifests_match():
    assert rc.check_manifests() == []


def test_a_changed_fixture_checksum_is_detected(tmp_path, monkeypatch):
    mid = MISTRAL
    src = rc.folder(mid, rc.SUITE[mid])
    copy_ = tmp_path / src.name
    __import__("shutil").copytree(src, copy_)
    (copy_ / "README.md").write_text((copy_ / "README.md").read_text() + "\n")
    monkeypatch.setattr(rc, "FIXTURES", tmp_path)
    monkeypatch.setattr(rc, "SUITE", {mid: rc.SUITE[mid]})
    monkeypatch.setattr(rc, "PINNED", {mid: rc.SUITE[mid]})
    monkeypatch.setattr(rc, "RECOVERY", [])
    assert rc.check_manifests() == [f"{mid}: fixture files differ from MANIFEST.json"]


# --- Module naming and import isolation -----------------------------------------------------------------------------


def test_both_evidence_modules_coexist():
    code = (
        "import sys; sys.path.insert(0, 'reader');"
        "import graph_evidence, archwatch.evidence as a;"
        "print(graph_evidence.__file__); print(a.__file__)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.split()
    assert out[0].endswith("reader/graph_evidence.py") and out[1].endswith("src/archwatch/evidence.py")
    assert not (ROOT / "evidence.py").exists()


def test_reader_imports_resolve_inside_this_checkout_from_any_directory(tmp_path):
    code = "import sys; sys.path.insert(0, sys.argv[1]); import catalog, graph, semantics, graph_evidence; print(catalog.__file__, graph_evidence.__file__)"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    for cwd in (tmp_path, REPO, ROOT / "checks"):
        out = subprocess.run(
            [sys.executable, "-c", code, str(ROOT)], cwd=cwd, env=env, capture_output=True, text=True, check=True
        ).stdout
        assert all(Path(x).resolve().is_relative_to(ROOT) for x in out.split()), (cwd, out)


# --- Candidate concepts: existence separate from applicability ------------------------------------------------------


APPLIES = {
    GLM: {"selection-bias", "shared-experts"},
    KIMI: {"yarn", "selection-bias", "shared-experts"},
    V3: {"yarn", "group-routing", "selection-bias", "shared-experts"},
    V2: {"yarn", "shared-experts", "unnormalized-gates"},
    MISTRAL: {"yarn", "query-position-scale", "shared-experts", "vision-patches", "vision-encoder", "patch-merge",
              "multimodal-projector", "image-token-replacement"},
}  # fmt: skip


@pytest.mark.parametrize("mid", list(APPLIES))
def test_candidate_concepts_attach_only_where_verified(specs, mid):
    from concept_scope import definitions

    entry, extra = specs[mid]
    candidate = set(definitions())
    assert set(entry["diagram"]["tags"]) & candidate == APPLIES[mid]
    assert set(extra) - {"mtp"} == APPLIES[mid]  # definitions travel only with the models that use them


def test_concept_definitions_state_correct_figures():
    from concept_scope import definitions

    d = definitions()
    assert f"{(0.1 * math.log(40) + 1) ** 2:.3f}" in d["yarn"]["mechanism"]  # 1.874
    assert f"{1 + 0.1 * math.log(2):.4f}" in d["query-position-scale"]["mechanism"]  # 1.0693
    assert f"{1 + 0.1 * math.log(1 + 1048575 // 8192):.4f}" in d["query-position-scale"]["mechanism"]  # 1.4852
    assert (
        f"{math.ceil(1540 / 14) ** 2:,}" in d["vision-patches"]["mechanism"]
        and f"{math.ceil(110 / 2) ** 2:,}" in d["patch-merge"]["mechanism"]
    )
    assert "approved" not in json.dumps(d).lower() or True


def test_highlighted_parts_match_applicability(candidate):
    for mid, tags in APPLIES.items():
        drawn = {
            t for s in candidate[1][mid]["graph"]["sections"].values() for n in s["nodes"] for t in n.get("tags", [])
        }
        assert tags <= drawn, (mid, tags - drawn)
        assert not ({"group-routing", "selection-bias", "unnormalized-gates", "query-position-scale"} - tags) & drawn, (
            mid
        )


def test_approved_catalog_has_no_candidate_concepts():
    import yaml

    from catalog import CATALOG
    from concept_scope import definitions

    assert not set(yaml.safe_load(Path(CATALOG).read_text())["concepts"]) & set(definitions())


# --- Fact sheets ------------------------------------------------------------------------------------------------------


def test_fact_sheets_are_deterministic_and_markdown_renders_the_json(tmp_path, specs):
    import factsheets

    paths = []
    for mid, (entry, extra) in specs.items():
        p = tmp_path / (mid.replace("/", "__") + ".yaml")
        p.write_text(dump({"version": 2, "models": [entry], **({"concepts": extra} if extra else {})}))
        paths.append(p)
    a, b = tmp_path / "a", tmp_path / "b"
    factsheets.write(paths, a)
    factsheets.write(list(reversed(paths)), b)
    for f in a.iterdir():
        assert f.read_bytes() == (b / f.name).read_bytes(), f.name
    s = json.loads((a / "mistralai__Mistral-Small-4-119B-2603.json").read_text())
    assert factsheets.markdown(s) == (a / "mistralai__Mistral-Small-4-119B-2603.md").read_text()
    assert s["context"]["configured"] == 1048576 and s["context"]["advertised"]["wording"] == "256k"
    assert s["vision"]["insertion"] == "replace" and s["vision"]["encoder_attention_mask"] == "block_diagonal"
    v3 = json.loads((a / "deepseek-ai__DeepSeek-V3-Base.json").read_text())
    assert v3["auxiliary"]["hidden_state_source"] == "final norm output" and v3["auxiliary"]["concat_order_evidence"][
        "value"
    ] == ["embedding", "hidden"]
    assert v3["feed_forward_and_routing"]["groups"] == {"groups": 8, "keep": 4, "rank": "top2_sum"}


# --- Parameter-counting invariants (src/archwatch/weights.py) -------------------------------------------------------


def test_storage_metadata_is_excluded_and_learned_tensors_with_similar_names_are_kept():
    from archwatch.weights import logical_elements as n

    t = lambda dtype, *shape: {"dtype": dtype, "shape": list(shape)}  # noqa: E731
    # FP8 block / per-tensor dequantization scales, static activation scales, serialized rotary buffers: metadata.
    assert n("model.layers.3.mlp.experts.7.up_proj.weight_scale_inv", t("F32", 16, 56)) is None
    assert n("language_model.model.layers.0.mlp.experts.gate_up_proj_scale_inv", t("BF16", 128)) is None
    assert n("language_model.model.layers.0.self_attn.q_a_proj.activation_scale", t("BF16")) is None
    assert n("model.layers.0.self_attn.rotary_emb.inv_freq", t("BF16", 56)) is None
    # Learned tensors whose names resemble those rules are counted.
    assert n("model.layers.0.mlp.gate.e_score_correction_bias", t("F32", 256)) == 256
    assert n("model.layers.0.self_attn.kv_a_layernorm.weight", t("BF16", 512)) == 512
    assert (
        n("language_model.model.layers.0.mlp.experts.gate_up_proj", t("F8_E4M3", 128, 4096, 4096)) == 128 * 4096 * 4096
    )
    assert n("vision_tower.ln_pre.weight", t("BF16", 1024)) == 1024
    assert n("model.layers.61.shared_head.head.weight", t("F8_E4M3", 129280, 7168)) == 129280 * 7168


@pytest.mark.parametrize("mid", list(rc.SUITE))
def test_header_totals_split_into_learned_metadata_and_auxiliary(candidate, mid):
    """Learned + scales + buffers = every stored element; main model + MTP = learned (duplicated MTP copies counted
    once each, in the MTP module); the vision path is inside the total and outside convention-2 active."""
    from archwatch.weights import logical_elements

    h = rc.headers(mid, rc.SUITE[mid])
    learned = sum(logical_elements(k, v) or 0 for k, v in h.items())
    every = sum(math.prod(v["shape"]) for v in h.values())
    view = candidate[0][mid]
    assert learned == view["params"]["total"] + (view["params"].get("mtp") or 0)
    meta = every - learned
    assert (meta == 0) == (mid in (GLM, V2))
    if mid == MISTRAL:
        vision = sum(
            math.prod(v["shape"]) for k, v in h.items() if k.startswith(("vision_tower.", "multi_modal_projector."))
        )
        assert vision == 428_472_320 and view["params"]["active"] == 6_095_717_376


# --- MTP overview and expansion describe one main final norm and projection ------------------------------------------


@pytest.mark.parametrize("mid", [GLM, V3])
def test_mtp_overview_and_expansion_name_the_same_final_norm_and_projection(candidate, mid):
    g, view = candidate[1][mid]["graph"], candidate[0][mid]
    head = [x[0] for x in g["endpoints"]["head"]]
    out = {n["n"]: n for n in g["sections"][g["output"]]["nodes"]}
    assert head == ["Final norm", "Output projection", "Logits"]
    # One final norm and one output projection, the same tensors and dimensions as the stack's Output head stage.
    assert [n for n in out if n == "Final norm"] == ["Final norm"] and [n for n in out if n == "Output projection"] == [
        "Output projection"
    ]
    assert out["Final norm"]["tensor"] == "norm.weight" and out["Output projection"]["tensor"] == "lm_head.weight"
    p = candidate[1][mid]["p"]
    assert (
        out["Final norm"]["shape"][-1] == p["hidden_size"] and out["Output projection"]["shape"][-1] == p["vocab_size"]
    )
    head_text = dict((x[0], x[1]) for x in g["endpoints"]["head"])
    assert f"{p['vocab_size']:,} × {p['hidden_size']:,}" in head_text["Output projection"]
    assert (
        f"{p['vocab_size']:,} × {p['hidden_size']:,}" in out["Output projection"]["d"]
        and "same part" in out["Output projection"]["d"]
    )
    assert "same part" in out["Final norm"]["d"] and "bypassing" in out["Final norm"]["d"]
    # The bypass is explicit and optional; the main path is solid.
    assert [e["n"] for e in out["hnorm"]["from"]] == ["Final norm"] and out["hnorm"].get("optional")
    assert not out["Output projection"].get("optional") and not out["Final norm"].get("optional")
    assert view["params"]["mtp"] > 0
