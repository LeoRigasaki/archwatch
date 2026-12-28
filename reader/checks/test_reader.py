"""Use real repository records without adding demonstration models to the approved catalog."""

import json
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from admission import compile_record  # noqa: E402
from build import build, render, validate  # noqa: E402
from catalog import CATALOG, load_catalog, reorder_models  # noqa: E402
from discover import scan  # noqa: E402

MUSE = "meta-models/Muse-Glimmer-1.5-30B"
QWEN35 = "Qwen/Qwen3.5-0.8B-Base"
GEMMA12 = "google/gemma-4-12B"


def example():
    return json.loads((ROOT.parent / "data/models/Qwen__Qwen3-0.6B-Base.json").read_bytes())


def test_repeatable():
    data, drawing = load_catalog()
    assert len(data["models"]) == len(yaml.safe_load(CATALOG.read_text())["models"])
    assert render(data, drawing) == render(*load_catalog())


def test_replay_real_record():
    d = load_catalog()[1]
    model, compiled = compile_record(example(), d)
    prior = next(x for x in d["models"] if x["id"] == model["id"])
    assert prior["p"] == compiled["p"]
    assert prior["sha"] == compiled["sha"]
    assert "traces" not in compiled and model["bench"] == []
    assert model["cache"]["grow"] == 114688


def test_candidate_and_quarantine(tmp_path):
    r = example()
    # Synthetic ID only for the isolated candidate test. No external calls.
    r["id"] = "fixture/known"
    (tmp_path / "known.json").write_text(json.dumps(r))
    r["id"] = "fixture/unknown"
    r["config_coverage"]["unconsumed"].append("novel_attention_route")
    (tmp_path / "novel.json").write_text(json.dumps(r))
    out = tmp_path / "out"
    report = scan(tmp_path, out)
    assert len(report["ready"]) == len(report["review"]) == 1
    assert "Unrecognized" in report["review"][0]["reason"]
    html = (out / "candidate.html").read_text()
    assert "fixture/known" in html and "fixture/unknown" not in html
    (tmp_path / "known.json").unlink()
    scan(tmp_path, out)
    assert not (out / "candidate.html").exists()


def test_unknown_real_architecture(tmp_path):
    r = json.loads((ROOT.parent / "data/models/nvidia__NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16.json").read_bytes())
    with pytest.raises(ValueError, match="latent_recurrent"):
        compile_record(r, load_catalog()[1])


def test_wrong_weights():
    r = example()
    for values in [r["published"], {c["field"]: c["value"] for c in r["checks"]}]:
        values["block_shapes"]["mixers"]["full_attention"]["tensors"]["self_attn.q_proj.weight"][0] += 1
    with pytest.raises(ValueError, match="Checkpoint tensor"):
        compile_record(r, load_catalog()[1])


@pytest.mark.parametrize("change", ["vision", "decoder", "gate", "ffn", "cache", "duplicate", "novel"])
def test_corrupt_catalog(change):
    data, d = load_catalog()
    muse = next(m for m in d["models"] if m["id"] == MUSE)
    reader_muse = next(m for m in data["models"] if m["id"] == MUSE)
    if change == "duplicate":
        d["models"].append(muse)
    elif change == "vision":
        muse["vision"]["p"]["layer_types"].reverse()
    elif change == "decoder":
        muse["p"]["layer_types"].reverse()
        reader_muse["layers"].reverse()
    elif change == "gate":
        muse["p"]["block_shapes"]["mixers"]["full_attention"]["tensors"]["self_attn.gate_proj.weight"].reverse()
    elif change == "ffn":
        muse["p"]["block_shapes"]["ffns"][0]["tensors"]["mlp.up_proj.weight"].reverse()
    elif change == "cache":
        reader_muse["cache"]["grow"] += 1
    else:
        muse["p"]["layer_types"][0] = "unsupported"
        muse["p"]["layer_type_counts"]["unsupported"] = 1
        muse["p"]["layer_type_counts"]["sliding_attention"] -= 1
    with pytest.raises(ValueError):
        validate(data, d)


def test_catalog_and_diagram_are_one_export(tmp_path):
    target = tmp_path / "reader.html"
    build(target, catalog=CATALOG, model_id="Qwen/Qwen3-0.6B-Base")
    html = target.read_text()
    library = json.JSONDecoder().raw_decode(html.split("<script>const D=", 1)[1])[0]
    assert len(library["models"]) == len(yaml.safe_load(CATALOG.read_text())["models"])
    assert library["startModel"] == "Qwen/Qwen3-0.6B-Base"
    for model in library["models"]:
        assert model["diagram"]["id"] == model["id"]
        assert model["diagram"]["p"]["layer_types"] == model["layers"]
    muse = next(m for m in library["models"] if m["id"] == "meta-models/Muse-Glimmer-1.5-30B")
    assert muse["layers"] == (["sliding_attention"] * 3 + ["full_attention"]) * 13
    assert len(muse["diagram"]["vision"]["p"]["layer_types"]) == 50
    assert (
        sum(len(m["layers"]) for m in library["models"]) == 788
    )  # 973 before Phase 6A removed six models (185 layers)
    with pytest.raises(ValueError, match="Unknown model"):
        build(target, model_id="missing/checkpoint")
    assert target.read_text() == html


def test_duplicate_key_rejected(tmp_path):
    source = tmp_path / "invalid.yaml"
    source.write_text("version: 1\nversion: 1\nmodels: []\n")
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_catalog(source)


@pytest.mark.parametrize("bad", ["0", "true", "-2", "12", "14", "99999999999"])
def test_bad_repeat_rejected(tmp_path, bad):
    source = tmp_path / "preview.yaml"
    before, muse = CATALOG.read_text().split("- id: meta-models/Muse-Glimmer-1.5-30B")
    source.write_text(
        before + "- id: meta-models/Muse-Glimmer-1.5-30B" + muse.replace("repeat: 13", f"repeat: {bad}", 1)
    )
    out = tmp_path / "preview.html"
    with pytest.raises(ValueError, match="repeat|schedule"):
        build(out, catalog=source)
    assert not out.exists()


@pytest.mark.parametrize(
    ("filename", "config"),
    [
        ("Qwen__Qwen3-0.6B-Base.json", None),
        ("Qwen__Qwen3-0.6B-Base.json", "config.json"),
        ("mistralai__Mistral-Large-3-675B-Base-2512.json", "params.json"),
    ],
)
def test_scan_recognizes_matching_config(tmp_path, filename, config):
    record = json.loads((ROOT.parent / "data/models" / filename).read_bytes())
    if config is None:
        record.pop("config_file", None)
    else:
        record["config_file"] = config
    (tmp_path / filename).write_text(json.dumps(record))
    report = scan(tmp_path, tmp_path / "out")
    assert report == {"unchanged": [record["id"]], "review": [], "ready": []}


def test_scan_detects_config_mismatch(tmp_path):
    record = example()
    record["config_file"] = "params.json"
    (tmp_path / "changed.json").write_text(json.dumps(record))
    report = scan(tmp_path, tmp_path / "out")
    assert not report["unchanged"] and len(report["review"]) == 1
    assert "config_file" in report["review"][0]["reason"]


def test_recheck_published_values(tmp_path):
    record = example()
    record["published"]["hidden_size"] += 1
    (tmp_path / "changed.json").write_text(json.dumps(record))
    report = scan(tmp_path, tmp_path / "out")
    assert not report["unchanged"] and len(report["review"]) == 1
    assert report["review"][0]["reason"] == "YAML differs from published fields: hidden_size"


def library_of(path):
    html = path.read_text()
    return json.JSONDecoder().raw_decode(html.split("<script>const D=", 1)[1])[0]


def test_model_order_does_not_change_any_model(tmp_path):
    """Reversed YAML entries: every model keeps its own data, diagram and spec rows, and the start page stays Muse."""
    source = tmp_path / "reversed.yaml"
    source.write_text(reorder_models(CATALOG.read_text()))
    a, b = tmp_path / "a.html", tmp_path / "b.html"
    build(a, catalog=CATALOG)
    build(b, catalog=source)
    left, right = library_of(a), library_of(b)
    assert [m["id"] for m in right["models"]] == [m["id"] for m in left["models"]][::-1]
    assert left["startModel"] == right["startModel"] == MUSE
    assert {m["id"]: m for m in left["models"]} == {m["id"]: m for m in right["models"]}


def test_spec_rows_match_the_javascript_renderer():
    from build import SPEC_FIELDS

    script = (ROOT / "src/architecture.js").read_text()
    keys = set(re.findall(r"^ '([a-z-]+)':x=>", script, re.M))
    assert keys == set(SPEC_FIELDS)
    assert "id===6" not in script and "M.length-1" not in script and "model_type===" not in script


def edit(model_id, part, change):
    """Apply `change` to one model's compiled data, then validate the whole catalog."""
    data, d = load_catalog()
    reader = next(m for m in data["models"] if m["id"] == model_id)
    drawing = next(m for m in d["models"] if m["id"] == model_id)
    change({"reader": reader, "p": drawing["p"], "vision": drawing.get("vision", {}).get("p"), "data": data}[part])
    if part == "p":  # the Reader profile carries the same scalar fields; keep both copies in step
        change(reader["pub"])
    validate(data, d)


@pytest.mark.parametrize(
    "model_id, part, change, message",
    [
        (MUSE, "vision", lambda v: v["block_shapes"].pop("adapter"), "needs block_shapes.adapter"),
        (MUSE, "vision", lambda v: v.__setitem__("out_hidden_size", 6000), "merged patch width"),
        (MUSE, "vision", lambda v: v.__setitem__("projector_hidden_size", 2048), "implementation expects"),
        (MUSE, "vision", lambda v: v.pop("merge_size"), "positive merge_size"),
        (MUSE, "reader", lambda r: r["spec"].append("unknown-row"), "unknown or repeated"),
        (MUSE, "reader", lambda r: r.__setitem__("spec_note", "Count {params_mtp}"), "spec_note"),
        (QWEN35, "p", lambda p: p.pop("params_mtp"), "needs"),
        (QWEN35, "p", lambda p: p.__setitem__("params_vision", 900_000_000), "below the main model total"),
        (QWEN35, "p", lambda p: p.__setitem__("tied_embeddings", "yes"), "tied_embeddings"),
        (GEMMA12, "p", lambda p: p.pop("rms_norm_eps"), "renderer needs rms_norm_eps"),
        (GEMMA12, "p", lambda p: p.pop("global_head_dim"), "renderer needs global_head_dim"),
        (MUSE, "data", lambda data: data.__setitem__("startModel", "missing/model"), "Unknown start model"),
    ],
)
def test_invalid_or_missing_fields_are_rejected(model_id, part, change, message):
    with pytest.raises(ValueError, match=message):
        edit(model_id, part, change)


def test_derived_rows_equal_the_values_they_replaced():
    """The rows that were hard-coded in architecture.js, now computed from YAML fields."""
    models = {m["id"]: m for m in load_catalog()[0]["models"]}
    drawings = {m["id"]: m for m in load_catalog()[1]["models"]}
    muse, p, v = models[MUSE], drawings[MUSE]["p"], drawings[MUSE]["vision"]["p"]
    c = muse["cache"]
    assert (p["layer_type_counts"]["sliding_attention"], p["layer_type_counts"]["full_attention"]) == (39, 13)
    assert p["num_attention_heads"] * p["head_dim"] == 4096 and p["ffn_intermediate"] == 19968
    assert (v["num_layers"], v["hidden_size"], v["adapter_widths"]) == (50, 1536, [6144, 4096, 4096, 6656])
    assert ((c["grow"] + c["window_full"] // c["window"]) // 1024, c["grow"] // 1024, c["window"]) == (52, 13, 2048)
    q = drawings[QWEN35]["p"]
    assert q["params_total"] - q["params_vision"] == 752_393_024  # convention 2: the total excludes MTP
    assert (q["params_vision"], q["params_mtp"], q["vocab_size"], q["tied_embeddings"]) == (
        100_592_896,
        20_452_864,
        248_320,
        True,
    )


# ---- Phase 4.1: YAML edits that must fail the build (the catalog text is mutated, then built end to end) ----

IND = " " * 12  # tensor lines inside block_shapes
FC1 = IND + "vision_adapter.fc1.weight: [4096, 6144]\n"
FC2 = IND + "vision_adapter.fc2.weight: [4096, 4096]\n"
PROJ = IND + "vision_projection.weight: [6656, 4096]\n"
PROJECTOR = "      projector_hidden_size: 4096  #"


def built_with(tmp_path, *edits):
    text = CATALOG.read_text()
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    source, out = tmp_path / "edited.yaml", tmp_path / "edited.html"
    source.write_text(text)
    build(out, catalog=source)
    return out


ADAPTER_CASES = {
    # the independently reproduced case: a declared, wrong adapter sequence
    "declared widths": ([(PROJECTOR, "      adapter_widths: [6144, 256, 6656]\n" + PROJECTOR)], "derived"),
    "intermediate width": (
        [
            (FC1, IND + "vision_adapter.fc1.weight: [256, 6144]\n"),
            (FC2, IND + "vision_adapter.fc2.weight: [4096, 256]\n"),
        ],
        "implementation expects",
    ),
    "missing projection": ([(PROJ, "")], "missing"),
    "extra projection": ([(PROJ, PROJ + IND + "vision_projection.extra.weight: [6656, 6656]\n")], "unexpected"),
    # reversed axes and wrong order are caught by the projection chain before the contract runs
    "reversed axes": ([(FC1, IND + "vision_adapter.fc1.weight: [6144, 4096]\n")], "takes 4096 inputs|axes reversed"),
    "operation order": ([(FC1 + FC2, FC2 + FC1)], "takes 6144 inputs|out of order"),
    "adjacent widths": ([(FC2, IND + "vision_adapter.fc2.weight: [4096, 2048]\n")], "takes 2048 inputs"),
    "merged patch width": ([("      merge_size: 2  #", "      merge_size: 3  #")], "merged patch width"),
    "declared merged width": (
        [("      out_hidden_size: 6144  #", "      out_hidden_size: 6000  #")],
        "merged patch width",
    ),
    "decoder width": ([(PROJ, IND + "vision_projection.weight: [4096, 4096]\n")], "implementation expects"),
    "projector config": ([(PROJECTOR, "      projector_hidden_size: 2048  #")], "implementation expects"),
}


@pytest.mark.parametrize("case", ADAPTER_CASES)
def test_vision_adapter_errors_are_rejected(tmp_path, case):
    edits, message = ADAPTER_CASES[case]
    with pytest.raises(ValueError, match=message):
        built_with(tmp_path, *edits)
    assert not (tmp_path / "edited.html").exists()


QWEN_HEADS = "    linear_attn_num_heads: 16\n    linear_attn_conv_kernel: 4\n"
DELTANET_CASES = {
    # the independently reproduced case, with the summary field changed too so only the tensors can disagree
    "widths 64, summary too": (
        [
            ("    linear_key_head_dim: 128", "    linear_key_head_dim: 64"),
            ("    linear_value_head_dim: 128", "    linear_value_head_dim: 64"),
            ("    linear_head_dim: 128", "    linear_head_dim: 64"),
        ],
        "implementation expects",
    ),
    "widths 64": (
        [
            ("    linear_key_head_dim: 128", "    linear_key_head_dim: 64"),
            ("    linear_value_head_dim: 128", "    linear_value_head_dim: 64"),
        ],
        "disagrees",
    ),
    "head counts": (
        [
            ("    linear_num_key_heads: 16", "    linear_num_key_heads: 8"),
            ("    linear_num_value_heads: 16", "    linear_num_value_heads: 8"),
            (QWEN_HEADS, QWEN_HEADS.replace("heads: 16", "heads: 8")),
        ],
        "implementation expects",
    ),
    "conv kernel": ([(QWEN_HEADS, QWEN_HEADS.replace("kernel: 4", "kernel: 3"))], "implementation expects"),
    "orientation": (
        [(IND + "linear_attn.out_proj.weight: [1024, 2048]", IND + "linear_attn.out_proj.weight: [2048, 1024]")],
        "axes reversed",
    ),
    "missing tensor": ([(IND + "linear_attn.in_proj_z.weight: [2048, 1024]\n", "")], "missing"),
    "cache: kernel-1 taps": ([("      fixed: 19759104", "      fixed: 19537920")], "cache"),
    "cache: growth": (
        [("      grow: 12288\n      window_full: 0", "      grow: 12289\n      window_full: 0")],
        "cache",
    ),
}


@pytest.mark.parametrize("case", DELTANET_CASES)
def test_deltanet_errors_are_rejected(tmp_path, case):
    edits, message = DELTANET_CASES[case]
    with pytest.raises(ValueError, match=message):
        built_with(tmp_path, *edits)


COUNT_CASES = {
    "main total": ([("      total: 852985920  #", "      total: 873438784  #")], "disagree"),
    "mtp": ([("      mtp: 20452864  #", "      mtp: 20452865  #")], "params.mtp"),
    "stored": ([("    params_stored: 873438784", "    params_stored: 852985920")], "counted once"),
    "stored missing": (
        [("    params_stored: 873438784  # header sum of all 488 tensors, the complete stored checkpoint\n", "")],
        "params_stored",
    ),
    "convention": ([("  counting_convention: 2\n", "  counting_convention: 1\n")], "counting convention"),
    "card estimate": ([("    card_params: 29600000000", "    card_params: 25000000000")], "card_params"),
}


@pytest.mark.parametrize("case", COUNT_CASES)
def test_counting_convention_errors_are_rejected(tmp_path, case):
    edits, message = COUNT_CASES[case]
    with pytest.raises(ValueError, match=message):
        built_with(tmp_path, *edits)


def test_linear_attention_without_an_implementation_contract_is_refused(tmp_path):
    from validation import ArchitectureError, validate_linear_attention

    p = next(m for m in load_catalog()[1]["models"] if m["id"] == QWEN35)["p"]
    with pytest.raises(ArchitectureError, match="No linear-attention implementation contract"):
        validate_linear_attention(dict(p, model_type="another_linear_model"), {})


def test_counting_convention_matches_the_archwatch_definition():
    import yaml

    from build import COUNTING_CONVENTION

    source = ROOT.parent / "config/counting-conventions.yaml"
    if not source.exists():  # a standalone Reader snapshot builds without the surrounding repository
        pytest.skip("ArchWatch repository conventions not present")
    conventions = yaml.safe_load(source.read_text())
    assert conventions["current"] == COUNTING_CONVENTION, "the Reader must follow the repository's current convention"
    assert COUNTING_CONVENTION in conventions["versions"]
    assert "except multi-token-prediction" in conventions["versions"][COUNTING_CONVENTION]["params_total"]
    data = load_catalog()[0]
    assert data["counting_convention"] == COUNTING_CONVENTION
    qwen = next(m for m in data["models"] if m["id"] == QWEN35)
    p = next(m for m in load_catalog()[1]["models"] if m["id"] == QWEN35)["p"]
    assert (qwen["params"]["total"], qwen["params"]["mtp"], p["params_stored"]) == (
        852_985_920,
        20_452_864,
        873_438_784,
    )
    assert qwen["params"]["total"] - p["params_vision"] == 752_393_024
    for model in data["models"]:  # the other models have no MTP module and keep their counts
        if model["id"] != QWEN35:
            assert model["params"].get("mtp") is None, model["id"]


def test_adapter_widths_are_derived_from_tensors_not_declared():
    from validation import linear_chain

    v = next(m for m in load_catalog()[1]["models"] if m["id"] == MUSE)["vision"]["p"]
    assert v["adapter_widths"] == [6144, 4096, 4096, 6656]
    assert v["adapter_widths"] == linear_chain(list(v["block_shapes"]["adapter"]["tensors"].items()))


def test_private_snapshot_includes_the_integrity_documentation():
    from review import source_files

    names = {str(f.relative_to(ROOT)) for f in source_files()}
    assert {"docs/architecture-integrity.md", "validation.py", "catalog/archwatch.yaml", "README.md"} <= names
    assert not any(n.startswith(("private/", "build/")) for n in names)


MISTRAL_CFG = (
    "    config_file: params.json  # Mistral-native release: no config.json at this revision (pipeline config_file)\n"
)
MISTRAL_LINK = (
    "https://huggingface.co/mistralai/Mistral-Large-3-675B-Base-2512/blob/3123f82420d99a7fc9313b2d69f9a0ab6cb6ab4d"
)
QWEN3_LINK = "https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/"


def test_config_links_name_the_shipped_file():
    data, d = load_catalog()
    files = {m["id"]: m["p"]["config_file"] for m in d["models"]}
    assert files["mistralai/Mistral-Large-3-675B-Base-2512"] == "params.json"
    assert {f for i, f in files.items() if i != "mistralai/Mistral-Large-3-675B-Base-2512"} == {"config.json"}
    mistral = next(m for m in data["models"] if m["id"] == "mistralai/Mistral-Large-3-675B-Base-2512")
    assert mistral["config"] == MISTRAL_LINK + "/params.json"


CONFIG_CASES = {
    "params.json model linked to config.json": (
        [("    config: " + MISTRAL_LINK + "/params.json", "    config: " + MISTRAL_LINK + "/config.json")],
        "config link",
    ),
    "file field removed": ([(MISTRAL_CFG, "")], "config link"),
    "unknown file": ([(MISTRAL_CFG, MISTRAL_CFG.replace("params.json  #", "settings.json  #"))], "config_file must be"),
}


@pytest.mark.parametrize("case", CONFIG_CASES)
def test_config_link_errors_are_rejected(tmp_path, case):
    edits, message = CONFIG_CASES[case]
    with pytest.raises(ValueError, match=message):
        built_with(tmp_path, *edits)


def test_config_json_model_linked_to_params_json_is_rejected(tmp_path):
    text = CATALOG.read_text()
    start = text.index("- id: Qwen/Qwen3-0.6B-Base")
    link = text.index("    config: " + QWEN3_LINK, start)
    end = text.index("\n", link)
    edited = text[:link] + text[link:end].replace("/config.json", "/params.json") + text[end:]
    source = tmp_path / "edited.yaml"
    source.write_text(edited)
    with pytest.raises(ValueError, match="config link"):
        build(tmp_path / "edited.html", catalog=source)


# glm4_moe_lite: a second reviewed family adapter, replayed from the pinned zai-org/GLM-4.7-Flash record
# (tests/test_real_formats.py checks this file against the pipeline run on the real fixture).
def glm_record():
    return json.loads((ROOT / "checks/fixtures/zai-org__GLM-4.7-Flash.json").read_text())


def tamper(r, field, edit):
    for values in [r["published"], {c["field"]: c["value"] for c in r["checks"]}]:
        edit(values[field])


def test_glm4_moe_lite_family_admits_the_real_record():
    model, drawing = compile_record(glm_record(), load_catalog()[1])
    assert model["params"] == {
        "total": 29_943_393_920,
        "active": 3_579_571_840,
        "active_non_embedding": 3_262_377_600,
        "mtp": 1_278_094_656,
    }
    assert model["cache"]["grow"] == 54_144
    # Where the cache sits depends on the runtime: the MLA latent (576 values) or expanded keys and values.
    assert [r["grow"] for r in model["cache"]["runtimes"]] == [2 * 576 * 47, 2 * 20 * (256 + 256) * 47]
    # Phase 4.4.1 candidate concepts attach from verified values: noaux_tc routing, one shared expert.
    assert {"mla", "kv-cache", "moe", "rope", "silu", "rmsnorm", "mtp", "selection-bias", "shared-experts"} == set(
        drawing["tags"]
    )
    assert drawing["p"]["model_type"] == "glm4_moe_lite" and drawing["p"]["params_stored"] == 31_221_488_576


@pytest.mark.parametrize(
    ("field", "edit", "message"),
    [
        (
            "block_shapes",
            lambda v: v["mixers"]["full_attention_mla"]["tensors"]["self_attn.o_proj.weight"].__setitem__(1, 4096),
            "Checkpoint tensor",
        ),
        ("moe_routing", lambda v: v.__setitem__("topk_group", 2), "ungrouped"),
        ("moe_routing", lambda v: v.__setitem__("norm_topk_prob", False), "normalized"),
    ],
)
def test_glm4_moe_lite_refuses_a_changed_layout(field, edit, message):
    r = glm_record()
    tamper(r, field, edit)
    with pytest.raises(ValueError, match=message):
        compile_record(r, load_catalog()[1])


def test_a_model_type_without_a_reviewed_family_adapter_is_refused():
    r = glm_record()
    r["published"]["model_type"] = "glm4_moe"
    with pytest.raises(ValueError, match="model-family adapter"):
        compile_record(r, load_catalog()[1])


def test_glm_passes_the_normal_admission_path_through_yaml_and_the_shared_renderer(tmp_path):
    (tmp_path / "glm.json").write_text(json.dumps(glm_record()))
    report = scan(tmp_path, tmp_path / "out")
    assert report["ready"] == [
        {"id": "zai-org/GLM-4.7-Flash", "revision": glm_record()["source_commit"], "via": "yaml"}
    ]
    assert not report["review"] and (tmp_path / "out/catalog/zai-org__GLM-4.7-Flash.yaml").exists()
    html = (tmp_path / "out/candidate.html").read_text()
    assert "graphArt" in html and "zai-org/GLM-4.7-Flash" in html and "Runtime cache" in html
    plain = render(*load_catalog())
    assert "graphArt" not in plain and "Runtime cache" not in plain
    novel = glm_record()
    novel["config_coverage"]["unconsumed"].append("novel_router_key")
    (tmp_path / "glm.json").write_text(json.dumps(novel))
    assert scan(tmp_path, tmp_path / "out2")["review"]
