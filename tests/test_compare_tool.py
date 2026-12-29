"""The compare tool: data written from published values only, shareable URL state, chart numbers = calculator."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "build/reference"


def data():
    return json.loads((SITE / "data/models.json").read_text())


def builder():
    import importlib.util

    spec = importlib.util.spec_from_file_location("site_builder_compare", ROOT / "reference_pages.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_json_holds_published_values_only():
    site = builder()
    published, held, _ = site.inventory()
    d = data()
    assert {m["id"] for m in d["models"]} == set(published)
    for repo in held:
        assert repo not in json.dumps(d)  # held records are not in the data at all
    for m in d["models"]:
        _, rec, pub = published[m["id"]]
        in_review = {r["field"] for r in rec["review_queue"]}
        for field, (shown, raw) in m["fields"].items():
            if field == "cache":
                continue
            assert field in pub and field not in in_review, (m["id"], field)
            assert shown == site.display(field, pub[field])
        assert m["layers"] == pub["layer_types"] and m["counts"] == pub["layer_type_counts"]
        assert m["params"]["total"] == pub["params_total"] and m["context"] == pub["context_length"]
        if set(pub["layer_types"]) & site.MLA_KINDS:
            assert "KV latent width" in m["derived"]["attention"][0]
            assert "key-value)" not in m["derived"]["attention"][0]
        for field in in_review:
            assert field not in m["fields"]


def test_chart_numbers_match_the_calculator():
    site = builder()
    published, _, _ = site.inventory()
    for m in data()["models"]:
        cache = site.render_cache(published[m["id"]][2])
        c = m["cache"]
        assert c["grow"] + 0 == cache["grows_per_token_bytes"]
        assert c["fixed"] + c["window_full"] == cache["constant_bytes"]
        assert m["series"][-1][0] == m["context"]
        for n, value in m["series"]:
            assert n <= m["context"]
            if n >= c["window"]:  # window full (or none): exactly the calculator's grows x n + constant
                assert value == cache["grows_per_token_bytes"] * n + cache["constant_bytes"], (m["id"], n)
            else:  # windowed layers have only n of their window tokens so far
                assert value == c["grow"] * n + c["window_full"] * n // c["window"] + c["fixed"]
    mistral = next(m for m in data()["models"] if m["id"] == "mistralai/Mistral-7B-v0.1")
    assert mistral["cache"]["grow"] == 0 and mistral["cache"]["window"] == 4096  # capped, never shown as 0 B


def test_key_rows_first_merged_fields_once_and_rest_collapsed():
    site = builder()
    d = data()
    assert d["order"] == [f for f in site.KEY_ROWS if f in d["labels"]]
    assert not set(d["order"]) & set(d["rest"]) and not site.MERGED & set(d["labels"])
    assert d["labels"]["ffn"] == "FFN hidden size" and "dense_ffn_intermediate" not in d["rest"]


def test_values_the_architecture_implies_are_derived_not_not_stated():
    site = builder()
    published, _, _ = site.inventory()
    models = {m["id"]: m for m in data()["models"]}
    llama, pub = models["meta-llama/Llama-3.1-8B"], published["meta-llama/Llama-3.1-8B"][2]
    comp = pub["parameter_components"]
    assert (
        llama["derived"]["params_active_non_embedding"][1] == pub["params_total"] - comp["embedding"] - comp["lm_head"]
    )
    assert llama["derived"]["v_head_dim"] == [f"{pub['head_dim']:,} (same as head size)", pub["head_dim"]]
    assert llama["derived"]["ffn"][1] == pub["ffn_intermediate"] and llama["derived"]["experts"][0] == "none (dense)"
    lfm = models["LiquidAI/LFM3-1.7B-Base"]  # tied embeddings: the shared matrix is subtracted once
    lpub = published["LiquidAI/LFM3-1.7B-Base"][2]
    assert (
        lfm["derived"]["params_active_non_embedding"][1]
        == lpub["params_total"] - lpub["parameter_components"]["embedding"]
    )
    ds = models["deepseek-ai/DeepSeek-V2-Lite"]
    assert "v_head_dim" not in ds["derived"]  # MLA has its own value head size; nothing is assumed
    assert ds["derived"]["ffn"][0].endswith("(dense layers)")
