"""Wave 3: independent checks of every Gemma qualification checkpoint from pinned inputs (gemma_family_oracle).

The rules come from the pinned Transformers c23aa74 code; the inputs are the checksummed fixtures. These checks hold
the facts the evidence matrix reports, including the ones that block reusing the 31B drawing and cache formula.
"""

import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent)]
from gemma_family_oracle import compare, layer_dims, sharing_modes, text_config  # noqa: E402
from qualification_inputs import raw, rc  # noqa: E402

MODELS = list(rc.QUALIFICATION)


@pytest.fixture(scope="module", params=MODELS)
def checked(request):
    config, headers = raw(request.param)
    return request.param, config, headers, compare(config, headers)


def test_every_text_tensor_predicted_from_config(checked):
    mid, _, _, o = checked
    assert o["matches"], (mid, o["missing"], o["unexpected"], o["mismatched"], o["unexplained_non_text"])


def test_cache_counts_only_layers_that_store(checked):
    mid, config, _, o = checked
    t = text_config(config)
    modes = o["sharing_modes"]
    want = {"grow": 0, "windowed": 0}
    for i, kind in enumerate(o["layer_types"]):
        if modes[i] != "reuse":
            d, kv, _ = layer_dims(t, i)
            want["windowed" if kind == "sliding_attention" else "grow"] += 2 * 2 * kv * d
    assert {k: o["cache"][k] for k in want} == want
    assert o["cache"]["window"] == t["sliding_window"] - 1


def test_kv_reuse_layers_match_the_code():
    for mid, first, stores in (("google/gemma-4-E4B-it", 24, [22, 23]), ("google/gemma-4-E2B-it", 15, [13, 14])):
        config, headers = raw(mid)
        t = text_config(config)
        modes = sharing_modes(t)
        assert modes.index("reuse") == first == t["num_hidden_layers"] - t["num_kv_shared_layers"]
        assert [i for i, m in enumerate(modes) if m == "store"] == stores
        # each store layer is the last non-reuse layer of its type
        for i in stores:
            kind = t["layer_types"][i]
            assert all(t["layer_types"][j] != kind for j in range(i + 1, first))
        # the checkpoint still stores K/V weights for reuse layers; the implementation drops them on load
        assert all(
            f"model.language_model.layers.{i}.self_attn.k_proj.weight" in headers
            for i in range(first, t["num_hidden_layers"])
        )
        assert compare(config, headers)["split"]["stored_unused_by_implementation"] > 0


def test_global_kv_heads_follow_k_eq_v():
    for mid in MODELS:
        if mid.startswith("google/gemma-3-"):  # No global_head_dim in this family.
            continue
        config, headers = raw(mid)
        t = text_config(config)
        if "global_head_dim" not in t:
            continue
        g = t["layer_types"].index("full_attention")
        d, kv, k_eq_v = layer_dims(t, g)
        k = headers[f"model.language_model.layers.{g}.self_attn.k_proj.weight"]["shape"]
        assert k == [kv * d, t["hidden_size"]], mid
        assert kv == (t["num_global_key_value_heads"] if t.get("attention_k_eq_v") else t["num_key_value_heads"]), mid
        assert (f"model.language_model.layers.{g}.self_attn.v_proj.weight" in headers) is not k_eq_v, mid


def test_double_wide_mlp_only_on_reuse_layers():
    config, headers = raw("google/gemma-4-E2B-it")
    t = text_config(config)
    widths = {
        i: headers[f"model.language_model.layers.{i}.mlp.gate_proj.weight"]["shape"][0]
        for i in range(t["num_hidden_layers"])
    }
    modes = sharing_modes(t)
    assert all(w == t["intermediate_size"] * (2 if modes[i] == "reuse" else 1) for i, w in widths.items())


def test_parallel_moe_active_parameters_match_the_card():
    config, headers = raw("google/gemma-4-26B-A4B-it")
    split = compare(config, headers)["split"]
    assert round(split["text_active_per_token"] / 1e9, 1) == 3.8  # card L73
    assert round(split["text_stored"] / 1e9, 1) == 25.2  # card L72


def test_gemma3_27b_default_schedule_ends_sliding():
    config, _ = raw("google/gemma-3-27b-it")
    t = text_config(config)
    assert "layer_types" not in t  # derived from the 6-layer default (configuration_gemma3.py L105–111)
    types = compare(*raw("google/gemma-3-27b-it"))["layer_types"]
    assert types.count("full_attention") == 10 and types[-1] == "sliding_attention"


def test_matrix_is_generated(tmp_path):
    import gemma_matrix

    rows = gemma_matrix.main(tmp_path)
    assert set(rows) == set(MODELS) and all(r["oracle"]["text_tensors_exact"] for r in rows.values())
