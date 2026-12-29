"""Each rule in config/counting-conventions.yaml (version 2) checked against src/archwatch/weights.py.

The 46 released checkpoints are read offline from the pinned evidence that tools/coverage_audit.py uses. Published
totals come from the committed coverage matrix; published active counts are pinned below from the release pages.
A checkpoint whose licensed config is not available locally (gated, public CI) is skipped, never guessed.
"""

import csv
import json
import math
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "reader")]

import coverage_audit as ca  # noqa: E402

from archwatch import extract, weights  # noqa: E402
from archwatch.pipeline import native_expert_bits_of  # noqa: E402

MATRIX = {r["model"]: r for r in csv.DictReader((ROOT / "docs/architecture-coverage-46.csv").open())}
RULES = yaml.safe_load((ROOT / "config/counting-conventions.yaml").read_text())["versions"][2]["rules"]
ROUTER = re.compile(r"(e_score_correction_bias|expert_bias|router\.bias|gate\.bias)$")
SCALAR = re.compile(r"(layer_scalar|std_bias|std_scale|input_min|input_max|output_min|output_max)$")
# Published active counts (release pages), one per routing family.
ACTIVE = {
    "deepseek-ai/DeepSeek-V3-Base": 36_625_618_432,
    "moonshotai/Kimi-K3": 104_189_614_848,
    "google/gemma-4-26B-A4B-it": 3_822_530_590,
    "Qwen/Qwen3-30B-A3B": 3_041_867_776,
    "openai/gpt-oss-20b": 3_608_307_264,
}
_LOADED = {}


def counted(mid):
    if mid not in _LOADED:
        row = MATRIX[mid]
        hybrid = row["yaml"] == "hybrid"
        cs, hs, c, h, _, _ = ca.inputs(mid, row["revision"], mid.replace("/", "__"), hybrid)
        if not c:
            pytest.skip(f"{mid}: pinned config not available locally (fetch-sources)")
        facts = extract.extract_mistral_params(c)[0] if "n_layers" in c and "dim" in c else extract.extract(c)
        opts = dict(
            quant_bits=facts.get("_quant_bits", (None,))[0],
            native_expert_bits=native_expert_bits_of(c),
            num_layers=int(row["layers"]),
        )
        _LOADED[mid] = c, h, weights.count(json.loads(json.dumps(h)), **opts)
    return _LOADED[mid]


def test_every_rule_is_documented():
    assert set(RULES) == {
        "unit",
        "router_biases",
        "learned_layer_scales",
        "stored_unused_shared_kv",
        "vision_and_audio",
        "mtp",
        "quantization_metadata",
        "buffers",
        "padding",
        "tied_embeddings",
        "total_versus_active",
        "mla_kv_heads",
        "vocabulary_check",
    }
    assert "no padding is removed" in RULES["padding"].lower()  # reported gap, not a silent change


@pytest.mark.parametrize("mid", sorted(MATRIX))
def test_rules_hold_and_reproduce_the_published_total(mid):
    c, h, n = counted(mid)
    row = MATRIX[mid]
    assert n["headline_total"] == int(row["params"]) and n["mtp_params"] == int(row["mtp"] or 0)
    assert n["total"] == int(row["stored"])  # stored = published total + MTP
    for name, t in h.items():
        if ROUTER.search(name) or SCALAR.search(name):  # router biases and learned scales are counted
            assert weights.logical_elements(name, t) == math.prod(t["shape"]), name
        if name.endswith(weights.BUFFER_SUFFIXES):
            assert weights.logical_elements(name, t) is None, name
    comp = n["by_component"]
    text = c.get("text_config", c)
    tied = text.get("tie_word_embeddings", c.get("tie_word_embeddings"))
    assert bool(comp.get("lm_head")) == (tied is False) or (tied is None and comp.get("lm_head"))
    rows = [t["shape"][0] for k, t in h.items() if weights._component(k) == "embedding" and len(t["shape"]) == 2]
    assert rows and all(r == int(row["vocab_size"]) for r in rows[:1])  # no padded embedding rows
    vision = comp.get("vision", 0) + comp.get("vision_projector", 0) + comp.get("audio", 0)
    assert n["text_total"] == n["total"] - vision


def test_stored_but_unused_shared_kv_is_counted():
    for mid, expected in (("google/gemma-4-E2B-it", 18_880_512), ("google/gemma-4-E4B-it", 55_055_616)):
        c, h, n = counted(mid)
        text = c["text_config"]
        first = text["num_hidden_layers"] - text["num_kv_shared_layers"]
        shared = sum(
            math.prod(t["shape"])
            for k, t in h.items()
            if (m := re.search(r"language_model\.layers\.(\d+)\.self_attn\.(k_proj|v_proj|k_norm)\.", k))
            and int(m[1]) >= first
        )
        assert shared == expected and str(f"{expected:,}") in RULES["stored_unused_shared_kv"]
        assert n["headline_total"] == int(MATRIX[mid]["params"])  # included in the published total


def test_quantization_metadata_is_skipped_and_packed_weights_unpacked():
    _, h, n = counted("deepseek-ai/DeepSeek-V3-Base")
    assert n["skipped_scale_tensors"] == sum(k.endswith("weight_scale_inv") for k in h) > 0
    _, h, n = counted("openai/gpt-oss-20b")
    blocks = [k for k in h if k.endswith("_blocks")]
    assert blocks and all(weights.logical_elements(k, h[k]) == 2 * math.prod(h[k]["shape"]) for k in blocks)


@pytest.mark.parametrize("mid", sorted(ACTIVE))
def test_active_accounting(mid):
    c, h, n = counted(mid)
    row = MATRIX[mid]
    a = weights.active_params(n, int(row["moe_num_experts"]), int(row["moe_active_experts"]))
    assert a["active"] == ACTIVE[mid]
    comp = n["by_component"]
    assert a["with_vision"] - a["text_active"] == comp.get("vision", 0) + comp.get("vision_projector", 0)
    if comp.get("lm_head"):  # untied: the input embedding is a lookup and is not active
        assert a["active"] == a["text_active"] - comp["embedding"]
    else:  # tied: the shared matrix counts once, as the head
        assert a["active"] == a["text_active"]


def test_mla_reports_configured_kv_heads_and_caches_the_latent():
    c, _, _ = counted("deepseek-ai/DeepSeek-V3-Base")
    row = MATRIX["deepseek-ai/DeepSeek-V3-Base"]
    assert int(row["num_kv_heads"]) == c["num_key_value_heads"] == c["num_attention_heads"]
    # Published cache growth per token (BF16): one latent of kv_lora_rank plus the rotary key per layer.
    assert int(row["layers"]) * (c["kv_lora_rank"] + c["qk_rope_head_dim"]) * 2 == 70_272
