"""Independent oracle for every Gemma qualification checkpoint (Gemma 4, Gemma 4 unified, Gemma 3 text decoders).

From the raw configuration alone it predicts every text-decoder tensor (name, shape, dtype) the pinned Transformers
c23aa74 implementation defines, the KV-sharing mode of each layer, the cache bytes per token and the split of the
stored total. It never reads the ArchWatch extractor's conclusions, a generated YAML or a rendered page; it is
checked against the raw header inventory, which it reads only to compare.

Rules, each from the pinned code (modeling_gemma4.py sha256 5a6c2c0c16b0…, configuration_gemma4.py 24d927959257…,
modeling_gemma4_unified.py 1f52e74891cd…, modeling_gemma3.py 0a3462c621f1…, configuration_gemma3.py 9b641333910c…,
cache_utils.py 97ae441f4316…):
  * Gemma 4 global layers use global_head_dim; they take num_global_key_value_heads only when attention_k_eq_v is
    set (configuration_gemma4.py L207–218), and then store no v_proj (modeling_gemma4.py L1145, L1166–1172).
  * KV sharing: the last num_kv_shared_layers layers "reuse" the K/V of the last earlier layer of the same type
    ("store"); configuration_gemma4.py L223–248. Reuse layers define no k_proj, v_proj, k_norm or v_norm
    (modeling_gemma4.py L1161–1173) and drop them on load if stored (L1574–1579); their cache layer is a dummy that
    stores nothing (cache_utils.py L2213–2219). use_double_wide_mlp doubles the MLP of reuse layers (L1050–1055).
  * Parallel MoE block (enable_moe_block): router (proj, scale, per_expert_scale), experts (gate_up_proj, down_proj)
    and three extra norms per layer (L1343–1348, L1257–1259, L1283–1290).
  * Per-layer inputs (hidden_size_per_layer_input): a packed per-layer embedding, a model projection and its norm
    (L1556–1571) and three tensors per layer (L1336–1341).
  * Every Gemma 4 layer stores a one-value layer_scalar buffer (L1334). Gemma 3 has none, no v_norm, q/k norms with
    learned scale, scaling query_pre_attn_scalar^-0.5 (modeling_gemma3.py L290, L315–316), and a 6-layer schedule
    pattern when layer_types is absent (configuration_gemma3.py L105–111).
  * Cache: keys and values of every non-reuse layer, 16-bit; sliding layers keep sliding_window − 1 positions
    (cache_utils.py L254–257, DynamicSlidingWindowLayer L1679).
"""

from __future__ import annotations

import re
from math import prod

BYTES = 2
GEMMA3_DEFAULTS = {
    "vocab_size": 262_208,
    "query_pre_attn_scalar": 256,
    "sliding_window_pattern": 6,
}  # config L73, L92, L105
NON_TEXT = re.compile(
    r"^(model\.)?(vision_tower|audio_tower|embed_vision|embed_audio|vision_embedder|multi_modal_projector)\."
)


def text_config(config):
    return config.get("text_config", config)


def family(config):
    mt = text_config(config).get("model_type", config.get("model_type"))
    return {"gemma4_text": "gemma4", "gemma4_unified_text": "gemma4", "gemma3_text": "gemma3"}[mt]


def layer_types(t):
    if t.get("layer_types"):
        return list(t["layer_types"])
    k = t.get("sliding_window_pattern", GEMMA3_DEFAULTS["sliding_window_pattern"])
    return ["sliding_attention" if (i + 1) % k else "full_attention" for i in range(t["num_hidden_layers"])]


def sharing_modes(t):
    """configuration_gemma4.py L223–248, transcribed."""
    n, shared, types = t["num_hidden_layers"], t.get("num_kv_shared_layers") or 0, layer_types(t)
    if shared == n:
        return ["reuse"] * n
    first = n - shared
    modes = [None if i < first else "reuse" for i in range(n)]
    if shared:
        rev = types[:first][::-1]
        for k in set(types):
            modes[first - 1 - rev.index(k)] = "store"
    return modes


def layer_dims(t, i):
    """(head width, key-value heads, values from keys) of layer i."""
    full = layer_types(t)[i] == "full_attention"
    if "global_head_dim" in t and full:
        k_eq_v = bool(t.get("attention_k_eq_v"))
        kv = (
            t["num_global_key_value_heads"]
            if k_eq_v and t.get("num_global_key_value_heads") is not None
            else t["num_key_value_heads"]
        )
        return t["global_head_dim"], kv, k_eq_v
    return t["head_dim"], t["num_key_value_heads"], False


def predict(config):
    """{tensor: (shape, dtype)} the implementation defines for the text decoder, plus the names it drops on load."""
    t, fam = text_config(config), family(config)
    h, n, nh = t["hidden_size"], t["num_hidden_layers"], t["num_attention_heads"]
    V = t.get("vocab_size", GEMMA3_DEFAULTS["vocab_size"] if fam == "gemma3" else None)
    if fam == "gemma4":
        pre = "model.language_model."
    else:
        pre = "language_model.model." if "text_config" in config else "model."
    out, ignored = {}, set()

    def add(name, shape):
        out[pre + name] = (list(shape), "BF16")

    add("embed_tokens.weight", [V, h])
    add("norm.weight", [h])
    ple = t.get("hidden_size_per_layer_input") or 0
    if ple:
        add("embed_tokens_per_layer.weight", [t["vocab_size_per_layer_input"], n * ple])
        add("per_layer_model_projection.weight", [n * ple, h])
        add("per_layer_projection_norm.weight", [ple])
    modes = sharing_modes(t) if fam == "gemma4" else [None] * n
    for i in range(n):
        p = f"layers.{i}."
        d, kv, k_eq_v = layer_dims(t, i)
        for norm in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            add(p + norm + ".weight", [h])
        add(p + "self_attn.q_proj.weight", [nh * d, h])
        add(p + "self_attn.q_norm.weight", [d])
        add(p + "self_attn.o_proj.weight", [h, nh * d])
        kv_names = ["self_attn.k_proj.weight", "self_attn.k_norm.weight"] + (
            [] if k_eq_v else ["self_attn.v_proj.weight"]
        )
        add(p + "self_attn.k_proj.weight", [kv * d, h])
        add(p + "self_attn.k_norm.weight", [d])
        if not k_eq_v:
            add(p + "self_attn.v_proj.weight", [kv * d, h])
        if modes[i] == "reuse":  # defined by the checkpoint's files, dropped by the implementation (L1574–1579)
            ignored |= {pre + p + x for x in kv_names}
        f = t["intermediate_size"] * (2 if t.get("use_double_wide_mlp") and modes[i] == "reuse" else 1)
        add(p + "mlp.gate_proj.weight", [f, h])
        add(p + "mlp.up_proj.weight", [f, h])
        add(p + "mlp.down_proj.weight", [h, f])
        if fam == "gemma4":
            add(p + "layer_scalar", [1])
        if t.get("enable_moe_block"):
            E, mi = t["num_experts"], t["moe_intermediate_size"]
            add(p + "router.proj.weight", [E, h])
            add(p + "router.scale", [h])
            add(p + "router.per_expert_scale", [E])
            add(p + "experts.gate_up_proj", [E, 2 * mi, h])
            add(p + "experts.down_proj", [E, h, mi])
            for norm in ("post_feedforward_layernorm_1", "post_feedforward_layernorm_2", "pre_feedforward_layernorm_2"):
                add(p + norm + ".weight", [h])
        if ple:
            add(p + "per_layer_input_gate.weight", [ple, h])
            add(p + "per_layer_projection.weight", [h, ple])
            add(p + "post_per_layer_input_norm.weight", [h])
    return out, ignored, pre


def cache(config):
    t = text_config(config)
    modes = sharing_modes(t) if family(config) == "gemma4" else [None] * t["num_hidden_layers"]
    grow = windowed = 0
    for i, kind in enumerate(layer_types(t)):
        if modes[i] == "reuse":
            continue  # a dummy cache layer: stores nothing
        d, kv, _ = layer_dims(t, i)
        per = BYTES * 2 * kv * d  # keys and values are both stored, also when values = keys
        if kind == "sliding_attention":
            windowed += per
        else:
            grow += per
    return {"grow": grow, "window": t["sliding_window"] - 1, "windowed": windowed}


def compare(config, headers):
    want, ignored, pre = predict(config)
    have = {k: (list(v["shape"]), v["dtype"]) for k, v in headers.items()}
    text = {k: v for k, v in have.items() if k.startswith(pre)}
    other = {k: v for k, v in have.items() if not k.startswith(pre)}
    missing = sorted(set(want) - set(text))
    extra = sorted(set(text) - set(want))
    wrong = sorted(k for k in set(want) & set(text) if want[k] != text[k])
    unexplained = sorted(k for k in other if not NON_TEXT.match(k))
    size = lambda names: sum(prod(have[k][0]) for k in names)  # noqa: E731
    buffers = [k for k in text if k.endswith(".layer_scalar")]
    t = text_config(config)
    towers = {}
    for k in other:
        m = NON_TEXT.match(k)
        if m:
            towers[m.group(2)] = towers.get(m.group(2), 0) + prod(have[k][0])
    split = {
        "stored_total": size(have),
        "text_stored": size(text),
        "non_text": towers,
        "buffers": size(buffers),
        "stored_unused_by_implementation": size(ignored & set(text)),
        "text_learned_used": size(text) - size(buffers) - size(ignored & set(text)),
    }
    if t.get("enable_moe_block"):
        E, k, experts = t["num_experts"], t["top_k_experts"], size([x for x in text if ".experts." in x])
        split["routed_expert_params"] = experts
        split["text_active_per_token"] = split["text_learned_used"] - experts * (E - k) // E
    if t.get("hidden_size_per_layer_input"):
        split["per_layer_embedding"] = size([pre + "embed_tokens_per_layer.weight"])
        split["text_without_per_layer_embedding"] = split["text_learned_used"] - split["per_layer_embedding"]
    modes = sharing_modes(t) if family(config) == "gemma4" else [None] * t["num_hidden_layers"]
    return {
        "family": family(config),
        "predicted_text": len(want),
        "stored_text": len(text),
        "missing": missing[:10],
        "unexpected": extra[:10],
        "mismatched": wrong[:10],
        "unexplained_non_text": unexplained[:10],
        "matches": not (missing or extra or wrong or unexplained),
        "layer_types": layer_types(t),
        "sharing_modes": modes,
        "reuse_layers": [i for i, m in enumerate(modes) if m == "reuse"],
        "store_layers": [i for i, m in enumerate(modes) if m == "store"],
        "cache": cache(config),
        "split": split,
    }
