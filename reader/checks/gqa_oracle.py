"""Independent tensor oracle for grouped-query-attention checkpoints (dense SwiGLU or softmax top-k MoE, optional
Pixtral vision tower).

Predicts every stored tensor (name, shape, dtype) from the raw configuration alone; it never reads the ArchWatch
extractor's conclusions, the generated YAML or the rendered HTML. Agreement with the raw safetensors header
inventory is an independent confirmation of what the Reader draws. Layouts (reviewed per checkpoint):
  separate     q_proj, k_proj, v_proj and gate_proj, up_proj (Llama, Mistral, Qwen3-MoE experts)
  fused        qkv_proj and gate_up_proj (Phi-3)
"""

from __future__ import annotations

import re
from math import prod

LAYOUTS = {
    "meta-llama/Meta-Llama-3-8B-Instruct": "separate",
    "Qwen/Qwen3-30B-A3B": "separate",
    "Qwen/Qwen3-235B-A22B": "separate",
    "Qwen/Qwen3-Coder-30B-A3B-Instruct": "separate",
    "microsoft/phi-4": "fused",
    "mistralai/Mistral-Small-3.1-24B-Instruct-2503": "separate",
}


def predict(config: dict, layout: str):
    text = config.get("text_config", config)
    wrapped = "text_config" in config
    prefix = "language_model.model." if wrapped else "model."
    head = "language_model.lm_head.weight" if wrapped else "lm_head.weight"
    h, n, V = text["hidden_size"], text["num_hidden_layers"], text["vocab_size"]
    nh, nkv = text["num_attention_heads"], text["num_key_value_heads"]
    d = text.get("head_dim") or h // nh
    out = {}

    def add(name, shape):
        out[name] = (list(shape), "BF16")

    add(prefix + "embed_tokens.weight", [V, h])
    add(prefix + "norm.weight", [h])
    if not config.get("tie_word_embeddings", text.get("tie_word_embeddings", False)):
        add(head, [V, h])
    moe = "num_experts" in text
    for i in range(n):
        p = f"{prefix}layers.{i}."
        add(p + "input_layernorm.weight", [h])
        add(p + "post_attention_layernorm.weight", [h])
        if layout == "fused":
            add(p + "self_attn.qkv_proj.weight", [nh * d + 2 * nkv * d, h])
        else:
            add(p + "self_attn.q_proj.weight", [nh * d, h])
            add(p + "self_attn.k_proj.weight", [nkv * d, h])
            add(p + "self_attn.v_proj.weight", [nkv * d, h])
        add(p + "self_attn.o_proj.weight", [h, nh * d])
        if text.get("model_type") in ("qwen3", "qwen3_moe"):  # per-head QK-norm (Qwen3 attention)
            add(p + "self_attn.q_norm.weight", [d])
            add(p + "self_attn.k_norm.weight", [d])
        if moe:
            E, ei = text["num_experts"], text["moe_intermediate_size"]
            add(p + "mlp.gate.weight", [E, h])
            for e in range(E):
                add(p + f"mlp.experts.{e}.gate_proj.weight", [ei, h])
                add(p + f"mlp.experts.{e}.up_proj.weight", [ei, h])
                add(p + f"mlp.experts.{e}.down_proj.weight", [h, ei])
        elif layout == "fused":
            f = text["intermediate_size"]
            add(p + "mlp.gate_up_proj.weight", [2 * f, h])
            add(p + "mlp.down_proj.weight", [h, f])
        else:
            f = text["intermediate_size"]
            add(p + "mlp.gate_proj.weight", [f, h])
            add(p + "mlp.up_proj.weight", [f, h])
            add(p + "mlp.down_proj.weight", [h, f])
    vc = config.get("vision_config")
    if vc:
        vh, vi, ps, ch = vc["hidden_size"], vc["intermediate_size"], vc["patch_size"], vc["num_channels"]
        m = config["spatial_merge_size"]
        add("vision_tower.patch_conv.weight", [vh, ch, ps, ps])
        add("vision_tower.ln_pre.weight", [vh])
        for i in range(vc["num_hidden_layers"]):
            p = f"vision_tower.transformer.layers.{i}."
            for proj in ("q", "k", "v", "o"):
                add(p + f"attention.{proj}_proj.weight", [vh, vh])
            add(p + "attention_norm.weight", [vh])
            add(p + "ffn_norm.weight", [vh])
            add(p + "feed_forward.gate_proj.weight", [vi, vh])
            add(p + "feed_forward.up_proj.weight", [vi, vh])
            add(p + "feed_forward.down_proj.weight", [vh, vi])
        add("multi_modal_projector.norm.weight", [vh])
        add("multi_modal_projector.patch_merger.merging_layer.weight", [vh, vh * m * m])
        add("multi_modal_projector.linear_1.weight", [h, vh])
        add("multi_modal_projector.linear_2.weight", [h, h])
    total = sum(prod(s) for s, _ in out.values())
    active = total
    if moe:
        E, k, ei = text["num_experts"], text["num_experts_per_tok"], text["moe_intermediate_size"]
        active = total - n * (E - k) * 3 * ei * h - V * h  # convention 2: idle experts and the input embedding out
    return out, {"total": total, "active": active}


def compare(config: dict, headers: dict, layout: str):
    want, totals = predict(config, layout)
    have = {k: (list(v["shape"]), v["dtype"]) for k, v in headers.items()}
    missing = sorted(set(want) - set(have))
    extra = sorted(set(have) - set(want))
    wrong = sorted(k for k in set(want) & set(have) if want[k] != have[k])
    return {
        "predicted": len(want),
        "stored": len(have),
        "missing": missing[:10],
        "unexpected": extra[:10],
        "mismatched": wrong[:10],
        "matches": not (missing or extra or wrong),
        "totals": totals,
        "layer_indices": sorted({int(m.group(1)) for k in have if (m := re.search(r"layers\.(\d+)\.", k))})[-1:],
    }
