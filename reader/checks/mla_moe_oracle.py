"""Independent tensor oracle for DeepSeek-style MLA + MoE checkpoints (with optional MTP and Pixtral vision).

Predicts every stored tensor (name, shape, dtype) from the raw configuration alone, plus a reviewed storage layout
for the checkpoint (how FP8 weights are scaled, whether experts are packed, which serialized buffers exist). It never
reads the ArchWatch extractor's conclusions, the generated YAML or the rendered HTML, so agreement with the raw
safetensors header inventory is an independent confirmation of the architecture the Reader draws.

Storage layouts (reviewed against each checkpoint's quantization_config and headers, see LAYOUTS):
  bf16                 everything BF16 (router bias F32)
  fp8_block            FP8 E4M3 linear weights with F32 weight_scale_inv of shape ceil(out/128) × ceil(in/128)
  fp8_tensor_packed    FP8 linear weights with per-tensor BF16 weight_scale_inv and activation_scale; routed
                       experts stored packed (gate_up_proj [E, 2·I, H], down_proj [E, H, I]) with per-expert scales
"""

from __future__ import annotations

from math import ceil, prod

LAYOUTS = {
    # checkpoint: (layout, documented artifacts {pattern: reason})
    "zai-org/GLM-4.7-Flash": ("bf16", {}),
    "moonshotai/Kimi-K2-Base": (
        "fp8_block",
        {
            r"model\.layers\.\d+\.self_attn\.rotary_emb\.inv_freq": "serialized non-persistent rotary buffer (unexplained length)"
        },
    ),
    "deepseek-ai/DeepSeek-V3-Base": ("fp8_block", {}),
    "deepseek-ai/DeepSeek-V2-Lite": ("bf16", {}),
    "mistralai/Mistral-Small-4-119B-2603": ("fp8_tensor_packed", {}),
    # Popular-models wave 1 (same storage layouts as the reviewed checkpoints of their families, checked per header).
    "deepseek-ai/DeepSeek-R1": ("fp8_block", {}),
    "deepseek-ai/DeepSeek-V3": ("fp8_block", {}),
    "moonshotai/Kimi-K2-Instruct": (
        "fp8_block",
        {
            r"model\.layers\.\d+\.self_attn\.rotary_emb\.inv_freq": "serialized non-persistent rotary buffer (unexplained length)"
        },
    ),
}


def predict(config: dict, layout: str):
    """{name: (shape, dtype, kind)} with kind in weight/scale; plus logical parameter totals."""
    text = config.get("text_config", config)
    wrapped = "text_config" in config
    prefix = "language_model.model." if wrapped else "model."
    head_name = "language_model.lm_head.weight" if wrapped else "lm_head.weight"
    h, n, heads, V = text["hidden_size"], text["num_hidden_layers"], text["num_attention_heads"], text["vocab_size"]
    nope, rope, v = text["qk_nope_head_dim"], text["qk_rope_head_dim"], text["v_head_dim"]
    q_rank, kv_rank = text.get("q_lora_rank"), text["kv_lora_rank"]
    E, k_active = text["n_routed_experts"], text["num_experts_per_tok"]
    ei, shared = text["moe_intermediate_size"], text.get("n_shared_experts") or 0
    dense_i, dense = text["intermediate_size"], text.get("first_k_dense_replace", 0)
    mtp = text.get("num_nextn_predict_layers", 0) or 0
    biased = text.get("topk_method") == "noaux_tc"
    out: dict[str, tuple] = {}
    fp8 = layout.startswith("fp8")

    def add(name, shape, dtype="BF16", kind="weight"):
        out[name] = (list(shape), dtype, kind)

    def linear(name, o, i):
        """A quantizable linear weight (and its scales under the layout)."""
        if not fp8:
            add(name, [o, i])
            return
        add(name, [o, i], "F8_E4M3")
        base = name.removesuffix(".weight")
        if layout == "fp8_block":
            add(base + ".weight_scale_inv", [ceil(o / 128), ceil(i / 128)], "F32", "scale")
        else:
            add(base + ".weight_scale_inv", [], "BF16", "scale")
            add(base + ".activation_scale", [], "BF16", "scale")

    def decoder_layer(i):
        p = f"{prefix}layers.{i}."
        add(p + "input_layernorm.weight", [h])
        add(p + "post_attention_layernorm.weight", [h])
        if q_rank:
            linear(p + "self_attn.q_a_proj.weight", q_rank, h)
            add(p + "self_attn.q_a_layernorm.weight", [q_rank])
            linear(p + "self_attn.q_b_proj.weight", heads * (nope + rope), q_rank)
        else:
            linear(p + "self_attn.q_proj.weight", heads * (nope + rope), h)
        linear(p + "self_attn.kv_a_proj_with_mqa.weight", kv_rank + rope, h)
        add(p + "self_attn.kv_a_layernorm.weight", [kv_rank])
        linear(p + "self_attn.kv_b_proj.weight", heads * (nope + v), kv_rank)
        linear(p + "self_attn.o_proj.weight", h, heads * v)
        if i < dense:
            for proj, o, ii in (("gate", dense_i, h), ("up", dense_i, h), ("down", h, dense_i)):
                linear(p + f"mlp.{proj}_proj.weight", o, ii)
            return
        add(p + "mlp.gate.weight", [E, h])
        if biased:
            add(p + "mlp.gate.e_score_correction_bias", [E], "F32")
        if layout == "fp8_tensor_packed":
            add(p + "mlp.experts.gate_up_proj", [E, 2 * ei, h], "F8_E4M3")
            add(p + "mlp.experts.down_proj", [E, h, ei], "F8_E4M3")
            for t in ("gate_up_proj", "down_proj"):
                add(p + f"mlp.experts.{t}_scale_inv", [E, 1, 1], "BF16", "scale")
                add(p + f"mlp.experts.{t}_activation_scale", [E], "BF16", "scale")
        else:
            for e in range(E):
                for proj, o, ii in (("gate", ei, h), ("up", ei, h), ("down", h, ei)):
                    linear(p + f"mlp.experts.{e}.{proj}_proj.weight", o, ii)
        si = ei * shared
        for proj, o, ii in (("gate", si, h), ("up", si, h), ("down", h, si)):
            linear(p + f"mlp.shared_experts.{proj}_proj.weight", o, ii)

    add(prefix + "embed_tokens.weight", [V, h])
    add(prefix + "norm.weight", [h])
    if not text.get("tie_word_embeddings", config.get("tie_word_embeddings", False)):
        add(head_name, [V, h])
    for i in range(n):
        decoder_layer(i)
    for i in range(n, n + mtp):
        decoder_layer(i)
        p = f"{prefix}layers.{i}."
        add(p + "enorm.weight", [h])
        add(p + "hnorm.weight", [h])
        add(p + "eh_proj.weight", [h, 2 * h])
        add(p + "embed_tokens.weight", [V, h])
        add(p + "shared_head.norm.weight", [h])
        add(p + "shared_head.head.weight", [V, h])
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
    return out, totals(out, text, n, dense, E, k_active, ei, h, V, prefix, vision=bool(vc))


def totals(out, text, n, dense, E, k_active, ei, h, V, prefix, vision):
    """Logical parameters (scales excluded): main (MTP excluded), MTP, vision, active per token (convention 2)."""
    size = {k: prod(s) for k, (s, _, kind) in out.items() if kind == "weight"}
    is_mtp = lambda k: any(k.startswith(f"{prefix}layers.{i}.") for i in range(n, n + 8))  # noqa: E731
    is_vision = lambda k: k.startswith(("vision_tower.", "multi_modal_projector."))  # noqa: E731
    mtp = sum(v for k, v in size.items() if is_mtp(k))
    vis = sum(v for k, v in size.items() if is_vision(k))
    main = sum(size.values()) - mtp
    active = main - V * h - vis - (n - dense) * (E - k_active) * 3 * ei * h
    return {"main": main, "mtp": mtp, "vision": vis, "active": active}


def compare(config: dict, headers: dict, layout: str, artifacts: dict):
    """Exact comparison: missing, unexpected (beyond documented artifacts) and mismatched tensors, plus totals."""
    import re  # noqa: PLC0415

    want, tot = predict(config, layout)
    have = {k: (list(v["shape"]), v["dtype"]) for k, v in headers.items()}
    documented = {k for k in have if any(re.fullmatch(p, k) for p in artifacts)}
    missing = sorted(set(want) - set(have))
    extra = sorted(set(have) - set(want) - documented)
    wrong = sorted(k for k in set(want) & set(have) if (want[k][0], want[k][1]) != have[k])
    artifact_shapes = sorted({json_shape(have[k]) for k in documented})
    return {
        "predicted": len(want),
        "stored": len(have),
        "documented_artifacts": len(documented),
        "artifact_shapes": artifact_shapes,
        "missing": missing[:10],
        "unexpected": extra[:10],
        "mismatched": wrong[:10],
        "matches": not (missing or extra or wrong),
        "scale_tensors": sum(1 for _, _, kind in want.values() if kind == "scale"),
        "totals": tot,
    }


def json_shape(entry):
    return f"{entry[1]}{entry[0]}"
