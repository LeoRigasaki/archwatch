"""Independent state sizing and input-shape checks for hybrid decoders, before Reader admission."""


def state_layout(config, shapes):
    """Validate one recurrent layer. Shapes use local weight names. No inferred runtime precision."""
    h = config["hidden_size"]

    def expect(key, *dims):
        if shapes.get(key) != list(dims):
            raise ValueError(f"{key}: expected {dims}, got {shapes.get(key)}")

    if config.get("model_type") == "kimi_linear":
        linear = config["linear_attn_config"]
        heads, key, kernel = linear["num_heads"], linear["head_dim"], linear["short_conv_kernel_size"]
        val = key
        channels = 3 * heads * key
        kind = "kda"
        for prefix in "qkv":
            expect(prefix + "_conv1d.weight", heads * key, 1, kernel)
            expect(prefix + "_proj.weight", heads * key, h)
        expect("b_proj.weight", heads, h)
        expect("o_proj.weight", h, heads * val)
        expect("dt_bias", heads * key)
        expect("A_log", 1, 1, heads, 1)
        expect("o_norm.weight", val)
        for prefix in "fg":
            expect(prefix + "_a_proj.weight", key, h)
            expect(prefix + "_b_proj.weight", heads * key, key)
    elif config.get("model_type") in {"qwen3_next", "qwen3_5_text", "qwen3_5_moe_text"}:
        heads, key, val = (
            config[k] for k in ("linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim")
        )
        kernel = config["linear_conv_kernel_dim"]
        kh = config["linear_num_key_heads"]
        if not kh or heads % kh:
            raise ValueError("incompatible key/value head counts")
        channels = 2 * kh * key + heads * val
        expect("conv1d.weight", channels, 1, kernel)
        expect("out_proj.weight", h, heads * val)
        expect("A_log", heads)
        expect("dt_bias", heads)
        expect("norm.weight", val)
        if config["model_type"] == "qwen3_next":
            kind = "gated_delta_net_fused"
            expect("in_proj_qkvz.weight", channels + heads * val, h)
            expect("in_proj_ba.weight", 2 * heads, h)
        else:
            kind = "gated_delta_net"
            expect("in_proj_qkv.weight", channels, h)
            expect("in_proj_z.weight", heads * val, h)
            for prefix in "ab":
                expect("in_proj_" + prefix + ".weight", heads, h)
    else:
        raise ValueError("unsupported hybrid implementation")
    if min(h, heads, key, val, kernel) <= 0:
        raise ValueError("nonpositive dimension")
    return {
        "mechanism": kind,
        "state": [heads, key, val],
        "state_elements": heads * key * val,
        "conv_channels": channels,
        "kernel": kernel,
        "minimum_history_elements": channels * (kernel - 1),
    }


def verify_decoder(t, headers, schedule):
    """Check decoder dimensions for each layer individually, including routed FFNs."""
    h = t["hidden_size"]
    prefix = "model.language_model." if "model.language_model.embed_tokens.weight" in headers else "model."

    def check(name, *dims):
        if headers.get(name, {}).get("shape") != list(dims):
            raise ValueError(f"{name} requires {dims}")

    check(prefix + "embed_tokens.weight", t["vocab_size"], h)
    check(prefix + "norm.weight", h)
    if not t.get("tie_word_embeddings"):
        check("lm_head.weight", t["vocab_size"], h)
    kimi = t["model_type"] == "kimi_linear"
    for i, kind in enumerate(schedule):
        b = prefix + f"layers.{i}."
        for k in ["input", "post_attention"]:
            check(b + k + "_layernorm.weight", h)
        a = b + "self_attn."
        heads = t["num_attention_heads"]
        if kind == "full_attention":
            w = t["head_dim"]
            for q in "qk":
                check(a + q + "_norm.weight", w)
            check(a + "q_proj.weight", 2 * heads * w, h)
            for k in "kv":
                check(a + k + "_proj.weight", t["num_key_value_heads"] * w, h)
            check(a + "o_proj.weight", h, heads * w)
        if kind == "full_attention_mla":
            d = t["kv_lora_rank"]
            check(a + "q_proj.weight", heads * (t["qk_nope_head_dim"] + t["qk_rope_head_dim"]), h)
            check(a + "kv_a_proj_with_mqa.weight", d + t["qk_rope_head_dim"], h)
            check(a + "kv_b_proj.weight", heads * (t["qk_nope_head_dim"] + t["v_head_dim"]), d)
            check(a + "kv_a_layernorm.weight", d)
            check(a + "o_proj.weight", h, heads * t["v_head_dim"])

        def mlp(base, w, keys=("gate_proj", "down_proj", "up_proj")):
            for j, k in enumerate(keys):
                check(base + k + ".weight", *((h, w) if j == 1 else (w, h)))

        n = t.get("num_experts")
        if not n or i < t.get("first_k_dense_replace", 0):
            mlp(b + "mlp.", t["intermediate_size"])
            continue
        base = b + ("block_sparse_moe." if kimi else "mlp.")
        w = t["moe_intermediate_size"]
        check(base + "gate.weight", n, h)
        if kimi:
            check(base + "gate.e_score_correction_bias", n)
        else:
            check(base + "shared_expert_gate.weight", 1, h)
        mlp(base + ("shared_experts." if kimi else "shared_expert."), t.get("shared_expert_intermediate_size", w))
        if base + "experts.down_proj" in headers:
            check(base + "experts.down_proj", n, h, w)
            check(base + "experts.gate_up_proj", n, 2 * w, h)
        else:
            for j in range(n):
                mlp(base + f"experts.{j}.", w, ("w1", "w2", "w3") if kimi else ("gate_proj", "down_proj", "up_proj"))
