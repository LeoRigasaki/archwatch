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


# ---------------------------------------------------------------- whole-checkpoint inventories (Phase 6A)
# An independent accounting of a checkpoint's stored tensors, written from each family's own config and modelling
# code. Every expected shape is derived from config values; any unknown tensor, shape mismatch or unsupported
# quantization raises. Shares no code with archwatch.weights, so agreement between the two is a real check.


def _numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def _mxfp4(config, name, packed, scales):
    """Logical element count of an mxfp4-pack-quantized weight, after checking the packing and its scales."""
    q = config.get("quantization_config") or {}
    groups = list((q.get("config_groups") or {}).values())
    w = groups[0]["weights"] if len(groups) == 1 else {}
    if not (
        q.get("quant_method") == "compressed-tensors"
        and q.get("format") == "mxfp4-pack-quantized"
        and w.get("num_bits") == 4
        and w.get("type") == "float"
        and w.get("strategy") == "group"
        and w.get("scale_dtype") == "torch.uint8"
    ):
        raise ValueError(f"{name}: unsupported quantization {q.get('format') or q.get('quant_method')}")
    group = w["group_size"]
    if packed["dtype"] != "U8" or scales is None or scales["dtype"] != "U8":
        raise ValueError(f"{name}: packed weight or scale has an unexpected dtype")
    rows, cols = packed["shape"]
    if scales["shape"] != [rows, cols * 2 // group]:
        raise ValueError(f"{name}: {scales['shape']} scales do not match {cols * 2} packed inputs in groups of {group}")
    return rows, cols * 2


def _expect(shapes, key, *dims):
    if shapes.get(key) != list(dims):
        raise ValueError(f"{key}: expected {list(dims)}, got {shapes.get(key)}")


def inventory(config, headers):
    """{components, totals, schedule} for a supported family; raises on anything it cannot account for."""
    kind = config.get("model_type")
    if kind == "lfm3":
        return _lfm3(config, headers)
    if kind in ("kimi_k3", "kimi_k31"):
        return _kimi_k3(config, headers)
    raise ValueError(f"no independent inventory for model_type {kind}")


def _components(headers, rules):
    """Assign every tensor to exactly one component; return {component: params} and the unclaimed names."""
    out, left = {}, []
    for name, entry in headers.items():
        for component, pattern in rules:
            if pattern.search(name):
                out[component] = out.get(component, 0) + _numel(entry["shape"])
                break
        else:
            left.append(name)
    return out, left


def _layers(headers, prefix):
    import re

    found = {}
    for name in headers:
        if m := re.match(re.escape(prefix) + r"(\d+)\.(.+)$", name):
            found.setdefault(int(m.group(1)), set()).add(m.group(2))
    return found


def _lfm3(c, headers):
    import re

    h, heads, kv, hd, ff, n = (
        c[k]
        for k in (
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "intermediate_size",
            "num_hidden_layers",
        )
    )
    if any(v["dtype"] not in ("BF16", "F16", "F32") for v in headers.values()):
        raise ValueError("unsupported quantization: LFM3 stores plain floating-point weights only")
    types = c["layer_types"]
    if len(types) != n or set(types) - {"conv", "full_attention", "sliding_attention"}:
        raise ValueError("layer_types does not describe every decoder layer")
    layers = _layers(headers, "model.layers.")
    if sorted(layers) != list(range(n)):
        raise ValueError(f"tensor layers {sorted(layers)[:3]}… do not cover {n} decoder layers")
    s = lambda name: headers.get(name, {}).get("shape")  # noqa: E731
    schedule = []
    for i in range(n):
        p = f"model.layers.{i}."
        local = {k: s(p + k) for k in layers[i]}
        for norm in ("operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm"):
            _expect(local, norm + ".weight", h)  # sandwich normalization around both branches
        _expect(local, "feed_forward.w1.weight", ff, h)
        _expect(local, "feed_forward.w3.weight", ff, h)
        _expect(local, "feed_forward.w2.weight", h, ff)
        if "conv.in_proj.weight" in local:
            _expect(local, "conv.in_proj.weight", 3 * h, h)  # B, C and x from one projection
            _expect(local, "conv.conv.weight", h, 1, c["conv_L_cache"])  # depthwise causal kernel
            _expect(local, "conv.out_proj.weight", h, h)
            schedule.append("conv")
        else:
            _expect(local, "self_attn.q_proj.weight", heads * hd, h)
            _expect(local, "self_attn.k_proj.weight", kv * hd, h)
            _expect(local, "self_attn.v_proj.weight", kv * hd, h)
            _expect(local, "self_attn.o_proj.weight", h, heads * hd)
            _expect(local, "self_attn.q_norm.weight", hd)
            _expect(local, "self_attn.k_norm.weight", hd)
            _expect(local, "self_attn.gate_proj.weight", heads, h)  # one sigmoid output gate per head
            schedule.append("attention")
        if len(local) != (14 if schedule[-1] == "attention" else 10):
            raise ValueError(f"layer {i}: unaccounted tensors {sorted(local)}")
    if schedule != ["conv" if t == "conv" else "attention" for t in types]:
        raise ValueError("tensor layout disagrees with config layer_types")
    _expect({k: s(k) for k in headers}, "model.embed_tokens.weight", c["vocab_size"], h)
    _expect({k: s(k) for k in headers}, "model.embedding_norm.weight", h)  # applied after the last layer
    if c.get("tie_word_embeddings") is not True or "lm_head.weight" in headers:
        raise ValueError("output head is not tied to the input embedding as configured")
    parts, left = _components(
        headers,
        [
            ("embedding", re.compile(r"^model\.embed_tokens\.")),
            ("final_norm", re.compile(r"^model\.embedding_norm\.")),
            ("attention", re.compile(r"\.self_attn\.")),
            ("short_conv", re.compile(r"\.conv\.")),
            ("ffn", re.compile(r"\.feed_forward\.")),
            ("norms", re.compile(r"_norm\.weight$")),
        ],
    )
    if left:
        raise ValueError(f"unaccounted tensors {left[:5]}")
    total = sum(parts.values())
    return dict(
        components=parts,
        total=total,
        text_total=total,
        vision_total=0,
        mtp=0,
        active=None,  # dense: every stored weight runs; the catalog publishes no separate active figure
        embedding=c["vocab_size"] * h,
        head="tied to the input embedding",
        schedule=[t if t == "conv" else t for t in types],
        tensor_schedule=schedule,
        note="full and sliding attention layers have identical tensors; the window comes from config only",
    )


def _kimi_k3(c, headers):
    import re

    t = c["text_config"]
    h, n, heads = t["hidden_size"], t["num_hidden_layers"], t["num_attention_heads"]
    lin = t["linear_attn_config"]
    full = [i - 1 for i in lin["full_attn_layers"]]  # the config lists decoder layers counting from 1
    kda = [i - 1 for i in lin["kda_layers"]]
    if sorted(full + kda) != list(range(n)):
        raise ValueError("full_attn_layers and kda_layers do not partition the decoder")
    dense = t["first_k_dense_replace"]
    E, K, shared = t["num_experts"], t["num_experts_per_token"], t["num_shared_experts"]
    latent, ew = t["routed_expert_hidden_size"], t["moe_intermediate_size"]
    kh, khd = lin["num_heads"], lin["head_dim"]
    rope, nope, vhd = t["qk_rope_head_dim"], t["qk_nope_head_dim"], t.get("v_head_dim", t["qk_nope_head_dim"])
    dsa = (t.get("dsa_config") or {}) if c.get("model_type") == "kimi_k31" else {}
    if dsa and [i - 1 for i in dsa["dsa_layers"]] != full:
        raise ValueError("DSA indexer layers differ from the full-attention layers")
    layers = _layers(headers, "language_model.model.layers.")
    if sorted(layers) != list(range(n)):
        raise ValueError("tensor layers do not cover the decoder")
    s = lambda name: headers.get(name, {}).get("shape")  # noqa: E731
    schedule, routed, routed_active, unpacked = [], 0, 0, {}
    for i in range(n):
        p = f"language_model.model.layers.{i}."
        local = {k: s(p + k) for k in layers[i]}
        for norm in ("input_layernorm", "post_attention_layernorm", "self_attention_res_norm", "mlp_res_norm"):
            _expect(local, norm + ".weight", h)
        _expect(local, "self_attention_res_proj.weight", 1, h)  # attention-residual mixing (attn_res_block_size)
        _expect(local, "mlp_res_proj.weight", 1, h)
        _expect(local, "self_attn.o_proj.weight", h, heads * vhd)
        _expect(local, "self_attn.g_proj.weight", heads * vhd, h)  # full-rank output gate
        if i in full:
            _expect(local, "self_attn.q_a_proj.weight", t["q_lora_rank"], h)
            _expect(local, "self_attn.q_a_layernorm.weight", t["q_lora_rank"])
            _expect(local, "self_attn.q_b_proj.weight", heads * (nope + rope), t["q_lora_rank"])
            _expect(local, "self_attn.kv_a_proj_with_mqa.weight", t["kv_lora_rank"] + rope, h)
            _expect(local, "self_attn.kv_a_layernorm.weight", t["kv_lora_rank"])
            _expect(local, "self_attn.kv_b_proj.weight", heads * (nope + vhd), t["kv_lora_rank"])
            if dsa:
                ih, ihd = dsa["index_num_heads"], dsa["index_head_dim"]
                _expect(local, "self_attn.indexer.wq_b.weight", ih * ihd, t["q_lora_rank"])
                _expect(local, "self_attn.indexer.wk.weight", ihd, h)
                _expect(local, "self_attn.indexer.weights_proj.weight", ih, h)
                _expect(local, "self_attn.indexer.k_norm.weight", ihd)
                _expect(local, "self_attn.indexer.k_norm.bias", ihd)
            schedule.append("gated_dsa_mla" if dsa else "full_attention_mla")
        else:
            if kh * khd != heads * vhd:
                raise ValueError("KDA width differs from the attention output width")
            for x in "qkv":
                _expect(local, f"self_attn.{x}_proj.weight", kh * khd, h)
                _expect(local, f"self_attn.{x}_conv1d.weight", kh * khd, 1, lin["short_conv_kernel_size"])
            _expect(local, "self_attn.b_proj.weight", kh, h)  # one write strength per head
            _expect(local, "self_attn.f_a_proj.weight", khd, h)  # low-rank decay projection
            _expect(local, "self_attn.f_b_proj.weight", kh * khd, khd)
            _expect(local, "self_attn.dt_bias", kh * khd)  # per channel, per head
            _expect(local, "self_attn.A_log", khd)  # unlike Kimi-Linear's [1, 1, heads, 1]
            _expect(local, "self_attn.o_norm.weight", khd)
            schedule.append("kda_linear")
        if i < dense:
            _expect(local, "mlp.gate_proj.weight", t["intermediate_size"], h)
            _expect(local, "mlp.up_proj.weight", t["intermediate_size"], h)
            _expect(local, "mlp.down_proj.weight", h, t["intermediate_size"])
            continue
        m = "block_sparse_moe."
        _expect(local, m + "gate.weight", E, h)
        _expect(local, m + "gate.e_score_correction_bias", E)
        # Experts run in a smaller latent width: down into it before routing, back up after (weights are [out, in]).
        _expect(local, m + "routed_expert_down_proj.weight", latent, h)
        _expect(local, m + "routed_expert_up_proj.weight", h, latent)
        _expect(local, m + "routed_expert_norm.weight", latent)
        # The checkpoint fuses the configured shared experts into one block of their combined width.
        _expect(local, m + "shared_experts.gate_proj.weight", shared * ew, h)
        _expect(local, m + "shared_experts.up_proj.weight", shared * ew, h)
        _expect(local, m + "shared_experts.down_proj.weight", h, shared * ew)
        ids = {int(x.split(".")[2]) for x in local if x.startswith(m + "experts.")}
        if ids != set(range(E)):
            raise ValueError(f"layer {i}: {len(ids)} routed experts stored, config says {E}")
        per = 0
        for e in range(E):
            for w, dims in (("w1", (ew, latent)), ("w3", (ew, latent)), ("w2", (latent, ew))):
                key = f"{m}experts.{e}.{w}."
                rows, cols = _mxfp4(
                    t, p + key, headers[p + key + "weight_packed"], headers.get(p + key + "weight_scale")
                )
                if (rows, cols) != dims:
                    raise ValueError(f"{p + key}: unpacked {(rows, cols)}, expected {dims}")
                unpacked[p + key + "weight_packed"] = rows * cols
                per += rows * cols
        routed += per
        routed_active += per * K // E
    if schedule != [
        ("gated_dsa_mla" if dsa else "full_attention_mla") if i in full else "kda_linear" for i in range(n)
    ]:
        raise ValueError("schedule mismatch")
    flat = {k: s(k) for k in headers}
    _expect(flat, "language_model.model.embed_tokens.weight", t["vocab_size"], h)
    _expect(flat, "language_model.lm_head.weight", t["vocab_size"], h)  # an untied head
    if c.get("tie_word_embeddings") or t.get("tie_word_embeddings"):
        raise ValueError("config ties embeddings but the checkpoint stores a separate head")
    if t.get("num_nextn_predict_layers") or any(re.search(r"mtp|nextn", k) for k in headers):
        raise ValueError("multi-token prediction weights are not modelled for this family")
    counted = {k: unpacked.get(k, _numel(v["shape"])) for k, v in headers.items() if not k.endswith(".weight_scale")}
    parts = {}
    rules = [
        ("embedding", r"^language_model\.model\.embed_tokens\."),
        ("lm_head", r"^language_model\.lm_head\."),
        ("vision", r"^(vision_tower|mm_projector)\."),
        ("routed_experts", r"\.block_sparse_moe\.experts\."),
        ("moe_router_latent_shared", r"\.block_sparse_moe\."),
        ("dense_mlp", r"\.mlp\.(gate|up|down)_proj\."),
        ("attention", r"\.self_attn\."),
        ("norms_residual_mixing", r"(layernorm|_res_norm|_res_proj|\.norm)\.weight$"),
    ]
    for k, v in counted.items():
        for comp, pat in rules:
            if re.search(pat, k):
                parts[comp] = parts.get(comp, 0) + v
                break
        else:
            raise ValueError(f"unaccounted tensor {k}")
    total = sum(parts.values())
    text = total - parts["vision"]
    embedding = t["vocab_size"] * h
    # Counting convention 2: unselected experts, MTP, the input embedding and the vision tower are not active.
    active = text - routed + routed_active - embedding
    return dict(
        components=parts,
        total=total,
        text_total=text,
        vision_total=parts["vision"],
        mtp=0,
        routed_experts=routed,
        active=active,
        active_non_embedding=active - parts["lm_head"],
        embedding=embedding,
        head="separate output projection",
        schedule=schedule,
        shared_experts=f"{shared} configured, stored fused as one {shared * ew}-wide block",
        quantization="routed experts mxfp4 (4-bit, group 32, uint8 scales); everything else BF16 or F32",
        scale_tensors=sum(1 for k in headers if k.endswith(".weight_scale")),
    )
