"""Reusable architecture checks: declared fields against verified checkpoint tensor shapes.

An implementation contract derives the tensors a mechanism must have from its configuration fields, following one
named reference implementation. A mechanism without a contract is refused rather than assumed to behave like another
model's. Linear weights are stored as [out, in], the PyTorch convention used by the checkpoints.
"""


class ArchitectureError(ValueError):
    """A declared architecture disagrees with its verified tensor shapes or implementation contract."""


def _positive(v):
    return type(v) is int and v > 0


def linear_chain(ops):
    """Widths through consecutive linear projections [(name, [out, in]), ...] → [in0, out0, out1, ...]."""
    widths = []
    for name, shape in ops:
        if not (isinstance(shape, list) and len(shape) == 2 and all(_positive(d) for d in shape)):
            raise ArchitectureError(f"{name} must be a 2-D linear weight [out, in], got {shape}")
        out, inp = shape
        if widths and inp != widths[-1]:
            raise ArchitectureError(f"{name} takes {inp} inputs but the previous projection produces {widths[-1]}")
        if not widths:
            widths.append(inp)
        widths.append(out)
    if not widths:
        raise ArchitectureError("Empty projection sequence")
    return widths


def compare_shapes(where, expected, actual, *, ordered=False):
    """Every expected tensor present with its exact shape, nothing extra, and (if ordered) in execution order."""
    if not isinstance(actual, dict):
        raise ArchitectureError(f"{where}: tensors must be a mapping of name to shape")
    if missing := [k for k in expected if k not in actual]:
        raise ArchitectureError(f"{where}: missing {missing}")
    if extra := [k for k in actual if k not in expected]:
        raise ArchitectureError(f"{where}: unexpected {extra}")
    if ordered and list(actual) != list(expected):
        raise ArchitectureError(f"{where}: operations out of order {list(actual)}; expected {list(expected)}")
    for name, shape in expected.items():
        got = actual[name]
        if got != shape:
            hint = " (axes reversed)" if isinstance(got, list) and got[::-1] == shape else ""
            raise ArchitectureError(f"{where}: {name} is {got}, implementation expects {shape}{hint}")


# ---- implementation contracts -------------------------------------------------------------------------------


def muse_vision_adapter(text, vision):
    """modeling_muse_glimmer: pixel_shuffle → MuseGlimmerVisionAdapter (fc1, act, fc2, act) → vision_projection."""
    for field in ("hidden_size", "merge_size", "out_hidden_size", "projector_hidden_size"):
        if not _positive(vision.get(field)):
            raise ArchitectureError(f"vision adapter needs a positive {field}")
    merged = vision["hidden_size"] * vision["merge_size"] ** 2  # pixel_shuffle folds merge² patches into channels
    if vision["out_hidden_size"] != merged:
        raise ArchitectureError(f"out_hidden_size {vision['out_hidden_size']} is not the merged patch width {merged}")
    proj = vision["projector_hidden_size"]
    return {
        "vision_adapter.fc1.weight": [proj, vision["out_hidden_size"]],
        "vision_adapter.fc2.weight": [proj, proj],
        "vision_projection.weight": [text["hidden_size"], proj],
    }


VISION_ADAPTERS = {"muse_glimmer_vision": muse_vision_adapter}


def validate_vision_adapter(text, vision):
    """Check the adapter against its contract; return the widths it maps through."""
    adapter = vision.get("block_shapes", {}).get("adapter")
    contract = VISION_ADAPTERS.get(vision.get("model_type"))
    if adapter is None:
        if contract:
            raise ArchitectureError(f"{vision.get('model_type')} needs its adapter tensors in block_shapes.adapter")
        return None
    if contract is None:
        raise ArchitectureError(f"No adapter implementation contract for {vision.get('model_type')}")
    actual = adapter.get("tensors")
    compare_shapes("vision adapter", contract(text, vision), actual, ordered=True)
    widths = linear_chain(list(actual.items()))
    if widths[0] != vision["out_hidden_size"] or widths[-1] != text["hidden_size"]:
        raise ArchitectureError(f"vision adapter maps {widths[0]} → {widths[-1]}, not merged patches → decoder width")
    return widths


def qwen35_gated_deltanet(p):
    """modeling_qwen3_5 Qwen3_5GatedDeltaNet: expected tensors and cached bytes per layer.

    conv_dim = 2·key_dim + value_dim (in_proj_qkv, conv1d); value_dim for z and out_proj; one A_log, dt_bias, a and b
    per value head; norm per value-head width. Cache: recurrent state [value heads, key width, value width] in float32,
    and the conv state padded to the full kernel length in 16 bits.
    """
    need = ("hidden_size", "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
            "linear_value_head_dim", "linear_attn_conv_kernel")  # fmt: skip
    if bad := [f for f in need if not _positive(p.get(f))]:
        raise ArchitectureError(f"Gated DeltaNet needs positive {bad}")
    h, kh, vh = p["hidden_size"], p["linear_num_key_heads"], p["linear_num_value_heads"]
    kd, vd, ck = p["linear_key_head_dim"], p["linear_value_head_dim"], p["linear_attn_conv_kernel"]
    key, value = kh * kd, vh * vd
    conv = 2 * key + value
    tensors = {
        "linear_attn.A_log": [vh],
        "linear_attn.dt_bias": [vh],
        "linear_attn.norm.weight": [vd],
        "linear_attn.conv1d.weight": [conv, 1, ck],
        "linear_attn.in_proj_qkv.weight": [conv, h],
        "linear_attn.in_proj_z.weight": [value, h],
        "linear_attn.in_proj_a.weight": [vh, h],
        "linear_attn.in_proj_b.weight": [vh, h],
        "linear_attn.out_proj.weight": [h, value],
    }
    return tensors, vh * kd * vd * 4 + conv * ck * 2


def fused_delta(p):
    tensors, size = qwen35_gated_deltanet(p)
    for key, pair in (("qkvz", ("qkv", "z")), ("ba", ("b", "a"))):
        width = sum(tensors.pop(f"linear_attn.in_proj_{k}.weight")[0] for k in pair)
        tensors[f"linear_attn.in_proj_{key}.weight"] = [width, p["hidden_size"]]
    return tensors, size


LINEAR_MIXERS = {
    "qwen3_5": qwen35_gated_deltanet,
    "qwen3_5_text": qwen35_gated_deltanet,
    "qwen3_5_moe_text": qwen35_gated_deltanet,
    "qwen3_next": fused_delta,
}


def validate_linear_attention(p, cache):
    """Declared linear-attention fields, tensors and cache bytes must agree for the model's own implementation."""
    layers = p["layer_types"]
    if "linear_attention" not in layers:
        return
    if p.get("model_type") == "qwen4_moe":
        # Pinned Qwen4 uses bf16 convolution buffers, fp32 recurrent state and int64 token history.
        ple = layers.count("linear_attention+ple")
        linear = layers.count("linear_attention") + ple
        full = layers.count("full_attention")
        if linear + full != len(layers) or ple != len(p["per_layer_embeddings"]["source_layer_ids"]):
            raise ArchitectureError("Unsupported sparse attention schedule")
        k = p["linear_num_key_heads"] * p["linear_key_head_dim"]
        v = p["linear_num_value_heads"] * p["linear_value_head_dim"]
        fixed = linear * ((2 * k + v) * p["linear_conv_kernel"] * 2 + v * p["linear_key_head_dim"] * 4)
        width = p["hidden_size"] * p["hyper_connection_multiplier"]
        history = (p["ple_conv_kernel_size"] - 1) * p["ngram_size"]
        fixed += ple * (width * history * 2 + (p["ngram_size"] - 1) * 8)
        ratio = p["indexer_compress_ratio"]
        index = p["indexer_kv_heads"] * p["indexer_head_dim"] * 2
        fixed += full * ratio * (index + 4 * int(p["head_dim"] * p["rope"]["partial_rotary_factor"]))
        grow = full * (4 * p["num_kv_heads"] * p["head_dim"] + index / ratio)
        if cache != dict(grow=grow, fixed=fixed, window=0, window_full=0):
            raise ArchitectureError(f"Sparse cache differs from expected {fixed} fixed and {grow} per token")
        return
    contract = LINEAR_MIXERS.get(p.get("model_type"))
    if contract is None:
        raise ArchitectureError(f"No linear-attention implementation contract for {p.get('model_type')}")
    expected, per_layer = contract(p)
    # Older summary fields must restate the contract's inputs, never contradict them.
    for summary, field in (
        ("linear_attn_num_heads", "linear_num_value_heads"),
        ("linear_head_dim", "linear_value_head_dim"),
    ):
        if summary in p and p[summary] != p[field]:
            raise ArchitectureError(f"{summary} {p[summary]} disagrees with {field} {p[field]}")
    mixer = p.get("block_shapes", {}).get("mixers", {}).get("linear_attention", {})
    compare_shapes("linear attention", expected, mixer.get("tensors"))
    linear, full = layers.count("linear_attention"), layers.count("full_attention")
    fixed, grow = linear * per_layer, full * 2 * p["num_kv_heads"] * p["head_dim"] * 2
    if cache.get("fixed") != fixed or cache.get("grow") != grow or cache.get("window") or cache.get("window_full"):
        raise ArchitectureError(f"cache {cache} disagrees with fixed {fixed} and growth {grow} bytes per token")
