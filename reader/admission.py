"""Conservative adapter from verified ArchWatch records to offline Reader entries."""

import re
from math import prod

from archwatch.publication import render_cache, render_values
from profile_text import render_profile

TEMPLATE = "Qwen/Qwen3-0.6B-Base"
IGNORED_CONFIG = set(
    "attention_bias attention_dropout bos_token_id eos_token_id initializer_range max_window_layers "
    "rms_norm_eps transformers_version use_cache use_sliding_window".split()
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_qwen(values):
    """Validate the whole block inventory, including norms and tied/untied output."""
    p = values
    n, w, d, f, v = (p[key] for key in ("num_layers", "hidden_size", "head_dim", "ffn_intermediate", "vocab_size"))
    h, k = p["num_attention_heads"], p["num_kv_heads"]
    require(all(type(x) is int and x > 0 for x in (n, w, d, f, v, h, k, p["context_length"])), "Invalid dimensions")
    require(h > k and h % k == 0 and d % 2 == 0, "Incompatible grouped attention")
    require(p["layer_types"] == ["full_attention"] * n, "Unsupported layer schedule")
    require(set(p["rope"]) == {"rope_theta"} and p["rope"]["rope_theta"] > 0, "Unknown RoPE variant")
    require(type(p["tied_embeddings"]) is bool, "Unknown output tying")
    q, kv = h * d, k * d
    attention = {
        "self_attn.q_proj.weight": [q, w],
        "self_attn.k_proj.weight": [kv, w],
        "self_attn.v_proj.weight": [kv, w],
        "self_attn.o_proj.weight": [w, q],
        "self_attn.k_norm.weight": [d],
        "self_attn.q_norm.weight": [d],
        "input_layernorm.weight": [w],
        "post_attention_layernorm.weight": [w],
    }
    ffn = {"mlp.gate_proj.weight": [f, w], "mlp.up_proj.weight": [f, w], "mlp.down_proj.weight": [w, f]}
    table = {"embed_tokens.weight": [v, w], "norm.weight": [w]}
    if not p["tied_embeddings"]:
        table["lm_head.weight"] = [v, w]
    require(
        p["block_shapes"]
        == {
            "mixers": {"full_attention": {"layers": n, "tensors": attention}},
            "ffns": [{"layer_ranges": [[0, n - 1]], "tensors": ffn}],
            "globals": table,
        },
        "Checkpoint tensor shapes or operations differ from the dense template",
    )
    total = n * sum(prod(x) for x in (attention | ffn).values()) + sum(prod(x) for x in table.values())
    require(p["params_total"] == total, "Stored parameter total differs from shapes")
    require(
        p["weight_header_summary"]
        == dict(tensor_count=n * 11 + len(table), skipped_buffer_tensors=0, skipped_scale_tensors=0),
        "Unexpected tensor inventory",
    )


def compile_record(record, diagram):
    mid, sha = record["id"], record["source_commit"]
    require(re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", mid, re.ASCII), "Invalid repository ID")
    require(re.fullmatch("[a-f0-9]{40}", sha), "Pin a full source revision")
    require(record["review_queue"] == [], "Resolve the verifier review queue")
    p = render_values(record)
    # The pipeline records which configuration file the checkpoint ships; links must name that file.
    p["config_file"] = record.get("config_file", "config.json")
    require(p["config_file"] in ("config.json", "params.json"), "Unrecognized configuration file")
    family = FAMILIES.get(p.get("model_type"))
    require(family is not None, "Needs a reviewed model-family adapter")
    return family(record, p, diagram)


def compile_qwen3(record, p, diagram):
    mid, sha = record["id"], record["source_commit"]
    ref = next(r for r in diagram["models"] if r["id"] == TEMPLATE)
    require(
        set(p) == set(ref["p"]) | {"parameter_components", "weight_header_summary", "layer_pattern_per_layer"},
        "Unexpected or missing fields",
    )
    for key in ("decoder_type", "attention_type", "activation", "ffn_gated", "qk_norm", "released_weights_format"):
        require(p[key] == ref["p"][key], f"Unsupported {key}")
    coverage = record["config_coverage"]
    require(not set(coverage["unconsumed"]) - IGNORED_CONFIG, "Unrecognized configuration keys")
    checks = {c["field"]: c for c in record["checks"]}
    require(
        all(checks[k]["value"] == v for k, v in p.items() if k != "config_file"),
        "Published fields differ from verifier decisions",
    )
    require(record["weight_layer_kinds"] == p["layer_pattern_per_layer"], "Weight layer mismatch")
    check_qwen(p)
    require(record["params"]["counted_from_weights"]["total"] == p["params_total"], "Weight count mismatch")
    url = f"https://huggingface.co/{mid}"
    publisher, title = mid.split("/")
    model = dict(
        id=mid,
        title=title,
        publisher=publisher,
        reference=True,
        source_commit=sha,
        diagram_commit=sha,
        source_url=f"{url}/tree/{sha}",
        config=f"{url}/blob/{sha}/{p['config_file']}",
        card=f"{url}/blob/{sha}/README.md",
        pub={k: v for k, v in p.items() if not isinstance(v, (list, dict))},
        layers=p["layer_types"],
        context=p["context_length"],
        params={"total": p["params_total"]},
        bench=[],
        cache=dict(fixed=0, window=0, window_full=0, grow=4 * p["head_dim"] * p["num_kv_heads"] * p["num_layers"]),
        profile=dict(
            intro=f"{p['num_layers']} dense Qwen3 layers with grouped-query attention and SwiGLU.",
            use=f"Each KV head serves {p['num_attention_heads'] // p['num_kv_heads']} query heads.",
            risk="Structural preview only. Capabilities and evaluation results have not been reviewed.",
            reason="",
            tools="",
            input="Text",
        ),
    )
    # Reuse only concept definitions. No inherited model claims, scores or token predictions.
    return model, dict(id=mid, sha=sha, p={k: p[k] for k in ref["p"]}, dense=0, extra=False, tags=ref["tags"])


# ---------------------------------------------------------------- glm4_moe_lite (reviewed family adapter)

GLM_FIELDS = set(
    "activation attention_type block_shapes config_file context_length decoder_type dense_ffn_intermediate "
    "dense_layers ffn_gated head_dim hidden_size layer_pattern_per_layer layer_type_counts layer_types "
    "mla_cached_width_per_token mla_kv_lora_rank mla_q_lora_rank mla_qk_rope_head_dim model_type "
    "moe_active_experts moe_expert_intermediate moe_num_experts moe_routing moe_shared_expert_intermediate "
    "moe_shared_experts num_attention_heads num_kv_heads num_layers num_mtp_layers parameter_components "
    "params_active params_active_non_embedding params_mtp params_total released_weights_format rope "
    "tied_embeddings v_head_dim vocab_size weight_header_summary".split()
)
# Config keys this family reads without a published field: token IDs only.
GLM_IGNORED_CONFIG = IGNORED_CONFIG | {"pad_token_id"}
# Pinned reference implementation (the model card's Transformers commit). Line numbers were read from it.
GLM_REFERENCE = (
    "https://github.com/huggingface/transformers/blob/76732b4e7120808ff989edbd16401f61fa6a0afa/"
    "src/transformers/models/glm4_moe_lite/modeling_glm4_moe_lite.py"
)


def glm_shapes(p):
    """The whole block inventory of an MLA + MoE (+ MTP) decoder, from its dimensions alone."""
    h, heads, n, k = p["hidden_size"], p["num_attention_heads"], p["num_layers"], p["dense_layers"]
    rope, qk, v = p["mla_qk_rope_head_dim"], p["head_dim"], p["v_head_dim"]
    q, kv, e, ei = p["mla_q_lora_rank"], p["mla_kv_lora_rank"], p["moe_num_experts"], p["moe_expert_intermediate"]
    si, di = p["moe_shared_expert_intermediate"] * p["moe_shared_experts"], p["dense_ffn_intermediate"]
    attention = {
        "input_layernorm.weight": [h],
        "post_attention_layernorm.weight": [h],
        "self_attn.q_a_proj.weight": [q, h],
        "self_attn.q_a_layernorm.weight": [q],
        "self_attn.q_b_proj.weight": [heads * qk, q],
        "self_attn.kv_a_proj_with_mqa.weight": [kv + rope, h],
        "self_attn.kv_a_layernorm.weight": [kv],
        "self_attn.kv_b_proj.weight": [heads * (qk - rope + v), kv],
        "self_attn.o_proj.weight": [h, heads * v],
    }
    dense = {"mlp.gate_proj.weight": [di, h], "mlp.up_proj.weight": [di, h], "mlp.down_proj.weight": [h, di]}
    router = {"mlp.gate.weight": [e, h], "mlp.gate.e_score_correction_bias": [e]}
    shared = {
        "mlp.shared_experts.gate_proj.weight": [si, h],
        "mlp.shared_experts.up_proj.weight": [si, h],
        "mlp.shared_experts.down_proj.weight": [h, si],
    }
    globals_ = {"embed_tokens.weight": [p["vocab_size"], h], "norm.weight": [h]}
    if not p["tied_embeddings"]:
        globals_["lm_head.weight"] = [p["vocab_size"], h]
    blocks = {
        "mixers": {"full_attention_mla": {"layers": n, "tensors": attention}},
        "ffns": [
            {"layer_ranges": [[0, k - 1]], "tensors": dense},
            {"layer_ranges": [[k, n - 1]], "tensors": router | shared},
        ],
        "globals": globals_,
    }
    size = {
        name: sum(prod(x) for x in group.values())
        for name, group in (("attention", attention), ("dense", dense), ("router", router), ("shared", shared))
    }
    norms = 2 * h
    size["attention"] -= norms  # the two decoder norms are counted under norms, the q/kv norms under attention
    routed = e * 3 * ei * h
    vocab_rows = p["vocab_size"] * h
    moe_layer = size["attention"] + norms + size["router"] + size["shared"] + routed
    components = {
        "attention_or_linear_mixer": n * size["attention"],
        "dense_ffn": k * size["dense"],
        "embedding": vocab_rows,
        "lm_head": 0 if p["tied_embeddings"] else vocab_rows,
        "moe_router": (n - k) * size["router"],
        "moe_shared_experts": (n - k) * size["shared"],
        "moe_routed_experts": (n - k) * routed,
        "norms": n * norms + h,
        # MTP: one more MLA + MoE layer, its enorm/hnorm/eh_proj, and its own embedding and shared head copies.
        "auxiliary": p["num_mtp_layers"] * (moe_layer + 2 * h + h * 2 * h + vocab_rows + h + vocab_rows),
    }
    tensors = 3 + n * len(attention) + k * len(dense) + (n - k) * (len(router) + len(shared) + 3 * e)
    tensors += p["num_mtp_layers"] * (len(attention) + len(router) + len(shared) + 3 * e + 6)
    total = sum(v for key, v in components.items() if key != "auxiliary")
    head = components["lm_head"] or vocab_rows
    active = (
        total
        - vocab_rows
        + (vocab_rows if p["tied_embeddings"] else 0)
        - (n - k) * (e - p["moe_active_experts"]) * 3 * ei * h
    )
    return blocks, components, tensors, total, active, head


def check_glm4_moe_lite(p):
    """Validate the complete inventory and every parameter component against the header-derived record."""
    n, k = p["num_layers"], p["dense_layers"]
    ints = (
        "num_layers",
        "hidden_size",
        "num_attention_heads",
        "num_kv_heads",
        "head_dim",
        "v_head_dim",
        "vocab_size",
        "context_length",
        "mla_q_lora_rank",
        "mla_kv_lora_rank",
        "mla_qk_rope_head_dim",
        "moe_num_experts",
        "moe_active_experts",
        "moe_expert_intermediate",
        "moe_shared_experts",
        "moe_shared_expert_intermediate",
        "dense_ffn_intermediate",
        "num_mtp_layers",
    )
    require(all(type(p[x]) is int and p[x] > 0 for x in ints), "Invalid dimensions")
    require(type(k) is int and 0 < k < n, "Expected leading dense layers followed by MoE layers")
    require(p["layer_types"] == ["full_attention_mla"] * n, "Unsupported layer schedule")
    require(p["layer_pattern_per_layer"] == ["mla"] * n, "Weight layer kinds must all be MLA")
    require(
        p["attention_type"] == "MLA" and p["num_kv_heads"] == p["num_attention_heads"],
        "Expected MLA with one latent per token",
    )
    require(p["head_dim"] > p["mla_qk_rope_head_dim"], "Query/key width must include a non-rotary part")
    require(p["decoder_type"] == "MoE" and p["activation"] == "silu" and p["ffn_gated"] is True, "Expected SwiGLU MoE")
    require(p["moe_active_experts"] < p["moe_num_experts"], "Active experts must be a subset")
    require(
        p["released_weights_format"] == "bfloat16" and type(p["tied_embeddings"]) is bool,
        "Unsupported weight format or tying",
    )
    require(
        set(p["rope"]) <= {"rope_theta", "partial_rotary_factor"}
        and p["rope"]["rope_theta"] > 0
        and p["rope"].get("partial_rotary_factor", 1.0) == 1.0,
        "Unknown RoPE variant",
    )
    routing = p["moe_routing"]
    require(
        routing.get("topk_method") == "noaux_tc" and routing.get("n_group") == 1 and routing.get("topk_group") == 1,
        "Expected ungrouped bias-adjusted top-k routing",
    )
    require(
        routing.get("norm_topk_prob") is True
        and isinstance(routing.get("routed_scaling_factor"), (int, float))
        and routing["routed_scaling_factor"] > 0,
        "Expected normalized, scaled routing weights",
    )
    require(
        p["mla_cached_width_per_token"] == p["mla_kv_lora_rank"] + p["mla_qk_rope_head_dim"], "MLA cache width mismatch"
    )
    blocks, components, tensors, total, active, _ = glm_shapes(p)
    require(p["block_shapes"] == blocks, "Checkpoint tensor shapes or operations differ from the glm4_moe_lite layout")
    require(p["parameter_components"] == components, "Parameter components differ from the layout")
    require(
        p["params_total"] == total and p["params_mtp"] == components["auxiliary"],
        "Stored parameter totals differ from shapes",
    )
    require(p["params_active"] == active, "Active parameter count differs from the routing arithmetic")
    require(
        p["weight_header_summary"] == dict(tensor_count=tensors, skipped_buffer_tensors=0, skipped_scale_tensors=0),
        "Unexpected tensor inventory",
    )


def compile_glm4_moe_lite(record, p, diagram):
    from archwatch import concepts  # noqa: PLC0415

    mid, sha = record["id"], record["source_commit"]
    require(set(p) == GLM_FIELDS, "Unexpected or missing fields: " + ", ".join(sorted(set(p) ^ GLM_FIELDS)))
    require(not set(record["config_coverage"]["unconsumed"]) - GLM_IGNORED_CONFIG, "Unrecognized configuration keys")
    checks = {c["field"]: c for c in record["checks"]}
    require(
        all(checks[x]["value"] == v for x, v in p.items() if x != "config_file"),
        "Published fields differ from verifier decisions",
    )
    require(record["weight_layer_kinds"] == p["layer_pattern_per_layer"], "Weight layer mismatch")
    check_glm4_moe_lite(p)
    counted = record["params"]["counted_from_weights"]
    require(
        counted["headline_total"] == p["params_total"] and counted["mtp_params"] == p["params_mtp"],
        "Weight count mismatch",
    )
    grow = render_cache(p)["grows_per_token_bytes"]
    expanded = 2 * p["num_attention_heads"] * (p["head_dim"] + p["v_head_dim"]) * p["num_layers"]
    require(
        grow == 2 * p["mla_cached_width_per_token"] * p["num_layers"], "Cache rule disagrees with the MLA latent width"
    )
    p = dict(p, params_stored=counted["total"], moe_scoring=implementation_fact(record, p, "moe_scoring"))
    url = f"https://huggingface.co/{mid}"
    publisher, title = mid.split("/")
    cfg = f"{url}/blob/{sha}/{p['config_file']}"
    n, k = p["num_layers"], p["dense_layers"]
    model = dict(
        id=mid,
        title=title,
        publisher=publisher,
        reference=True,
        source_commit=sha,
        diagram_commit=sha,
        source_url=f"{url}/tree/{sha}",
        config=cfg,
        card=f"{url}/blob/{sha}/README.md",
        pub={x: v for x, v in p.items() if not isinstance(v, (list, dict))},
        layers=p["layer_types"],
        context=p["context_length"],
        params={
            "total": p["params_total"],
            "active": p["params_active"],
            "active_non_embedding": p["params_active_non_embedding"],
            "mtp": p["params_mtp"],
        },
        bench=[],
        cache=dict(
            fixed=0,
            window=0,
            window_full=0,
            grow=grow,
            # Runtime choice for the memory calculator: where the cache sits in the MLA data flow.
            runtimes=[
                dict(name="MLA-aware latent cache (vLLM, SGLang)", grow=grow),
                dict(name="Expanded keys and values (Transformers reference)", grow=expanded),
            ],
        ),
        spec=["vocabulary", "embedding", "mtp-params", "stored-params"],
        # Numbers are field placeholders (reader/profile_text.py); the compiler renders them from the record.
        profile_template=dict(
            intro=(
                "{num_layers} decoder layers with multi-head latent attention: layer {last_dense_layer} has a dense SwiGLU block, "
                "layers {moe_first_layer}–{num_layers} route each token to {moe_active_experts} of {moe_num_experts} experts plus "
                "{moe_shared_experts} shared expert. One extra MLA + MoE layer is stored for multi-token prediction."
            ),
            use=(
                "Each token caches one {mla_kv_lora_rank}-wide latent and one {mla_qk_rope_head_dim}-wide rotary key per layer "
                "({mla_cached_width_per_token} values, {cache_mla_latent} bytes per token at {cache_bits} bits) in MLA-aware "
                "runtimes such as vLLM and SGLang. The Transformers reference caches the expanded {num_attention_heads} keys "
                "and values instead ({expanded_values_per_layer} values per token per layer)."
            ),
            risk="Structural record verified from config, safetensors headers and the pinned reference implementation. Capabilities and evaluation results have not been reviewed.",
            reason="",
            tools="",
            input="Text",
        ),
    )
    status = lambda f: checks[f]["status"]  # noqa: E731
    tags = {
        "mla": {
            "scope": f"Latent key-value attention in all {n} layers; queries also pass through a {p['mla_q_lora_rank']}-wide latent.",
            "status": status("mla_kv_lora_rank"),
            "fields": ["layer_type_counts", "mla_kv_lora_rank", "mla_q_lora_rank"],
        },
        "kv-cache": {
            "scope": f"{p['mla_cached_width_per_token']} cached values per token per layer in MLA-aware runtimes; the Transformers reference caches expanded keys and values (lines 303–324).",
            "status": status("mla_cached_width_per_token"),
            "fields": ["mla_cached_width_per_token", "layer_type_counts"],
        },
        "moe": {
            "scope": f"Routed experts in layers {k + 1}–{n}; sigmoid scores with a selection bias (reference implementation lines 470–491).",
            "status": status("moe_num_experts"),
            "fields": ["moe_active_experts", "moe_num_experts", "moe_routing"],
        },
        "rope": {
            "scope": f"Rotary encoding on the {p['mla_qk_rope_head_dim']}-wide part of each query and the shared rotary key.",
            "status": status("rope"),
            "fields": ["rope", "mla_qk_rope_head_dim"],
        },
        "silu": {
            "scope": "Published feed-forward activation; not a claim about every activation in the model.",
            "status": status("activation"),
            "fields": ["activation"],
        },
        "rmsnorm": {
            "scope": "Decoder and latent normalization: Glm4MoeLiteRMSNorm in the pinned reference implementation (line 389).",
            "status": "reference implementation",
            "fields": ["block_shapes"],
        },
        "mtp": {
            "scope": f"{p['num_mtp_layers']} stored MTP layer (layer {n + 1}); the reference implementation skips it on load (line 586), serving engines use it to draft tokens.",
            "status": status("params_mtp"),
            "fields": ["num_mtp_layers", "params_mtp"],
        },
    }
    if "mtp" not in diagram["tags"]:
        entry = concepts.registry()["mtp"]
        diagram["tags"]["mtp"] = {x: entry[x] for x in ("title", "short", "summary", "mechanism")}
    model["cache_bytes"] = mla_cache_bytes(p)
    model["profile"] = render_profile(model["profile_template"], p, mla_cache_bytes(p), mid)
    from graph_evidence import select  # noqa: PLC0415

    attach_candidate_concepts(tags, diagram, p, select(mid, sha, p)["facts"], checks)
    return model, dict(id=mid, sha=sha, p=p, dense=k, extra=False, tags=tags, reference=GLM_REFERENCE)


def attach_candidate_concepts(tags, diagram, p, facts, checks):
    """Candidate-scoped concepts (catalog/concepts-candidate.yaml) whose conditions hold for this model's verified
    values (reader/concept_scope.py); their definitions travel with the generated specification."""
    from concept_scope import applicable, definitions  # noqa: PLC0415

    defs = definitions()
    status = lambda f: checks[f]["status"] if f in checks else "verified configuration"  # noqa: E731
    for key, scope in applicable(p, facts, status).items():
        tags[key] = scope
        diagram["tags"].setdefault(key, dict(defs[key]))


# ---------------------------------------------------------------- shared helpers for MLA + MoE checkpoints


def implementation_fact(record, p, name):
    """A behaviour fixed by the applicable implementation (reader/evidence), checked against the config if stated."""
    from graph_evidence import select  # noqa: PLC0415

    fact = select(record["id"], record["source_commit"], p)["facts"].get(name)
    stated = (p.get("moe_routing") or {}).get("scoring_func") if name == "moe_scoring" else None
    require(fact is not None or stated is not None, f"No primary source states {name}")
    if fact is not None and stated is not None:
        require(
            fact["value"] == stated,
            f"{name}: config says {stated}, implementation {fact['source']} says {fact['value']}",
        )
    return stated if stated is not None else fact["value"]


def mla_cache_bytes(p):
    """16-bit bytes per token across the decoder for the cache representations MLA code paths use."""
    n, heads, qk, v = p["num_layers"], p["num_attention_heads"], p["head_dim"], p["v_head_dim"]
    return {
        "mla_latent": 2 * (p["mla_kv_lora_rank"] + p["mla_qk_rope_head_dim"]) * n,
        "expanded_kv": 2 * heads * (qk + v) * n,
        "expanded_kv_padded": 2 * heads * (qk + qk) * n,
    }


# ---------------------------------------------------------------- MLA + MoE checkpoints (reviewed family rules)
#
# One adapter for DeepSeek-style MLA + MoE decoders. Each family states only what its reviewed sources fix: the
# configuration keys it may leave unpublished, the stored weight format and expert layout, and stored buffers.
# Everything else (inventory, parameter components, tensor and scale counts, cache widths) is predicted from the
# published dimensions and compared with the header-derived record.
MLA_MOE_FIELDS = set(
    "activation attention_type block_shapes config_file context_length decoder_type dense_layers ffn_gated head_dim "
    "hidden_size layer_pattern_per_layer layer_type_counts layer_types mla_cached_width_per_token mla_kv_lora_rank "
    "mla_qk_rope_head_dim model_type moe_active_experts moe_expert_intermediate moe_num_experts moe_routing "
    "moe_shared_expert_intermediate moe_shared_experts num_attention_heads num_kv_heads num_layers "
    "parameter_components params_active params_active_non_embedding params_total released_weights_format rope "
    "tied_embeddings v_head_dim vocab_size weight_header_summary".split()
)
OPTIONAL_FIELDS = {
    "activation_card_name",
    "mla_q_lora_rank",
    "dense_ffn_intermediate",
    "num_mtp_layers",
    "params_mtp",
    "normalization_modules",
    "normalization_type",
}
VISION_FIELDS = set(
    "vision_encoder_layers vision_hidden_size vision_intermediate_size vision_patch_size vision_num_channels "
    "vision_num_heads vision_head_dim vision_image_size vision_activation vision_rope_theta vision_spatial_merge_size "
    "vision_projector_activation vision_feature_layer image_token_index".split()
)
DEEPSEEK_IGNORED = IGNORED_CONFIG | {
    "auto_map.AutoConfig", "auto_map.AutoModel", "auto_map.AutoModelForCausalLM",  # remote-code hooks (read, not run)
    "aux_loss_alpha", "seq_aux", "ep_size", "pretraining_tp",  # training and parallelism settings
    "moe_layer_freq",  # every post-dense layer is MoE: checked against the stored FFN blocks
    "torch_dtype", "quantization_config.activation_scheme", "quantization_config.fmt",
    "quantization_config.weight_block_size",  # checked through the stored scale-tensor shapes and counts
}  # fmt: skip
FAMILY_RULES = {
    "kimi_k2": dict(ignored=DEEPSEEK_IGNORED, weights="fp8_block", stored_rope_buffers=True),
    "deepseek_v3": dict(ignored=DEEPSEEK_IGNORED, weights="fp8_block"),
    "deepseek_v2": dict(ignored=DEEPSEEK_IGNORED, weights="bfloat16"),
    "mistral3": dict(
        ignored=IGNORED_CONFIG
        | {
            "dtype", "multimodal_projector_bias", "quantization_config.activation_scheme", "quantization_config.dequantize",
            "quantization_config.modules_to_not_convert", "quantization_config.weight_block_size",
            "text_config.attention_bias", "text_config.attention_dropout", "text_config.bos_token_id",
            "text_config.eos_token_id", "text_config.initializer_range", "text_config.mlp_bias", "text_config.pad_token_id",
            "text_config.pretraining_tp", "text_config.rms_norm_eps", "text_config.tie_word_embeddings",
            "text_config.use_cache",
            "text_config.head_dim", "text_config.qk_head_dim",  # equal to the published query/key width (checked)
            "text_config.rope_interleave",  # rotary pairing order; recorded as a checkpoint note
            "vision_config.attention_dropout", "vision_config.initializer_range", "vision_config.model_type",
            "vision_config.rope_parameters.rope_type",
        },
        weights="fp8_tensor",
        packed_experts=True,
        vision="pixtral",
    ),
}  # fmt: skip
FP8_BLOCK = 128


def mla_moe_layout(p, rules):
    """Predicted block shapes, parameter components, tensor and scale counts, totals and active count."""
    h, heads, n = p["hidden_size"], p["num_attention_heads"], p["num_layers"]
    k, mtp = p["dense_layers"], p.get("num_mtp_layers") or 0
    rope, qk, v, kv = p["mla_qk_rope_head_dim"], p["head_dim"], p["v_head_dim"], p["mla_kv_lora_rank"]
    E, ei, si, V = (
        p["moe_num_experts"],
        p["moe_expert_intermediate"],
        p["moe_shared_expert_intermediate"],
        p["vocab_size"],
    )
    q = p.get("mla_q_lora_rank")
    query = (
        {
            "self_attn.q_a_proj.weight": [q, h],
            "self_attn.q_a_layernorm.weight": [q],
            "self_attn.q_b_proj.weight": [heads * qk, q],
        }
        if q
        else {"self_attn.q_proj.weight": [heads * qk, h]}
    )
    attention = {
        "input_layernorm.weight": [h],
        "post_attention_layernorm.weight": [h],
        **query,
        "self_attn.kv_a_proj_with_mqa.weight": [kv + rope, h],
        "self_attn.kv_a_layernorm.weight": [kv],
        "self_attn.kv_b_proj.weight": [heads * (qk - rope + v), kv],
        "self_attn.o_proj.weight": [h, heads * v],
    }
    di = p.get("dense_ffn_intermediate")
    dense = (
        {"mlp.gate_proj.weight": [di, h], "mlp.up_proj.weight": [di, h], "mlp.down_proj.weight": [h, di]} if k else {}
    )
    biased = p["moe_routing"].get("topk_method") == "noaux_tc"
    router = {"mlp.gate.weight": [E, h], **({"mlp.gate.e_score_correction_bias": [E]} if biased else {})}
    shared = {
        "mlp.shared_experts.gate_proj.weight": [si, h],
        "mlp.shared_experts.up_proj.weight": [si, h],
        "mlp.shared_experts.down_proj.weight": [h, si],
    }
    blocks = {
        "ffns": ([{"layer_ranges": [[0, k - 1]], "tensors": dense}] if k else [])
        + [{"layer_ranges": [[k, n - 1]], "tensors": router | shared}],
        "globals": {"embed_tokens.weight": [V, h], "lm_head.weight": [V, h], "norm.weight": [h]},
        "mixers": {"full_attention_mla": {"layers": n, "tensors": attention}},
    }
    size = lambda d: sum(prod(x) for x in d.values())  # noqa: E731
    att = size(attention) - 2 * h
    routed = E * 3 * ei * h
    moe_layer = att + 2 * h + size(router) + size(shared) + routed
    comp = {
        "attention_or_linear_mixer": n * att,
        "embedding": V * h,
        "lm_head": V * h,
        "moe_routed_experts": (n - k) * routed,
        "moe_router": (n - k) * size(router),
        "moe_shared_experts": (n - k) * size(shared),
        "norms": n * 2 * h + h,
    }
    if k:
        comp["dense_ffn"] = k * size(dense)
    if mtp:
        comp["auxiliary"] = mtp * (moe_layer + 3 * h + 2 * h * h + 2 * V * h)
    vision = vision_layout(p) if rules.get("vision") else None
    if vision:
        blocks["vision"] = vision["blocks"]
        comp["vision"], comp["vision_projector"] = vision["encoder"], vision["projector"]
    # Stored tensors: weights, quantization scales and (for some checkpoints) rotary buffers.
    expert_tensors = 2 if rules.get("packed_experts") else 3 * E
    linear_att = sum(1 for name in query | attention if name.endswith("proj.weight") or name.endswith("mqa.weight"))
    weights = 3 + n * len(attention) + k * len(dense) + (n - k) * (len(router) + len(shared) + expert_tensors)
    weights += mtp * (len(attention) + len(router) + len(shared) + expert_tensors + 6)
    if vision:
        weights += vision["tensor_count"]
    fp8 = {
        "fp8_block": n * linear_att + 3 * k + (n - k) * (3 + expert_tensors) + mtp * (linear_att + 3 + expert_tensors),
        "fp8_tensor": 2
        * (n * linear_att + 3 * k + (n - k) * (3 + expert_tensors) + mtp * (linear_att + 3 + expert_tensors)),
        "bfloat16": 0,
    }[rules["weights"]]
    buffers = n if rules.get("stored_rope_buffers") else 0
    total = sum(v for key, v in comp.items() if key != "auxiliary")
    active = (
        total
        - V * h
        - (n - k) * (E - p["moe_active_experts"]) * 3 * ei * h
        - comp.get("vision", 0)
        - comp.get("vision_projector", 0)
    )
    summary = dict(tensor_count=weights + fp8 + buffers, skipped_buffer_tensors=buffers, skipped_scale_tensors=fp8)
    return blocks, comp, summary, total, active


def vision_layout(p):
    vh, vi, ps, ch = (
        p["vision_hidden_size"],
        p["vision_intermediate_size"],
        p["vision_patch_size"],
        p["vision_num_channels"],
    )
    m, h = p["vision_spatial_merge_size"], p["hidden_size"]
    layer = {
        "attention.k_proj.weight": [vh, vh], "attention.o_proj.weight": [vh, vh], "attention.q_proj.weight": [vh, vh],
        "attention.v_proj.weight": [vh, vh], "attention_norm.weight": [vh], "feed_forward.down_proj.weight": [vh, vi],
        "feed_forward.gate_proj.weight": [vi, vh], "feed_forward.up_proj.weight": [vi, vh], "ffn_norm.weight": [vh],
    }  # fmt: skip
    stem = {"ln_pre.weight": [vh], "patch_conv.weight": [vh, ch, ps, ps]}
    projector = {
        "linear_1.weight": [h, vh], "linear_2.weight": [h, h], "norm.weight": [vh],
        "patch_merger.merging_layer.weight": [vh, vh * m * m],
    }  # fmt: skip
    size = lambda d: sum(prod(x) for x in d.values())  # noqa: E731
    L = p["vision_encoder_layers"]
    return dict(
        blocks={"layers": L, "projector": projector, "stem": stem, "tensors": layer},
        encoder=size(stem) + L * size(layer),
        projector=size(projector),
        tensor_count=len(stem) + L * len(layer) + len(projector),
    )


def check_mla_moe(record, p, rules):
    n, k = p["num_layers"], p["dense_layers"]
    ints = ("num_layers", "hidden_size", "num_attention_heads", "num_kv_heads", "head_dim", "v_head_dim", "vocab_size",
            "context_length", "mla_kv_lora_rank", "mla_qk_rope_head_dim", "moe_num_experts", "moe_active_experts",
            "moe_expert_intermediate", "moe_shared_experts", "moe_shared_expert_intermediate")  # fmt: skip
    require(all(type(p[x]) is int and p[x] > 0 for x in ints), "Invalid dimensions")
    require(
        type(k) is int and 0 <= k < n and (k == 0) == ("dense_ffn_intermediate" not in p or not k),
        "Invalid dense prefix",
    )
    require(
        p["layer_types"] == ["full_attention_mla"] * n and p["layer_pattern_per_layer"] == ["mla"] * n,
        "Unsupported layer schedule",
    )
    require(
        p["attention_type"] == "MLA" and p["num_kv_heads"] == p["num_attention_heads"],
        "Expected MLA with one latent per token",
    )
    require(p["head_dim"] > p["mla_qk_rope_head_dim"], "Query/key width must include a non-rotary part")
    require(p["decoder_type"] == "MoE" and p["activation"] == "silu" and p["ffn_gated"] is True, "Expected SwiGLU MoE")
    require(p["moe_active_experts"] < p["moe_num_experts"], "Active experts must be a subset")
    require(
        p["moe_shared_expert_intermediate"] % p["moe_expert_intermediate"] == 0
        and p["moe_shared_expert_intermediate"] // p["moe_expert_intermediate"] == p["moe_shared_experts"],
        "Shared width must be shared experts × expert width",
    )
    require(
        p["mla_cached_width_per_token"] == p["mla_kv_lora_rank"] + p["mla_qk_rope_head_dim"], "MLA cache width mismatch"
    )
    fmt_ok = {"fp8_block": "fp8", "fp8_tensor": "fp8", "bfloat16": "bfloat16"}[rules["weights"]]
    require(
        p["released_weights_format"] == fmt_ok and p["tied_embeddings"] is False, "Unexpected weight format or tying"
    )
    rope = p["rope"]
    scaling = rope.get("scaling", rope)  # DeepSeek nests YaRN under scaling; Mistral 4 states it flat
    require(
        rope.get("rope_theta", 0) > 0 and (scaling.get("type") or scaling.get("rope_type")) == "yarn",
        "Expected YaRN RoPE",
    )
    require(
        scaling.get("mscale") == scaling.get("mscale_all_dim"),
        "Rotary magnitude scaling is not drawn (mscale ≠ mscale_all_dim)",
    )
    routing = p["moe_routing"]
    require(
        isinstance(routing.get("routed_scaling_factor"), (int, float)) and routing["routed_scaling_factor"] > 0,
        "Invalid routing scale",
    )
    require(
        routing.get("topk_group", 1) <= routing.get("n_group", 1)
        and p["moe_num_experts"] % routing.get("n_group", 1) == 0,
        "Invalid expert groups",
    )
    if rules.get("vision"):
        require(VISION_FIELDS <= set(p), "Vision fields missing")
        require(
            p["vision_num_heads"] * p["vision_head_dim"] == p["vision_hidden_size"],
            "Vision heads do not span the width",
        )
    blocks, comp, summary, total, active = mla_moe_layout(p, rules)
    require(p["block_shapes"] == blocks, "Checkpoint tensor shapes or operations differ from the MLA + MoE layout")
    require(p["parameter_components"] == comp, "Parameter components differ from the layout")
    require(
        p["params_total"] == total and p.get("params_mtp") == comp.get("auxiliary"),
        "Stored parameter totals differ from shapes",
    )
    require(p["params_active"] == active, "Active parameter count differs from the routing arithmetic")
    require(
        p["weight_header_summary"] == summary, f"Unexpected tensor inventory: {p['weight_header_summary']} vs {summary}"
    )


def compile_mla_moe(record, p, diagram):
    from archwatch import concepts  # noqa: PLC0415

    rules = FAMILY_RULES[p["model_type"]]
    mid, sha = record["id"], record["source_commit"]
    allowed = MLA_MOE_FIELDS | OPTIONAL_FIELDS | (VISION_FIELDS if rules.get("vision") else set())
    require(
        MLA_MOE_FIELDS <= set(p) <= allowed,
        "Unexpected or missing fields: " + ", ".join(sorted((set(p) - allowed) | (MLA_MOE_FIELDS - set(p)))),
    )
    require(
        not set(record["config_coverage"]["unconsumed"]) - rules["ignored"],
        "Unrecognized configuration keys: "
        + ", ".join(sorted(set(record["config_coverage"]["unconsumed"]) - rules["ignored"])),
    )
    checks = {c["field"]: c for c in record["checks"]}
    require(
        all(checks[x]["value"] == v for x, v in p.items() if x != "config_file"),
        "Published fields differ from verifier decisions",
    )
    require(record["weight_layer_kinds"] == p["layer_pattern_per_layer"], "Weight layer mismatch")
    check_mla_moe(record, p, rules)
    counted = record["params"]["counted_from_weights"]
    require(
        counted["headline_total"] == p["params_total"] and counted["mtp_params"] == (p.get("params_mtp") or 0),
        "Weight count mismatch",
    )
    require(
        render_cache(p)["grows_per_token_bytes"] == 2 * p["mla_cached_width_per_token"] * p["num_layers"],
        "Cache rule disagrees with the MLA latent width",
    )
    mtp = p.get("num_mtp_layers") or 0
    p = dict(p, moe_scoring=implementation_fact(record, p, "moe_scoring"))
    if mtp:
        p["params_stored"] = counted["total"]
    url = f"https://huggingface.co/{mid}"
    publisher, title = mid.split("/")
    n, k = p["num_layers"], p["dense_layers"]
    cache = mla_cache_bytes(p)
    q = f"a {p['mla_q_lora_rank']:,}-wide query latent" if p.get("mla_q_lora_rank") else "a direct query projection"
    model = dict(
        id=mid, title=title, publisher=publisher, reference=True, source_commit=sha, diagram_commit=sha,
        source_url=f"{url}/tree/{sha}", config=f"{url}/blob/{sha}/{p['config_file']}", card=f"{url}/blob/{sha}/README.md",
        pub={x: v for x, v in p.items() if not isinstance(v, (list, dict))}, layers=p["layer_types"], context=p["context_length"],
        params={key: p[f] for key, f in (("total", "params_total"), ("active", "params_active"), ("active_non_embedding", "params_active_non_embedding"), ("mtp", "params_mtp")) if f in p},
        bench=[], cache=dict(fixed=0, window=0, window_full=0, grow=cache["mla_latent"]), cache_bytes=cache,
        spec=["vocabulary", "embedding"] + (["mtp-params", "stored-params"] if mtp else []),
        profile_template=dict(
            intro=("{num_layers} decoder layers with multi-head latent attention and "
                   + ("a {mla_q_lora_rank}-wide query latent" if p.get("mla_q_lora_rank") else "a direct query projection")
                   + ("; the first {dense_layers} use a dense SwiGLU block" if k else "")
                   + ("; layers {moe_first_layer}–{num_layers} route" if k else "; every layer routes") + " each token to {moe_active_experts} of {moe_num_experts} experts plus {moe_shared_experts} shared."
                   + (" {num_mtp_layers} extra layer is stored for multi-token prediction." if mtp else "")
                   + (" A Pixtral vision encoder feeds image tokens into the language model." if rules.get("vision") else "")),
            use="Each token caches {mla_cached_width_per_token} values per layer in MLA-aware runtimes ({cache_mla_latent} bytes per token at {cache_bits} bits).",
            risk="Structural record verified from config, safetensors headers and the pinned implementation. Capabilities and evaluation results have not been reviewed.",
            reason="", tools="", input="Text and images" if rules.get("vision") else "Text",
        ),
    )  # fmt: skip
    status = lambda f: checks[f]["status"]  # noqa: E731
    tags = {
        "mla": {"scope": f"Latent key-value attention in all {n} layers with {q}.", "status": status("mla_kv_lora_rank"), "fields": ["layer_type_counts", "mla_kv_lora_rank"]},
        "kv-cache": {"scope": f"{p['mla_cached_width_per_token']} cached values per token per layer in MLA-aware runtimes.", "status": status("mla_cached_width_per_token"), "fields": ["mla_cached_width_per_token", "layer_type_counts"]},
        "moe": {"scope": f"Routed experts in layers {k + 1}–{n}; {p['moe_scoring']} scores.", "status": status("moe_num_experts"), "fields": ["moe_active_experts", "moe_num_experts", "moe_routing"]},
        "rope": {"scope": f"Rotary encoding{' with YaRN' if (p.get('rope') or {}).get('scaling', p.get('rope') or {}).get('type') == 'yarn' else ''} on the {p['mla_qk_rope_head_dim']}-wide part of each query and the shared rotary key.", "status": status("rope"), "fields": ["rope", "mla_qk_rope_head_dim"]},
        "silu": {"scope": "Published feed-forward activation; not a claim about every activation in the model.", "status": status("activation"), "fields": ["activation"]},
        "rmsnorm": {"scope": "Decoder and latent normalization (RMSNorm) in the pinned implementation.", "status": "reference implementation", "fields": ["block_shapes"]},
    }  # fmt: skip
    if mtp:
        tags["mtp"] = {
            "scope": f"{mtp} stored MTP layer (layer {n + 1}).",
            "status": status("params_mtp"),
            "fields": ["num_mtp_layers", "params_mtp"],
        }
        if "mtp" not in diagram["tags"]:
            entry = concepts.registry()["mtp"]
            diagram["tags"]["mtp"] = {x: entry[x] for x in ("title", "short", "summary", "mechanism")}
    from graph_evidence import select  # noqa: PLC0415

    sel = select(mid, sha, p)
    ref = sel["entries"].get("reference", {}).get("url", "")
    model["profile"] = render_profile(model["profile_template"], p, mla_cache_bytes(p), mid)
    attach_candidate_concepts(tags, diagram, p, sel["facts"], checks)
    return model, dict(id=mid, sha=sha, p=p, dense=k, extra=False, tags=tags, reference=ref)


FAMILIES = {
    "qwen3": compile_qwen3,
    "glm4_moe_lite": compile_glm4_moe_lite,
    **{family: compile_mla_moe for family in FAMILY_RULES},
}
