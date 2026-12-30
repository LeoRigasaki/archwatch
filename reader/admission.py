"""Conservative adapter from verified ArchWatch records to offline Reader entries."""

import functools
import re
from math import prod

from archwatch.publication import render_cache, render_values
from profile_text import render_profile

TEMPLATE = "Qwen/Qwen3-0.6B-Base"
IGNORED_CONFIG = set(
    "attention_bias attention_dropout bos_token_id eos_token_id initializer_range max_window_layers "
    "rms_norm_eps transformers_version use_cache use_sliding_window".split()
)


@functools.cache
def publisher_names():
    """Hub organisation → the display publisher the approved catalog uses for it (one name per organisation), so a
    generated model gets the same byline and publisher icon as the approved models of its organisation."""
    import yaml  # noqa: PLC0415

    from catalog import CATALOG  # noqa: PLC0415

    names = {}
    for e in yaml.safe_load(open(CATALOG, encoding="utf-8"))["models"]:
        org, pub = e["id"].split("/")[0], (e.get("reader") or {}).get("publisher")
        if pub:
            require(names.setdefault(org, pub) == pub, f"Organisation {org} has two publisher names")
    return names


def publisher_name(mid):
    org = mid.split("/")[0]
    return publisher_names().get(org, org)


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


def compile_record(record, diagram, qualification=False, *, return_spec=False):
    """`qualification=True` (review previews only) lets a model type under a publication hold through admission so
    a proposed drawing rule can be checked; it is never used for a candidate or the approved Reader."""
    if "hybrid_inputs" in record:
        from catalog import compile_model
        from hybrid import admit

        entry = admit(record, qualification)
        if return_spec:
            return entry
        from catalog import load_catalog

        data, drawings = load_catalog()
        old = next(((m, d) for m, d in zip(data["models"], drawings["models"]) if m["id"] == record["id"]), None)
        return compile_model(entry, allow_graph=True, approved=old)
    mid, sha = record["id"], record["source_commit"]
    require(re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", mid, re.ASCII), "Invalid repository ID")
    require(re.fullmatch("[a-f0-9]{40}", sha), "Pin a full source revision")
    pub = record["published"]
    if record["review_queue"] and pub.get("model_type") in RESOLVING_TYPES and "mla_kv_lora_rank" not in pub:
        record = resolve_record(record)  # a copy; the stored record is unchanged
    p = render_values(record, qualification=qualification)
    # The pipeline records which configuration file the checkpoint ships; links must name that file.
    p["config_file"] = record.get("config_file", "config.json")
    require(p["config_file"] in ("config.json", "params.json"), "Unrecognized configuration file")
    family = FAMILIES.get(p.get("model_type"))
    require(family is not None, "Needs a reviewed model-family adapter")
    if family is compile_mistral3 and "mla_kv_lora_rank" not in p:
        family = compile_gqa
    # Only the GQA adapter resolves review items, and only from independent evidence (resolve_review); every other
    # family needs an empty verifier review queue.
    require(
        record["review_queue"] == [] or family in (compile_gqa, compile_gemma4), "Resolve the verifier review queue"
    )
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
    publisher, title = publisher_name(mid), mid.split("/")[1]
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


def mla_cache_bytes(p, indexed=False):
    """Bytes per token across the decoder for the cache representations MLA code paths use (16-bit unless stated).

    Indexed MLA keeps an indexer key per token next to the latent, so the plain MLA representations never apply:
    mla_latent_dsa_fp8 is the official reference (16-bit latent and rotary key, FP8 indexer key, one FP32 scale per
    `dsa_index_key_scale_block` values); mla_latent_dsa_bf16 keeps the indexer key at 16 bits (Transformers)."""
    n, heads, qk, v = p["num_layers"], p["num_attention_heads"], p["head_dim"], p["v_head_dim"]
    if indexed:
        latent, idx = p["mla_kv_lora_rank"] + p["mla_qk_rope_head_dim"], p["dsa_index_head_dim"]
        block = p.get("dsa_index_key_scale_block")
        require(
            isinstance(block, int) and block > 0 and idx % block == 0, "Indexer key scale block must divide the key"
        )
        return {
            "mla_latent_dsa_fp8": (2 * latent + idx + 4 * (idx // block)) * n,
            "mla_latent_dsa_bf16": 2 * (latent + idx) * n,
        }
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
# Indexed MLA (DeepSeek sparse attention): the lightning indexer's published dimensions.
DSA_FIELDS = {"dsa_index_num_heads", "dsa_index_head_dim", "dsa_index_topk", "dsa_index_key_width"}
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
    # DeepSeek-V3 plus a lightning indexer in every attention layer (indexed MLA); the indexer's dimensions are
    # published fields, its key-cache precision an implementation fact (reader/evidence/implementations.yaml).
    # scale_fmt (ue8m0: power-of-two FP8 scales) changes no shape or count; the reference stores scales as FP32.
    "deepseek_v32": dict(ignored=DEEPSEEK_IGNORED | {"quantization_config.scale_fmt"}, weights="fp8_block", indexer=True),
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
    linear_att = sum(1 for name in query | attention if name.endswith("proj.weight") or name.endswith("mqa.weight"))
    if rules.get("indexer"):  # lightning indexer: wq_b and wk are FP8 with block scales; weights_proj is 16-bit
        ih, idim = p["dsa_index_num_heads"], p["dsa_index_head_dim"]
        attention |= {
            "self_attn.indexer.wq_b.weight": [ih * idim, q],
            "self_attn.indexer.wk.weight": [idim, h],
            "self_attn.indexer.k_norm.weight": [idim],
            "self_attn.indexer.k_norm.bias": [idim],
            "self_attn.indexer.weights_proj.weight": [ih, h],
        }
        linear_att += 2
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
        "mixers": {
            ("indexed_mla" if rules.get("indexer") else "full_attention_mla"): {"layers": n, "tensors": attention}
        },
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
    indexed = bool(rules.get("indexer"))
    kind, weight_kind = ("indexed_mla", "dsa_mla") if indexed else ("full_attention_mla", "mla")
    require(
        p["layer_types"] == [kind] * n and p["layer_pattern_per_layer"] == [weight_kind] * n,
        "Unsupported layer schedule",
    )
    if indexed:  # every layer carries a lightning indexer; its shapes are checked through the layout below
        require(all(type(p.get(x)) is int and p[x] > 0 for x in DSA_FIELDS), "Indexer dimensions missing or invalid")
        require(p["dsa_index_head_dim"] > p["mla_qk_rope_head_dim"], "Indexer key must include a non-rotary part")
        require(
            p["dsa_index_key_width"] == p["dsa_index_head_dim"],
            "Indexer key width (wk rows) differs from its head width",
        )
        require(p["dsa_index_topk"] < p["context_length"], "Top-k must select fewer positions than the context")
        require(p.get("mla_q_lora_rank"), "The indexer reads the query latent: a query latent is required")
    else:
        require(not DSA_FIELDS & set(p), "Indexer dimensions on a plain MLA checkpoint")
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
    allowed |= DSA_FIELDS if rules.get("indexer") else set()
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
    indexed = bool(rules.get("indexer"))
    index_width = p["dsa_index_head_dim"] if indexed else 0
    require(
        render_cache(p)["grows_per_token_bytes"]
        == 2 * (p["mla_cached_width_per_token"] + index_width) * p["num_layers"],
        "Cache rule disagrees with the MLA latent width" + (" and the indexer key" if indexed else ""),
    )
    mtp = p.get("num_mtp_layers") or 0
    p = dict(p, moe_scoring=implementation_fact(record, p, "moe_scoring"))
    if indexed:  # the indexer key's FP8 scale block is fixed by the implementation, not the configuration
        p["dsa_index_key_scale_block"] = implementation_fact(record, p, "dsa_index_key_scale_block")
    if mtp:
        p["params_stored"] = counted["total"]
    url = f"https://huggingface.co/{mid}"
    publisher, title = publisher_name(mid), mid.split("/")[1]
    n, k = p["num_layers"], p["dense_layers"]
    cache = mla_cache_bytes(p, indexed)
    first_cache = "mla_latent_dsa_fp8" if indexed else "mla_latent"
    q = f"a {p['mla_q_lora_rank']:,}-wide query latent" if p.get("mla_q_lora_rank") else "a direct query projection"
    model = dict(
        id=mid, title=title, publisher=publisher, reference=True, source_commit=sha, diagram_commit=sha,
        source_url=f"{url}/tree/{sha}", config=f"{url}/blob/{sha}/{p['config_file']}", card=f"{url}/blob/{sha}/README.md",
        pub={x: v for x, v in p.items() if not isinstance(v, (list, dict))}, layers=p["layer_types"], context=p["context_length"],
        params={key: p[f] for key, f in (("total", "params_total"), ("active", "params_active"), ("active_non_embedding", "params_active_non_embedding"), ("mtp", "params_mtp")) if f in p},
        bench=[], cache=dict(fixed=0, window=0, window_full=0, grow=cache[first_cache]), cache_bytes=cache,
        spec=["vocabulary", "embedding"] + (["mtp-params", "stored-params"] if mtp else []),
        profile_template=dict(
            intro=("{num_layers} decoder layers with multi-head latent attention and "
                   + ("a {mla_q_lora_rank}-wide query latent" if p.get("mla_q_lora_rank") else "a direct query projection")
                   + ("; a lightning indexer ({dsa_index_num_heads} heads of {dsa_index_head_dim}) scores the current and earlier positions. Each query uses up to {dsa_index_topk} positions with the highest scores. Shorter contexts keep all visible positions" if indexed else "")
                   + ((". The first {dense_layers} layers use a dense SwiGLU block" if indexed else "; the first {dense_layers} use a dense SwiGLU block") if k else "")
                   + ("; layers {moe_first_layer}–{num_layers} route" if k else "; every layer routes") + " each token to {moe_active_experts} of {moe_num_experts} experts plus {moe_shared_experts} shared."
                   + (" {num_mtp_layers} extra layer is stored for multi-token prediction." if mtp else "")
                   + (" A Pixtral vision encoder feeds image tokens into the language model." if rules.get("vision") else "")),
            use=("Each layer caches {mla_cached_width_per_token} values for the latent and rotated key together, plus a {dsa_index_head_dim}-wide indexer key per token: {cache_mla_latent_dsa_fp8} bytes per token in the reference inference, which stores the indexer key in eight-bit floating point with a scale per block, or {cache_mla_latent_dsa_bf16} with the indexer key at {cache_bits} bits."
                 if indexed else "Each token caches {mla_cached_width_per_token} values per layer in MLA-aware runtimes ({cache_mla_latent} bytes per token at {cache_bits} bits)."),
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
    if indexed:
        tags["dsa"] = {"scope": f"Lightning indexer in all {n} layers: {p['dsa_index_num_heads']} ReLU heads of {p['dsa_index_head_dim']} score the current and earlier positions from the shared query latent.", "status": status("dsa_index_num_heads"), "fields": ["dsa_index_num_heads", "dsa_index_head_dim"]}  # fmt: skip
        tags["sparse-attention"] = {"scope": f"Each query can attend to its own position and earlier ones. The indexer selects up to {p['dsa_index_topk']} visible positions.", "status": status("dsa_index_topk"), "fields": ["dsa_index_topk"]}  # fmt: skip
        for concept in ("dsa", "sparse-attention"):
            if concept not in diagram["tags"]:
                entry = concepts.registry()[concept]
                diagram["tags"][concept] = {x: entry[x] for x in ("title", "short", "summary", "mechanism")}
    model["profile"] = render_profile(model["profile_template"], p, mla_cache_bytes(p, indexed), mid)
    attach_candidate_concepts(tags, diagram, p, sel["facts"], checks)
    return model, dict(id=mid, sha=sha, p=p, dense=k, extra=False, tags=tags, reference=ref)


# ---------------------------------------------------------------- grouped-query attention (dense or top-k MoE)
#
# One adapter for decoder-only checkpoints whose every layer is full attention with grouped query heads, a SwiGLU
# feed-forward block or a softmax top-k MoE without shared experts, an optional Pixtral vision tower and untied
# embeddings. Model types are listed with what their pinned Transformers implementation fixes; nothing is inferred
# from a model's name.
GQA_TYPES = {"llama", "qwen3_moe", "phi3", "mistral3"}
RESOLVING_TYPES = GQA_TYPES | {
    "gemma4",
    "gemma4_unified",
    "gemma3",
    "gemma3_text",
}  # adapters that settle review items from independent evidence
GQA_IGNORED = set(
    "_name_or_path attention_dropout bos_token_id eos_token_id pad_token_id initializer_range rms_norm_eps "
    "transformers_version use_cache pretraining_tp embd_pdrop resid_pdrop output_router_logits router_aux_loss_coef "
    "decoder_sparse_step max_window_layers mlp_only_layers use_sliding_window original_max_position_embeddings "
    "attention_bias multimodal_projector_bias text_config.attention_dropout text_config.initializer_range "
    "text_config.rms_norm_eps text_config.use_cache vision_config.attention_dropout vision_config.initializer_range "
    "vision_config.model_type".split()
)


def resolve_record(record):
    """A copy of the record with the review items the GQA adapter can settle from independent evidence published,
    each with a note saying how; any other review item keeps the record in review."""
    import copy  # noqa: PLC0415

    from graph_evidence import select  # noqa: PLC0415

    rec = copy.deepcopy(record)
    pub = rec["published"]
    notes = resolve_review(rec, pub, select(rec["id"], rec["source_commit"], pub)["checkpoint"])
    rec["review_queue"], rec["admission_notes"] = [], notes
    for note in notes:  # the publication gate needs a passing decision; say exactly who made it and how
        field = note.split(":")[0]
        check = next((c for c in rec["checks"] if c["field"] == field), None)
        if check is None:
            check = {"field": field}
            rec["checks"].append(check)
        check.update(
            value=pub[field], published=True, status="verified", resolved_by=f"reader admission (compile_gqa): {note}"
        )
    return rec


def resolve_review(record, p, checkpoint):
    """Review items this adapter can settle from independent evidence; anything else stays in review."""
    notes = []
    for item in record["review_queue"]:
        field, cands = item["field"], {c["evidence"].split(":")[0]: c for c in item.get("candidates", [])}
        if field == "context_length" and set(cands) == {"config", "card"}:
            # Two different quantities: the configured maximum (config) and the publisher's wording (card). The
            # wording must already be recorded, with its card line, in the checkpoint's context evidence.
            require(
                (checkpoint.get("context") or {}).get("advertised"), "Context conflict: record the card wording first"
            )
            p["context_length"] = cands["config"]["value"]
            notes.append(
                f"context_length: configured maximum {cands['config']['value']:,} from the configuration; card wording kept separately"
            )
        elif (
            field in ("num_layers", "params_total") and "card" in cands and field in (checkpoint.get("card_rows") or {})
        ):
            # The card parser read another checkpoint's row of a multi-model table; this checkpoint's own column is
            # recorded (with its line) in the checkpoint evidence and must agree with the config and the weights.
            row, counted = checkpoint["card_rows"][field], record["params"]["counted_from_weights"]
            if field == "num_layers":
                values = {c["value"] for k, c in cands.items() if k != "card"}
                require(
                    values == {row["value"]},
                    f"Card row for num_layers ({row['value']}) disagrees with config/weights {values}",
                )
                p[field] = row["value"]
            else:
                # The row names the weight count it states (text_total by default, or total) and how the card
                # shortens it (rounded by default, or truncated), at the wording's own number of decimals.
                text = row["wording"].rstrip("B")
                stated, digits = float(text), len(text.split(".")[1]) if "." in text else 0
                measure, value = row.get("measure", "text_total"), counted[row.get("measure", "text_total")]
                shown = (
                    round(value / 1e9, digits)
                    if row.get("rounding", "round") == "round"
                    else int(value / 10 ** (9 - digits)) / 10**digits
                )
                require(shown == stated, f"Card row {row['wording']} disagrees with {value:,} ({measure})")
                p[field] = cands["weights"]["value"]
            notes.append(
                f"{field}: the card's own column ({row['lines']}) agrees with config and weights; the parser had read another model's row"
            )
        elif field == "layer_pattern_per_layer" and set(record["weight_layer_kinds"]) == {"unknown"}:
            # The weight classifier does not know fused tensor names; check every layer's tensors here instead.
            n, mixer = p["num_layers"], p["block_shapes"]["mixers"].get("full_attention", {})
            ffns = p["block_shapes"]["ffns"]
            require(
                mixer.get("layers") == n and "self_attn.o_proj.weight" in mixer.get("tensors", {}),
                "Layer kinds unverified",
            )
            require(len(ffns) == 1 and ffns[0]["layer_ranges"] == [[0, n - 1]], "Layer kinds unverified")
            p["layer_pattern_per_layer"] = ["attention"] * n
            notes.append(f"layer_pattern_per_layer: all {n} layers verified from fused attention and MLP tensors")
        else:
            raise ValueError(f"Resolve the verifier review queue ({field})")
    return notes


def compile_gqa(record, p, diagram, composed=None):
    """`composed` (tools/compose.py): a registry composition that matched this checkpoint's exact tensor layout and
    checked its configuration keys; it replaces the model-type allow-list and the fixed list of ignored keys, and
    every other requirement below still applies. Without it the adapter is exactly the reviewed one."""
    from archwatch import concepts  # noqa: PLC0415,F401
    from graph_evidence import select  # noqa: PLC0415

    mid, sha = record["id"], record["source_commit"]
    if composed is None:
        require(p.get("model_type") in GQA_TYPES, "Needs a reviewed model-family adapter")
    ignored = GQA_IGNORED if composed is None else set(composed["accepted_config"])
    sel = select(mid, sha, p)
    notes = record.get("admission_notes", [])
    require(not set(record["config_coverage"]["unconsumed"]) - ignored, "Unrecognized configuration keys: "
            + ", ".join(sorted(set(record["config_coverage"]["unconsumed"]) - ignored)))  # fmt: skip
    checks = {c["field"]: c for c in record["checks"]}
    resolved = {n.split(":")[0] for n in notes}
    require(
        all(checks[x]["value"] == v for x, v in p.items() if x in checks and x not in resolved),
        "Published fields differ from verifier decisions",
    )
    require(
        p.get("attention_type") == "GQA" and p.get("activation") == "silu" and p.get("tied_embeddings") is False,
        "Outside the GQA adapter",
    )
    n = p["num_layers"]
    require(p["layer_types"] == ["full_attention"] * n, "Unsupported layer schedule")
    require(
        p.get("layer_pattern_per_layer") == ["attention"] * n
        or record["weight_layer_kinds"] == p.get("layer_pattern_per_layer"),
        "Weight layer mismatch",
    )
    require(p["num_attention_heads"] % p["num_kv_heads"] == 0, "Incompatible grouped attention")
    require(record["params"]["counted_from_weights"]["total"] == p["params_total"], "Weight count mismatch")
    moe = p.get("decoder_type") == "MoE"
    if moe:
        p = dict(p, moe_scoring=implementation_fact(record, p, "moe_scoring"))
        require(
            not p.get("moe_shared_experts") and not p.get("dense_layers"),
            "Outside the GQA adapter (shared or dense layers)",
        )
    vision = "vision_encoder_layers" in p
    cache = {"kv": 2 * 2 * p["num_kv_heads"] * p["head_dim"] * n}
    url, publisher, title = f"https://huggingface.co/{mid}", publisher_name(mid), mid.split("/")[1]
    ffn = ("every layer routes each token to {moe_active_experts} of {moe_num_experts} experts (softmax top-k, no shared expert)"
           if moe else "every layer has a dense SwiGLU block {ffn_intermediate} wide")  # fmt: skip
    model = dict(
        id=mid, title=title, publisher=publisher, reference=True, source_commit=sha, diagram_commit=sha,
        source_url=f"{url}/tree/{sha}", config=f"{url}/blob/{sha}/{p['config_file']}", card=f"{url}/blob/{sha}/README.md",
        pub={x: v for x, v in p.items() if not isinstance(v, (list, dict))}, layers=p["layer_types"], context=p["context_length"],
        params={key: p[f] for key, f in (("total", "params_total"), ("active", "params_active"), ("active_non_embedding", "params_active_non_embedding")) if f in p},
        bench=[], cache=dict(fixed=0, window=0, window_full=0, grow=cache["kv"]), cache_bytes=cache,
        spec=["vocabulary", "embedding"], admission_notes=notes,
        profile_template=dict(
            intro="{num_layers} decoder layers with grouped-query attention ({num_attention_heads} query heads over {num_kv_heads} key-value heads"
                  + (", per-head QK-norm" if p.get("qk_norm") else "") + "); " + ffn + "."
                  + (" A Pixtral vision encoder feeds image tokens into the language model." if vision else ""),
            use="Each token caches the keys and values of {num_kv_heads} heads of {head_dim} values per layer ({cache_kv} bytes per token at {cache_bits} bits).",
            risk="Structural record verified from config, safetensors headers and the pinned implementation. Capabilities and evaluation results have not been reviewed.",
            reason="", tools="", input="Text and images" if vision else "Text",
        ),
    )  # fmt: skip
    status = lambda f: checks[f]["status"] if f in checks else "verified configuration"  # noqa: E731
    group = p["num_attention_heads"] // p["num_kv_heads"]
    tags = {
        "gqa": {"scope": f"All {n} layers: {p['num_attention_heads']} query heads share {p['num_kv_heads']} key-value heads ({group} per group).", "status": status("num_kv_heads"), "fields": ["num_attention_heads", "num_kv_heads"]},
        "kv-cache": {"scope": f"{2 * p['num_kv_heads'] * p['head_dim']:,} cached values per token per layer (keys and values).", "status": status("num_kv_heads"), "fields": ["num_kv_heads", "head_dim", "num_layers"]},
        "rope": {"scope": f"Rotary encoding on all {p['head_dim']} values of each query and key head.", "status": status("rope"), "fields": ["rope", "head_dim"]},
        "silu": {"scope": "Published feed-forward activation; not a claim about every activation in the model.", "status": status("activation"), "fields": ["activation"]},
        "rmsnorm": {"scope": "Decoder normalization (RMSNorm) in the pinned implementation.", "status": "reference implementation", "fields": ["block_shapes"]},
    }  # fmt: skip
    if p.get("qk_norm"):
        tags["qk-norm"] = {
            "scope": f"Per-head RMSNorm on queries and keys ({p['head_dim']} values) before RoPE.",
            "status": status("qk_norm"),
            "fields": ["qk_norm", "block_shapes"],
        }
    if moe:
        tags["moe"] = {
            "scope": f"Routed experts in all {n} layers; softmax scores, top-{p['moe_active_experts']}.",
            "status": status("moe_num_experts"),
            "fields": ["moe_active_experts", "moe_num_experts", "moe_routing"],
        }
    model["profile"] = render_profile(model["profile_template"], p, cache, mid)
    attach_candidate_concepts(tags, diagram, p, sel["facts"], checks)
    ref = sel["entries"].get("reference", {}).get("url", "")
    return model, dict(id=mid, sha=sha, p=p, dense=0, extra=False, tags=tags, reference=ref)


# ---------------------------------------------------------------- Gemma 4 (sliding and global attention, sandwich norms)
GEMMA4_IGNORED = set(
    "audio_config audio_token_id boa_token_id boi_token_id eoa_token_id eoa_token_index eoi_token_id eos_token_id "
    "image_token_id initializer_range text_config.attention_bias text_config.attention_dropout text_config.bos_token_id "
    "text_config.dtype text_config.eos_token_id text_config.expert_intermediate_size text_config.initializer_range "
    "text_config.pad_token_id text_config.rms_norm_eps text_config.tie_word_embeddings text_config.top_k_experts "
    "text_config.use_bidirectional_attention text_config.use_cache "
    "text_config.vocab_size_per_layer_input transformers_version video_token_id vision_soft_tokens_per_image "
    "text_config.moe_intermediate_size".split()  # null unless the MoE block is enabled, which is refused by name
)


GEMMA3_IGNORED = set(
    "_sliding_window_pattern attention_bias attention_dropout attn_logit_softcapping bos_token_id eos_token_id "
    "initializer_range pad_token_id rms_norm_eps transformers_version use_bidirectional_attention use_cache "
    "boi_token_index eoi_token_index image_token_index mm_tokens_per_image".split()
)


def compile_local_global(record, p, diagram):
    """Sliding/global sandwich decoders (Gemma 4, Gemma 4 unified, Gemma 3). Every structural feature is admitted only
    with the facts its drawing needs; an unknown configuration key or a missing essential fact stops admission."""
    from graph_evidence import select  # noqa: PLC0415
    from semantics import cache_bytes  # noqa: PLC0415

    mid, sha = record["id"], record["source_commit"]
    sel = select(mid, sha, p)
    notes = record.get("admission_notes", [])
    gemma3 = p.get("query_pre_attn_scalar") is not None
    ignored = (GEMMA3_IGNORED | {"text_config." + k for k in GEMMA3_IGNORED}) if gemma3 else GEMMA4_IGNORED
    unknown = {
        # Vision and audio paths are not drawn (the diagram is labelled text decoder only).
        k
        for k in record["config_coverage"]["unconsumed"]
        if not k.startswith(("vision_config.", "audio_config."))
    } - ignored
    require(not unknown, "Unrecognized configuration keys: " + ", ".join(sorted(unknown)))
    checks = {c["field"]: c for c in record["checks"]}
    resolved = {n.split(":")[0] for n in notes}
    require(
        all(checks[x]["value"] == v for x, v in p.items() if x in checks and x not in resolved),
        "Published fields differ from verifier decisions",
    )
    n, types = p["num_layers"], p["layer_types"]
    # Both layer types must occur; nothing is assumed about which type the last layer has.
    require(set(types) == {"sliding_attention", "full_attention"}, "Unsupported layer schedule")
    require(p.get("sandwich_norm") is True and p.get("tied_embeddings") is True, "Outside the local/global adapter")
    require(
        p.get("activation") == "gelu_pytorch_tanh" and p.get("ffn_gated") is True, "Outside the local/global adapter"
    )
    require(not p.get("bidirectional_attention"), "Bidirectional text attention: not drawn")
    if gemma3:
        rope = p.get("rope") or {}
        require(
            {"sliding_attention", "full_attention"} <= rope.keys(), "Gemma 3 RoPE per layer type is not established"
        )
        require(not p.get("attention_k_eq_v") and not p.get("kv_shared_layer_count"), "Outside the Gemma 3 path")
    else:
        require(p.get("global_head_dim") and "attention_k_eq_v" in p, "Global-layer head layout is not established")
        if p.get("attention_k_eq_v"):
            require(p.get("num_global_kv_heads"), "k_eq_v without a global key-value head count")
    if p.get("moe_parallel_block"):
        require(
            all(
                p.get(k)
                for k in ("moe_num_experts", "moe_active_experts", "moe_expert_intermediate", "dense_ffn_intermediate")
            )
            and not p.get("moe_shared_experts"),
            "Parallel MoE block without expert count, active count and width",
        )
    if p.get("per_layer_input_size"):
        require(p.get("per_layer_vocab_size"), "Per-layer inputs without the per-layer vocabulary")
    if p.get("kv_shared_layer_count"):
        from graph import kv_sharing  # noqa: PLC0415

        share = kv_sharing(p)
        require(
            share is not None and len(share["source"]) == p["kv_shared_layer_count"],
            "KV sharing without a producer for every reusing layer",
        )
    require(record["params"]["counted_from_weights"]["total"] == p["params_total"], "Weight count mismatch")
    rule = (sel["facts"].get("kv_cache_window") or {}).get("value")
    cache = cache_bytes(p, window_rule=rule)
    kv = cache["kv"]
    require(isinstance(kv, dict) and kv.get("window"), "Sliding-window cache rule is not established")
    slide, full = types.count("sliding_attention"), types.count("full_attention")
    window = kv["window"]
    url, publisher, title = f"https://huggingface.co/{mid}", publisher_name(mid), mid.split("/")[1]
    scalar = not gemma3  # Gemma 4 layers store a layer_scalar buffer (the template checks it against the headers)
    intro = (
        "{num_layers} decoder layers with sandwich normalization: {sliding_layers} sliding-window layers "
        "({sliding_window} positions) and {global_layers} global layers."
    )
    if p.get("attention_k_eq_v"):
        intro += " Global layers use a wider head and take their values from the keys."
    if gemma3:
        intro += " Attention scores are multiplied by the inverse square root of query_pre_attn_scalar ({query_pre_attn_scalar})."
    if p.get("kv_shared_layer_count"):
        intro += (
            " The last {kv_shared_layer_count} layers reuse the keys and values of an earlier layer of their type"
            " and add nothing to the cache."
        )
    if p.get("moe_parallel_block"):
        intro += (
            " Each layer runs a dense GeGLU MLP {dense_ffn_intermediate} wide beside {moe_active_experts} of"
            " {moe_num_experts} routed experts ({moe_expert_intermediate} wide), read from the residual before the"
            " pre-FFN norm."
        )
    else:
        doubled = p.get("double_wide_mlp") and p.get("kv_shared_layer_count")
        intro += " A GeGLU block {ffn_intermediate} wide in every layer" + (
            ", twice as wide in the layers that reuse keys and values." if doubled else "."
        )
    if p.get("per_layer_input_size"):
        intro += " Each layer adds a third residual branch driven by its own per-layer input of {per_layer_input_size} values."
    if scalar:
        intro += " Each layer's output is multiplied by its stored one-value layer scalar."
    media = [
        m
        for m, present in (
            ("images", p.get("vision_encoder_layers") or p.get("vision_patch_size")),
            ("audio", (p.get("parameter_components") or {}).get("audio")),
        )
        if present
    ]
    model = dict(
        id=mid, title=title, publisher=publisher, reference=True, source_commit=sha, diagram_commit=sha,
        source_url=f"{url}/tree/{sha}", config=f"{url}/blob/{sha}/{p['config_file']}", card=f"{url}/blob/{sha}/README.md",
        pub={x: v for x, v in p.items() if not isinstance(v, (list, dict))}, layers=types, context=p["context_length"],
        params={"total": p["params_total"]},
        bench=[], cache=dict(fixed=0, window=window, window_full=kv["windowed"] * window, grow=kv["grow"]),
        cache_bytes=cache, spec=["vocabulary", "embedding"], admission_notes=notes,
        profile_template=dict(
            intro=intro,
            use="Global layers cache {cache_kv_grow} bytes per token for the whole context; sliding layers add {cache_kv_windowed} bytes per token "
                "for their last {cache_kv_window} positions only ({cache_bits}-bit values).",
            risk="Structural record verified from config, safetensors headers and the pinned implementation. Capabilities and evaluation results have not been reviewed.",
            reason="", tools="",
            input=("Text, " + " and ".join(media) + "; the diagram draws the text decoder only") if media else "Text",
        ),
    )  # fmt: skip
    status = lambda f: checks[f]["status"] if f in checks else "verified configuration"  # noqa: E731
    rope = p.get("rope") or {}
    partial = (rope.get("full_attention") or {}).get("partial_rotary_factor")
    linear = ((rope.get("full_attention") or {}).get("scaling") or {}).get("factor")
    global_head = p.get("global_head_dim") or p["head_dim"]
    global_kv = p["num_global_kv_heads"] if p.get("attention_k_eq_v") else p["num_kv_heads"]
    if partial:
        rope_scope = f"proportional RoPE on global layers ({2 * int(partial * global_head // 2):,} of {global_head} values rotate)."
    elif linear:
        rope_scope = f"linear RoPE scaling ×{linear:g} on global layers only."
    else:
        rope_scope = "default RoPE on global layers with their own base."
    tags = {
        "sliding-window": {"scope": f"{slide} of {n} layers attend over the last {p['sliding_window']:,} positions.", "status": status("sliding_window"), "fields": ["sliding_window", "layer_types"]},
        ("mqa" if p["num_kv_heads"] == global_kv == 1 else "gqa"): {"scope": f"Sliding layers: {p['num_attention_heads']} query heads over {p['num_kv_heads']} KV head{'s' if p['num_kv_heads'] != 1 else ''}; global layers over {global_kv} (head {global_head}).", "status": status("num_kv_heads"), "fields": ["num_kv_heads", "num_global_kv_heads"]},
        "qk-norm": {"scope": "Per-head RMSNorm on queries and keys" + ("" if gemma3 else " (and a weightless value norm)") + " before attention.", "status": status("qk_norm"), "fields": ["qk_norm", "block_shapes"]},
        "kv-cache": {"scope": f"Global layers keep every position; sliding layers keep their last {window:,}." + (" Layers that reuse keys and values store nothing." if p.get("kv_shared_layer_count") else ""), "status": status("sliding_window"), "fields": ["sliding_window", "layer_types", "num_kv_heads"]},
        "rope": {"scope": "Default RoPE on sliding layers; " + rope_scope, "status": status("rope"), "fields": ["rope"]},
        "rmsnorm": {"scope": "RMSNorms before and after each residual branch (sandwich normalization) in the pinned implementation.", "status": status("sandwich_norm"), "fields": ["sandwich_norm", "block_shapes"]},
    }  # fmt: skip
    env_cache = {"kv_grow": kv["grow"], "kv_windowed": kv["windowed"], "kv_window": window}
    q = dict(p, sliding_layers=slide, global_layers=full)
    model["profile"] = render_profile(model["profile_template"], q, env_cache, mid)
    attach_candidate_concepts(tags, diagram, p, sel["facts"], checks)
    ref = sel["entries"].get("reference", {}).get("url", "")
    return model, dict(id=mid, sha=sha, p=p, dense=0, extra=False, tags=tags, reference=ref)


compile_gemma4 = compile_local_global  # the qualified Gemma 4 path, kept under its earlier name


COMPOSED_COMPILERS = {"gqa": compile_gqa}  # registry composition `compiler` names -> family checks


def compile_composed(record, diagram, composition):
    """Admission by registry composition (tools/compose.py) instead of by model type: the same preamble as
    compile_record, then the composition's family compiler with the composition's checked configuration policy."""
    mid, sha = record["id"], record["source_commit"]
    require(re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", mid, re.ASCII), "Invalid repository ID")
    require(re.fullmatch("[a-f0-9]{40}", sha), "Pin a full source revision")
    require(record["review_queue"] == [], "Resolve the verifier review queue")
    p = render_values(record)  # publication holds apply in full
    p["config_file"] = record.get("config_file", "config.json")
    require(p["config_file"] == "config.json", "Composition reads config.json only")
    compiler = COMPOSED_COMPILERS.get(composition["compiler"])
    require(compiler is not None, f"Unknown composition compiler {composition['compiler']}")
    return compiler(record, p, diagram, composed=composition)


def compile_mistral3(record, p, diagram):
    return compile_mla_moe(record, p, diagram)


FAMILIES = {
    "qwen3": compile_qwen3,
    "glm4_moe_lite": compile_glm4_moe_lite,
    **{family: compile_mla_moe for family in FAMILY_RULES},
    "mistral3": compile_mistral3,  # MLA checkpoints keep the MLA adapter; dense ones go to compile_gqa
    "gemma4": compile_gemma4,
    # Same verified text decoder (modeling_gemma4_unified.py: attention, MLP, norms and embedding identical to
    # Gemma 4 at c23aa74; the decoder layer is the Gemma 4 layer without MoE and per-layer inputs).
    "gemma4_unified": compile_gemma4,
    "gemma3": compile_local_global,  # Gemma 3 text decoder (modeling_gemma3.py), same sandwich local/global layout
    "gemma3_text": compile_local_global,
    **{family: compile_gqa for family in GQA_TYPES - {"mistral3"}},
}
