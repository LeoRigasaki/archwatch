"""Conservative adapter from verified ArchWatch records to offline Reader entries."""

import re
from math import prod

from archwatch.publication import render_values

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
    require(p.get("model_type") == "qwen3", "Needs a reviewed model-family adapter")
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
