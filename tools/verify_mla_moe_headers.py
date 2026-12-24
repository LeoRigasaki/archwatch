"""Independent safetensors-header check for DeepSeek-style MLA + MoE (+ MTP) checkpoints, e.g. glm4_moe_lite.

Predicts the complete tensor inventory (every name, shape and dtype) from the pinned config alone, then compares
it with the checkpoint's safetensors headers, read by HTTP range requests (no weights). It does not use the
pipeline's own counter (weights.count), so agreement between the two is an independent confirmation of:

  - layer schedule: N decoder layers, the first `first_k_dense_replace` dense, the rest MoE, plus MTP layers;
  - tensor shapes of MLA (q/kv low-rank paths), router, routed and shared experts, embeddings and heads;
  - routing state: a float32 e_score_correction_bias per MoE router (selection bias, noaux_tc);
  - parameter totals (main model, MTP module, stored checkpoint, active per token) and the MLA cache width.

  python tools/verify_mla_moe_headers.py zai-org/GLM-4.7-Flash --revision <sha> --out report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from math import prod
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from archwatch import hub  # noqa: E402


def expected_inventory(c: dict) -> dict[str, tuple[list[int], str]]:
    h, n, heads = c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"]
    qk = c["qk_nope_head_dim"] + c["qk_rope_head_dim"]
    E, ei, si = c["n_routed_experts"], c["moe_intermediate_size"], c["moe_intermediate_size"] * c["n_shared_experts"]
    out = {}

    def add(name, shape, dtype="BF16"):
        out[name] = (shape, dtype)

    def layer(i):
        pre = f"model.layers.{i}."
        add(pre + "input_layernorm.weight", [h])
        add(pre + "post_attention_layernorm.weight", [h])
        if c.get("q_lora_rank"):
            add(pre + "self_attn.q_a_proj.weight", [c["q_lora_rank"], h])
            add(pre + "self_attn.q_a_layernorm.weight", [c["q_lora_rank"]])
            add(pre + "self_attn.q_b_proj.weight", [heads * qk, c["q_lora_rank"]])
        else:
            add(pre + "self_attn.q_proj.weight", [heads * qk, h])
        add(pre + "self_attn.kv_a_proj_with_mqa.weight", [c["kv_lora_rank"] + c["qk_rope_head_dim"], h])
        add(pre + "self_attn.kv_a_layernorm.weight", [c["kv_lora_rank"]])
        add(pre + "self_attn.kv_b_proj.weight", [heads * (c["qk_nope_head_dim"] + c["v_head_dim"]), c["kv_lora_rank"]])
        add(pre + "self_attn.o_proj.weight", [h, heads * c["v_head_dim"]])
        if i < c["first_k_dense_replace"]:
            for k, s in (
                ("gate", [c["intermediate_size"], h]),
                ("up", [c["intermediate_size"], h]),
                ("down", [h, c["intermediate_size"]]),
            ):
                add(pre + f"mlp.{k}_proj.weight", s)
        else:
            add(pre + "mlp.gate.weight", [E, h])
            add(pre + "mlp.gate.e_score_correction_bias", [E], "F32")
            for e in range(E):
                for k, s in (("gate", [ei, h]), ("up", [ei, h]), ("down", [h, ei])):
                    add(pre + f"mlp.experts.{e}.{k}_proj.weight", s)
            for k, s in (("gate", [si, h]), ("up", [si, h]), ("down", [h, si])):
                add(pre + f"mlp.shared_experts.{k}_proj.weight", s)

    add("model.embed_tokens.weight", [c["vocab_size"], h])
    add("model.norm.weight", [h])
    if not c.get("tie_word_embeddings"):
        add("lm_head.weight", [c["vocab_size"], h])
    for i in range(n):
        layer(i)
    for i in range(n, n + c.get("num_nextn_predict_layers", 0)):
        layer(i)
        pre = f"model.layers.{i}."
        add(pre + "enorm.weight", [h])
        add(pre + "hnorm.weight", [h])
        add(pre + "eh_proj.weight", [h, 2 * h])
        add(pre + "embed_tokens.weight", [c["vocab_size"], h])
        add(pre + "shared_head.norm.weight", [h])
        add(pre + "shared_head.head.weight", [c["vocab_size"], h])
    return out


def verify(repo: str, revision: str) -> dict:
    info = hub.repo_info(repo)
    if info["sha"] != revision:
        raise SystemExit(f"{repo} is now at {info['sha']}, not the pinned {revision}")
    config = hub.get_json(repo, "config.json", revision=revision)
    headers = hub.safetensors_headers(repo, info=info)
    return {"repo": repo, "revision": revision} | compare(config, headers)


def compare(config: dict, headers: dict) -> dict:
    """Compare the predicted inventory with safetensors headers ({name: {shape, dtype}}); no network."""
    actual = {k: (v["shape"], v["dtype"]) for k, v in headers.items()}
    want = expected_inventory(config)
    missing, extra = sorted(set(want) - set(actual)), sorted(set(actual) - set(want))
    wrong = sorted(
        k for k in set(want) & set(actual) if list(want[k][0]) != list(actual[k][0]) or want[k][1] != actual[k][1]
    )
    n, E, k_active = config["num_hidden_layers"], config["n_routed_experts"], config["num_experts_per_tok"]
    size = {k: prod(s) for k, (s, _) in actual.items()}
    main = sum(
        v
        for k, v in size.items()
        if not k.startswith(f"model.layers.{n}.")
        and not any(k.startswith(f"model.layers.{i}.") for i in range(n, n + 8))
    )
    mtp = sum(size.values()) - main
    routed_per_layer = 3 * config["moe_intermediate_size"] * config["hidden_size"]
    moe_layers = n - config["first_k_dense_replace"]
    # Counting convention 2: per-token weights, input embedding excluded (a row lookup), output head counted.
    active = main - size["model.embed_tokens.weight"] - moe_layers * (E - k_active) * routed_per_layer
    cache_width = config["kv_lora_rank"] + config["qk_rope_head_dim"]
    return {
        "tensors": {
            "expected": len(want),
            "actual": len(actual),
            "missing": missing[:20],
            "extra": extra[:20],
            "shape_or_dtype_mismatch": wrong[:20],
        },
        "inventory_matches": not (missing or extra or wrong),
        "schedule": {
            "decoder_layers": n,
            "dense_layers": config["first_k_dense_replace"],
            "moe_layers": moe_layers,
            "mtp_layers": config.get("num_nextn_predict_layers", 0),
        },
        "routing": {
            "experts": E,
            "active": k_active,
            "shared": config["n_shared_experts"],
            "selection_bias_tensors": sum(
                1
                for k, (s, d) in actual.items()
                if k.endswith("mlp.gate.e_score_correction_bias") and d == "F32" and s == [E]
            ),
            "topk_method": config.get("topk_method"),
            "norm_topk_prob": config.get("norm_topk_prob"),
            "routed_scaling_factor": config.get("routed_scaling_factor"),
            "groups": [config.get("n_group"), config.get("topk_group")],
        },
        "params": {"main": main, "mtp": mtp, "stored": main + mtp, "active_per_token": active},
        "cache": {"values_per_token_per_layer": cache_width, "bytes_per_token_bf16": 2 * cache_width * n},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo")
    ap.add_argument("--revision", required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    report = verify(args.repo, args.revision)
    text = json.dumps(report, indent=1)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    sys.exit(0 if report["inventory_matches"] else 1)


if __name__ == "__main__":
    main()
