"""SYNTHETIC test fixture: a made-up MLA + MoE + MTP model built from a handful of dimensions.

It is not a real model and carries no real evidence (every evidence entry has kind `synthetic`, which the graph
compiler accepts only for IDs under synthetic/). It exists to show that a second specification can reference the
same mechanisms, and that changing its dimensions changes the drawn dimensions, with no renderer change.

Tensor shapes and parameter counts are written out here from the dimensions directly (not from the mechanism
library), so the compiler's derived shapes are checked against an independent construction.

  python reader/checks/synthetic.py <output.yaml> [--hidden 1024 ...]
"""

import argparse
import copy

import yaml

DEFAULT = dict(hidden=1024, heads=16, head_dim=128, rope=32, v=128, q_rank=384, kv_rank=256, experts=32, k=2,
               width=512, shared=1, dense_layers=2, dense_width=4096, layers=12, vocab=32000)  # fmt: skip
SYNTHETIC = {"kind": "synthetic", "title": "SYNTHETIC test fixture: no source"}


def synthetic_doc(template, **dims):
    d = {**DEFAULT, **dims}
    h, H, hd, r, v, qr, kr = (d[x] for x in ("hidden", "heads", "head_dim", "rope", "v", "q_rank", "kv_rank"))
    E, k, w, sh, dl, dw, L, V = (
        d[x] for x in ("experts", "k", "width", "shared", "dense_layers", "dense_width", "layers", "vocab")
    )
    nope = hd - r
    attention = {
        "input_layernorm.weight": [h],
        "post_attention_layernorm.weight": [h],
        "self_attn.kv_a_layernorm.weight": [kr],
        "self_attn.kv_a_proj_with_mqa.weight": [kr + r, h],
        "self_attn.kv_b_proj.weight": [H * (nope + v), kr],
        "self_attn.o_proj.weight": [h, H * v],
        "self_attn.q_a_layernorm.weight": [qr],
        "self_attn.q_a_proj.weight": [qr, h],
        "self_attn.q_b_proj.weight": [H * hd, qr],
    }
    dense = {"mlp.down_proj.weight": [h, dw], "mlp.gate_proj.weight": [dw, h], "mlp.up_proj.weight": [dw, h]}
    moe = {
        "mlp.gate.e_score_correction_bias": [E],
        "mlp.gate.weight": [E, h],
        "mlp.shared_experts.down_proj.weight": [h, sh * w],
        "mlp.shared_experts.gate_proj.weight": [sh * w, h],
        "mlp.shared_experts.up_proj.weight": [sh * w, h],
    }
    attn = qr * h + qr + H * hd * qr + (kr + r) * h + kr + H * (nope + v) * kr + h * H * v
    dense_layer = attn + 2 * h + 3 * dw * h
    moe_layer = attn + 2 * h + E * h + E + 3 * sh * w * h + E * 3 * w * h
    total = 2 * V * h + h + dl * dense_layer + (L - dl) * moe_layer
    mtp = moe_layer + 3 * h + 2 * h * h + 2 * V * h
    active = total - V * h - (L - dl) * (E - k) * 3 * w * h
    doc = copy.deepcopy(template)
    entry = doc["models"][0]
    a = entry["architecture"]
    a.update(
        schedule=[{"repeat": L, "pattern": ["full_attention_mla"]}],
        num_layers=L, hidden_size=h, vocab_size=V, num_attention_heads=H, num_kv_heads=H, head_dim=hd, v_head_dim=v,
        mla_qk_rope_head_dim=r, mla_q_lora_rank=qr, mla_kv_lora_rank=kr, mla_cached_width_per_token=kr + r,
        moe_num_experts=E, moe_active_experts=k, moe_expert_intermediate=w, moe_shared_experts=sh,
        moe_shared_expert_intermediate=sh * w, dense_layers=dl, dense_ffn_intermediate=dw,
        layer_type_counts={"full_attention_mla": L}, layer_pattern_per_layer=["mla"] * L, model_type="synthetic_mla_moe",
        params_total=total, params_mtp=mtp, params_stored=total + mtp, params_active=active,
        params_active_non_embedding=active - V * h, parameter_components={}, weight_header_summary={},
        block_shapes={"globals": {"embed_tokens.weight": [V, h], "lm_head.weight": [V, h], "norm.weight": [h]},
                      "mixers": {"full_attention_mla": {"layers": L, "tensors": attention}},
                      "ffns": [{"layer_ranges": [[0, dl - 1]], "tensors": dense}, {"layer_ranges": [[dl, L - 1]], "tensors": moe}]},
    )  # fmt: skip
    entry["id"] = "synthetic/mla-moe-test"
    entry["reader"].update(
        title="Synthetic MLA-MoE (test fixture)",
        publisher="synthetic",
        reference=False,
        profile={
            "intro": "SYNTHETIC test fixture, not a real model.",
            "use": "",
            "risk": "No real evidence.",
            "reason": "",
            "tools": "",
            "input": "Text",
        },
    )
    entry["diagram"]["tags"] = {
        t: {**v, "scope": "SYNTHETIC test fixture", "status": "synthetic"} for t, v in entry["diagram"]["tags"].items()
    }
    entry["diagram"]["reference"] = ""
    g = entry["graph"]
    g["attention"][0]["layers"] = [1, L]
    g["ffn"][0]["layers"], g["ffn"][1]["layers"] = [1, dl], [dl + 1, L]
    g["cache"]["expect"] = {"mla_latent": 2 * (kr + r) * L, "expanded_kv": 2 * H * (hd + v) * L}
    g["evidence"] = {key: dict(SYNTHETIC) for key in g["evidence"]}
    doc.pop("concepts", None)
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("template", help="A generated version-2 YAML to borrow the structure from")
    parser.add_argument("output")
    for key, value in DEFAULT.items():
        parser.add_argument(f"--{key.replace('_', '-')}", type=int, default=value)
    args = vars(parser.parse_args())
    template = yaml.safe_load(open(args.pop("template")))
    out = args.pop("output")
    with open(out, "w") as f:
        f.write("# SYNTHETIC test fixture (reader/checks/synthetic.py). Not a real model; no real evidence.\n")
        f.write(yaml.safe_dump(synthetic_doc(template, **args), sort_keys=False, allow_unicode=True, width=120))
    print(out)
