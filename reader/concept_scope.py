"""Which candidate concepts apply to a model, decided from its verified fields and implementation facts only.

Concept definitions live in catalog/concepts-candidate.yaml (existence). This module decides applicability: a concept
is attached to a model only when the condition below holds for that model's verified values. No condition names a
model or a family. Each attached concept carries the Reader's per-model scope, status and fields.
"""

from pathlib import Path

import yaml

DEFINITIONS = Path(__file__).resolve().parent / "catalog" / "concepts-candidate.yaml"
KEYS = ("title", "short", "summary", "mechanism")


def definitions():
    doc = yaml.safe_load(DEFINITIONS.read_text())
    if doc.get("version") != 1:
        raise ValueError(f"{DEFINITIONS.name}: expected version 1")
    for k, v in doc["concepts"].items():
        if set(v) - set(KEYS) or not {"title", "short", "summary"} <= set(v):
            raise ValueError(f"{DEFINITIONS.name}: concept {k} needs title, short, summary (and optionally mechanism)")
    return doc["concepts"]


def _yarn(p):
    rope = p.get("rope") or {}
    s = rope.get("scaling") if isinstance(rope.get("scaling"), dict) else rope
    return s if s.get("type") == "yarn" or s.get("rope_type") == "yarn" else None


def applicable(p, facts, status):
    """{concept: {scope, status, fields}} for the candidate concepts whose conditions hold for this model."""
    r, out = p.get("moe_routing") or {}, {}
    fmt = lambda v: f"{int(v):,}" if isinstance(v, (int, float)) and float(v).is_integer() else str(v)  # noqa: E731
    if y := _yarn(p):
        out["yarn"] = dict(
            scope=f"YaRN factor {fmt(y['factor'])} over {fmt(y['original_max_position_embeddings'])} positions; softmax scale × mscale² "
            f"(mscale_all_dim {fmt(y.get('mscale_all_dim'))}).",
            status=status("rope"),
            fields=["rope"],
        )
    rope = p.get("rope") or {}
    if rope.get("llama_4_scaling_beta") is not None:
        out["query-position-scale"] = dict(
            scope=f"Queries × 1 + {rope['llama_4_scaling_beta']} · ln(1 + ⌊position / {fmt(rope['original_max_position_embeddings'])}⌋), after RoPE.",
            status=status("rope"),
            fields=["rope"],
        )
    if (r.get("n_group") or 1) > 1 and (r.get("topk_group") or 1) < r["n_group"]:
        rank = (facts.get("group_score") or {}).get("value")
        out["group-routing"] = dict(
            scope=f"{r['topk_group']} of {r['n_group']} groups kept per token"
            + (" (groups ranked by the sum of their two highest selection scores)." if rank == "top2_sum" else "."),
            status=status("moe_routing"),
            fields=["moe_routing"],
        )
    if r.get("topk_method") == "noaux_tc":
        out["selection-bias"] = dict(
            scope="e_score_correction_bias added to the scores for selection only; gates use the unbiased scores.",
            status=status("moe_routing"),
            fields=["moe_routing", "block_shapes"],
        )
    if p.get("moe_shared_experts"):
        n = p["moe_shared_experts"]
        out["shared-experts"] = dict(
            scope=f"{n} shared expert{'s' if n > 1 else ''} in every MoE layer"
            + (f", stored fused at width {fmt(p['moe_shared_expert_intermediate'])}." if n > 1 else "."),
            status=status("moe_shared_experts"),
            fields=["moe_shared_experts", "moe_shared_expert_intermediate"],
        )
    if p.get("moe_num_experts") and r.get("norm_topk_prob") is False:
        out["unnormalized-gates"] = dict(
            scope="norm_topk_prob false: the chosen experts keep their softmax probabilities as weights.",
            status=status("moe_routing"),
            fields=["moe_routing"],
        )
    if p.get("vision_encoder_layers") and p.get("vision_spatial_merge_size"):  # the drawn (Pixtral) image path
        v = p
        out["vision-patches"] = dict(
            scope=f"{v['vision_patch_size']} × {v['vision_patch_size']} patches of {v['vision_num_channels']} channels → {fmt(v['vision_hidden_size'])} values; 2D RoPE.",
            status=status("vision_patch_size"),
            fields=["vision_patch_size", "vision_hidden_size"],
        )
        out["vision-encoder"] = dict(
            scope=f"{v['vision_encoder_layers']} encoder layers, {v['vision_num_heads']} heads × {v['vision_head_dim']}, SwiGLU {fmt(v['vision_intermediate_size'])}.",
            status=status("vision_encoder_layers"),
            fields=["vision_encoder_layers", "vision_num_heads", "vision_intermediate_size"],
        )
        out["patch-merge"] = dict(
            scope=f"{v['vision_spatial_merge_size']} × {v['vision_spatial_merge_size']} patches per image token.",
            status=status("vision_spatial_merge_size"),
            fields=["vision_spatial_merge_size"],
        )
        out["multimodal-projector"] = dict(
            scope=f"{fmt(v['vision_hidden_size'])} → {fmt(v['hidden_size'])} → {fmt(v['hidden_size'])} with {v['vision_projector_activation'].upper()}.",
            status=status("vision_hidden_size"),
            fields=["vision_hidden_size", "hidden_size"],
        )
    if p.get("image_token_index") is not None:
        out["image-token-replacement"] = dict(
            scope=f"Embeddings of image token {p['image_token_index']} replaced by projected image features (masked scatter).",
            status=status("image_token_index"),
            fields=["image_token_index"],
        )
    return out
