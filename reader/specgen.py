"""Generate a version-2 catalog entry (graph spec v1) from an admitted pipeline record.

  python reader/specgen.py <record.json> --output <model.yaml>

The record first passes Reader admission (admission.compile_record and its family verification). The graph is then
proposed from the record's verified features, never from its model type:

  attention   MLA; variant q_lora (query latent) or direct_query; features yarn and llama4_query_scale from the
              published rope structure
  ffn         swiglu for dense blocks; moe with a variant chosen from the routing facts (sigmoid with bias,
              group-limited sigmoid, greedy softmax, normalized softmax); feature multi_shared
  output      mtp_decoding when one MTP layer is stored, otherwise decoding
  input       pixtral_vision when a Pixtral-style vision block is stored

Evidence comes from reader/evidence (implementations, runtimes, reports, checkpoints) and is selected for this exact
checkpoint. An approved model with the same revision is marked `replaces` and inherits its curated Reader content at
load time instead of copying it. The output is plain YAML; every value is re-verified by the catalog compiler.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from admission import compile_record
from catalog import CATALOG, load_catalog
from graph_evidence import graph_evidence, select

READER_KEYS = ("title", "publisher", "reference", "bench", "spec", "profile")
CACHE_ORDER = ("mla_latent_dsa_fp8", "mla_latent_dsa_bf16", "mla_latent", "expanded_kv", "expanded_kv_padded", "kv")


def schedule(layers):
    groups = []
    for kind in layers:
        if groups and groups[-1]["pattern"] == [kind]:
            groups[-1]["repeat"] += 1
        else:
            groups.append({"repeat": 1, "pattern": [kind]})
    return groups


def rope_features(p):
    """YaRN (nested under `scaling` or flat) and the Llama-4 query scale, with bindings to the published paths."""
    rope = p.get("rope") or {}
    nested = isinstance(rope.get("scaling"), dict)
    yarn = rope.get("scaling") if nested else rope
    features, bind = [], {}
    if (yarn.get("type") or yarn.get("rope_type")) == "yarn":
        base = "rope.scaling." if nested else "rope."
        features.append("yarn")
        for local, key in (
            ("yarn_factor", "factor"),
            ("yarn_original", "original_max_position_embeddings"),
            ("yarn_mscale", "mscale"),
            ("yarn_mscale_all", "mscale_all_dim"),
        ):
            bind[local] = base + key
    if rope.get("llama_4_scaling_beta") is not None:
        features.append("llama4_query_scale")
        bind.update(l4_beta="rope.llama_4_scaling_beta", l4_original="rope.original_max_position_embeddings")
    return features, bind


def moe_variant(p):
    r, scoring = p.get("moe_routing") or {}, p.get("moe_scoring")
    groups = r.get("n_group", 1) != r.get("topk_group", 1)
    if scoring == "sigmoid" and r.get("topk_method") == "noaux_tc" and r.get("norm_topk_prob") is True:
        return "sigmoid_noaux_tc_grouped" if groups else "sigmoid_noaux_tc"
    if scoring == "softmax" and r.get("topk_method") == "greedy" and r.get("norm_topk_prob") is False:
        return "softmax_greedy"
    if scoring == "softmax" and "topk_method" not in r and r.get("norm_topk_prob") is True and not groups:
        return "softmax_topk_norm"
    return None


def gqa_attention(p, shapes):
    """Grouped-query attention section, its variant chosen from the header tensor names (never from a model name)."""
    names = set(shapes["mixers"]["full_attention"]["tensors"])
    if (p.get("rope") or {}).keys() - {"rope_theta"}:
        return None  # rotary scaling variants are not in the library yet
    layer = {"input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.o_proj.weight"}
    if names == layer | {"self_attn.qkv_proj.weight"}:
        variant = "fused_qkv"
    elif names == layer | {"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"}:
        variant = "standard"
    elif names == layer | {"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                           "self_attn.q_norm.weight", "self_attn.k_norm.weight"}:  # fmt: skip
        variant = "qk_norm"
    else:
        return None
    return {"mechanism": "gqa", "variant": variant, "layers": [1, p["num_layers"]], "tensors": "mixers.full_attention"}


SANDWICH_TENSORS = {"input_layernorm.weight", "post_attention_layernorm.weight", "pre_feedforward_layernorm.weight",
                    "post_feedforward_layernorm.weight"}  # fmt: skip
QK_TENSORS = {"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.o_proj.weight", "self_attn.q_norm.weight",
              "self_attn.k_norm.weight"}  # fmt: skip


def local_global_attention(p, shapes):
    """Sliding/global sandwich attention: one section per contiguous run of layers with the same variant and KV role
    (own keys and values, the producer later layers reuse, or a reuser). Variants follow the header tensors and the
    configuration (attention_k_eq_v, query_pre_attn_scalar, RoPE scaling), never a model name."""
    from graph import kv_sharing  # noqa: PLC0415

    names = {k: set(v["tensors"]) for k, v in shapes["mixers"].items()}
    scalar = "layer_scalar" in names["sliding_attention"]
    base = SANDWICH_TENSORS | QK_TENSORS | ({"layer_scalar"} if scalar else set())
    k_eq_v = bool(p.get("attention_k_eq_v"))
    want = {"sliding_attention": base | {"self_attn.v_proj.weight"},
            "full_attention": base | (set() if k_eq_v else {"self_attn.v_proj.weight"})}  # fmt: skip
    if names != want:
        return None
    if p.get("query_pre_attn_scalar") is not None:  # scores × query_pre_attn_scalar^-0.5, no value norm
        linear = ((p.get("rope") or {}).get("full_attention") or {}).get("scaling")
        variants = {
            "sliding_attention": "scaled_sliding",
            "full_attention": "scaled_global_linear" if linear else "scaled_global",
        }
    else:
        variants = {"sliding_attention": "sliding", "full_attention": "global_k_eq_v" if k_eq_v else "global"}
    share = kv_sharing(p) or {"source": {}, "consumers": {}}
    types, runs = p["layer_types"], []
    for i, kind in enumerate(types):
        role = ["kv_reuse"] if i in share["source"] else ["kv_store"] if i in share["consumers"] else []
        key = (variants[kind], tuple(role), share["source"].get(i))
        if runs and runs[-1][0] == key and not role == ["kv_store"]:
            runs[-1][2] = i
        else:
            runs.append([key, i, i])
    sections = []
    for (variant, role, _), start, end in runs:
        section = {"mechanism": "gemma4_attention", "variant": variant}
        if role:
            section["features"] = list(role)
        section.update(layers=[start + 1, end + 1], tensors=f"mixers.{types[start]}")
        sections.append(section)
    return sections


def propose_graph(p, mtp_drawn=True):
    """The mechanism sections a record supports, or None when its features are not all covered."""
    n, shapes = p["num_layers"], p.get("block_shapes", {})
    if set(shapes.get("mixers", {})) == {"sliding_attention", "full_attention"} and p.get("sandwich_norm"):
        attention = local_global_attention(p, shapes)
        if attention is None:
            return None
        scalar = "layer_scalar" in shapes["mixers"]["sliding_attention"]["tensors"]
        layer = (
            "sandwich_residual_ple"
            if p.get("per_layer_input_size")
            else "sandwich_residual"
            if scalar
            else "sandwich_residual_plain"
        )
        graph = finish_graph(p, shapes, {"layer": layer, "attention": attention, "ffn": []}, mtp_drawn)
        if graph and p.get("per_layer_input_size"):  # the third residual branch, from the per-layer tensor block
            blocks = shapes.get("per_layer") or []
            if len(blocks) != 1 or blocks[0]["layer_ranges"] != [[0, n - 1]]:
                return None
            graph["per_layer"] = [
                {"mechanism": "per_layer_input", "variant": "gated", "layers": [1, n], "tensors": "per_layer.0"}
            ]
        if graph and p.get("final_logit_softcapping"):
            graph["output"]["features"] = ["logit_softcap"]
        if graph and p.get("vision_encoder_layers"):  # the vision path is not drawn: label the diagram text-only
            graph["input"] = {"mechanism": "text_only_input", "variant": "standard"}
        elif graph and p.get("vision_patch_size"):  # encoder-free image input (an embedder), also not drawn
            graph["input"] = {"mechanism": "text_only_input", "variant": "encoder_free"}
        return graph
    if set(p["layer_types"]) == {"full_attention"} and set(shapes.get("mixers", {})) == {"full_attention"}:
        attention = gqa_attention(p, shapes)
        if attention is None:
            return None
        return finish_graph(p, shapes, {"layer": "pre_norm_residual", "attention": [attention], "ffn": []}, mtp_drawn)
    kinds = set(p["layer_types"])
    if kinds not in ({"full_attention_mla"}, {"indexed_mla"}) or set(shapes.get("mixers", {})) != kinds:
        return None
    (kind,) = kinds
    features, bind = rope_features(p)
    if kind == "indexed_mla":  # the lightning indexer feature of the mla mechanism (Phase 6D.5)
        features = [*features, "lightning_indexer"]
    attention = {
        "mechanism": "mla",
        "variant": "q_lora" if p.get("mla_q_lora_rank") else "direct_query",
        "layers": [1, n],
        "tensors": f"mixers.{kind}",
    }
    if features:
        attention.update(features=features, bind=bind) if bind else attention.update(features=features)
    return finish_graph(p, shapes, {"layer": "pre_norm_residual", "attention": [attention], "ffn": []}, mtp_drawn)


def layer_kind_labels(graph, kinds):
    """{layer kind: label} for layer kinds a graph's attention sections draw, from the mechanism library (a feature
    that sets the layer type also sets the label). Nothing is named in code."""
    if not kinds:
        return {}
    from graph import load_library  # noqa: PLC0415

    lib, out = load_library(), {}
    for section in graph.get("attention", []):
        mech = lib["mechanisms"][section["mechanism"]]
        label, layer_type = mech.get("label"), mech.get("layer_type")
        for f in section.get("features", []):
            feature = mech.get("features", {}).get(f) or {}
            layer_type, label = feature.get("layer_type", layer_type), feature.get("label", label)
        if layer_type in kinds and label:
            out[layer_type] = label
    return out


def finish_graph(p, shapes, graph, mtp_drawn=True):
    """Feed-forward sections, input stage, output stage and embeddings, shared by every attention family."""
    for index, block in enumerate(shapes.get("ffns", [])):
        if len(block["layer_ranges"]) != 1:
            return None
        (start, end), names = block["layer_ranges"][0], set(block["tensors"])
        section = {"layers": [start + 1, end + 1], "tensors": f"ffns.{index}"}
        parallel = {"mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight", "router.proj.weight",
                    "router.scale", "router.per_expert_scale", "experts.gate_up_proj", "experts.down_proj",
                    "pre_feedforward_layernorm_2.weight", "post_feedforward_layernorm_1.weight",
                    "post_feedforward_layernorm_2.weight"}  # fmt: skip
        if names == parallel and p.get("moe_parallel_block"):
            section.update(mechanism="parallel_moe", variant="renormalized")
        elif names == {"mlp.gate.weight"} and not p.get("moe_shared_experts"):
            norm = (p.get("moe_routing") or {}).get("norm_topk_prob")
            if p.get("moe_scoring") != "softmax" or type(norm) is not bool:
                return None
            section.update(mechanism="moe_topk", variant="renormalized" if norm else "raw")
        elif "mlp.gate.weight" in names:
            variant = moe_variant(p)
            if variant is None:
                return None
            section.update(mechanism="moe", variant=variant)
            if p["moe_shared_experts"] > 1:
                section["features"] = ["multi_shared"]
            if variant == "sigmoid_noaux_tc_grouped" and "indexed_mla" in p["layer_types"]:
                section.setdefault("features", []).append("group_selection_detail")
        elif {"mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"} == names and p.get(
            "activation"
        ) in ("silu", "gelu_pytorch_tanh"):
            width = block["tensors"]["mlp.gate_proj.weight"][0]
            field = next((f for f in ("dense_ffn_intermediate", "ffn_intermediate") if p.get(f) == width), None)
            if field is None and p.get("double_wide_mlp") and width == 2 * p.get("ffn_intermediate", 0):
                section.update(
                    mechanism="swiglu", variant="gelu_tanh_double_wide"
                )  # the semantic check ties it to reuse layers
            elif field is None:
                return None
            else:
                variant = {"silu": "silu", "gelu_pytorch_tanh": "gelu_tanh"}[p["activation"]]
                section.update(mechanism="swiglu", variant=variant, bind={"width": field})
        elif {"mlp.gate_up_proj.weight", "mlp.down_proj.weight"} == names and p.get("activation") == "silu":
            width = block["tensors"]["mlp.down_proj.weight"][1]
            field = next((f for f in ("dense_ffn_intermediate", "ffn_intermediate") if p.get(f) == width), None)
            if field is None:
                return None
            section.update(mechanism="swiglu", variant="fused_gate_up", bind={"width": field})
        else:
            return None
        graph["ffn"].append(
            {k: section[k] for k in ("mechanism", "variant", "features", "layers", "tensors", "bind") if k in section}
        )
    if "vision" in shapes and "vision_spatial_merge_size" in p:
        graph["input"] = {"mechanism": "pixtral_vision", "variant": "patch_merge_projector", "tensors": "vision"}
    graph["output"] = (
        {"mechanism": "mtp_decoding", "variant": "single_layer"}
        if p.get("num_mtp_layers") == 1 and mtp_drawn
        else {"mechanism": "decoding", "variant": "standard"}
    )
    if p.get("tied_embeddings") is False:
        graph["embedding"] = {"mechanism": "token_embedding", "variant": "untied"}
        graph["head"] = {"mechanism": "output_head", "variant": "untied"}
    return graph


def cache_spec(model, sel):
    """Representations this checkpoint's applicable implementation and runtime use, with admission's byte counts."""
    used_by = sel["checkpoint"].get("cache_used_by") or {}
    supported = {rep for entry in sel["entries"].values() for rep in (entry.get("caches") or {})}
    runtimes = []
    for rep in CACHE_ORDER:
        if rep not in used_by:
            continue
        if rep not in supported:
            raise ValueError(
                f"{model['id']}: checkpoint evidence lists {rep}, but no applicable implementation or runtime uses it"
            )
        runtimes.append(
            {"representation": rep, "used_by": used_by[rep]["used_by"], "evidence": used_by[rep]["evidence"]}
        )
    if not runtimes:
        raise ValueError(f"{model['id']}: no cache representation is backed by applicable evidence")
    return {
        "runtimes": runtimes,
        "expect": {r["representation"]: model["cache_bytes"][r["representation"]] for r in runtimes},
    }


def generate(record, qualification=False, *, compiled=None):
    """A version-2 specification for an admitted record. `qualification=True` (review previews only) admits a
    model type under a publication hold; the specification is marked and only a qualification build loads it."""
    data, diagrams = load_catalog()
    if "hybrid_inputs" in record:
        return {
            "version": 2,
            "models": [compile_record(record, diagrams, qualification=qualification, return_spec=True)],
        }
    if compiled is None:
        model, drawing = compile_record(record, diagrams, qualification=qualification)  # family verification and checks
    else:  # a registry composition (tools/compose.py): the same family checks, routed by structure, never by name
        model, drawing = compiled(record, diagrams)
    p = dict(drawing["p"])
    # MTP is drawn only where a pinned runtime establishes its wiring (concatenation order); otherwise the stored
    # layer is counted and decoding is drawn as standard.
    wired = "mtp_concat_order" in select(model["id"], drawing["sha"], p)["facts"]
    graph = propose_graph(p, mtp_drawn=wired)
    if graph is None:
        raise ValueError(f"{record['id']}: features not covered by the mechanism library")
    mid, rev = model["id"], drawing["sha"]
    summary = record["published"].get("weight_header_summary")
    evidence, sel = graph_evidence(mid, rev, p, json.dumps(summary, sort_keys=True) if summary is not None else "")
    if "reference" not in evidence:
        raise ValueError(f"{mid}: no applicable reference implementation in reader/evidence")
    drawn_vision = "input" in graph and graph["input"]["mechanism"] != "text_only_input"
    if drawn_vision and "vision" not in evidence:
        raise ValueError(f"{mid}: vision input stored, but no applicable vision implementation in reader/evidence")
    graph["cache"] = cache_spec(model, sel)
    if p.get("tied_embeddings") is True and "embedding_scale" in sel["facts"]:
        graph["embedding"] = (
            {"mechanism": "token_embedding", "variant": "tied_scaled_ple", "tensors": "globals"}
            if p.get("per_layer_input_size")
            else {"mechanism": "token_embedding", "variant": "tied_scaled"}
        )
        graph["head"] = {"mechanism": "output_head", "variant": "tied"}
    graph["evidence"] = evidence
    arch = {"schedule": schedule(p["layer_types"]), **{k: v for k, v in p.items() if k != "layer_types"}}
    approved = {m["id"]: m for m in data["models"]}.get(mid)
    entry = {"id": mid, "revision": rev, "architecture": arch}
    if approved is not None:
        if approved["source_commit"] != rev:
            raise ValueError(f"{mid}: the approved entry is at {approved['source_commit']}, not {rev}")
        entry["replaces"] = rev  # inherit the approved Reader content; the compiler checks consistency
        entry["reader"] = {}
    else:
        entry["reader"] = {k: model[k] for k in READER_KEYS if k in model}
        entry["reader"]["profile"] = model["profile_template"]  # numbers as field placeholders, rendered on load
    entry["diagram"] = {k: drawing[k] for k in ("tags", "extra", "reference") if k in drawing}
    entry["graph"] = graph
    if qualification:
        entry["qualification"] = True
    catalog_doc = yaml.safe_load(CATALOG.read_text())
    known = set(catalog_doc["concepts"])
    doc = {"version": 2, "models": [entry]}
    if new_kinds := layer_kind_labels(graph, set(p["layer_types"]) - set(catalog_doc["shared"].get("kinds") or {})):
        doc["kinds"] = new_kinds  # a layer kind the approved catalog never drew, labelled by its graph mechanism
    if new := {k: v for k, v in diagrams["tags"].items() if k in drawing["tags"] and k not in known}:
        doc["concepts"] = new
    holds = sel["checkpoint"].get("holds") or []
    if holds:
        raise ValueError(f"{mid}: publication held: {'; '.join(holds)}")
    return doc


def dump(doc):
    header = (
        "# Generated by reader/specgen.py from an admitted pipeline record. Graph spec v1 (docs/reader-graph-spec.md).\n"
        "# Every dimension is re-derived and checked by reader/graph.py when this file is loaded.\n"
    )
    return header + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=120)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("record", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--qualification", action="store_true", help="review preview of a held model type (never a candidate)"
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(dump(generate(json.loads(args.record.read_text()), qualification=args.qualification)))
    print(args.output)


__all__ = ["generate", "dump", "propose_graph", "select"]
