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
CACHE_ORDER = ("mla_latent", "expanded_kv", "expanded_kv_padded")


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


def propose_graph(p):
    """The mechanism sections a record supports, or None when its features are not all covered."""
    n, shapes = p["num_layers"], p.get("block_shapes", {})
    if set(p["layer_types"]) != {"full_attention_mla"} or set(shapes.get("mixers", {})) != {"full_attention_mla"}:
        return None
    features, bind = rope_features(p)
    attention = {
        "mechanism": "mla",
        "variant": "q_lora" if p.get("mla_q_lora_rank") else "direct_query",
        "layers": [1, n],
        "tensors": "mixers.full_attention_mla",
    }
    if features:
        attention.update(features=features, bind=bind)
    graph = {"layer": "pre_norm_residual", "attention": [attention], "ffn": []}
    for index, block in enumerate(shapes.get("ffns", [])):
        if len(block["layer_ranges"]) != 1:
            return None
        (start, end), names = block["layer_ranges"][0], set(block["tensors"])
        section = {"layers": [start + 1, end + 1], "tensors": f"ffns.{index}"}
        if "mlp.gate.weight" in names:
            variant = moe_variant(p)
            if variant is None:
                return None
            section.update(mechanism="moe", variant=variant)
            if p["moe_shared_experts"] > 1:
                section["features"] = ["multi_shared"]
        elif {"mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"} == names and p.get(
            "activation"
        ) == "silu":
            width = block["tensors"]["mlp.gate_proj.weight"][0]
            field = next((f for f in ("dense_ffn_intermediate", "ffn_intermediate") if p.get(f) == width), None)
            if field is None:
                return None
            section.update(mechanism="swiglu", variant="silu", bind={"width": field})
        else:
            return None
        graph["ffn"].append(
            {k: section[k] for k in ("mechanism", "variant", "features", "layers", "tensors", "bind") if k in section}
        )
    if "vision" in shapes and "vision_spatial_merge_size" in p:
        graph["input"] = {"mechanism": "pixtral_vision", "variant": "patch_merge_projector", "tensors": "vision"}
    graph["output"] = (
        {"mechanism": "mtp_decoding", "variant": "single_layer"}
        if p.get("num_mtp_layers") == 1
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


def generate(record):
    data, diagrams = load_catalog()
    model, drawing = compile_record(record, diagrams)  # normal admission: family verification and checks
    p = dict(drawing["p"])
    graph = propose_graph(p)
    if graph is None:
        raise ValueError(f"{record['id']}: features not covered by the mechanism library")
    mid, rev = model["id"], drawing["sha"]
    summary = record["published"].get("weight_header_summary")
    evidence, sel = graph_evidence(mid, rev, p, json.dumps(summary, sort_keys=True) if summary is not None else "")
    if "reference" not in evidence:
        raise ValueError(f"{mid}: no applicable reference implementation in reader/evidence")
    if "input" in graph and "vision" not in evidence:
        raise ValueError(f"{mid}: vision input stored, but no applicable vision implementation in reader/evidence")
    graph["cache"] = cache_spec(model, sel)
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
    known = set(yaml.safe_load(CATALOG.read_text())["concepts"])
    doc = {"version": 2, "models": [entry]}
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
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(dump(generate(json.loads(args.record.read_text()))))
    print(args.output)


__all__ = ["generate", "dump", "propose_graph", "select"]
