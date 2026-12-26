"""Deterministic architecture fact sheets for graph-described models: JSON and Markdown from one structure.

  python reader/factsheets.py <spec.yaml>... --output <dir> [--oracle results/oracle.json]

Everything comes from the compiled candidate (verified record + mechanism graph), the evidence registries
(reader/evidence/) and, when given, the independent tensor-oracle results. Nothing is written by hand here: the
Markdown is a rendering of the JSON, so the two cannot disagree.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from catalog import load_catalog  # noqa: E402
from graph_evidence import select  # noqa: E402
from semantics import yarn  # noqa: E402

COMPARISONS = ROOT / "evidence" / "comparisons.yaml"


def ranges(layers):
    """[(first, last, attention key, ffn key)] runs of identical sections, 1-based."""
    out = []
    for i, (a, f) in enumerate(layers):
        if out and out[-1][2:] == (a, f):
            out[-1] = (out[-1][0], i + 1, a, f)
        else:
            out.append((i + 1, i + 1, a, f))
    return out


def sheet(view, drawing, oracle=None, verification=None):
    mid, rev, p, g = view["id"], view["source_commit"], drawing["p"], drawing["graph"]
    sel = select(mid, rev, p)
    ck = sel["checkpoint"]
    secs = g["sections"]
    node = lambda key, op: next((n for n in secs[key]["nodes"] if n.get("op") == op), None)  # noqa: E731
    y = yarn(p)
    attend = node("attention:0", "attention")
    qscale = node("attention:0", "position_scale")
    moe_key = next((k for k in secs if k.startswith("ffn:") and secs[k]["mechanism"] == "moe"), None)
    moe = secs[moe_key] if moe_key else None
    r = p.get("moe_routing") or {}
    out = secs.get(g.get("output") or "")
    inp = secs.get(g.get("input") or "")
    comparisons = (yaml.safe_load(COMPARISONS.read_text()) or {}).get("comparisons", {})
    sources = {
        "model_card": view["card"],
        "configuration": view["config"],
        "weight_headers": f"https://huggingface.co/{mid}/blob/{rev}/model.safetensors.index.json",
        "implementations": [
            {
                "role": role,
                "id": e["id"],
                "title": e["title"],
                "url": e["url"],
                "applies_because": "shipped with this exact checkpoint"
                if "checkpoint" in e["applies_to"]
                else f"implements model type {e['applies_to'].get('model_type')}",
            }
            for role, e in sel["entries"].items()
            if role in ("reference", "vision")
        ],  # fmt: skip
        "runtime": {k: sel["entries"]["runtime"][k] for k in ("id", "title", "url")}
        if "runtime" in sel["entries"]
        else None,
        "report": {
            "title": sel["entries"]["report"]["title"],
            "url": sel["entries"]["report"]["url"],
            "applies_to": "this exact checkpoint (listed in reports.yaml)",
            "sections_used": sel["entries"]["report"].get("sections", []),
        }
        if "report" in sel["entries"]
        else None,
    }
    schedule = [
        {"layers": f"{a}–{b}" if a != b else str(a), "attention": secs[at]["label"], "ffn": secs[ff]["label"]}
        for a, b, at, ff in ranges(g["layers"])
    ]
    attention = {
        "mechanism": secs["attention:0"]["mechanism"],
        "variant": secs["attention:0"]["variant"],
        "heads": p["num_attention_heads"],
        "query": f"{p['mla_q_lora_rank']:,}-wide query latent"
        if p.get("mla_q_lora_rank")
        else "direct query projection",
        "mask": attend["attrs"]["mask"],
        "softmax_multiplier": attend["attrs"].get("softmax_mult", 1.0),
    }
    if "mla_kv_lora_rank" in p:  # multi-head latent attention
        attention.update(
            kv_latent=p["mla_kv_lora_rank"],
            rotary_key=p["mla_qk_rope_head_dim"],
            qk_head=p["head_dim"],
            v_head=p["v_head_dim"],
        )
    else:  # grouped-query attention with a key-value cache
        attention.update(query="query projection" + (" with per-head QK-norm" if p.get("qk_norm") else ""),
                         kv_heads=p["num_kv_heads"], head=p["head_dim"], group=p["num_attention_heads"] // p["num_kv_heads"])  # fmt: skip
    position = {
        "rope_theta": (p.get("rope") or {}).get("rope_theta"),
        "yarn": {
            k: y.get(k)
            for k in (
                "factor",
                "original_max_position_embeddings",
                "beta_fast",
                "beta_slow",
                "mscale",
                "mscale_all_dim",
            )
        }
        if y
        else None,
        "softmax_multiplier_exact": attention["softmax_multiplier"],
        "query_position_scale": qscale["attrs"] if qscale else None,
        "note": "Rotary frequency scaling, the YaRN softmax multiplier and the query position scale are separate operations.",
    }
    routing = None
    if moe:
        score = next(n for n in moe["nodes"] if n.get("op", "").startswith("score_"))
        gate = next(n for n in moe["nodes"] if n.get("op") in ("gather", "gather_normalize"))
        groups = next((n for n in moe["nodes"] if n.get("op") == "group_select"), None)
        routing = {
            "variant": moe["variant"],
            "experts": p["moe_num_experts"],
            "active": p["moe_active_experts"],
            "expert_width": p["moe_expert_intermediate"],
            "shared": p.get("moe_shared_experts"),
            "shared_width": p.get("moe_shared_expert_intermediate"),
            "scores": score["op"].removeprefix("score_"),
            "scores_evidence": sel["facts"].get("moe_scoring"),
            "selection_bias": any(n.get("op") == "bias_add" for n in moe["nodes"]),
            "groups": groups["attrs"] if groups else None,
            "group_score_evidence": sel["facts"].get("group_score"),
            "renormalized": gate["op"] == "gather_normalize",
            "scale": r.get("routed_scaling_factor"),
            "dense_prefix_layers": p.get("dense_layers", 0),
        }
    auxiliary = None
    if out and any(n.get("op") == "decoder_layer" for n in out["nodes"]):
        concat = next(n for n in out["nodes"] if n.get("op") == "concat")
        auxiliary = {
            "mtp_layers": p.get("num_mtp_layers"),
            "mtp_parameters": p.get("params_mtp"),
            "hidden_state_source": "final norm output",
            "hidden_state_evidence": sel["facts"].get("mtp_hidden_source"),
            "concat_order_drawn": concat["attrs"]["order"],
            "concat_order_evidence": sel["facts"].get("mtp_concat_order"),
        }
    vision = None
    if inp:
        enc = next(n for n in inp["nodes"] if n.get("op") == "vision_encoder")
        layer = secs[enc["expand"]] if enc.get("expand") else None
        vision = {
            "patch": p.get("vision_patch_size"),
            "channels": p.get("vision_num_channels"),
            "width": p.get("vision_hidden_size"),
            "layers": p.get("vision_encoder_layers"),
            "heads": p.get("vision_num_heads"),
            "head_dim": p.get("vision_head_dim"),
            "ffn": p.get("vision_intermediate_size"),
            "merge": p.get("vision_spatial_merge_size"),
            "projector_activation": p.get("vision_projector_activation"),
            "image_token": p.get("image_token_index"),
            "insertion": next(n for n in inp["nodes"] if n["id"] == "insert")["op"],
            "encoder_layer_drawn": [n["n"] for n in layer["nodes"]] if layer else None,
            "encoder_attention_mask": next(
                (n["attrs"]["mask"] for n in layer["nodes"] if n.get("op") == "attention"), None
            )
            if layer
            else None,
        }
    cites = []
    for key, sec in sorted(secs.items()):
        for n in sec["nodes"]:
            if c := n.get("cite"):
                cites.append(
                    {"section": key, "part": n["n"], "source": c["key"], "lines": c.get("lines"), "url": c["url"]}
                )
    ws = p.get("weight_header_summary") or {}
    return {
        "model": mid,
        "publisher": view["publisher"],
        "revision": rev,
        "sources": sources,
        "summary": view["profile"]["intro"],
        "schedule": schedule,
        "dimensions": {
            "layers": p["num_layers"],
            "hidden": p["hidden_size"],
            "vocabulary": p["vocab_size"],
            "tied_embeddings": p.get("tied_embeddings"),
        },
        "attention": attention,
        "feed_forward_and_routing": routing,
        "normalization": p.get("normalization_type", "RMSNorm"),
        "position": position,
        "auxiliary": auxiliary,
        "vision": vision,
        "parameters": {
            "main_model": view["params"].get("total"),
            "active_per_token": view["params"].get("active"),
            "active_non_embedding": view["params"].get("active_non_embedding"),
            "mtp": view["params"].get("mtp"),
            "stored": p.get("params_stored"),
            "components": p.get("parameter_components"),
            "excluded_scale_tensors": ws.get("skipped_scale_tensors"),
            "excluded_buffers": ws.get("skipped_buffer_tensors"),
            "convention": "Counted from the safetensors headers: FP8 scale tensors and serialized buffers excluded; the MTP module counted separately; active = routed experts in use + shared experts + attention + dense layers + norms + output head (input embedding excluded).",
        },
        "context": view.get("context_detail"),
        "cache": [
            {**r_, "used_by": (ck.get("cache_used_by") or {}).get(r_["representation"], {}).get("used_by")}
            for r_ in view["cache"]["runtimes"]
        ],
        "concepts": {k: v["scope"] for k, v in sorted(drawing["tags"].items())},
        "discrepancies": ck.get("uncertainties", []),
        "holds": ck.get("holds", []),
        "independent_oracle": oracle,
        "comparison": comparisons.get(mid),
        "verification": verification or {},
        "source_locations": cites,
    }


def fmt(v):
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def markdown(s):
    L = [f"# {s['model'].split('/')[1]} — architecture fact sheet", "",
         f"`{s['model']}` at revision `{s['revision']}` ({s['publisher']}). Generated from `{s['model'].replace('/', '__')}.json` "
         "in this folder; both files are rendered from the same structure by reader/factsheets.py.", "",
         "## Sources", "", "| Source | Location | Applies because |", "|---|---|---|",
         f"| Model card | {s['sources']['model_card']} | this checkpoint |",
         f"| Configuration | {s['sources']['configuration']} | this checkpoint |",
         f"| Weight headers | {s['sources']['weight_headers']} (range requests) | this checkpoint |"]  # fmt: skip
    for e in s["sources"]["implementations"]:
        L.append(f"| {e['role']}: {e['title']} | {e['url']} | {e['applies_because']} |")
    if s["sources"]["runtime"]:
        L.append(
            f"| runtime: {s['sources']['runtime']['title']} | {s['sources']['runtime']['url']} | runtime conventions only |"
        )
    if rep := s["sources"]["report"]:
        L.append(f"| report: {rep['title']} | {rep['url']} | {rep['applies_to']} |")
        L += ["", "Report sections used: " + "; ".join(rep["sections_used"]) + "."]
    L += [
        "",
        "## Summary",
        "",
        s["summary"],
        "",
        "## Layer schedule",
        "",
        "| Layers | Attention | Feed-forward |",
        "|---|---|---|",
    ]
    L += [f"| {x['layers']} | {x['attention']} | {x['ffn']} |" for x in s["schedule"]]
    d, a = s["dimensions"], s["attention"]
    L += ["", "## Dimensions and attention", "", "| Fact | Value |", "|---|---|",
          f"| Decoder layers · hidden · vocabulary | {fmt(d['layers'])} · {fmt(d['hidden'])} · {fmt(d['vocabulary'])} ({'tied' if d['tied_embeddings'] else 'untied'}) |",
          f"| Attention | {a['mechanism']} ({a['variant']}), {a['heads']} heads, {a['query']} |",
          (f"| KV latent · rotary key · q/k head · v head | {a['kv_latent']} · {a['rotary_key']} · {a['qk_head']} · {a['v_head']} |"
           if "kv_latent" in a else f"| KV heads · head width · query heads per KV head | {a['kv_heads']} · {a['head']} · {a['group']} |"),
          f"| Mask · softmax multiplier (exact) | {a['mask']} · {a['softmax_multiplier']!r} |",
          f"| Normalization | {s['normalization']} |"]  # fmt: skip
    pos = s["position"]
    L += ["", "## Position encoding", "", f"RoPE θ {fmt(pos['rope_theta'])}. {pos['note']}", ""]
    if pos["yarn"]:
        L.append("YaRN: " + ", ".join(f"{k} {fmt(v)}" for k, v in sorted(pos["yarn"].items()) if v is not None)
                 + f"; softmax scale × {pos['softmax_multiplier_exact']!r} (mscale², exact).")  # fmt: skip
    if pos["query_position_scale"]:
        q = pos["query_position_scale"]
        L.append(
            f"Query position scale: × 1 + {q['beta']} · ln(1 + ⌊position / {fmt(q['original'])}⌋), after RoPE, before attention."
        )
    if r := s["feed_forward_and_routing"]:
        L += ["", "## Feed-forward and expert routing", "", "| Fact | Value |", "|---|---|",
              f"| Experts | {fmt(r['experts'])} routed (width {fmt(r['expert_width'])}), {r['active']} active; {r['shared']} shared (width {fmt(r['shared_width'])}) |",
              f"| Dense prefix | {r['dense_prefix_layers']} layer(s) |",
              f"| Scores | {r['scores']} (evidence: {(r['scores_evidence'] or {}).get('source')} {(r['scores_evidence'] or {}).get('lines', '')}) |",
              f"| Selection bias | {fmt(r['selection_bias'])} |",
              f"| Group-limited selection | {('keep ' + str(r['groups']['keep']) + ' of ' + str(r['groups']['groups']) + ', ranked by ' + r['groups']['rank'] + ' (' + str((r['group_score_evidence'] or {}).get('source')) + ' ' + str((r['group_score_evidence'] or {}).get('lines', '')) + ')') if r['groups'] else 'no'} |",
              f"| Gates renormalized · scale | {fmt(r['renormalized'])} · {r['scale']} |"]  # fmt: skip
    if x := s["auxiliary"]:
        L += ["", "## Auxiliary modules", "",
              f"{x['mtp_layers']} stored MTP layer(s), {fmt(x['mtp_parameters'])} parameters (not in the main-model total). Hidden-state input: "
              f"{x['hidden_state_source']} ({(x['hidden_state_evidence'] or {}).get('source')} {(x['hidden_state_evidence'] or {}).get('lines', '')}). "
              f"Concatenation drawn {x['concat_order_drawn']}; runtime order {(x['concat_order_evidence'] or {}).get('value')} "
              f"({(x['concat_order_evidence'] or {}).get('lines', '')})."]  # fmt: skip
    if v := s["vision"]:
        L += ["", "## Vision pathway", "",
              f"Patches {v['patch']} × {v['patch']} × {v['channels']} → {fmt(v['width'])}; {v['layers']} encoder layers ({v['heads']} heads × {v['head_dim']}, "
              f"SwiGLU {fmt(v['ffn'])}, {v['encoder_attention_mask']} attention); {v['merge']} × {v['merge']} patch merge; "
              f"{v['projector_activation'].upper()} projector; image token {v['image_token']} {v['insertion']}d by image features.",
              "", "Encoder layer parts as drawn (wiring in the diagram): " + ", ".join(v["encoder_layer_drawn"] or []) + "."]  # fmt: skip
    pa = s["parameters"]
    L += ["", "## Parameters", "", "| Quantity | Value |", "|---|---|"]
    for k in (
        "main_model",
        "active_per_token",
        "active_non_embedding",
        "mtp",
        "stored",
        "excluded_scale_tensors",
        "excluded_buffers",
    ):
        if pa.get(k) is not None:
            L.append(f"| {k.replace('_', ' ')} | {fmt(pa[k])} |")
    for k, val in sorted((pa.get("components") or {}).items()):
        L.append(f"| component: {k} | {fmt(val)} |")
    L += ["", pa["convention"]]
    if c := s["context"]:
        L += [
            "",
            "## Context",
            "",
            "| Value | Meaning |",
            "|---|---|",
            f"| {fmt(c['configured'])} positions | configured maximum (configuration) |",
        ]
        if adv := c.get("advertised"):
            L.append(f"| {adv['wording']} | publisher-advertised (model card {adv['lines']}), quoted, not converted |")
        if rt := c.get("runtime_example"):
            L.append(f"| {fmt(rt['tokens'])} tokens | {rt['runtime']} example (model card {rt['lines']}) |")
        if c.get("note"):
            L += ["", c["note"]]
    L += [
        "",
        "## Cache representations (16-bit values, batch 1)",
        "",
        "| Representation | Bytes per token | Used by |",
        "|---|---|---|",
    ]
    L += [f"| {x['representation']} | {fmt(x['grow'])} | {x['used_by']} |" for x in s["cache"]]
    L += ["", "## Related concepts", ""] + [f"- **{k}**: {v}" for k, v in s["concepts"].items()]
    L += (
        ["", "## Known discrepancies and unverified claims", ""]
        + [f"- {u}" for u in s["discrepancies"]]
        + ([f"- HOLD: {h}" for h in s["holds"]] or ["- No publication hold."])
    )
    if o := s["independent_oracle"]:
        L += ["", "## Independent tensor oracle", "",
              f"{o['predicted']:,} tensors predicted from the raw configuration; {o['stored']:,} stored; documented artifacts "
              f"{o.get('documented_artifacts', 0)} {o.get('artifact_shapes', [])}; exact match: {fmt(o['matches'])}."]  # fmt: skip
    if cmp_ := s["comparison"]:
        L += ["", "## Independent comparison (not a source)", "", f"{cmp_['source']} ({cmp_['match']}; retrieved {cmp_['retrieved']}): "
              + ", ".join(f"{k} {v}" for k, v in sorted(cmp_["values"].items())) + f". {cmp_['url']}"]  # fmt: skip
    if s["verification"]:
        L += ["", "## Verification status", ""] + [f"- {k}: {v}" for k, v in sorted(s["verification"].items())]
    L += ["", "## Source locations", "", "| Section | Part | Source | Lines |", "|---|---|---|---|"]
    L += [f"| {c['section']} | {c['part']} | {c['source']} | {c['lines'] or ''} |" for c in s["source_locations"]]
    return "\n".join(L) + "\n"


def write(specs, output: Path, oracle=None, verification=None):
    data, diagrams = load_catalog(extra=specs)
    views = {m["id"]: m for m in data["models"]}
    output.mkdir(parents=True, exist_ok=True)
    written = []
    for d in diagrams["models"]:
        if "graph" not in d:
            continue
        s = sheet(views[d["id"]], d, (oracle or {}).get(d["id"]), (verification or {}).get(d["id"]))
        stem = d["id"].replace("/", "__")
        text = json.dumps(s, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
        (output / f"{stem}.json").write_text(text)
        (output / f"{stem}.md").write_text(markdown(json.loads(text)))  # rendered from the JSON as written
        written.append(stem)
    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="+", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--oracle", type=Path)
    a = ap.parse_args()
    print(write(a.specs, a.output, json.loads(a.oracle.read_text()) if a.oracle else None))
