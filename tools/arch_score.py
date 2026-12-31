"""Evaluation side only: score generated YAML against independent targets. Never imported by the generator.

Qwen/Qwen4-35B-A3B is scored against the frozen evaluation pack (build/6d6/evaluation, MANIFEST a153f191…) and
the frozen reference numbers (build/6d6/reference, FREEZE 65cc1006…). DeepSeek-V3.2 is scored against the approved
release: its reviewed line anchors in reader/evidence/implementations.yaml and the released Reader figures.

Matching follows SPEC.md §7 without names or node counts: a canonical operation is anchored when a generated node
in a section used by the same layers cites a line inside the operation's evidence window (call site or callee), and
typed when that node's operation is compatible with the canonical kind. Invariants are pass, fail or unverifiable;
unverifiable on a blocking invariant blocks admission.

Usage: python tools/arch_score.py qwen|deepseek <generated.yaml>
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import arch_checks
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "build/6d6/evaluation/Qwen4-35B-A3B"
REF = ROOT / "build/6d6/reference/Qwen4-35B-A3B"
SPEC_MANIFEST = "a153f191b3620cdd7adbf9bdcc31290477437b0bb461da768679e64f7f1a2b69"
REF_FREEZE = "65cc1006b7f04623f751ec65ec90ba51c2e2111f9b505e35be57de2cd715a051"

# Generated operation (or helper callee pattern) compatible with each canonical kind. Evaluation-side vocabulary.
COMPATIBLE = {
    "projection": r"^projection$", "rmsnorm": r"^rmsnorm$", "gated_rmsnorm": r"^gated_rmsnorm$",
    "layernorm": r"^layernorm$", "lookup": r"^lookup$", "rope": r"rotary|rope", "rope_tables": r"rope_tables",
    "stream_expand": r"^repeat$", "replace": r"^replace$", "token_ids": r".", "ngram_hash": r"^hash$|gather|concat",
    "stream_gate": r"sqrt|sign|sigmoid|sum|multiply", "multiply": r"^multiply$|sigmoid", "causal_conv": r"conv",
    "add": r"^add$", "stream_add": r"^add$|residual", "stream_mix": r"^mean$|multiply", "stream_inject": r"^multiply$",
    "decay": r"softplus|^add$", "l2norm": r"delta_rule|l2", "gated_delta_rule": r"delta_rule",
    "cache_write": r"^cache$", "group_pool": r"compression_groups|^mean$", "index_score": r"matmul|relu|^sum$",
    "group_topk": r"select_compression|topk", "sparse_attention": r"^attention$", "score_softmax": r"softmax",
    "topk": r"^topk$", "renormalize": r"divide", "routed_experts": r"projection|activation|multiply",
    "weighted_sum": r"multiply|^add$", "swiglu": r"projection|activation|multiply", "patch_embed": r"conv",
    "learned_position": r"lookup", "rope2d": r"rope_tables", "vit_block": r"layers", "patch_merge": r"layernorm|projection",
    "mlp": r"projection|activation",
}  # fmt: skip


def checked(folder, manifest, digest):
    if hashlib.sha256((folder / manifest).read_bytes()).hexdigest() != digest:
        raise ValueError(f"changed {folder / manifest}")
    for row in (folder / manifest).read_text().splitlines():
        sha, name = row.split()
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"changed {name}")


def windows(ev):
    if not ev:
        return []
    return [tuple(ev)] if isinstance(ev[0], int) else [tuple(w) for w in ev]


def generated(path):
    doc = yaml.safe_load(Path(path).read_text())
    doc["generated"] = json.loads(Path(path).with_suffix(".provenance.json").read_text())
    model = doc["models"][0]
    return doc, model, model["graph"]["hybrid"]


def node_span(n):
    """The node's own lines, its callee body and every call site that led to it (SPEC §2: call site or callee)."""
    a, b = n["source"]["lines"]
    spans = [(a, b)]
    attrs = n["source"]["attrs"]
    if attrs.get("callee_span"):
        spans.append(tuple(attrs["callee_span"]))
    spans += [(s[1], s[2]) for s in attrs.get("sites") or []]
    spans += [tuple(x) for x in attrs.get("post_lines") or []]  # minor steps folded into this part
    return spans


def node_kind(n):
    s = n["source"]
    callee = s["attrs"].get("callee")
    return f"{s['op']} {callee}" if callee else s["op"]


def paths(sec):
    by = {n["n"]: n for n in sec["nodes"]}
    up = {n["n"]: {e["n"] for e in n.get("from", []) if e["n"] in by} for n in sec["nodes"]}

    def reaches(a, b, avoid=lambda x: False):
        seen, stack = set(), [b]
        while stack:
            x = stack.pop()
            if x == a:
                return True
            if x in seen or (x != b and avoid(by[x])):
                continue
            seen.add(x)
            stack.extend(up.get(x, ()))
        return False

    return by, reaches


# --------------------------------------------------------------------------------------------- Qwen4 vs frozen pack
def score_qwen(path):
    checked(SPEC, "MANIFEST.sha256", SPEC_MANIFEST)
    checked(REF, "FREEZE.sha256", REF_FREEZE)
    spec = yaml.safe_load((SPEC / "operations.yaml").read_text())
    doc, model, g = generated(path)
    layers = g["layers"]
    n = len(layers)
    types = ["attention" if i % 4 == 3 else "linear" for i in range(n)]

    def sections_for(scope, slot):
        if scope == "once":
            return []
        if isinstance(scope, dict) and "layers" in scope:
            ids = range(n) if scope["layers"] == "all" else scope["layers"]
        elif isinstance(scope, dict) and "layer_type" in scope:
            ids = [i for i in range(n) if types[i] == scope["layer_type"]]
        else:
            ids = range(n)
        return sorted({layers[i][slot] for i in ids})

    plan = {
        "input": (["input"], None), "vision": (["input"], None), "output": (["output"], None),
        "ple": (sections_for({"layers": [1]}, 0), None), "gated_deltanet": (sections_for({"layer_type": "linear"}, 0), None),
        "qsa": (sections_for({"layer_type": "attention"}, 0), None), "moe": (sections_for({"layers": "all"}, 1), None),
    }  # fmt: skip
    results = {}
    for name, sec in spec["sections"].items():
        if sec.get("level") == "conditional":
            continue
        if name == "gated_residual":
            targets = [(f"{op['id']}@{side}", op, sections_for({"layers": "all"}, slot))
                       for side, slot in (("attention", 0), ("moe", 1)) for op in sec["ops"]]  # fmt: skip
        else:
            keys = plan[name][0]
            targets = [(op["id"], op, keys) for op in sec["ops"]]
        for key, op, keys in targets:
            row = dict(kind=op["kind"], sections=keys, anchored=[], typed=[])
            for sk in keys:
                for gn in g["sections"].get(sk, {}).get("nodes", []):
                    if any(lo <= b and hi >= a for a, b in node_span(gn) for lo, hi in windows(op.get("evidence"))):
                        row["anchored"].append(f"{sk}/{gn['n']}")
                        if re.search(COMPATIBLE.get(op["kind"], r"."), node_kind(gn)):
                            row["typed"].append(f"{sk}/{gn['n']}")
            if op["kind"] in ("stream_add",) and not row["typed"]:
                # Residual joins are drawn by the Reader's residual Add when the section ends in a residual branch.
                if any(nd.get("out") == "Residual branch" for sk in keys for nd in g["sections"][sk]["nodes"]):
                    row["typed"].append("reader residual add")
                    row["anchored"].append("reader residual add")
            results[key] = row
    p = model["architecture"]
    for key in ("in.embed", "in.tokens", "out.lm_head"):  # drawn by the Reader's own endpoints from the record
        if key in results and not results[key]["typed"] and p.get("vocab_size") and p.get("hidden_size"):
            results[key]["typed"] = results[key]["anchored"] = ["reader endpoint"]
    total = len(results)
    anchored = sum(bool(r["anchored"]) for r in results.values())
    typed = sum(bool(r["typed"]) for r in results.values())

    # ---- invariants decidable from the generated graph
    inv = {}

    def first(sec, name, nth=1, op=None):
        """The nth part whose source variable or callee fully matches `name` (display labels are not used)."""
        hits = [nd["n"] for nd in sec["nodes"]
                if any(re.fullmatch(name, str(v)) for v in (nd["source"].get("name"), nd["source"]["attrs"].get("callee")))
                and (op is None or nd["source"]["op"] == op)]  # fmt: skip
        return hits[nth - 1] if len(hits) >= nth else None

    att = g["sections"][plan["qsa"][0][0]]
    by, reaches = paths(att)
    v, attn = first(att, "v_proj"), first(att, r".*attention.*", op="attention")
    rope = [nd["n"] for nd in att["nodes"] if re.search(r"rotary", node_kind(nd))]
    inv["ROPE-01"] = "pass" if v and attn and reaches(v, attn) and not any(
        reaches(v, r) for r in rope) else "fail"  # fmt: skip
    qn, kn, r0 = first(att, "q_norm"), first(att, "k_norm"), first(att, "apply_rotary_pos_emb")
    pool, kln, r3 = (
        first(att, r".*compression_groups"),
        first(att, "k_layernorm"),
        first(att, "apply_rotary_pos_emb", 3),
    )
    gdn = g["sections"][plan["gated_deltanet"][0][0]]
    gby, greach = paths(gdn)
    rule, gnorm = first(gdn, r".*delta_rule"), first(gdn, "norm")
    inv["NORM-01"] = "pass" if all([qn and r0 and reaches(qn, r0), kn and r0 and reaches(kn, r0),
                                     pool and kln and reaches(pool, kln), kln and r3 and reaches(kln, r3),
                                     rule and gnorm and greach(rule, gnorm)]) else "fail"  # fmt: skip
    sel = first(att, r"select_compression.*")
    inv["SPARSE-05"] = "pass" if sel and attn and reaches(sel, attn) else "fail"
    edges_qg = {e.get("label") for nd in att["nodes"] for e in nd.get("from", []) if e["n"] == first(att, "q_proj")}
    inv["FUSED-02"] = "pass" if {"query_states", "gate"} <= edges_qg else ("unverifiable" if not edges_qg else "fail")
    moe = g["sections"][plan["moe"][0][0]]
    mby, mreach = paths(moe)
    sm, tk, dv = (
        first(moe, r".*probs"),
        first(moe, "router_top_value", op="topk"),
        first(moe, "router_top_value", op="divide"),
    )
    inv["ROUTE-01"] = "pass" if sm and tk and dv and mreach(sm, tk) and mreach(tk, dv) else "fail"
    inv["ROUTE-02"] = (
        "pass" if first(moe, "shared_expert_gate") and first(moe, "shared_expert_output", op="multiply") else "fail"
    )
    ok = True
    for sk in {k for row in layers for k in row}:
        sec = g["sections"][sk]
        s_by, s_reach = paths(sec)
        norm, mix, inj = first(sec, "hc_norm"), first(sec, "mixed_input", op="mean"), first(sec, "injection")
        winj = first(sec, "injection_weights")
        ok &= bool(norm and mix and inj and winj and s_reach(norm, mix) and s_reach(norm, winj) and s_reach(winj, inj))
        ok &= any(nd.get("out") == "Residual branch" for nd in sec["nodes"])
    inv["RES-02"] = inv["RES-03"] = "pass" if ok else "fail"
    out = g["sections"].get("output", {"nodes": []})
    inv["RES-05"] = "pass" if (not model["architecture"].get("tied_embeddings") and out["nodes"]
                               and not any(re.search("norm", nd["source"]["op"]) and nd["source"].get("name") != "hc_norm"
                                           for nd in out["nodes"] if nd["source"]["scope"]!="mtp")) else "fail"  # fmt: skip
    sched = ["linear" if row[0].startswith("linear") else "attention" for row in layers]
    inv["SCHED-01"] = "pass" if sched == types else "fail"
    ple_rows = [i for i, row in enumerate(layers) if "+" in row[0]]
    inv["COND-01"] = "pass" if ple_rows == spec["schedule"]["ple_layers"] else "fail"
    ple = g["sections"][layers[1][0]]
    hashed = [nd for nd in ple["nodes"] if nd["source"]["op"] == "hash"]
    reads_ids = any(re.search(r"input_ids|token", e["n"]) for nd in ple["nodes"] for e in nd.get("from", [])
                    if e["n"].startswith("in:"))  # fmt: skip
    inv["COND-02"] = "pass" if hashed and reads_ids else "fail"
    qproj = next((nd for nd in att["nodes"] if nd["n"] == first(att, "q_proj")), None)
    split = (qproj or {}).get("source", {}).get("attrs", {}).get("split", "")
    experts_gate = any(e.get("label") == "gate" for nd in moe["nodes"] for e in nd.get("from", []))
    inv["FUSED-01"] = "pass" if re.search(r"head_dim \* 2.*\b2, dim=-1", split) and experts_gate else (
        "unverifiable" if not split else "fail")  # fmt: skip
    gated = [nd for nd in gdn["nodes"] if nd["source"]["op"] == "gated_rmsnorm"]
    act = {str(nd["source"]["attrs"].get("facts", {}).get("activation")) for nd in gated}
    inv["REC-04"] = "pass" if act == {"sigmoid"} else ("fail" if act else "unverifiable")
    expand = [nd for nd in g["sections"]["input"]["nodes"] if nd["source"]["op"] == "repeat"
              and "hidden_states.repeat" in str(nd["source"]["attrs"].get("fn"))]  # fmt: skip
    hc_width = {nd["source"]["attrs"].get("shape", [None])[0] for sk in {k for r in layers for k in r}
                for nd in g["sections"][sk]["nodes"] if nd["source"].get("name") == "hc_norm"}  # fmt: skip
    inv["RES-01"] = "pass" if expand and hc_width == {4 * model["architecture"]["hidden_size"]} else "fail"
    select = next((nd for nd in att["nodes"] if nd["n"] == sel), None)
    args = (select or {}).get("source", {}).get("attrs", {}).get("args", {})
    inv["SPARSE-02"] = "pass" if args.get("budget") == 2048 and args.get("group_size") == 4 else "fail"
    text = (select or {}).get("d", "").lower()
    inv["SPARSE-01"] = "stated" if "incomplete" in text or "complete" in text else "unverifiable"
    inv["SPARSE-03"] = "stated" if "tail" in text else "unverifiable"
    rows = {r["state"]: r for r in doc["generated"]["cache"]["rows"]}
    rec = next((r for k, r in rows.items() if "recurrent" in k), None)
    inv["REC-01"] = "pass" if rec and rec["bytes"] == 32 * 128 * 128 * 4 and rec["layers"] == 30 else "fail"
    inv["CACHE-01"] = "pass" if len(rows) == len(spec["cache_states"]) else "fail"
    for k in ("FUSED-01", "FUSED-03", "RES-01", "RES-04", "NORM-02", "ROPE-02", "SPARSE-01", "SPARSE-02",
              "SPARSE-03", "SPARSE-04", "SPARSE-06", "REC-02", "REC-03", "REC-04", "ROUTE-03", "EVID-01", "EVID-02"):  # fmt: skip
        inv.setdefault(k, "unverifiable")
    inv["EVID-01"] = "pass" if anchored == total else "fail"
    inv["EVID-02"] = "pass" if not any(re.search("mtp|draft", sk, re.I) for sk in g["sections"]) else "fail"

    # ---- numbers against the frozen reference
    ref_p = json.loads((REF / "parameter-reconciliation.json").read_text())
    ref_m = json.loads((REF / "memory-reconciliation.json").read_text())
    want = dict(
        stored_main=ref_p["totals"]["language_main_including_ngram"] + ref_p["totals"]["vision_encoder"],
        active=ref_p["active_per_text_token"]["A_compute_weights_with_lm_head"],
        grow=ref_m["growing_per_token"]["total_bf16_bytes_amortized"],
        fixed=ref_m["constant_per_sequence"]["total_transformers_bytes"],
        headers=ref_p["totals"]["all_floating_parameters"],
        mtp=ref_p["components"]["mtp"]["params"],
        active_non_embedding=ref_p["active_per_text_token"]["A_compute_weights_with_lm_head"]
        - ref_p["components"]["output"]["params"],
    )
    got = dict(stored_main=model["reader"]["params"]["total"], active=model["reader"]["params"].get("active"),
               grow=model["reader"]["cache"]["grow"], fixed=model["reader"]["cache"]["fixed"],
               headers=doc["generated"]["params_from_headers"], mtp=model["reader"]["params"].get("mtp"),
               active_non_embedding=model["reader"]["params"].get("active_non_embedding"))  # fmt: skip
    arch_checks.invariants(inv, g, doc["generated"]["cache"]["rows"])
    blocking = yaml.safe_load((SPEC / "invariants.yaml").read_text())["invariants"]
    blocked = sorted(k for k, v in inv.items() if v not in ("pass", "stated") and blocking[k]["severity"] == "blocking")
    blocked += arch_checks.check(doc, model, g, True)
    blocked += [k for k, v in want.items() if got[k] != v]
    blocked += [k for k, v in inv.items() if v != "pass" and k not in blocked]
    if typed != total:
        blocked.append("missing types")
    return dict(
        target="frozen evaluation pack + reference",
        operations=dict(
            total=total, anchored=anchored, typed=typed, missing=sorted(k for k, r in results.items() if not r["typed"])
        ),  # fmt: skip
        invariants=inv,
        blocking_not_passed=blocked,
        numbers={k: dict(generated=got[k], reference=want[k], match=got[k] == want[k]) for k in want},
        detail=results,
    )


# --------------------------------------------------------------------------------------------- DeepSeek vs release
def score_deepseek(path):
    doc, model, g = generated(path)
    reg = yaml.safe_load((ROOT / "reader/evidence/implementations.yaml").read_text())
    anchors = (
        next(v for k, v in reg["implementations"].items() if k.startswith("deepseek-v3.2-shipped"))["lines"]
        if "implementations" in reg
        else next(v for k, v in reg.items() if k.startswith("deepseek-v3.2-shipped"))["lines"]
    )
    page = (ROOT / "build/production/site/index.html").read_text()
    released = next(m for m in json.JSONDecoder().raw_decode(page.split("const D=", 1)[1])[0]["models"]
                    if m["id"] == model["id"])  # fmt: skip
    nodes = [nd for sec in g["sections"].values() for nd in sec["nodes"]]
    rows = {}
    for key, spec in anchors.items():
        spans = [
            tuple(int(x) for x in part.strip().lstrip("L").replace("–", "-").split("-")) for part in spec.split(",")
        ]
        spans = [(s[0], s[-1]) for s in spans]
        hits = [nd["n"] for nd in nodes if any(a <= hi and b >= lo for a, b in node_span(nd) for lo, hi in spans)]
        rows[key] = hits
    covered = sum(bool(v) for v in rows.values())
    rel_layers = released["layers"]
    dense = sum(1 for row in g["layers"] if row[1].startswith("dense"))
    numbers = dict(
        total=(model["reader"]["params"]["total"], released["params"]["total"]),
        active=(model["reader"]["params"].get("active"), released["params"]["active"]),
        active_non_embedding=(model["reader"]["params"].get("active_non_embedding"),
                              released["params"].get("active_non_embedding")),
        grow=(model["reader"]["cache"]["grow"], released["cache"]["grow"]),
        mtp=(model["reader"]["params"].get("mtp"), released["params"].get("mtp")),
        layers=(len(g["layers"]), len(rel_layers)),
        dense_layers=(dense, released["diagram"]["dense"]),
    )  # fmt: skip
    return dict(
        blocking_not_passed=arch_checks.check(doc, model, g, False)
        + [k for k, (a, b) in numbers.items() if a != b]
        + [k for k, v in rows.items() if not v],
        target="approved release (implementations.yaml anchors, released Reader figures)",
        anchors=dict(total=len(rows), covered=covered, missing=sorted(k for k, v in rows.items() if not v)),
        numbers={k: dict(generated=a, released=b, match=a == b) for k, (a, b) in numbers.items()},
        detail=rows,
    )


if __name__ == "__main__":
    which, path = sys.argv[1], sys.argv[2]
    result = score_qwen(path) if which == "qwen" else score_deepseek(path)
    out = Path(path).with_suffix(".score.json")
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "detail"}, indent=1))
    if result["blocking_not_passed"]:
        raise SystemExit(1)
