"""Offline, revision-specific probes. Never supplied to the blind generator."""

import hashlib
import re

SOURCE = "bfe5b89186b579910b6d59fa7e0cf1f7a75ceb4ec5d0f5b54f0ccbe77cdb6a63"
# Each operation needs a source span, a matching description and the right stage.
RULES = {
    "latent": (560, r"q_norm|latent|query|wq_a", None),
    "index_query": (460, r"query|queries|wq_b|q_proj", None),
    "index_key": (466, r"key|\bwk\b|k_proj", None),
    "key_norm": (467, r"norm", None),
    "cache_write": (476, r"cache|store|write", None),
    "weights": (478, r"weight|scal", None),
    "query_quant": (474, r"quant|fp8", None),
    "score": (480, r"score|fp8_index|dot.product", None),
    "selection": (483, r"top.?k|top[ -]?[0-9]|select", None),
    "prefill_mask": (586, r"mask|sparse|scatter", "prefill"),
    "decode_mask": (602, r"mask|sparse|scatter", "decode"),
    "prefill_output": (589, r"einsum|attent|value|weighted|aggregate", "prefill"),
    "decode_output": (605, r"einsum|attent|value|weighted|aggregate", "decode"),
    "residual": (849, r"residual|skip|add", None),
}
PATHS = [
    ("latent", "index_query"),
    ("index_key", "key_norm"),
    ("key_norm", "cache_write"),
    ("index_query", "score"),
    ("cache_write", "score"),
    ("weights", "score"),
    ("query_quant", "weights"),
    ("score", "selection"),
    ("selection", "prefill_mask"),
    ("selection", "decode_mask"),
    ("prefill_mask", "prefill_output"),
    ("decode_mask", "decode_output"),
]


def probe(draft, source, config):
    if hashlib.sha256(source.encode()).hexdigest() != SOURCE:
        raise ValueError("unsupported source revision")
    hits = {k: set() for k in RULES}
    ancestors = {}
    fused = set()
    issues = {}
    buffers = {b["name"].split(".")[-1]: b for b in draft["state"]}
    for name in ("k_cache", "k_scale_cache", "kv_cache", "pe_cache"):
        if name not in buffers:
            issues["buffer:" + name] = ["missing cache"]
    for name, allowed in {
        "k_cache": {"float8_e4m3fn", "fp8_e4m3fn", "fp8", "e4m3fn"},
        "k_scale_cache": {"float32", "fp32"},
    }.items():
        if name in buffers and buffers[name]["dtype"].lower().removeprefix("torch.") not in allowed:
            issues["buffer:" + name] = ["unconfirmed cache dtype"]
    for n in draft["nodes"]:
        key = n["id"]
        stages = set(n["stages"])
        start, end = n["start_line"], n["end_line"]
        text = n["component"] + " " + n["operation"]
        if (
            start == end
            and source.splitlines()[start - 1].strip() == "end_pos = start_pos + seqlen"
            and re.search(r"query.*(?:rmsnorm|norm)", text, re.I)
        ):
            issues.setdefault(key, []).append("wrong query normalization citation")
        # At this exact revision wk immediately feeds k_norm. A combined
        # operation must describe both calls in order and cite both lines.
        if (
            (start, end) == (466, 467)
            and re.search(r"\bwk\b.*(?:layernorm|k_norm)", n["operation"], re.I)
            and not re.search(r"\b(?:no|not|skip|without)\b", n["operation"], re.I)
        ):
            fused.update((key, s) for s in stages if s in ("prefill", "decode"))
        for stage in stages:
            parents = {(p, stage) for p in n["inputs"] if (p, stage) in ancestors}
            ancestors[key, stage] = parents.union(*(ancestors[p] for p in parents))
        for name, (line, pattern, stage) in RULES.items():
            if start <= line <= end and end - start < 12 and re.search(pattern, text, re.I):
                hits[name].update((key, s) for s in stages if s != "unknown" and stage in (None, s))
        if 574 <= start <= end <= 589 and "decode" in stages:
            issues.setdefault(key, []).append("prefill-only code marked decode")
        if 591 <= start <= end <= 606 and "prefill" in stages:
            issues.setdefault(key, []).append("decode-only code marked prefill")
        if start <= 460 <= end <= 465 and re.search("query|wq_b", text, re.I):
            dims = re.findall(r"\b\d+\b", n["output_shape"])
            if len(dims) >= 2 and list(map(int, dims[-2:])) != [config["index_n_heads"], config["index_head_dim"]]:
                issues.setdefault(key, []).append("check index query head dimensions")
        if start <= 483 <= end and re.search("top.?k|top[ -]?[0-9]|select", text, re.I):
            for k in re.findall(r"top[ -]?(?:k\s*[:=]?\s*)?(\d[\d,]*)", text, re.I):
                if int(k.replace(",", "")) != config["index_topk"]:
                    issues.setdefault(key, []).append("selection limit contradicts config")
    gaps = []
    missing_stages = []
    for a, b in PATHS:
        required = {RULES[b][2]} if RULES[b][2] else {"prefill", "decode"}
        covered = {stage for key, stage in hits[b] if ancestors[key, stage] & hits[a]}
        if (a, b) == ("index_key", "key_norm"):
            covered.update(stage for _, stage in fused & hits[a] & hits[b])
        if not covered:
            gaps.append(f"{a}->{b}")
        missing_stages.extend(f"{a}->{b}:{s}" for s in sorted(required - covered))
    return {
        "unconfirmed": [k for k, v in hits.items() if not v],
        "unresolved": gaps,
        "missing_stages": missing_stages,
        "fused_nodes": sorted({k for k, _ in fused}),
        "flags": issues,
    }


def corrections(draft, source, config):
    """Only correct uniquely identifiable declarations and branch labels. Never invent missing edges."""
    import copy

    candidate = copy.deepcopy(draft)
    checks = probe(draft, source, config)
    edits = []
    for state in candidate["state"]:
        name = state["name"].split(".")[-1]
        lines = [i for i, line in enumerate(source.splitlines(), 1) if f'register_buffer("{name}",' in line]
        if len(lines) == 1 and lines[0] != state["source_line"]:
            state["source_line"] = lines[0]
            edits.append(f"state:{name}")
    for n in candidate["nodes"]:
        for issue in checks["flags"].get(n["id"], []):
            if issue == "wrong query normalization citation":
                targets = [i for i, line in enumerate(source.splitlines(), 1) if "self.q_norm(self.wq_a(x))" in line]
                if len(targets) == 1:
                    n["start_line"] = n["end_line"] = targets[0]
                    edits.append(f"citation:{n['id']}")
            if "-only code" in issue:
                n["stages"] = [issue.split("-")[0]]
                edits.append(f"stage:{n['id']}")
    # At the pinned call site the head weights consume the scale from query quantization.
    if "query_quant->weights" in checks["unresolved"]:
        producers = [
            n
            for n in candidate["nodes"]
            if n["start_line"] <= 474 <= n["end_line"] and re.search("quant|fp8", n["operation"], re.I)
        ]
        consumers = [
            n
            for n in candidate["nodes"]
            if n["start_line"] == 478 and n["end_line"] == 479 and "weight" in n["operation"].lower()
        ]
        if len(producers) == len(consumers) == 1:
            a, b = producers[0], consumers[0]
            if (
                candidate["nodes"].index(a) < candidate["nodes"].index(b)
                and set(b["stages"]) <= set(a["stages"])
                and a["id"] not in b["inputs"]
            ):
                b["inputs"].append(a["id"])
                edits.append(f"dependency:{b['id']}")
    if len(edits) > 4:
        return draft, []
    return candidate, edits


def assess(raw, pin, config, source, spans, edges):
    import json

    from gemini_review import review, unique

    baseline = review(raw, pin, config, source, spans, edges)
    result = {"status": "research_only", "baseline": baseline}
    if "diagnostics" not in baseline or any(i.startswith("$") or "checkpoint" in i for i in baseline["issues"]):
        return result
    draft = json.loads(raw, object_pairs_hook=unique)
    before = probe(draft, source, config)
    result["before"] = before
    candidate, edits = corrections(draft, source, config)
    if not edits:
        return result
    result["attempted"] = edits
    final = review(json.dumps(candidate), pin, config, source, spans, edges)
    after = probe(candidate, source, config)
    if (
        final["issues"]
        or any(set(v) - set(before["flags"].get(k, [])) for k, v in after["flags"].items())
        or any(set(after[k]) - set(before[k]) for k in ("unconfirmed", "unresolved", "missing_stages"))
    ):
        result["repair"] = "discarded"
        return result
    result.update(repair="research_only", after=after, recheck=final, corrected=candidate)
    return result


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    from gemini_draft import evidence
    from gemini_review import reference

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("responses", nargs="+", type=Path)
    args = parser.parse_args()
    pin, config, source = evidence(args.fixture)
    spans, edges = reference(pin)
    print(
        json.dumps(
            {str(p): assess(p.read_bytes(), pin, config, source, spans, edges) for p in args.responses}, indent=2
        )
    )
