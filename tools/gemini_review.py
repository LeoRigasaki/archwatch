"""Offline citation and dependency comparison. Never approves or imports a draft."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import yaml
from gemini_draft import ROOT, normalize, unique


def lines(span):
    out = set()
    for item in span.split(", "):
        match = re.fullmatch(r"L(\d+)(?:[–-](\d+))?", item)
        if not match:
            raise ValueError(f"bad evidence range {item}")
        a, b = match.groups()
        out.update(range(int(a), int(b or a) + 1))
    return out


def reference(checkpoint):
    page = ROOT / "build/production/site/index.html"
    checksum = next(
        row.split()[0]
        for row in (ROOT / "reader/integrated/checksums.sha256").read_text().splitlines()
        if row.endswith(" index.html")
    )
    raw = page.read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError("Unreviewed reference graph")
    models = json.JSONDecoder().raw_decode(raw.decode().split("const D=", 1)[1])[0]["models"]
    [model] = [m for m in models if m["id"] + "@" + m["source_commit"] == checkpoint]
    graph = model["diagram"]["graph"]["sections"]["attention:0"]["nodes"]
    entries = yaml.safe_load((ROOT / "reader/evidence/implementations.yaml").read_text())["implementations"]
    [impl] = [s for s in entries.values() if s["applies_to"].get("checkpoint") == checkpoint]
    names = {n["n"]: n["id"] for n in graph}
    spans = {n["id"]: lines(impl["lines"]["mla." + n["id"]]) for n in graph}
    edges = {(names[f["n"]], n["id"]) for n in graph for f in n["from"] if f["n"] in names}
    return spans, edges


def score(draft, spans, edges):
    # Citations only establish where to look. Overlaps never prove mathematical equivalence.
    ancestors = {}
    hits = {k: set() for k in spans}
    for node in draft["nodes"]:
        parents = set(node["inputs"])
        ancestors[node["id"]] = parents.union(*(ancestors[p] for p in parents))
        start, end = node["start_line"], node["end_line"]
        if end - start >= 12:
            continue
        for key, region in spans.items():
            if any(start <= line <= end for line in region):
                hits[key].add(node["id"])
    absent = sorted(k for k, v in hits.items() if not v)
    gaps = sorted([a, b] for a, b in edges if not any(ancestors[t] & hits[a] for t in hits[b]))
    return dict(
        missing_anchors=absent,
        unresolved_paths=gaps,
        unknown_stages=sum("unknown" in n["stages"] for n in draft["nodes"]),
        nodes=len(draft["nodes"]),
        config_values=len(draft["configuration"]),
        unknowns=draft["unknowns"],
    )


def repair(raw, replacements, allowed, checkpoint, config, source):
    """Apply only caller-flagged node corrections by original ID, then revalidate everything."""
    data = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(replacements, dict) or not 1 <= len(replacements) <= 4 or not set(replacements) <= set(allowed):
        raise ValueError("invalid repair scope")
    for key, node in replacements.items():
        if not isinstance(node, dict) or node.get("id") != key:
            raise ValueError("changed ID")
        [idx] = [i for i, n in enumerate(data["nodes"]) if n["id"] == key]
        data["nodes"][idx] = node
    return normalize(json.dumps(data), checkpoint, config, source)


def review(raw, pin, config, source, spans, edges):
    """Keep rejected responses out of the valid runs, but explain every independent failure."""
    from gemini_draft import SCHEMA
    from jsonschema import Draft202012Validator, ValidationError
    from research_guard import strict

    try:
        draft = strict(raw)
    except (ValueError, RecursionError):
        return {"status": "rejected", "issues": ["malformed JSON or duplicate key"]}
    errors = list(Draft202012Validator(SCHEMA).iter_errors(draft))
    issues = [f"{e.json_path}: {e.validator}" for e in errors]
    if any(e.json_path != "$.version" for e in errors):
        return {"status": "rejected", "issues": issues}
    if draft["checkpoint"] != pin:
        issues.append("checkpoint mismatch")
    config_errors = [
        x["key"]
        for x in draft["configuration"]
        if type(x["value"]) is not int or type(config.get(x["key"])) is not int or config[x["key"]] != x["value"]
    ]
    issues.extend(f"config: {key}" for key in config_errors)
    source_lines = source.splitlines()
    for buf in draft["state"]:
        line = buf["source_line"]
        name = buf["name"].split(".")[-1]
        if (
            type(line) is not int
            or line > len(source_lines)
            or not re.search(r"""register_buffer\(\s*["']""" + re.escape(name) + r"""["']""", source_lines[line - 1])
        ):
            issues.append(f"buffer declaration: {name}")
    try:
        normalize(raw, pin, config, source)
    except (ValueError, ValidationError) as exc:
        if not issues:
            issues.append(str(exc)[:120])
    result = dict(
        status="rejected" if issues else "structurally_valid",
        issues=issues,
        matching_config=len(draft["configuration"]) - len(config_errors),
    )
    try:
        result["diagnostics"] = score(draft, spans, edges)
    except KeyError:
        result["issues"].append("unresolved input")
        result["status"] = "rejected"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("drafts", nargs="+", type=Path)
    args = parser.parse_args()
    from gemini_draft import evidence

    pin, config, source = evidence(args.fixture)
    spans, edges = reference(pin)
    result = {
        "checkpoint": pin,
        "anchor_count": len(spans),
        "path_count": len(edges),
        "status": "research_only",
        "runs": [],
    }
    for path in args.drafts:
        result["runs"].append(review(path.read_bytes(), pin, config, source, spans, edges))
    print(json.dumps(result, indent=2))
