"""Offline review of a research patch. Findings never authorize publication."""

import json
import sys
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

from inkling_correction import SCHEMA, build, sha
from jsonschema import Draft202012Validator


def strict(data):
    def pairs(items):
        if len(dict(items)) != len(items):
            raise ValueError("duplicate JSON key")
        return dict(items)

    def bad(name):
        raise ValueError(name)

    return json.loads(data, object_pairs_hook=pairs, parse_constant=bad)


def check_schedule(schedule, trace):
    rows = trace["visits"]
    layers = trace["cache"]["layers"]
    expected = {
        "physical_layers": len(layers),
        "visit_order": [r["layer"] for r in rows],
        "cache_indices": [r["cache"] for r in rows],
        "full_attention_layers": [i for i, layer in enumerate(layers) if layer["kv"]["limit"] is None],
    }
    if "restarts" in schedule:
        expected["restarts"] = [
            dict(
                visit=r["visit"],
                hidden=r["hidden"],
                previous_final=r["message"]["final"],
                previous_blocks=[-1 if b == "embedding" else b for b in r["message"]["blocks"]],
            )
            for r in rows
            if r.get("message", {}).get("index") == 0
        ]
    return [f"schedule: {k}" for k, v in expected.items() if schedule[k] != v]


def check_graph(nodes):
    graph = {}
    errors = []
    ids = {n["id"] for n in nodes}
    for n in nodes:
        key = n["id"]
        graph[key] = []
        for ref in n["inputs"]:
            if ref.removeprefix("previous:") not in ids:
                errors.append(f"unknown edge {ref} -> {key}")
            elif not ref.startswith("previous:"):
                graph[key].append(ref)
    try:
        list(TopologicalSorter(graph).static_order())
    except CycleError as e:
        errors.append(f"unmarked cycle {e.args[1]}")
    return errors


def citations(items, lines):
    errors = []
    for n in items:
        key = n.get("id", n.get("name", "schedule"))
        a, b = n["start_line"], n["end_line"]
        sent = lines.get(n["source"], [])
        if not (0 < a <= b < a + 60 and a in sent and b in sent):
            errors.append(f"citation {key} {n['source']} {a}-{b}")
    return errors


def review(folder, trace):
    body, lines, prior = build(folder)
    meta = strict((folder / "result.json").read_bytes())
    raw = (folder / "response.json").read_bytes()
    if (
        sha(body) != meta["request_sha256"]
        or sha(raw) != meta["response_sha256"]
        or body != (folder / "request.json").read_bytes()
        or meta.get("finish") != "STOP"
    ):
        raise ValueError("unverified exchange")
    patch = strict(raw)
    Draft202012Validator(SCHEMA).validate(patch)
    if not prior["checkpoint"] == patch["checkpoint"] == trace["checkpoint"]:
        raise ValueError("wrong checkpoint")
    config = strict(Path(strict((folder / "inputs.json").read_bytes())["config.json"]["path"]).read_bytes())
    nodes = {n["id"]: dict(n, source="decoder") for n in prior["nodes"]}
    if len(nodes) != len(prior["nodes"]) or set(patch["remove"]) & {n["id"] for n in patch["nodes"]}:
        raise ValueError("ambiguous node replacement")
    for key in patch["remove"]:
        del nodes[key]
    for section, field in [("nodes", "id"), ("configuration", "key"), ("state", "name")]:
        if len({r[field] for r in patch[section]}) != len(patch[section]):
            raise ValueError("duplicate " + field)
    nodes.update({n["id"]: n for n in patch["nodes"]})
    merged = list(nodes.values())
    facts = {r["key"]: r["value"] for d in [prior, patch] for r in d["configuration"]}
    errors = []
    for key, v in facts.items():
        ref = config
        for k in key.split("."):
            ref = ref.get(k) if isinstance(ref, dict) else None
        if (
            ref != v
            or type(ref) is not type(v)
            or isinstance(v, list)
            and any(type(a) is not type(b) for a, b in zip(v, ref))
        ):
            errors.append("config: " + key)
    errors += check_schedule(patch["schedule"], trace)
    raw_citations = citations([*merged, *patch["state"], patch["schedule"]], lines)
    repairs = []
    for item in [*merged, *patch["state"], patch["schedule"]]:
        label = item["source"]
        if label.startswith("Text") and label[4:] in lines and label not in lines:
            item["source"] = label[4:]
            repairs.append([label, item["source"]])
        a, b = item["start_line"], item["end_line"]
        if 0 < a <= b < a + 60 and a in lines.get(item["source"], []) and b not in lines[item["source"]]:
            src = Path(strict((folder / "inputs.json").read_bytes())[item["source"]]["path"]).read_text().splitlines()
            while b > a and b <= len(src) and (not src[b - 1].strip() or src[b - 1].lstrip().startswith("#")):
                b -= 1
            if b != item["end_line"]:
                repairs.append([item["source"], item["end_line"], b])
                item["end_line"] = b
    for n in merged:
        for edge in n["inputs"]:
            producer = nodes.get(edge.removeprefix("previous:"))
            if edge.startswith("previous:") and producer and "pre_loop" in producer["id"]:
                errors.append(f"check previous-pass producer {edge} -> {n['id']} against traced block history")
    errors += citations([*merged, *patch["state"], patch["schedule"]], lines)
    errors += check_graph(merged)
    if not patch["state"]:
        errors.append("missing state inventory")
    if not any(i.startswith("previous:") for n in merged for i in n["inputs"]):
        errors.append("missing previous-pass edge")
    if not any(n["source"] == "vision" for n in merged):
        errors.append("missing vision implementation")
    if not any(n["source"] == "drafter" for n in merged):
        errors.append("missing drafter implementation")
    return dict(
        qualification=False,
        raw_citations=raw_citations,
        citation_repairs=repairs,
        issues=errors,
        config_count=len(facts),
        merged_nodes=merged,
        states=patch["state"],
        schedule=patch["schedule"],
        unknowns=patch["unknowns"],
    )


if __name__ == "__main__":
    result = review(Path(sys.argv[1]), strict(Path(sys.argv[2]).read_bytes()))
    Path(sys.argv[3]).write_text(json.dumps(result, indent=2))
    print(len(result["merged_nodes"]), result["issues"])
