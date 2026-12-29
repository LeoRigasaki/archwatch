"""Shadow admission only. No discovery, publication or release writes."""

import json
import math
from graphlib import TopologicalSorter
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

from catalog import CatalogLoader
from release_policy import refuse_excluded

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = yaml.safe_load((ROOT / "docs/candidate-v1.schema.yaml").read_bytes())
Draft202012Validator.check_schema(SCHEMA)
VALIDATOR = Draft202012Validator(SCHEMA)


MECHANISMS = frozenset(
    (
        "embedding",
        "head",
        "untied_head",
        "swiglu",
        "dense",
        "experts",
        "gqa",
        "gated gqa",
        "mha",
        "mqa",
        "mla",
        "short_conv",
        "mamba2",
        "mlp",
        "gated_delta_net",
        "kda",
    )
)


class EvidenceMismatch(ValueError):
    """A well-formed candidate disagrees with independently reconstructed fields."""


class CandidateLoader(CatalogLoader):
    def flatten_mapping(self, node):
        if any(key.tag == "tag:yaml.org,2002:merge" for key, _ in node.value):
            raise ValueError("YAML merges are not candidate data")
        super().flatten_mapping(node)


def load_candidate(text):
    # Bound nesting before construction. Shared tensor shapes may use YAML aliases.
    if len(text) > 2_000_000:
        raise ValueError("Candidate too large")
    depth = 0
    for event in yaml.parse(text, Loader=CandidateLoader):
        if isinstance(event, yaml.events.CollectionStartEvent):
            depth += 1
            if depth > 32:
                raise ValueError("Candidate too deep")
        elif isinstance(event, yaml.events.CollectionEndEvent):
            depth -= 1
    return yaml.load(text, Loader=CandidateLoader)


def check_data(value):
    # Count expanded nodes, including repeated aliases, before schema traversal.
    pending = [(value, 0)]
    budget = 200000
    while pending:
        item, depth = pending.pop()
        budget -= 1
        if depth > 32 or budget < len(pending):
            raise ValueError("Excessive or recursive candidate data")
        if isinstance(item, dict):
            if any(type(key) is not str for key in item):
                raise ValueError("Expected string keys")
            pending.extend((v, depth + 1) for v in item.values())
        elif isinstance(item, list):
            pending.extend((v, depth + 1) for v in item)
        elif type(item) is float:
            if not math.isfinite(item):
                raise ValueError("Non-finite number")
        elif item is not None and type(item) not in (int, str, bool):
            raise ValueError("Invalid candidate scalar")


def unique(items):
    index = {}
    for row in items:
        if row["id"] in index:
            raise ValueError(f"Duplicate ID: {row['id']}")
        index[row["id"]] = row
    return index


def check_batch(candidates, base):
    """Check identity before merging entries into any ID-keyed dictionary."""
    seen = set()
    for candidate in candidates:
        check_data(candidate)
        VALIDATOR.validate(candidate)
        pin = candidate["checkpoint"]
        mid = pin["repo"]
        if any(v != v.strip() for v in pin.values()):
            raise ValueError("Invalid checkpoint whitespace")
        refuse_excluded([mid], "Candidate")
        if mid in seen:
            raise ValueError(f"Duplicate candidate or replacement: {mid}")
        seen.add(mid)
        if mid in base or "replaces" in pin:
            if base.get(mid) != pin["revision"] or pin.get("replaces") != pin["revision"]:
                raise ValueError(f"Invalid replacement: {mid}")


def validate(candidate, base, *, replay=False):
    check_batch([candidate], base)
    evidence = unique(candidate["evidence"])
    components = unique(candidate["components"])
    if candidate["review"]["status"] != "ready_for_review" and not (replay and candidate["review"]["status"] == "held"):
        raise ValueError("Candidate is not ready for shadow compilation")
    if not set(candidate["counts"]["evidence"]) <= evidence.keys():
        raise ValueError("Unknown count evidence")
    pin = candidate["checkpoint"]
    for row in evidence.values():
        if row["kind"] in {"config", "inventory", "index"} and (
            row["revision"] != pin["revision"] or row["source"] != pin["repo"]
        ):
            raise ValueError("Evidence checkpoint mismatch")
    counts = candidate["counts"]
    if max(counts["embedding"], counts["active"] or 0) > counts["total"]:
        raise ValueError("Impossible parameter counts")
    if not any(evidence[k]["kind"] == "inventory" and "/counts" in evidence[k]["claims"] for k in counts["evidence"]):
        raise ValueError("Missing inventory for counts")
    roles = [c["role"] for c in components.values() if c["scope"] == "drawn"]
    if sorted(roles) != ["decoder", "embedding", "head"]:
        raise ValueError("Expected one drawn decoder, embedding and head")
    if bool(counts["mtp"]) != any(c["role"] == "mtp" for c in components.values()):
        raise ValueError("MTP component mismatch")
    # "input" is the incoming layer state. Recurrent edges belong in state,
    # not the acyclic graph of operations within a single step.
    dependencies = {}
    for component in components.values():
        if component["scope"] != "drawn":
            if (
                component["scope"] != "counted_only"
                or component["operations"]
                or component["layers"]
                or component["schedule"]
            ):
                raise ValueError("Unsupported component scope")
            continue
        if (component["role"] == "decoder") != (0 < component["layers"] <= 10000) or component["layers"] > 10000:
            raise ValueError("Invalid component depth")
        ops = unique(component["operations"])
        if any("." in key or key == "input" for key in [component["id"], *ops]):
            raise ValueError("Ambiguous graph ID")
        for op in ops.values():
            node = (component["id"], op["id"])
            dependencies[node] = set()
            for ref in op["inputs"]:
                if ref == "input":
                    continue
                source, _, name = ref.partition(".")
                dependencies[node].add((source, name) if name else (component["id"], ref))
            if not set(op["evidence"]) <= evidence.keys():
                raise ValueError("Unknown operation evidence")
            kinds = {evidence[k]["kind"] for k in op["evidence"] if "/components" in evidence[k]["claims"]}
            if not {"config", "inventory"} <= kinds:
                raise ValueError("Missing operation evidence")
            if op["mechanism"] not in MECHANISMS:
                raise ValueError("Unsupported mechanism in components")
            if len(op["inputs"]) != len(set(op["inputs"])):
                raise ValueError("Duplicate operation input")
        layers = 0
        used = set()
        for group in component["schedule"]:
            layers += group["repeat"] * len(group["pattern"])
            for layer in group["pattern"]:
                if not set(layer) <= ops.keys():
                    raise ValueError("Unknown scheduled operation")
                used.update(layer)
        if layers != component["layers"]:
            raise ValueError("Schedule length mismatch")
        if layers and used != ops.keys():
            raise ValueError("Unscheduled decoder operation")
    if any(not refs <= dependencies.keys() for refs in dependencies.values()):
        raise ValueError("Unknown operation input")
    TopologicalSorter(dependencies).prepare()
    for component in components.values():
        for group in component["schedule"]:
            for layer in group["pattern"]:
                available = set()
                for name in layer:
                    node = (component["id"], name)
                    if any(dep[0] == node[0] and dep not in available for dep in dependencies[node]):
                        raise ValueError("Out-of-order layer dependency")
                    available.add(node)


def compile_candidate(text):
    """Only registered adapters can turn an untrusted manifest into a Reader spec."""
    import llama_import
    import specgen

    candidate = load_candidate(text)
    base = yaml.load((ROOT / "reader/catalog/archwatch.yaml").read_bytes(), Loader=CatalogLoader)
    validate(candidate, {m["id"]: m["revision"] for m in base["models"]})
    adapters = {llama_import.ADAPTER: llama_import.to_record}
    adapter = adapters.get(candidate["adapter"])
    if adapter is None:
        raise ValueError("Unsupported adapter")
    return specgen.generate(adapter(candidate))


def canonical(value):
    """Preserve JSON scalar types (Python equality treats true and 1 as equal)."""
    return json.dumps(value, sort_keys=True, allow_nan=False)
