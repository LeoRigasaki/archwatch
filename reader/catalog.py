"""Compile the single ArchWatch YAML catalog into the Reader and canvas views."""

import re
from pathlib import Path

import yaml
from validation import ArchitectureError, linear_chain

CATALOG = Path(__file__).resolve().parent / "catalog" / "archwatch.yaml"


class CatalogLoader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    def construct_mapping(self, node, deep=False):
        values = super().construct_mapping(node, deep=deep)
        if len(values) != len(node.value):
            raise ValueError(f"Duplicate YAML key near line {node.start_mark.line + 1}")
        return values


def stack(spec):
    """Expand ordered groups. Keep the independent layer counts for validation."""
    config = spec.copy()
    total = config["num_layers"]
    if type(total) is not int or not 1 <= total <= 10000 or "layer_types" in config:
        raise ValueError("Expected 1–10000 layers and a schedule")
    groups = config.pop("schedule")
    if not isinstance(groups, list) or not groups:
        raise ValueError("Missing schedule groups")
    layers = []
    for group in groups:
        if not isinstance(group, dict) or set(group) != {"repeat", "pattern"}:
            raise ValueError("Each schedule group needs repeat and pattern")
        n, pattern = group["repeat"], group["pattern"]
        if type(n) is not int or n < 1 or not isinstance(pattern, list) or not pattern:
            raise ValueError("Expected positive repeat and nonempty pattern")
        if len(layers) + n * len(pattern) > total or not all(isinstance(k, str) for k in pattern):
            raise ValueError("Invalid schedule or too many layers")
        layers.extend(pattern * n)
    if len(layers) != total:
        raise ValueError("Incomplete layer schedule")
    config["layer_types"] = layers
    return config


def compile_model(entry):
    fields = {
        "id",
        "revision",
        "menu_rank",
        "architecture",
        "reader",
        "diagram",
        "vision",
        "attention_label",
        "full_profile",
    }
    if unknown := entry.keys() - fields:
        raise ValueError(f"Unknown model keys {unknown}")
    mid, revision = entry["id"], entry["revision"]
    if not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", mid, re.ASCII):
        raise ValueError(f"Invalid model ID {mid}")
    p = stack(entry["architecture"])
    # The configuration file the checkpoint actually ships (Mistral-native releases use params.json).
    p.setdefault("config_file", "config.json")
    view = entry["reader"].copy()
    drawing = entry["diagram"].copy()
    if {"id", "sha", "p", "vision"} & drawing.keys() or {"id", "pub", "layers", "diagram_commit"} & view.keys():
        raise ValueError(f"{mid} has conflicting generated fields")
    drawing.update(id=mid, sha=revision, p=p)
    if "vision" in entry:
        vision = entry["vision"]
        vp = stack(vision["architecture"])
        if "adapter_widths" in vp:
            raise ArchitectureError(f"{mid}: adapter_widths is derived from block_shapes.adapter; do not declare it")
        if adapter := vp.get("block_shapes", {}).get("adapter"):
            vp["adapter_widths"] = linear_chain(list(adapter["tensors"].items()))
        drawing["vision"] = dict(p=vp, tags=vision["tags"])
    pub = {k: v for k, v in p.items() if not isinstance(v, (dict, list))}
    if entry.get("full_profile"):
        pub = p.copy()
    if "attention_label" in entry:
        pub["attention_type"] = entry["attention_label"]
    if "counts" in view and view["counts"] != p["layer_type_counts"]:
        raise ValueError(f"{mid} layer counts disagree")
    if "menu_rank" in entry:
        if type(entry["menu_rank"]) is not int or entry["menu_rank"] < 1:
            raise ValueError(f"Invalid menu rank for {mid}")
        view["menu_rank"] = entry["menu_rank"]
    view.update(id=mid, diagram_commit=revision, pub=pub, layers=p["layer_types"].copy())
    return view, drawing


def reorder_models(text, order=reversed):
    """The same catalog text with its model entries in another order (regression checks for order independence)."""
    head, rest = text.split("\nmodels:\n", 1)
    body, tail = rest.split("\nconcepts:\n", 1)
    parts = re.split(r"(?m)^(?=- id: )", body)  # top-level entries only; nested lists are indented
    if parts[0].strip():
        raise ValueError("Unexpected catalog layout")
    entries = [e if e.endswith("\n") else e + "\n" for e in parts[1:]]
    return head + "\nmodels:\n" + "".join(order(entries)) + "\nconcepts:\n" + tail


def load_catalog(path=CATALOG):
    doc = yaml.load(Path(path).read_bytes(), Loader=CatalogLoader)
    if not isinstance(doc, dict) or doc.get("version") != 1 or not doc.get("models"):
        raise ValueError("Expected ArchWatch catalog version 1 with models")
    profiles, diagrams = [], []
    seen = set()
    for entry in doc["models"]:
        mid = entry["id"]
        if mid in seen:
            raise ValueError(f"Duplicate model {mid}")
        seen.add(mid)
        profile, diagram = compile_model(entry)
        profiles.append(profile)
        diagrams.append(diagram)
    return dict(doc["shared"], models=profiles), dict(tags=doc["concepts"], models=diagrams)
