"""Shared graph compilation for tests. The independent tensor oracles do not import this module."""

import copy
import json
from pathlib import Path

import yaml

from catalog import stack
from graph import compile_graph, load_library
from graph_evidence import select

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "checks" / "fixtures" / "popular"


def record(mid):
    return json.loads((FIX / (mid.replace("/", "__") + ".json")).read_text())


def compiled(specs, mid):
    entry = specs[mid]["models"][0]
    p = stack(copy.deepcopy(entry["architecture"]))
    p.setdefault("config_file", "config.json")
    concepts = {
        **yaml.safe_load((ROOT / "catalog" / "archwatch.yaml").read_text())["concepts"],
        **(specs[mid].get("concepts") or {}),
    }
    g, derived = compile_graph(entry["graph"], p, concepts=concepts, library=load_library(), model_id=mid)
    return g, p, select(mid, entry["revision"], p)["facts"], derived["cache"]
