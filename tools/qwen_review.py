"""Blind Qwen draft diagnostics. No reference answers, network, or release imports."""

import hashlib
import json
from pathlib import Path

import qwen_state
from gemini_draft import ROOT, SCHEMA, normalize, unique
from gemini_packet import QWEN, qwen_packet
from jsonschema import Draft202012Validator, ValidationError


def integers(data, prefix=""):
    for name, value in data.items():
        path = prefix + name
        if isinstance(value, dict):
            yield from integers(value, path + ".")
        elif type(value) is int:
            yield path, value


def assess(raw, folder):
    qwen_packet(folder)
    config = dict(integers(json.loads((folder / "config.json").read_text())))
    source = (folder / "model.py").read_text()
    result = {"sha256": hashlib.sha256(raw).hexdigest(), "status": "rejected"}
    try:
        doc = json.loads(raw, object_pairs_hook=unique)
        Draft202012Validator(SCHEMA).validate(doc)
        items = doc["configuration"]
        nodes = doc["nodes"]
        result.update(
            nodes=len(nodes),
            edges=sum(len(n["inputs"]) for n in nodes),
            config_fields=len(items),
            config_errors=[x["key"] for x in items if config.get(x["key"]) != x["value"]],
        )
        # State lives in the cache object: check call, slot, owner, dimensions and dtype together (qwen_state).
        checked = qwen_state.check(doc["state"], source, json.loads((folder / "config.json").read_text()))
        result["state_citation_issues"] = {k: v for k, v in checked.items() if v}
        result["state_sites_missing"] = qwen_state.missing(
            doc["state"], source, json.loads((folder / "config.json").read_text())
        )
        if len({s["name"] for s in doc["state"]}) != len(doc["state"]):
            raise ValueError("duplicate state name")
        # The graph check excludes state, whose literal-name rule in gemini_draft does not fit cache writes.
        normalize(json.dumps(dict(doc, state=[])), QWEN, config, source)
        result["graph_structure"] = "valid"
        if result["state_citation_issues"]:
            raise ValueError("invalid state citation " + next(iter(result["state_citation_issues"])))
        if result["state_sites_missing"]:
            raise ValueError("missing state " + result["state_sites_missing"][0])
        result["status"] = "structurally_valid"
    except ValidationError as exc:
        result["reason"] = exc.json_path + " " + exc.validator
    except ValueError as exc:
        result["reason"] = str(exc)[:120]
    return result


if __name__ == "__main__":
    import sys

    print(json.dumps({p: assess(Path(p).read_bytes(), ROOT / "build/lab66/qwen") for p in sys.argv[1:]}, indent=2))
