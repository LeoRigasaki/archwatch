"""6D.6 offline research only. Read strict JSON and emit a normalized draft to stdout."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
TEXT = {"type": "string", "pattern": r"\S", "maxLength": 4096}
LINE = {"type": "integer", "minimum": 1}


def closed(**properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def array(items, minimum=0):
    return {"type": "array", "items": items, "minItems": minimum, "maxItems": 512}


SCHEMA = closed(
    version={"const": "research-v1"},
    checkpoint=TEXT,
    configuration=array(closed(key=TEXT, value={"type": "integer"}), 1),
    nodes=array(
        closed(
            id=TEXT,
            component=TEXT,
            operation=TEXT,
            inputs=array(TEXT),
            output_shape=TEXT,
            stages=array({"enum": ["prefill", "decode", "unknown"]}, 1),
            start_line=LINE,
            end_line=LINE,
        ),
        1,
    ),
    state=array(closed(name=TEXT, shape=TEXT, dtype=TEXT, source_line=LINE)),
    unknowns=array(TEXT),
)


def unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key}")
        obj[key] = value
    return obj


def normalize(raw, checkpoint, config, source):
    draft = json.loads(raw, object_pairs_hook=unique)
    Draft202012Validator(SCHEMA).validate(draft)
    if draft["checkpoint"] != checkpoint:
        raise ValueError("wrong checkpoint")
    lines = source.splitlines()
    ids = {}
    for section, field in (("configuration", "key"), ("state", "name")):
        items = draft[section]
        if len({x[field] for x in items}) != len(items):
            raise ValueError(f"duplicate {field}")
        items.sort(key=lambda x: x[field])
    for item in draft["configuration"]:
        value = config.get(item["key"])
        if type(value) is not int or type(item["value"]) is not int or value != item["value"]:
            raise ValueError(f"unsupported config claim {item['key']}")
    for state in draft["state"]:
        line = state["source_line"]
        if type(line) is not int or line > len(lines) or state["name"].split(".")[-1] not in lines[line - 1]:
            raise ValueError(f"invalid state citation {state['name']}")
    for node in draft["nodes"]:
        start, end = node["start_line"], node["end_line"]
        if type(start) is not int or type(end) is not int or not start <= end <= len(lines):
            raise ValueError("invalid source range")
        old = node["id"]
        inputs = node["inputs"]
        if old in ids or len(set(inputs)) != len(inputs) or any(x not in ids for x in inputs):
            raise ValueError(f"duplicate node or invalid dependency at {old}")
        node["inputs"] = [ids[x] for x in inputs]
        node["id"] = ids[old] = f"n{len(ids) + 1:03}"
        stages = node["stages"]
        if len(set(stages)) != len(stages) or ("unknown" in stages and len(stages) > 1):
            raise ValueError("ambiguous stages")
        stages.sort()
    return {"status": "research_only", "source_sha256": hashlib.sha256(source.encode()).hexdigest(), "draft": draft}


def evidence(folder):
    manifest = json.loads((folder / "MANIFEST.json").read_bytes())

    def pinned(path, digest):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"changed evidence {path.name}")
        return data.decode()

    def read(name):
        return json.loads(pinned(folder / name, manifest["files"][name]))

    mid = manifest["checkpoint"].split("@")[0]
    [digest] = [
        s["sha256"]
        for s in read("evidence.json")["sources"]
        if s["repo"] == mid and s["path"] == "inference/model.py" and s["status"] == "pinned"
    ]
    source = pinned(ROOT / "cache/test-fixtures" / folder.name / "evidence" / digest, digest)
    return manifest["checkpoint"], read("config.json"), source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("response", type=Path)
    args = parser.parse_args()
    result = normalize(args.response.read_bytes(), *evidence(args.fixture))
    print(yaml.safe_dump(result, sort_keys=True), end="")


if __name__ == "__main__":
    main()
