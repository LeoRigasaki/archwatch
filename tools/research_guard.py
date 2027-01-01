"""Data-only boundary between provider replies, local research and rendering."""

import hashlib
import json
import math
import re
from pathlib import Path

from gemini_draft import SCHEMA, unique
from jsonschema import Draft202012Validator

MAX_REPLY = 2**20


def strict(data):
    if len(data) > MAX_REPLY:
        raise ValueError("oversized reply")

    def number(value):
        n = float(value)
        if not math.isfinite(n):
            raise ValueError("non-finite number")
        return n

    result = json.loads(data, object_pairs_hook=unique, parse_constant=number, parse_float=number)
    # Reject lone surrogates before persistence.
    encoded = json.dumps(result, ensure_ascii=False)
    encoded.encode()
    if re.search(r"<\s*/?\s*(?:script|iframe|object|embed|svg|img|style|link)\b", encoded, re.I):
        raise ValueError("active markup in research data")
    return result


def validate(data, checkpoint, config, source):
    draft = strict(data)
    if not Draft202012Validator(SCHEMA).is_valid(draft):
        raise ValueError("invalid research schema")
    if draft["checkpoint"] != checkpoint:
        raise ValueError("checkpoint mismatch")
    for category, key in (("configuration", "key"), ("state", "name"), ("nodes", "id")):
        if len({row[key] for row in draft[category]}) != len(draft[category]):
            raise ValueError("duplicate " + key)
    for claim in draft["configuration"]:
        value = config
        for key in claim["key"].split("."):
            value = value.get(key) if isinstance(value, dict) else None
        if type(value) is not int or type(claim["value"]) is not int or value != claim["value"]:
            raise ValueError("unsupported configuration")
    length = len(source.splitlines())
    seen = set()
    for node in draft["nodes"]:
        refs = node["inputs"]
        if len(set(refs)) != len(refs) or not set(refs) <= seen:
            raise ValueError("invalid dependency")
        seen.add(node["id"])
        stages = node["stages"]
        if len(set(stages)) != len(stages) or ("unknown" in stages and len(stages) > 1):
            raise ValueError("ambiguous stage")
        a, b = node["start_line"], node["end_line"]
        if type(a) is not int or type(b) is not int or not 1 <= a <= b <= length:
            raise ValueError("invalid citation")
    for state in draft["state"]:
        line = state["source_line"]
        if type(line) is not int or not 1 <= line <= length:
            raise ValueError("invalid state citation")
    return draft


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bounded(path):
    with Path(path).open("rb") as f:
        data = f.read(MAX_REPLY + 1)
    if len(data) > MAX_REPLY:
        raise ValueError("oversized cache entry")
    return data
