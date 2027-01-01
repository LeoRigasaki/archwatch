"""Resolve Reader diagram parameters for generated previews from the pinned configuration (Phase 6E.0, L5).

Explicit semantic mappings (config/preview_params.yaml) replace name matching: each field lists its meaning, type
and configuration paths. Values computed by the generator are preserved; approved values are never read, only the
names of the fields an approved drawing carries. A mapped field the approved drawing carries is required; approved
fields outside the mapping are reported, not guessed. Every resolved value is returned with its provenance. Alias
conflicts, disagreement with a computed value, type mismatches and unresolved required fields are refused. Reader
validation still runs on the result (reader/build.py).
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MAPPING = ROOT / "config/preview_params.yaml"
TYPES = {"int": (int,), "float": (int, float), "bool": (bool,), "str": (str,)}


class ParameterError(ValueError):
    pass


def load(path=MAPPING):
    data = yaml.safe_load(Path(path).read_text())
    if data.get("version") != 1:
        raise ParameterError("preview parameter mapping version 1 required")
    for name, f in data["fields"].items():
        if f.get("type") not in TYPES or not f.get("sources") or not f.get("meaning"):
            raise ParameterError(f"{name}: meaning, type and sources are required")
    return data["fields"]


def lookup(config, path):
    value = config
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return None, False
        value = value[key]
    return value, True


def typed(value, kind):
    if kind in ("int", "float") and isinstance(value, bool):
        return False
    return isinstance(value, TYPES[kind])


def resolve(params, config, *, required=(), mapping=None):
    """Return (params, provenance, unmapped). ``params`` (generated) are never overwritten.

    ``required`` names the fields a replaced drawing carries. Those the mapping covers must resolve, else the preview
    is refused; those it does not cover are returned as ``unmapped`` for the preview report, never guessed."""
    mapping = load() if mapping is None else mapping
    out, provenance = dict(params), {k: "generated" for k in params}
    for name, field in sorted(mapping.items()):
        found = [(path, value) for path in field["sources"] for value, ok in [lookup(config, path)] if ok]
        found = [(p, v) for p, v in found if v is not None]
        if not found:
            continue
        for path, value in found:
            if not typed(value, field["type"]):
                raise ParameterError(f"{name}: {path} is {type(value).__name__}, expected {field['type']}")
        if len({repr(v) for _, v in found}) > 1:
            raise ParameterError(f"{name}: aliases disagree: " + ", ".join(f"{p}={v!r}" for p, v in found))
        path, value = found[0]
        if name in out:
            if out[name] != value:
                raise ParameterError(f"{name}: computed {out[name]!r} but {path} is {value!r}")
            continue
        out[name] = value
        provenance[name] = f"config:{path}"
    missing = sorted((set(required) & mapping.keys()) - out.keys())
    if missing:
        raise ParameterError("unresolved required preview fields: " + ", ".join(missing))
    return out, provenance, sorted(set(required) - mapping.keys() - out.keys())
