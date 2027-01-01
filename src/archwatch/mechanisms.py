"""Shared mechanism registry (config/mechanisms.yaml): one name, its aliases and its capabilities per mechanism.

Discovery, the verifier and onboarding read mechanism names from here; tests/test_mechanisms_6d2.py checks the
memory, diagram and importer capabilities against the code that implements them. A null capability is missing.
"""

from __future__ import annotations

import functools
import re
from pathlib import Path

import yaml

REGISTRY = Path(__file__).resolve().parents[2] / "config" / "mechanisms.yaml"
TOP_FIELDS = (
    "version",
    "model_type_aliases",
    "text_variants",
    "serialized_defaults",
    "layer_kinds",
    "features",
    "operations",
    "tensor_evidence",
    "compositions",
)
COMPOSITION_FIELDS = ("compiler", "layer_kind", "published", "rope_keys", "mixer", "ffn", "globals", "config",
                      "implementation", "anchors", "cache", "properties", "facts")  # fmt: skip
IMPLEMENTATION_ROLES = ("causal_lm", "model", "decoder_layer", "attention", "mlp")
PROPERTIES = ("dimensions", "activation", "normalization", "norm_placement", "residual", "rope", "attention_layout",
              "cache", "embedding_tying", "biases", "qk_norm")  # fmt: skip
LAYER_FIELDS = (
    "role",
    "aliases",
    "weight_kind",
    "concept",
    "config",
    "memory",
    "diagram",
    "candidate_v1",
    "operations",
)
FEATURE_FIELDS = ("concept", "facts", "rope_types")
DEFAULT_FIELDS = ("default", "kind")
DEFAULT_KINDS = ("generation", "training", "architecture")
DIAGRAM = re.compile(r"(graph|hybrid):[a-z0-9_]+|specialised")
NAME = re.compile(r"[a-z0-9_]+")
CAPABILITIES = ("memory", "diagram", "candidate_v1")
REQUIRED_CAPABILITIES = ("memory", "diagram")  # candidate-v1 replays released models; a new checkpoint never needs it
_MISSING = object()


class _StrictLoader(yaml.SafeLoader):
    """safe_load, except that a repeated key at any depth is an error instead of silently replacing the first."""


def _no_duplicates(loader, node, deep=False):
    keys = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in keys:
            raise ValueError(f"mechanisms.yaml: duplicate key {key!r} at line {key_node.start_mark.line + 1}")
        keys.add(key)
    return loader.construct_mapping(node, deep=deep)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_duplicates)


def _fail(message):
    raise ValueError(f"mechanisms.yaml: {message}")


def _mapping(value, where):
    if not isinstance(value, dict) or not value:
        _fail(f"{where} must be a non-empty mapping")
    if bad := sorted(str(k) for k in value if not isinstance(k, str) or not k):
        _fail(f"{where} has non-string keys {bad}")
    return value


def _names(value, where, *, empty=True):
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        _fail(f"{where} must be a list of names")
    if len(set(value)) != len(value):
        _fail(f"{where} repeats a name")
    if not empty and not value:
        _fail(f"{where} must not be empty")
    return value


def _exact(entry, fields, where):
    if not isinstance(entry, dict):
        _fail(f"{where} must be a mapping")
    if missing := [f for f in fields if f not in entry]:
        _fail(f"{where} is missing {missing}")
    if extra := sorted(set(entry) - set(fields)):
        _fail(f"{where} has unexpected fields {extra}")


def _optional_text(value, where):
    if value is not None and (not isinstance(value, str) or not value):
        _fail(f"{where} must be null or a name")


@functools.cache
def registry(path: Path = REGISTRY) -> dict:
    data = yaml.load(Path(path).read_text(), Loader=_StrictLoader)  # noqa: S506 - SafeLoader subclass
    _exact(data, TOP_FIELDS, "the registry")
    if type(data["version"]) is not int or data["version"] != 1:
        _fail("unsupported version")

    aliases = data["model_type_aliases"]
    if not isinstance(aliases, dict) or not all(isinstance(k, str) and isinstance(v, str) and k and v
                                                for k, v in aliases.items()):  # fmt: skip
        _fail("model_type_aliases must map model type names to model type names")
    if same := sorted(k for k, v in aliases.items() if k == v):
        _fail(f"model_type_aliases map a name to itself: {same}")
    if chained := sorted(set(aliases) & set(aliases.values())):
        _fail(f"model_type_aliases must not chain: {chained}")
    variants = _names(data["text_variants"], "text_variants")
    if bad := [v for v in variants if not v.endswith("_text") or v in aliases]:
        _fail(f"text_variants must be canonical names ending in _text: {bad}")

    for key, spec in _mapping(data["serialized_defaults"], "serialized_defaults").items():
        _exact(spec, DEFAULT_FIELDS, f"serialized default {key}")
        if spec["kind"] not in DEFAULT_KINDS:
            _fail(f"serialized default {key} has kind {spec['kind']!r}, expected one of {DEFAULT_KINDS}")
        if spec["default"] is not None and type(spec["default"]) not in (bool, int, float, str):
            _fail(f"serialized default {key} must have a scalar default")

    ops = _mapping(data["operations"], "operations")
    for op, spec in ops.items():
        if not isinstance(spec, dict) or "supported" not in spec:
            _fail(f"operation {op} must define supported")
        if extra := sorted(set(spec) - {"supported", "note"}):
            _fail(f"operation {op} has unexpected fields {extra}")
        if type(spec["supported"]) is not bool:
            _fail(f"operation {op} must set supported to true or false")
        if "note" in spec and (not isinstance(spec["note"], str) or not spec["note"]):
            _fail(f"operation {op} has an empty note")
        if not spec["supported"] and "note" not in spec:
            _fail(f"unsupported operation {op} must say why in a note")

    seen = {}
    for kind, entry in _mapping(data["layer_kinds"], "layer_kinds").items():
        where = f"layer kind {kind}"
        _exact(entry, LAYER_FIELDS, where)
        if not NAME.fullmatch(kind):
            _fail(f"{where} is not a lower-case name")
        if entry["role"] not in ("mixer", "block"):
            _fail(f"{where} has role {entry['role']!r}")
        for field in ("weight_kind",):
            if not isinstance(entry[field], str) or not entry[field]:
                _fail(f"{where} must name its {field}")
        _optional_text(entry["concept"], f"{where} concept")
        _optional_text(entry["memory"], f"{where} memory")
        for field in ("aliases", "config", "diagram", "candidate_v1"):
            _names(entry[field], f"{where} {field}")
        _names(entry["operations"], f"{where} operations", empty=False)
        if bad := [d for d in entry["diagram"] if not DIAGRAM.fullmatch(d)]:
            _fail(f"{where} has malformed diagram capabilities {bad}")
        for name in (kind, *entry["aliases"]):
            if name in seen:  # an alias may never point at two kinds: that would silently merge mechanisms
                _fail(f"{name!r} names both {seen[name]} and {kind}")
            seen[name] = kind
        if unknown := sorted(set(entry["operations"]) - set(ops)):
            _fail(f"{where} uses unregistered operations {unknown}")
        if all(ops[op]["supported"] for op in entry["operations"]):
            # Supported means a new checkpoint can be specified, drawn and accounted for: every capability must exist.
            if missing := [c for c in REQUIRED_CAPABILITIES if not entry[c]]:
                _fail(f"{where} has only supported operations but no {missing} capability")
    if unused := sorted(set(ops) - {op for e in data["layer_kinds"].values() for op in e["operations"]}):
        _fail(f"operations {unused} belong to no layer kind")

    for token, spec in _mapping(data["features"], "features").items():
        where = f"feature {token}"
        if not isinstance(spec, dict) or "concept" not in spec:
            _fail(f"{where} must define concept")
        if extra := sorted(set(spec) - set(FEATURE_FIELDS)):
            _fail(f"{where} has unexpected fields {extra}")
        _optional_text(spec["concept"], f"{where} concept")
        for field in ("facts", "rope_types"):
            if field in spec:
                _names(spec[field], f"{where} {field}", empty=False)
        if spec["concept"] is None and not (spec.get("facts") or spec.get("rope_types")):
            _fail(f"{where} has neither a concept nor evidence that signals it")
    _tensor_rules(data["tensor_evidence"], data["layer_kinds"])
    _compositions(data["compositions"], data["layer_kinds"])
    return data


def _compositions(compositions, kinds):
    from .claims import _expression  # noqa: PLC0415 - claims imports this module

    for name, comp in _mapping(compositions, "compositions").items():
        where = f"composition {name}"
        _exact(comp, COMPOSITION_FIELDS, where)
        if comp["compiler"] not in ("gqa",):
            _fail(f"{where} names unknown compiler {comp['compiler']!r}")
        if comp["layer_kind"] not in kinds or kinds[comp["layer_kind"]]["role"] != "mixer":
            _fail(f"{where} layer_kind must be a registered mixer")
        facts = set(_names(comp["facts"], f"{where} facts", empty=False))
        for part in ("mixer", "ffn", "globals"):
            for tensor, shape in _mapping(comp[part], f"{where} {part}").items():
                if not isinstance(shape, list) or not shape:
                    _fail(f"{where} {part} {tensor} needs a shape")
                for dim in shape:
                    try:
                        _, used = _expression(dim)
                    except (ValueError, SyntaxError, TypeError) as error:
                        _fail(f"{where} {part} {tensor}: {error}")
                    if unknown := sorted(used - facts):
                        _fail(f"{where} {part} {tensor} uses facts not listed in facts: {unknown}")
        _mapping(comp["published"], f"{where} published")
        _names(comp["rope_keys"], f"{where} rope_keys", empty=False)
        config = comp["config"]
        _exact(config, ("harmless", "values"), f"{where} config")
        harmless = set(_names(config["harmless"], f"{where} config harmless"))
        if overlap := sorted(harmless & set(config["values"])):
            _fail(f"{where} config lists {overlap} as both harmless and value-constrained")
        for key, allowed in _mapping(config["values"], f"{where} config values").items():
            if allowed != "any_when_sliding_window_off" and not isinstance(allowed, list):
                _fail(f"{where} config value {key} must list its allowed values")
        impl = comp["implementation"]
        _exact(impl, IMPLEMENTATION_ROLES, f"{where} implementation")
        for role, rule in impl.items():
            rwhere = f"{where} implementation {role}"
            if not isinstance(rule, dict) or set(rule) - {"builds", "forward", "residual_adds"} or "builds" not in rule:
                _fail(f"{rwhere} must define builds, forward and optionally residual_adds")
            for attr, kind in _mapping(rule["builds"], f"{rwhere} builds").items():
                if not isinstance(kind, str) or not kind:
                    _fail(f"{rwhere} builds {attr} must name a constructor")
                if kind.startswith("role:") and kind[5:] not in IMPLEMENTATION_ROLES:
                    _fail(f"{rwhere} builds {attr} names unknown role {kind[5:]}")
            _names(rule.get("forward", []), f"{rwhere} forward", empty=False)
            if "residual_adds" in rule and (type(rule["residual_adds"]) is not int or rule["residual_adds"] < 0):
                _fail(f"{rwhere} residual_adds must be a non-negative integer")
        _exact(comp["cache"], ("representation", "call", "after"), f"{where} cache")
        if comp["cache"]["representation"] not in ("kv",):
            _fail(f"{where} cache representation must be kv")
        bad_props = sorted(set(_names(comp["properties"], f"{where} properties", empty=False)) - set(PROPERTIES))
        if bad_props:
            _fail(f"{where} names unknown properties {bad_props}")
        role_calls = [*comp["anchors"].values(), comp["cache"]["call"], comp["cache"]["after"]]
        for ref in role_calls:
            role, _, call = str(ref).partition(".")
            if role not in impl or call not in impl[role].get("forward", []):
                _fail(f"{where} anchor or cache call {ref!r} is not in the forward order of role {role!r}")
        for anchor, call in _mapping(comp["anchors"], f"{where} anchors").items():
            if (
                not isinstance(call, str)
                or not re.fullmatch(r"[A-Za-z_]\w*\.[A-Za-z_][\w.]*", call)
                or "." not in anchor
            ):
                _fail(f"{where} anchor {anchor} must name role.call")


def _tensor_rules(rules, kinds):
    from .claims import _expression  # noqa: PLC0415 - claims imports this module

    if not isinstance(rules, list) or not rules:
        _fail("tensor_evidence must be a non-empty list")
    ids = set()
    for rule in rules:
        if not isinstance(rule, dict) or not isinstance(rule.get("id"), str):
            _fail("every tensor_evidence rule needs an id")
        where = f"tensor rule {rule['id']}"
        if rule["id"] in ids:
            _fail(f"{where} is defined twice")
        ids.add(rule["id"])
        if ("measure" in rule) == ("equals" in rule):
            _fail(f"{where} must define exactly one of measure and equals")
        fields = ("id", "measure" if "measure" in rule else "equals", "tensor", "dim", "kinds")
        _exact({k: v for k, v in rule.items() if k != "required"}, fields, where)
        if "required" in rule and type(rule["required"]) is not bool:
            _fail(f"{where} required must be true or false")
        if rule.get("required") and not rule["kinds"]:
            _fail(f"{where} is required but names no layer kinds to require it in")
        if type(rule["dim"]) is not int:
            _fail(f"{where} dim must be an integer")
        try:
            re.compile(rule["tensor"])
        except (re.error, TypeError) as error:
            _fail(f"{where} tensor is not a regular expression: {error}")
        if unknown := sorted(set(_names(rule["kinds"], f"{where} kinds")) - set(kinds)):
            _fail(f"{where} names unregistered layer kinds {unknown}")
        if "measure" in rule and (not isinstance(rule["measure"], str) or not NAME.fullmatch(rule["measure"])):
            _fail(f"{where} measure must be a fact name")
        if "equals" in rule:
            try:
                _expression(rule["equals"]) if isinstance(rule["equals"], str) else _fail(f"{where} equals")
            except (ValueError, SyntaxError) as error:
                _fail(f"{where}: {error}")


def layer_kinds() -> dict:
    return registry()["layer_kinds"]


def canonical(name: str | None) -> str | None:
    """The registered layer kind for a name or alias; None when the name is not registered."""
    if name in layer_kinds():
        return name
    return next((k for k, e in layer_kinds().items() if name in e["aliases"]), None)


def model_type(name: str | None) -> str | None:
    """The model type the repository's rules use for a reported model type (renamed families keep their rules)."""
    return registry().get("model_type_aliases", {}).get(name, name)


def hold_types(name: str | None) -> list[str]:
    """Model types whose publication holds apply to a reported model type, most specific first."""
    canonical = model_type(name)
    out = [name, canonical]
    if canonical in registry()["text_variants"]:
        out.append(canonical.removesuffix("_text"))
    return list(dict.fromkeys(out))


def mixer_kinds() -> set[str]:
    return {k for k, e in layer_kinds().items() if e["role"] == "mixer"}


def block_kinds() -> set[str]:
    return {k for k, e in layer_kinds().items() if e["role"] == "block"}


def weight_kinds() -> dict[str, str]:
    return {k: e["weight_kind"] for k, e in layer_kinds().items()}


def token_concepts() -> dict[str, str]:
    out = {f"mixer:{k}": e["concept"] for k, e in layer_kinds().items() if e["concept"] and e["role"] == "mixer"}
    out.update({t: f["concept"] for t, f in registry()["features"].items() if f.get("concept")})
    return out


def serialized_defaults() -> dict[str, dict]:
    """Keys every transformers PretrainedConfig writes, with the value it writes when nothing was configured."""
    return registry()["serialized_defaults"]


def _same_value(value, default) -> bool:
    if isinstance(default, bool) or isinstance(value, bool) or default is None or value is None:
        return type(value) is type(default) and value == default  # False is not 0, None is not 0
    if isinstance(default, (int, float)) and isinstance(value, (int, float)):
        return value == default
    return type(value) is type(default) and value == default


def is_serialized_default(key: str, value, parent_path: tuple) -> bool:
    """True only for a registered key, directly inside a config object, holding exactly its serialized default."""
    spec = serialized_defaults().get(key)
    if spec is None:
        return False
    if parent_path and not parent_path[-1].endswith("_config"):
        return False
    return _same_value(value, spec["default"])


def strip_serialized_defaults(config: dict) -> dict:
    """The config without serialized defaults; every non-default value and every nested non-config key is kept."""

    def walk(value, path, in_config):
        if isinstance(value, dict):
            out = {}
            for k, v in value.items():
                if in_config and is_serialized_default(k, v, path):
                    continue
                child = in_config and isinstance(k, str) and k.endswith("_config") and isinstance(v, dict)
                out[k] = walk(v, (*path, k), child)
            return out
        if isinstance(value, list):
            return [walk(v, path, False) for v in value]
        return value

    return walk(config, (), True)


def _lookup(config, key: str):
    value = config
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return _MISSING
        value = value[part]
    return value


def classify_config_key(key: str, structural_noise, config: dict | None = None) -> str:
    """'default' for a serialized default at its default value, 'noise' for non-architectural keys, else
    'structural'. Without the config the value is unknown, so nothing is called a default."""
    *parents, name = key.split(".")
    value = _lookup(config, key) if isinstance(config, dict) else _MISSING
    in_config = all(p.endswith("_config") for p in parents)
    if value is not _MISSING and in_config and is_serialized_default(name, value, tuple(parents)):
        return "default"
    return "noise" if structural_noise(key) else "structural"


def feature_present(token: str, values: dict) -> bool:
    """Whether extractor facts signal a feature with registered evidence (vision tower, YaRN)."""
    spec = registry()["features"][token]
    if any(values.get(f) is not None for f in spec.get("facts", [])):
        return True
    wanted = set(spec.get("rope_types", []))
    return bool(wanted) and bool(rope_types(values.get("rope")) & wanted)


def rope_types(rope) -> set[str]:
    """Every rope type named anywhere in the rope parameters, including the legacy rope_scaling `type` key."""
    found = set()
    if isinstance(rope, dict):
        for key in ("rope_type", "type"):
            if isinstance(rope.get(key), str):
                found.add(rope[key])
        for value in rope.values():
            found |= rope_types(value)
    return found


def capabilities(kind: str) -> dict:
    """Registered capabilities of one layer kind and the operations each missing capability leaves unbuilt."""
    entry = layer_kinds()[kind]
    missing = [c for c in REQUIRED_CAPABILITIES if not entry[c]]
    return {
        "kind": kind,
        "operations": entry["operations"],
        "memory": entry["memory"],
        "diagram": entry["diagram"],
        "candidate_v1": entry["candidate_v1"],
        "missing": missing,
    }


EVIDENCE_ORDER = ("conflicting", "incomplete", "unchecked", "verified")  # worst first


def field_evidence(field: str, facts: dict, checks: dict) -> str:
    """verified (two agreeing sources), unchecked (one source), conflicting (sources disagree) or missing."""
    status = checks.get(field)
    if status == "conflict":
        return "conflicting"
    if facts.get(field) is None:
        return "missing"
    return "verified" if status == "verified" else "unchecked"


def assess(kinds, facts: dict | None = None, checks: dict | None = None) -> dict:
    """Map reported layer kinds to the registry. Two separate answers per kind:

    capability  supported when every operation has a reviewed composer, else unsupported
    evidence    verified, unchecked (single source), incomplete (a required fact is missing) or conflicting

    `checks` maps a fact to its verifier status; a fact without a check is a single-source claim. Knowing how to
    represent a mechanism never implies that this checkpoint was shown to implement it.
    """
    facts, checks = facts or {}, checks or {}
    report, unknown = {}, []
    ops = registry()["operations"]
    for name in sorted(set(kinds)):
        kind = canonical(name)
        if kind is None:
            unknown.append(name)
            continue
        cap = capabilities(kind)
        fields = {f: field_evidence(f, facts, checks) for f in layer_kinds()[kind]["config"]}
        cap["capability"] = "supported" if all(ops[op]["supported"] for op in cap["operations"]) else "unsupported"
        # A qualified drawing label identifies its base mixer, but its extra paths
        # are valid only inside the fingerprinted graph. Never compose them as ordinary attention.
        if name != kind and ("__" in name or "+" in name):
            cap["missing"] = [*cap["missing"], "reviewed_graph"]
            cap["capability"] = "unsupported"
        cap["config_evidence"] = fields
        cap["config_missing"] = [f for f, e in fields.items() if e == "missing"]
        cap["config_conflicting"] = [f for f, e in fields.items() if e == "conflicting"]
        cap["config_unchecked"] = [f for f, e in fields.items() if e == "unchecked"]
        cap["evidence"] = (
            "conflicting" if cap["config_conflicting"]
            else "incomplete" if cap["config_missing"]
            else "unchecked" if cap["config_unchecked"]
            else "verified"
        )  # fmt: skip
        report[name] = cap
    missing = sorted({op for c in report.values() for op in c["operations"] if not ops[op]["supported"]})
    worst = min((EVIDENCE_ORDER.index(c["evidence"]) for c in report.values()), default=None)
    return {
        "layer_kinds": report,
        "unregistered": unknown,
        "capability": "unsupported"
        if unknown or missing or any(c["capability"] == "unsupported" for c in report.values())
        else ("supported" if report else "unknown"),
        "evidence": EVIDENCE_ORDER[worst] if worst is not None else "incomplete",
        "missing_capabilities": {n: c["missing"] for n, c in report.items() if c["missing"]},
        "missing_operations": {op: ops[op].get("note", "") for op in missing},
    }
