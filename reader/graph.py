"""Compile declarative architecture graphs (graph spec v1, docs/reader-graph-spec.md) into Reader drawings.

A model entry in a version-2 catalog may carry `graph:`. It names reusable mechanisms from the shared library
(catalog/mechanisms.yaml), the layers each one covers, the record fields they bind to, the block_shapes entry
that holds their tensors, the cache representations a runtime may use, and the evidence behind them. The
compiler resolves every dimension from verified fields, checks every derived tensor shape against the record,
validates the operation graphs and emits plain data for the shared renderer (diagram/graph.js). Expressions are
data: parameter names, integer literals and [op, a, b] with op in add, sub, mul, div. Nothing is evaluated as code.
"""

from __future__ import annotations

import copy
import math
import re
from math import prod
from pathlib import Path

import yaml

LIBRARY = Path(__file__).resolve().parent / "catalog" / "mechanisms.yaml"
GRAPH_SPEC_VERSION = 1
BYTES_PER_CACHE_VALUE = 2  # the Reader's cache estimates are 16-bit
OPS = {"add", "sub", "mul", "div"}
CHECKS = {"eq", "gt", "ge"}
NODE_KEYS = {
    "id",
    "label",
    "sub",
    "text",
    "tags",
    "icon",
    "at",
    "from",
    "requires",
    "output",
    "loop",
    "optional",
    "example",
    "evidence",
    "qualified",
    "op",
    "shape",
    "tensor",
    "attrs",
    "expand",
}
EDGE_KEYS = {"node", "input", "label", "route", "optional"}
SECTION_KEYS = {"mechanism", "variant", "features", "layers", "tensors", "bind"}
GRAPH_KEYS = {"layer", "input", "attention", "ffn", "output", "embedding", "head", "cache", "evidence"}
KINDS = {"attention", "ffn", "output", "embedding", "head", "input", "vision_layer"}
# Symbolic axes in node shapes; every other dimension resolves to a number.
SYMBOLIC_AXES = {"batch", "seq", "patches", "image_tokens"}
# Variant and feature patches: data edits applied in order to a copy of the base mechanism.
PATCH_KEYS = {
    "note",
    "requires",
    "params",
    "drop_params",
    "derived",
    "checks",
    "tensors",
    "drop_tensors",
    "caches",
    "lanes",
    "nodes",
}
NODE_PATCH_KEYS = {"remove", "add", "patch", "append"}
# Named mathematical functions an expression may call: [name, a, b]. Pure, documented, no other code runs.
FUNCTIONS = {
    # YaRN softmax-scale multiplier mscale² with mscale = 0.1 · m · ln(factor) + 1 (DeepSeek/YaRN convention)
    # Exact; text templates round for display only.
    "yarn_mscale_sq": lambda factor, m: (0.1 * m * math.log(factor) + 1.0) ** 2 if factor > 1 else 1.0,
}
EVIDENCE_KEYS = {"url", "kind", "title", "lines", "notes", "summary"}
EVIDENCE_KINDS = {"config", "safetensors-headers", "implementation", "model-card", "report", "serving-runtime"}
NAME = re.compile(r"[a-z_][a-z0-9_]*")
TEMPLATE = re.compile(r"\{([^{}|]+)(\|raw)?\}")
PINNED = re.compile(r"/(blob|tree|resolve)/[0-9a-f]{40}(/|$)|arxiv\.org/abs/\d{4}\.\d{4,5}(v\d+)?$")  # fmt: skip


class GraphError(ValueError):
    pass


def fail(where, message):
    raise GraphError(f"{where}: {message}")


# ---------------------------------------------------------------------------------------------------------------
# Library


class _StrictLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = [self.construct_object(k, deep=deep) for k, _ in node.value]
        if len(keys) != len(set(keys)):
            raise GraphError(f"library: duplicate key near line {node.start_mark.line + 1}")
        return super().construct_mapping(node, deep=deep)


def load_library(path=LIBRARY):
    lib = yaml.load(Path(path).read_text(), Loader=_StrictLoader)
    if not isinstance(lib, dict) or lib.get("version") != GRAPH_SPEC_VERSION:
        fail("library", f"expected mechanism library version {GRAPH_SPEC_VERSION}")
    for key in ("examples", "icons", "markers", "layers", "mechanisms"):
        if key not in lib:
            fail("library", f"missing {key}")
    for name, mech in lib["mechanisms"].items():
        check_mechanism(lib, name, mech)
    return lib


def resolve(lib, name, variant, features=(), where=None):
    """The mechanism as one variant plus features describe it: a patched copy, statically checked."""
    where = where or f"mechanism {name}"
    base = lib["mechanisms"].get(name)
    if base is None:
        fail(where, f"unknown mechanism {name!r}")
    if variant not in base.get("variants", {}):
        fail(where, f"unsupported variant {variant!r} of {name} (supported: {sorted(base.get('variants', {}))})")
    mech = copy.deepcopy({k: v for k, v in base.items() if k not in ("variants", "features")})
    mech.setdefault("requires", [])
    patches = [("variant " + variant, base["variants"][variant])]
    for f in features or ():
        if f not in base.get("features", {}):
            fail(where, f"unsupported feature {f!r} of {name} (supported: {sorted(base.get('features', {}))})")
        patches.append(("feature " + f, base["features"][f]))
    for label, patch in patches:
        apply_patch(mech, patch or {}, f"{where} {label}")
    check_mechanism(lib, name, mech, resolved=True)
    return mech


def apply_patch(mech, patch, where):
    if unknown := set(patch) - PATCH_KEYS:
        fail(where, f"unknown patch keys {sorted(unknown)}")
    mech["requires"] = mech.get("requires", []) + list(patch.get("requires", []))
    mech["checks"] = mech.get("checks", []) + list(patch.get("checks", []))
    params = mech.setdefault("params", {})
    for p_ in patch.get("drop_params", []):
        params.pop(p_, None)
    params.update(patch.get("params", {}))
    mech["derived"] = {**mech.get("derived", {}), **patch.get("derived", {})}
    tensors = mech.setdefault("tensors", {})
    for t in patch.get("drop_tensors", []):
        if t not in tensors:
            fail(where, f"drops unknown tensor {t}")
        tensors.pop(t)
    tensors.update(patch.get("tensors", {}))
    mech["caches"] = {**mech.get("caches", {}), **patch.get("caches", {})}
    if "lanes" in patch:
        mech["lanes"] = patch["lanes"]
    edits = patch.get("nodes") or {}
    if unknown := set(edits) - NODE_PATCH_KEYS:
        fail(where, f"unknown node edits {sorted(unknown)}")
    nodes = mech.setdefault("nodes", [])
    ids = {n["id"] for n in nodes}
    for i in edits.get("remove", []):
        if i not in ids:
            fail(where, f"removes unknown node {i}")
    nodes[:] = [n for n in nodes if n["id"] not in edits.get("remove", [])]
    nodes.extend(copy.deepcopy(edits.get("add", [])))
    by_id = {n["id"]: n for n in nodes}
    for i, fields in (edits.get("patch") or {}).items():
        if i not in by_id:
            fail(where, f"patches unknown node {i}")
        by_id[i].update(copy.deepcopy(fields))
    for i, fields in (edits.get("append") or {}).items():
        if i not in by_id:
            fail(where, f"appends to unknown node {i}")
        for k, v in fields.items():
            by_id[i][k] = (str(by_id[i].get(k, "")) + " " + v).strip()


def check_mechanism(lib, name, mech, resolved=False):
    """Static checks that hold for every model: graph shape, references, examples and icons."""
    where = f"mechanism {name}"
    if not NAME.fullmatch(name):
        fail(where, "invalid identifier")
    if mech.get("kind") not in KINDS:
        fail(where, f"unknown kind {mech.get('kind')!r}")
    if not resolved:
        if not mech.get("variants"):
            fail(where, "declares no supported variants")
        # every supported combination must be a valid graph on its own
        for v in mech["variants"]:
            resolve({**lib, "mechanisms": {name: mech}}, name, v, (), f"{where} variant {v}")
            for f in mech.get("features", {}):
                resolve({**lib, "mechanisms": {name: mech}}, name, v, (f,), f"{where} variant {v} + feature {f}")
        return
    nodes = mech.get("nodes") or []
    ids = [n.get("id") for n in nodes]
    if len(set(ids)) != len(ids):
        fail(where, f"duplicate node identifiers {sorted({i for i in ids if ids.count(i) > 1})}")
    for node in nodes:
        if unknown := set(node) - NODE_KEYS:
            fail(where, f"node {node.get('id')}: unknown keys {sorted(unknown)}")
        if not NAME.fullmatch(str(node.get("id"))):
            fail(where, f"invalid node identifier {node.get('id')!r}")
        if node.get("icon") not in lib["icons"]:
            fail(where, f"node {node['id']}: unknown icon {node.get('icon')!r}")
        if (ev := node.get("evidence")) is not None and ev not in mech.get("evidence", []):
            fail(where, f"node {node['id']}: evidence {ev!r} is not declared by the mechanism")
        if ex := node.get("example"):
            if ex.get("id") not in lib["examples"]:
                fail(where, f"node {node['id']}: unknown example {ex.get('id')!r}")
            if set(ex.get("args", {})) != set(lib["examples"][ex["id"]]):
                fail(where, f"node {node['id']}: example {ex['id']} needs arguments {lib['examples'][ex['id']]}")
    if mech["kind"] in {"embedding", "head"}:
        return
    check_flow(where, nodes)


def check_flow(where, nodes):
    """Directed operation graph: valid endpoints, required inputs, no cycles, every operation connected."""
    by_id = {n["id"]: n for n in nodes}
    cells = {}
    for n in nodes:
        at = n.get("at")
        if not (isinstance(at, list) and len(at) == 2 and all(type(v) is int and v >= 0 for v in at)):
            fail(where, f"node {n['id']}: needs a grid position [lane, column]")
        if tuple(at) in cells:
            fail(where, f"nodes {cells[tuple(at)]} and {n['id']} share a grid cell")
        cells[tuple(at)] = n["id"]
        inputs = n.get("from") or []
        if not inputs:
            fail(where, f"node {n['id']}: missing required inputs")
        if len(inputs) < n.get("requires", 1):
            fail(where, f"node {n['id']}: needs {n['requires']} inputs, has {len(inputs)}")
        for e in inputs:
            if unknown := set(e) - EDGE_KEYS:
                fail(where, f"edge into {n['id']}: unknown keys {sorted(unknown)}")
            if ("node" in e) == bool(e.get("input")):
                fail(where, f"edge into {n['id']}: name exactly one of node or input")
            if "node" in e and e["node"] not in by_id:
                fail(where, f"edge into {n['id']}: invalid connection endpoint {e['node']!r}")
            route = e.get("route")
            if (
                route is not None
                and route not in ("down", "up")
                and not (
                    isinstance(route, dict) and set(route) == {"track"} and isinstance(route["track"], (int, float))
                )
            ):
                fail(where, f"edge into {n['id']}: unsupported route {route!r}")
            if route in ("down", "up"):
                src = by_id.get(e.get("node"), {}).get("at", [None, None])
                if src[1] != n["at"][1] or (route == "down") != (n["at"][0] > src[0]):
                    fail(where, f"edge {e.get('node')}→{n['id']}: {route} needs the same column, {route}ward")
    # Cycles: decoding loops are explicit (`loop` on a node), never edges.
    state = {}

    def visit(i, trail):
        if state.get(i) == 1:
            fail(where, f"unintended cycle through {' → '.join(trail + [i])}")
        if state.get(i) == 2:
            return
        state[i] = 1
        for e in by_id[i].get("from", []):
            if "node" in e:
                visit(e["node"], trail + [i])
        state[i] = 2

    for i in by_id:
        visit(i, [])
    sinks = [n["id"] for n in nodes if n.get("output") or n.get("loop")]
    if not sinks:
        fail(where, "no output")
    forward = {i: [n["id"] for n in nodes if any(e.get("node") == i for e in n.get("from", []))] for i in by_id}
    reach = set()
    stack = [n["id"] for n in nodes if any(e.get("input") for e in n["from"])]
    while stack:
        i = stack.pop()
        if i not in reach:
            reach.add(i)
            stack.extend(forward[i])
    if missing := set(by_id) - reach:
        fail(where, f"disconnected operations {sorted(missing)} (not reachable from the input)")
    useful, stack = set(), list(sinks)
    while stack:
        i = stack.pop()
        if i not in useful:
            useful.add(i)
            stack.extend(e["node"] for e in by_id[i]["from"] if "node" in e)
    if dead := set(by_id) - useful:
        fail(where, f"disconnected operations {sorted(dead)} (no path to an output)")


# ---------------------------------------------------------------------------------------------------------------
# Values


def field(p, path, where):
    value = p
    for part in str(path).split("."):
        if not isinstance(value, dict) or part not in value:
            fail(where, f"unresolved dimension reference {path!r}")
        value = value[part]
    return value


def evaluate(expr, env, where):
    if type(expr) in (int, bool):
        return expr
    if isinstance(expr, str):
        if expr not in env:
            fail(where, f"unresolved reference {expr!r}")
        return env[expr]
    if isinstance(expr, list) and len(expr) == 3 and expr[0] in FUNCTIONS:
        a, b = (evaluate(x, env, where) for x in expr[1:])
        if not all(type(v) in (int, float) for v in (a, b)):
            fail(where, f"{expr[0]} needs numbers, got {a!r} and {b!r}")
        return FUNCTIONS[expr[0]](a, b)
    if isinstance(expr, list) and len(expr) == 3 and expr[0] in OPS:
        a, b = (evaluate(x, env, where) for x in expr[1:])
        if not all(type(v) is int for v in (a, b)):
            fail(where, f"{expr[0]} needs integers, got {a!r} and {b!r}")
        if expr[0] == "div":
            if b == 0 or a % b:
                fail(where, f"{a} is not divisible by {b}")
            return a // b
        return {"add": a + b, "sub": a - b, "mul": a * b}[expr[0]]
    fail(where, f"invalid expression {expr!r}")


def holds(check, env, where):
    if not (isinstance(check, list) and len(check) == 3 and check[0] in CHECKS):
        fail(where, f"invalid check {check!r}")
    op, a, b = check
    left = evaluate(a, env, where)
    right = b if isinstance(b, str) and b not in env else evaluate(b, env, where)
    ok = (
        {"eq": left == right, "gt": left > right, "ge": left >= right}[op]
        if type(left) is type(right)
        or {
            type(left),
            type(right),
        }
        <= {int, float}
        else False
    )
    if not ok:
        fail(where, f"{a} = {left!r} fails {op} {right!r}")


def fmt(value):
    if type(value) is bool:
        return str(value).lower()
    if type(value) is int:
        return f"{value:,}"
    if type(value) is float:
        return f"{int(value):,}" if value.is_integer() else f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def render(text, env, where):
    def sub(match):
        name, raw = match.group(1), match.group(2)
        if name not in env:
            fail(where, f"template references unknown value {name!r}")
        return str(env[name]) if raw else fmt(env[name])

    return TEMPLATE.sub(sub, str(text))


def environment(mech, binding, p, where):
    params = dict(mech.get("params", {}))
    for local, path in (binding or {}).items():
        if local not in params:
            fail(where, f"bind names unknown parameter {local!r}")
        params[local] = path
    env = {local: field(p, path, where) for local, path in params.items()}
    for name, expr in mech.get("derived", {}).items():
        env[name] = evaluate(expr, env, where)
    return env


# ---------------------------------------------------------------------------------------------------------------
# Model graphs


def layer_ranges(sections, n, where):
    """Each slot's sections cover layers 1..n exactly once, in order."""
    covered = []
    for s in sections:
        r = s.get("layers")
        if not (isinstance(r, list) and len(r) == 2 and all(type(v) is int for v in r) and 1 <= r[0] <= r[1] <= n):
            fail(where, f"invalid layer range {r!r}")
        covered.extend(range(r[0], r[1] + 1))
    if covered != list(range(1, n + 1)):
        fail(where, f"layer schedule must cover layers 1–{n} once, in order")


def compile_graph(graph, p, *, concepts, library=None, model_id="model"):
    """Return (compiled graph, derived Reader fields). Raises GraphError on any unresolved or inconsistent value."""
    lib = library or load_library()
    where = f"{model_id} graph"
    if not isinstance(graph, dict) or (unknown := set(graph) - GRAPH_KEYS):
        fail(where, f"unknown keys {sorted(unknown) if isinstance(graph, dict) else graph}")
    evidence = graph.get("evidence") or {}
    for key, ev in evidence.items():
        if unknown := set(ev) - EVIDENCE_KEYS:
            fail(where, f"evidence {key}: unknown keys {sorted(unknown)}")
        if ev.get("kind") == "synthetic":
            # Synthetic test fixtures only: never real evidence, never an approved model.
            if not model_id.startswith("synthetic/"):
                fail(where, f"evidence {key}: synthetic evidence is reserved for synthetic/ test fixtures")
            continue
        if ev.get("kind") not in EVIDENCE_KINDS:
            fail(where, f"evidence {key}: unknown kind {ev.get('kind')!r}")
        if not str(ev.get("url", "")).startswith("https://") or not PINNED.search(ev["url"].split("#")[0]):
            fail(where, f"evidence {key}: needs a pinned https URL, got {ev.get('url')!r}")
    template = lib["layers"].get(graph.get("layer"))
    if template is None:
        fail(where, f"unknown layer template {graph.get('layer')!r}")
    if p.get("sandwich_norm"):
        fail(where, "pre_norm_residual does not describe sandwich normalization")
    n = p["num_layers"]
    t_env = {k: field(p, v, where) for k, v in template["params"].items()}
    layer_tensors = {k: [evaluate(d, t_env, where) for d in v] for k, v in template["tensors"].items()}
    sections, layers, used = {}, [[None, None] for _ in range(n)], {}
    envs, tensor_params = {}, {}

    def section(slot, index, spec, sub_key=None):
        sw = f"{where} {slot}[{index}]" if index is not None else f"{where} {slot}"
        if not isinstance(spec, dict) or (unknown := set(spec) - SECTION_KEYS):
            fail(sw, f"unknown keys {sorted(unknown) if isinstance(spec, dict) else spec}")
        name = spec.get("mechanism")
        if name not in lib["mechanisms"]:
            fail(sw, f"unknown mechanism {name!r}")
        mech = resolve(lib, name, spec.get("variant"), spec.get("features") or (), sw)
        if mech["kind"] != slot:
            fail(sw, f"{name} is a {mech['kind']} mechanism, not {slot}")
        env = environment(mech, spec.get("bind"), p, sw)
        for check in mech.get("requires", []) + mech.get("checks", []):
            holds(check, env, sw)
        expected = {k: [evaluate(d, env, sw) for d in v] for k, v in mech.get("tensors", {}).items()}
        if "tensors" in spec:
            block = p.get("block_shapes", {})
            for part in str(spec["tensors"]).split("."):
                block = block[int(part)] if isinstance(block, list) and part.isdigit() else (block or {}).get(part)
                if block is None:
                    fail(sw, f"unresolved tensor block {spec['tensors']!r}")
            if "stem" in block:  # vision tower: stem, one representative layer, projector
                if block.get("layers") != env.get("v_layers"):
                    fail(sw, f"vision block has {block.get('layers')} layers, {name} expects {env.get('v_layers')}")
                actual = {
                    **{"stem." + k: v for k, v in block["stem"].items()},
                    **{"layer." + k: v for k, v in block["tensors"].items()},
                    **{"projector." + k: v for k, v in block["projector"].items()},
                }
            else:
                actual = block["tensors"]
            if slot == "ffn":
                start, end = spec["layers"]
                if block.get("layer_ranges") != [[start - 1, end - 1]]:
                    fail(sw, f"tensor block covers layers {block.get('layer_ranges')}, section covers {start}–{end}")
            for key, shape in expected.items():
                if key not in actual:
                    fail(sw, f"missing tensor {key}")
                if list(actual[key]) != shape:
                    fail(sw, f"incompatible tensor dimensions: {key} is {actual[key]}, {name} expects {shape}")
            # An expansion describes one part of its parent's tensors; the parent accounts for the rest.
            if sub_key is None and (extra := set(actual) - set(expected) - set(layer_tensors)):
                fail(sw, f"tensors not described by {name}: {sorted(extra)}")
            for key in set(actual) & set(layer_tensors):
                if list(actual[key]) != layer_tensors[key]:
                    fail(sw, f"incompatible tensor dimensions: {key} is {actual[key]}, expects {layer_tensors[key]}")
        elif expected:
            fail(sw, f"{name} needs a tensors block")
        size = sum(prod(s) for s in expected.values()) + (env[mech["extra_params"]] if "extra_params" in mech else 0)
        key = sub_key or (f"{slot}:{index}" if index is not None else slot)
        evid = mech.get("evidence", [])
        if missing := [e for e in evid if e not in evidence]:
            fail(sw, f"missing required evidence {missing}")
        sections[key] = build_section(lib, name, mech, spec.get("variant"), env, evidence, concepts, sw)
        sections[key]["features"] = list(spec.get("features") or [])
        sections[key]["kind"] = mech["kind"]
        # Resolved values and tensors, for the semantic validator (reader/semantics.py).
        sections[key]["values"] = {k: v for k, v in env.items() if isinstance(v, (bool, int, float, str))}
        sections[key]["tensors"] = {k: list(v) for k, v in actual.items()} if "tensors" in spec else {}
        for node in sections[key]["nodes"]:
            if node.get("expand"):  # a reusable sub-mechanism drawn inside the part when it is expanded
                inner = lib["mechanisms"].get(node["expand"])
                if inner is None:
                    fail(sw, f"node {node['id']}: unknown expansion {node['expand']!r}")
                sub = {"mechanism": node["expand"], "variant": next(iter(inner.get("variants") or {None: 0}))}
                if "tensors" in spec:
                    sub["tensors"] = spec["tensors"]
                if "bind" in spec:
                    sub["bind"] = spec["bind"]
                node["expand"], _ = section(inner["kind"], None, sub, sub_key=f"{key}/{node['id']}")
        envs[key], tensor_params[key], used[key] = env, size, name
        return key, mech

    for slot in ("attention", "ffn"):
        specs = graph.get(slot)
        if not isinstance(specs, list) or not specs:
            fail(where, f"{slot} needs at least one section")
        layer_ranges(specs, n, f"{where} {slot}")
        for index, spec in enumerate(specs):
            key, mech = section(slot, index, spec)
            start, end = spec["layers"]
            for i in range(start - 1, end):
                if slot == "attention" and p["layer_types"][i] != mech.get("layer_type"):
                    fail(
                        where, f"layer {i + 1} is {p['layer_types'][i]}, {spec['mechanism']} draws {mech['layer_type']}"
                    )
                layers[i][0 if slot == "attention" else 1] = key
            if mech.get("placement") == "after_dense" and start - 1 != envs[key]["dense"]:
                fail(
                    where,
                    f"{spec['mechanism']} must start after the {envs[key]['dense']} dense layer(s), starts at {start}",
                )
    dense = next((i for i, (_, f) in enumerate(layers) if lib["mechanisms"][used[f]].get("marker") == "experts"), n)
    endpoints = {}
    for slot, out in (("embedding", "embed"), ("head", "head")):
        if slot in graph:
            key, _ = section(slot, None, graph[slot])
            endpoints[out] = [[nd["n"], nd["d"], nd["ic"]] for nd in sections.pop(key)["nodes"]]
    input_key = None
    if "input" in graph:
        input_key, _ = section("input", None, graph["input"])
    output = None
    if "output" in graph:
        output, mech = section("output", None, graph["output"])
        if check := mech.get("layer_params_check"):
            last = layers[-1]
            layer = sum(prod(s) for s in layer_tensors.values()) + tensor_params[last[0]] + tensor_params[last[1]]
            want, extra = (envs[output][x] for x in check)
            if want != layer + extra:
                fail(
                    where,
                    f"{check[0]} = {want:,} but one decoder layer ({layer:,}) + {check[1]} ({extra:,}) = {layer + extra:,}",
                )
    cache = compile_cache(graph.get("cache"), lib, used, envs, layers, evidence, where)
    compiled = dict(
        version=GRAPH_SPEC_VERSION,
        layer=graph["layer"],
        sections=sections,
        layers=layers,
        output=output,
        input=input_key,
        endpoints=endpoints,
        caches=cache["runtimes"] if cache else [],
    )
    return compiled, dict(dense=dense, cache=cache)


def attr(value, env, where):
    """A node attribute: an expression or parameter name resolves; anything else is a literal."""
    if isinstance(value, list) and value and isinstance(value[0], str) and (value[0] in OPS or value[0] in FUNCTIONS):
        return evaluate(value, env, where)
    if isinstance(value, list):
        return [attr(v, env, where) for v in value]
    if isinstance(value, str) and value in env:
        return env[value]
    return value


def build_section(lib, name, mech, variant, env, evidence, concepts, where):
    nodes, labels = [], {}
    for node in mech.get("nodes", []):
        ref = f"{name}.{node['id']}"
        label = render(node["label"], env, where)
        if label in labels.values():
            fail(where, f"duplicate label {label!r}")
        labels[node["id"]] = label
        tags = node.get("tags", [])
        if missing := set(tags) - set(concepts):
            fail(where, f"node {node['id']}: unknown concepts {sorted(missing)}")
        text = render(node.get("text", ""), env, where)
        ev_key = node.get("evidence")
        cite = None
        if ev_key:
            ev = evidence[ev_key]
            cite = dict(key=ev_key, url=ev.get("url", ""), title=ev.get("title", ev_key))
            for line_key in (f"{ref}", f"{ref}@{ev_key}"):
                if line_key in (ev.get("lines") or {}):
                    cite["lines"] = ev["lines"][line_key]
        for ev in evidence.values():  # model-specific notes (runtime conventions, precision) from any source
            if note := (ev.get("notes") or {}).get(ref):
                text += " " + note
        out = dict(
            id=node["id"],
            op=node.get("op"),
            n=label,
            s=render(node.get("sub", ""), env, where),
            d=text,
            tags=tags,
            ic=node["icon"],
        )
        if "at" in node:
            out["lane"], out["col"] = node["at"]
        if "shape" in node:
            out["shape"] = [
                d if isinstance(d, str) and d in SYMBOLIC_AXES else evaluate(d, env, where) for d in node["shape"]
            ]
        for key in ("tensor", "expand"):
            if key in node:
                out[key] = node[key]
        if "attrs" in node:
            out["attrs"] = {k: attr(v, env, where) for k, v in node["attrs"].items()}
        if cite:
            out["cite"] = cite
        for flag in ("optional", "qualified"):
            if flag in node:
                out[flag] = node[flag]
        if "output" in node:
            out["out"] = render(node["output"], env, where)
        if "loop" in node:
            out["out"], out["loop"] = node["loop"], True
        if ex := node.get("example"):
            out["example"] = dict(id=ex["id"], args={k: evaluate(v, env, where) for k, v in ex.get("args", {}).items()})
        nodes.append(out)
    for out, node in zip(nodes, mech.get("nodes", [])):
        if "from" in node:
            out["from"] = []
            for e in node["from"]:
                edge = dict(n="in" if e.get("input") else labels[e["node"]])
                if "label" in e:
                    edge["label"] = render(e["label"], env, where)
                route = e.get("route")
                if route in ("down", "up"):
                    edge[route] = True
                elif isinstance(route, dict):
                    edge["track"] = route["track"]
                if e.get("optional"):
                    edge["optional"] = True
                out["from"].append(edge)
    known = {f"{name}.{n['id']}" for n in mech.get("nodes", [])}
    for ev_key, ev in evidence.items():
        for k in list(ev.get("lines") or {}) + list(ev.get("notes") or {}):
            if k.split("@")[0].split(".")[0] == name and k.split("@")[0] not in known:
                fail(where, f"evidence {ev_key} cites unknown node {k}")
    return dict(
        mechanism=name,
        variant=variant,
        title=mech["title"],
        label=render(mech.get("label", mech["title"]), env, where),
        overview=mech.get("overview"),
        marker=mech.get("marker"),
        concept=mech.get("concept"),
        concept_label=render(mech["concept_label"], env, where) if "concept_label" in mech else None,
        captions=mech.get("lanes", []),
        inLabel=render(mech.get("input", ""), env, where),
        nodes=nodes,
    )


def compile_cache(spec, lib, used, envs, layers, evidence, where):
    if spec is None:
        return None
    runtimes, expect = spec.get("runtimes") or [], spec.get("expect") or {}
    if not runtimes:
        fail(where, "cache needs at least one runtime representation")
    out = []
    for r in runtimes:
        rep = r.get("representation")
        owners = [
            k for k, m in used.items() if k.startswith("attention:") and rep in lib["mechanisms"][m].get("caches", {})
        ]
        if not owners:
            fail(where, f"cache representation {rep!r} is not provided by any attention mechanism in use")
        if r.get("evidence") not in evidence:
            fail(where, f"cache representation {rep}: missing required evidence {r.get('evidence')!r}")
        grow = 0
        for key in owners:
            per_layer = evaluate(lib["mechanisms"][used[key]]["caches"][rep]["per_layer"], envs[key], where)
            grow += BYTES_PER_CACHE_VALUE * per_layer * sum(1 for a, _ in layers if a == key)
        if rep not in expect:
            fail(where, f"cache representation {rep}: missing expected bytes per token")
        if expect[rep] != grow:
            fail(
                where,
                f"incorrect cache calculation for {rep}: expected {expect[rep]:,} bytes per token, graph gives {grow:,}",
            )
        name = lib["mechanisms"][used[owners[0]]]["caches"][rep]["name"]
        out.append(dict(representation=rep, name=f"{name} ({r['used_by']})" if r.get("used_by") else name, grow=grow))
    if set(expect) - {r["representation"] for r in out}:
        fail(
            where,
            f"cache expectations for unknown representations {sorted(set(expect) - {r['representation'] for r in out})}",
        )
    return dict(
        fixed=0,
        window=0,
        window_full=0,
        grow=out[0]["grow"],
        runtimes=[dict(name=r["name"], grow=r["grow"], representation=r["representation"]) for r in out],
    )
