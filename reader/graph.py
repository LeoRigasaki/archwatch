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
GRAPH_KEYS = {"layer", "input", "attention", "ffn", "per_layer", "output", "embedding", "head", "cache", "evidence"}
KINDS = {"attention", "ffn", "per_layer", "output", "embedding", "head", "input", "vision_layer"}
# Where a named section input comes from (mechanism `inputs`): the residual stream before the branch's pre-norm, the
# model-level per-layer input of this layer, or the keys and values another layer produced (an explicit cross-layer
# reference, resolved by the compiler and stated on the drawing).
INPUT_SOURCES = {"pre_norm_residual", "per_layer_input", "kv_producer"}
# Cross-layer KV sharing rules a mechanism may name (`kv_reuse` / `kv_store`): the last `count` layers reuse the keys
# and values of the last earlier non-reusing layer of their own layer type (that layer "stores" them).
KV_SHARING_RULES = {"last_earlier_of_same_type"}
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
    "layer_type",
    "label",
    "inputs",
    "discarded",
    "drop_caches",
    "kv_reuse",
    "kv_store",
}
NODE_PATCH_KEYS = {"remove", "add", "patch", "append", "merge"}
# Named mathematical functions an expression may call: [name, a, b]. Pure, documented, no other code runs.
FUNCTIONS = {
    # YaRN softmax-scale multiplier mscale² with mscale = 0.1 · m · ln(factor) + 1 (DeepSeek/YaRN convention)
    # Exact; text templates round for display only.
    "yarn_mscale_sq": lambda factor, m: (0.1 * m * math.log(factor) + 1.0) ** 2 if factor > 1 else 1.0,
    # Proportional RoPE: 2 · int(partial · head_dim // 2) values rotate (modeling_rope_utils, rope_angles).
    "rotated_width": lambda partial, head_dim: 2 * int(partial * head_dim // 2),
    # A softmax scale stated as scalar^-0.5 (e.g. Gemma 3 query_pre_attn_scalar); exact, rounded for display only.
    "inv_sqrt": lambda value, _unused=0: value**-0.5,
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
        feature = dict(base["features"][f] or {})
        # A feature may apply to some variants only (e.g. KV reuse needs a layer that would otherwise own K and V).
        if variant not in feature.pop("variants", [variant]):
            fail(where, f"feature {f!r} does not apply to variant {variant!r}")
        patches.append(("feature " + f, feature))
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
    for c in patch.get("drop_caches", []):
        if c not in mech["caches"]:
            fail(where, f"drops unknown cache {c}")
        mech["caches"].pop(c)
    # Named inputs, tensors stored in the checkpoint but discarded by the implementation on load, and KV sharing.
    mech["inputs"] = {**mech.get("inputs", {}), **patch.get("inputs", {})}
    mech["discarded"] = {**mech.get("discarded", {}), **patch.get("discarded", {})}
    for key in ("kv_reuse", "kv_store"):
        if key in patch:
            mech[key] = patch[key]
    if "layer_type" in patch:  # a variant may draw another layer type (e.g. sliding vs global attention)
        mech["layer_type"] = patch["layer_type"]
    if "label" in patch:
        mech["label"] = patch["label"]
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
    for i, fields in (edits.get("merge") or {}).items():  # dicts merge, lists extend (unique), scalars replace
        if i not in by_id:
            fail(where, f"merges into unknown node {i}")
        for k, v in copy.deepcopy(fields).items():
            old = by_id[i].get(k)
            if isinstance(old, dict) and isinstance(v, dict):
                by_id[i][k] = {**old, **v}
            elif isinstance(old, list) and isinstance(v, list):
                by_id[i][k] = old + [x for x in v if x not in old]
            else:
                by_id[i][k] = v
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
            for f, feature in mech.get("features", {}).items():
                if v in (feature or {}).get("variants", [v]):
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
    for key, spec in (mech.get("inputs") or {}).items():
        if not NAME.fullmatch(key) or not isinstance(spec, dict) or spec.get("source") not in INPUT_SOURCES:
            fail(where, f"input {key!r}: needs a source in {sorted(INPUT_SOURCES)}")
    for node in nodes:
        for e in node.get("from") or []:
            if isinstance(e.get("input"), str) and e["input"] not in (mech.get("inputs") or {}):
                fail(where, f"node {node['id']}: undeclared input {e['input']!r}")
    for key in ("kv_reuse", "kv_store"):
        if key in mech and mech[key] not in KV_SHARING_RULES:
            fail(where, f"{key}: unknown sharing rule {mech[key]!r}")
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


def kv_sharing(p):
    """Rule last_earlier_of_same_type, from the configuration: the last kv_shared_layer_count layers reuse the keys and
    values of the last earlier non-reusing layer of their own type. Returns {source: {reuser: producer},
    consumers: {producer: [reusers]}} (0-based), or None when no layer shares."""
    count, types = p.get("kv_shared_layer_count") or 0, p.get("layer_types") or []
    if not count:
        return None
    first = len(types) - count
    if first <= 0:
        return None  # every layer reusing has no producer: unsupported, never guessed
    source, consumers = {}, {}
    for i in range(first, len(types)):
        producers = [j for j in range(first) if types[j] == types[i]]
        if producers:
            source[i] = producers[-1]
            consumers.setdefault(producers[-1], []).append(i)
    return {"source": source, "consumers": consumers}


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
    if bool(p.get("sandwich_norm")) != bool(template.get("sandwich")):
        fail(
            where,
            f"layer template {graph.get('layer')} {'does' if template.get('sandwich') else 'does not'} describe sandwich normalization; the record says sandwich_norm={p.get('sandwich_norm')}",
        )
    n = p["num_layers"]
    t_env = {k: field(p, v, where) for k, v in template["params"].items()}
    layer_tensors = {k: [evaluate(d, t_env, where) for d in v] for k, v in template["tensors"].items()}
    if unknown := set(template.get("buffers") or ()) - layer_tensors.keys():
        fail(where, f"layer template {graph.get('layer')}: buffers {sorted(unknown)} are not template tensors")
    # Values stored as buffers (counted in the stored total, not learned): per layer, from the checked shapes.
    buffer_values = {b: prod(layer_tensors[b]) * n for b in template.get("buffers") or ()}
    # Residual branches of one layer, in order: by default attention then FFN; a template may declare more (e.g. a
    # per-layer-input branch) and whether each branch has a pre-norm and a post-norm.
    branches = template.get("branches") or [{"slot": "attention"}, {"slot": "ffn"}]
    slots = [b["slot"] for b in branches]
    if slots[:2] != ["attention", "ffn"] or len(set(slots)) != len(slots) or not set(slots) <= KINDS:
        fail(where, f"layer template {graph.get('layer')}: unsupported branches {slots}")
    sections, layers, used = {}, [[None] * len(slots) for _ in range(n)], {}
    envs, tensor_params, discarded_values = {}, {}, {}
    sharing = kv_sharing(p)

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
        if "kv_reuse" in mech or "kv_store" in mech:  # explicit cross-layer references, from the configuration
            if "layers" not in spec or sharing is None:
                fail(sw, f"{name}: KV sharing needs a layer range and a configured kv_shared_layer_count")
            span = range(spec["layers"][0] - 1, spec["layers"][1])
            if "kv_reuse" in mech:
                sources = {sharing["source"].get(i) for i in span}
                if None in sources or len(sources) != 1:
                    fail(
                        sw, f"layers {spec['layers']} do not all reuse one producer layer: {sorted(map(str, sources))}"
                    )
                env["kv_source"] = sources.pop() + 1  # 1-based, as drawn
            if "kv_store" in mech:
                if len(span) != 1 or span[0] not in sharing["consumers"]:
                    fail(sw, f"layers {spec['layers']}: a KV store section is the one producer layer")
                readers = sharing["consumers"][span[0]]
                env.update(
                    kv_store_layer=span[0] + 1,
                    kv_readers=len(readers),
                    kv_first_reader=readers[0] + 1,
                    kv_last_reader=readers[-1] + 1,
                )
        for check in mech.get("requires", []) + mech.get("checks", []):
            holds(check, env, sw)
        expected = {k: [evaluate(d, env, sw) for d in v] for k, v in mech.get("tensors", {}).items()}
        dropped = {k: [evaluate(d, env, sw) for d in v] for k, v in (mech.get("discarded") or {}).items()}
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
            elif spec["tensors"] == "globals":  # model-level tensors (embedding tables, projections, final norm)
                actual = block
            else:
                actual = block["tensors"]
            if slot in ("ffn", "per_layer"):
                start, end = spec["layers"]
                ranges = block.get("layer_ranges") or []
                if not any(a <= start - 1 and end - 1 <= b for a, b in ranges):
                    fail(sw, f"tensor block covers layers {ranges}, section covers {start}–{end}")
            for key, shape in {**expected, **dropped}.items():
                if key not in actual:
                    fail(sw, f"missing tensor {key}")
                if list(actual[key]) != shape:
                    fail(sw, f"incompatible tensor dimensions: {key} is {actual[key]}, {name} expects {shape}")
            # An expansion describes one part of its parent's tensors; the parent accounts for the rest. Model-level
            # globals are shared by the embedding, the head and the final norm, each checking its own.
            if (
                sub_key is None
                and spec["tensors"] != "globals"
                and (extra := set(actual) - set(expected) - set(dropped) - set(layer_tensors))
            ):
                fail(sw, f"tensors not described by {name}: {sorted(extra)}")
            for key in set(actual) & set(layer_tensors):
                if list(actual[key]) != layer_tensors[key]:
                    fail(sw, f"incompatible tensor dimensions: {key} is {actual[key]}, expects {layer_tensors[key]}")
        elif expected or dropped:
            fail(sw, f"{name} needs a tensors block")
        if dropped:  # stored in the checkpoint, never used by the implementation: counted apart, per layer
            count = spec["layers"][1] - spec["layers"][0] + 1 if "layers" in spec else 1
            discarded_values[sub_key or f"{slot}:{index}"] = sum(prod(v) for v in dropped.values()) * count
        size = sum(prod(s) for s in expected.values()) + (env[mech["extra_params"]] if "extra_params" in mech else 0)
        key = sub_key or (f"{slot}:{index}" if index is not None else slot)
        evid = mech.get("evidence", [])
        if missing := [e for e in evid if e not in evidence]:
            fail(sw, f"missing required evidence {missing}")
        sections[key] = build_section(lib, name, mech, spec.get("variant"), env, evidence, concepts, sw)
        sections[key]["features"] = list(spec.get("features") or [])
        sections[key]["kind"] = mech["kind"]
        sections[key]["layer_type"] = mech.get("layer_type")
        sections[key]["caches"] = copy.deepcopy(mech.get("caches", {}))  # resolved (variants may change them)
        if mech.get("discarded"):
            sections[key]["discarded"] = sorted(mech["discarded"])
        if "kv_source" in env:
            sections[key]["kv_source"] = env["kv_source"]
        if "kv_store_layer" in env:
            sections[key]["kv_readers"] = [env["kv_first_reader"], env["kv_last_reader"]]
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

    for slot in slots:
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
                layers[i][slots.index(slot)] = key
            if mech.get("placement") == "after_dense" and start - 1 != envs[key]["dense"]:
                fail(
                    where,
                    f"{spec['mechanism']} must start after the {envs[key]['dense']} dense layer(s), starts at {start}",
                )
    # Every per-layer tensor the layer template names must be stored (a template that draws a norm or buffer the
    # checkpoint lacks would otherwise pass unnoticed).
    stored = set().union(*(set(sections[k]["tensors"]) for row in layers for k in row))
    if missing := set(layer_tensors) - stored:
        fail(
            where, f"layer template {graph.get('layer')} names tensors the checkpoint does not store: {sorted(missing)}"
        )
    dense = next((i for i, row in enumerate(layers) if lib["mechanisms"][used[row[1]]].get("marker") == "experts"), n)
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
            layer = sum(prod(s) for s in layer_tensors.values()) + sum(tensor_params[k] for k in last)
            want, extra = (envs[output][x] for x in check)
            if want != layer + extra:
                fail(
                    where,
                    f"{check[0]} = {want:,} but one decoder layer ({layer:,}) + {check[1]} ({extra:,}) = {layer + extra:,}",
                )
    cache = compile_cache(graph.get("cache"), lib, used, envs, layers, evidence, where, sections)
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
    if buffer_values:  # only templates that store buffers (other graphs compile byte-identically)
        compiled["buffers"] = buffer_values
    if "branches" in template:  # only templates that declare their branches (others compile byte-identically)
        compiled["branches"] = copy.deepcopy(template["branches"])
    if discarded_values:
        compiled["discarded"] = discarded_values
    return compiled, dict(dense=dense, cache=cache, buffers=buffer_values, discarded=discarded_values)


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
                inp = e.get("input")
                edge = dict(n=("in:" + inp if isinstance(inp, str) else "in") if inp else labels[e["node"]])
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
    # A citation may name a node the library defines even when this variant removes it.
    library = lib["mechanisms"].get(name, {})
    added = [n for part in (*library.get("variants", {}).values(), *library.get("features", {}).values())
             for n in ((part or {}).get("nodes") or {}).get("add", [])]  # fmt: skip
    known = {f"{name}.{n['id']}" for n in [*mech.get("nodes", []), *library.get("nodes", []), *added]}
    for ev_key, ev in evidence.items():
        for k in list(ev.get("lines") or {}) + list(ev.get("notes") or {}):
            if k.split("@")[0].split(".")[0] == name and k.split("@")[0] not in known:
                fail(where, f"evidence {ev_key} cites unknown node {k}")
    out = dict(
        mechanism=name,
        variant=variant,
        title=mech["title"],
        label=render(mech.get("label", mech["title"]), env, where),
        overview=mech.get("overview"),
        marker=mech.get("marker"),
        concept=mech.get("concept"),
        concept_label=render(mech["concept_label"], env, where) if "concept_label" in mech else None,
        captions=[render(c, env, where) for c in mech.get("lanes", [])],
        inLabel=render(mech.get("input", ""), env, where),
        nodes=nodes,
    )
    if mech.get("inputs"):  # named inputs beside the section input: drawn on their own lane, with their source
        out["inputs"] = {
            k: dict(label=render(v["label"], env, where), source=v["source"], lane=v.get("lane", 0))
            for k, v in mech["inputs"].items()
        }
    return out


def compile_cache(spec, lib, used, envs, layers, evidence, where, sections):
    if spec is None:
        return None
    runtimes, expect = spec.get("runtimes") or [], spec.get("expect") or {}
    if not runtimes:
        fail(where, "cache needs at least one runtime representation")
    out = []
    for r in runtimes:
        rep = r.get("representation")
        # The sections' own resolved mechanisms: a variant or feature may add or drop a cache (KV reuse drops it).
        owners = [k for k in used if k.startswith("attention:") and rep in sections[k]["caches"]]
        if not owners:
            fail(where, f"cache representation {rep!r} is not provided by any attention mechanism in use")
        if r.get("evidence") not in evidence:
            fail(where, f"cache representation {rep}: missing required evidence {r.get('evidence')!r}")
        grow, windowed, window = 0, 0, None
        for key in owners:
            # The section's own resolved mechanism (variants may change its cache, e.g. sliding vs global layers).
            spec_cache = sections[key]["caches"][rep]
            count = sum(1 for row in layers if row[0] == key)
            if "bytes_per_layer" in spec_cache:  # mixed precision (e.g. 16-bit latent + FP8 key + FP32 scale), in bytes
                if "window" in spec_cache or "per_layer" in spec_cache:
                    fail(where, f"cache representation {rep}: bytes_per_layer excludes per_layer and window")
                value = evaluate(spec_cache["bytes_per_layer"], envs[key], where)
                if value != int(value):
                    fail(where, f"cache representation {rep}: {value} bytes per layer is not a whole number")
                grow += int(value) * count
                continue
            per_layer = evaluate(spec_cache["per_layer"], envs[key], where)
            if "window" in spec_cache:  # bytes stop growing after the window (sliding-window cache)
                w = evaluate(spec_cache["window"], envs[key], where)
                if window not in (None, w):
                    fail(where, f"cache representation {rep}: sections keep different windows ({window}, {w})")
                window, windowed = w, windowed + BYTES_PER_CACHE_VALUE * per_layer * count
            else:
                grow += BYTES_PER_CACHE_VALUE * per_layer * count
        if rep not in expect:
            fail(where, f"cache representation {rep}: missing expected bytes per token")
        # Expected: bytes per token for unbounded layers, or {grow, window, windowed} when some layers keep a window.
        got = grow if window is None else {"grow": grow, "window": window, "windowed": windowed}
        if expect[rep] != got:
            fail(where, f"incorrect cache calculation for {rep}: expected {expect[rep]}, graph gives {got}")
        base_caches = lib["mechanisms"][used[owners[0]]].get("caches", {})
        # A cache added by a feature (e.g. indexed MLA) is named in the section's resolved mechanism.
        name = (base_caches.get(rep) or sections[owners[0]]["caches"][rep])["name"]
        entry = dict(representation=rep, name=f"{name} ({r['used_by']})" if r.get("used_by") else name, grow=grow)
        if window is not None:
            entry.update(window=window, windowed=windowed)
        out.append(entry)
    if set(expect) - {r["representation"] for r in out}:
        fail(
            where,
            f"cache expectations for unknown representations {sorted(set(expect) - {r['representation'] for r in out})}",
        )
    first = out[0]
    return dict(
        fixed=0,
        # Reader cache fields: window_full is the bytes the windowed layers hold once their window is full.
        window=first.get("window", 0),
        window_full=first.get("windowed", 0) * first.get("window", 0),
        grow=first["grow"],
        runtimes=[{k: r[k] for k in ("name", "grow", "representation", "window", "windowed") if k in r} for r in out],
    )
