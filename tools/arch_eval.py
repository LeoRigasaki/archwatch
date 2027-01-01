"""6D.6E.10 evaluation of serialized outputs against the frozen 6D.6E.4 pack (build/6d6e4/evaluation/Inkling-2-Mini).

    python tools/arch_eval.py OUT.json

Three outputs are scored separately with one procedure (pack SPEC.md):
  generated  build/6d6e9/generated/inkling-2-mini.yaml (the Reader YAML as written)
  original   Hydrogen's unmodified research draft (build/6d6e4/retry/response.json)
  corrected  Hydrogen's 6D.6E.8 patch merged into the draft (inkling_review), raw and repaired citations

Types and scope never come from labels or prose. A node's type is its serialized `op` (generated) or, for any output,
the operations the static trace of the pinned code finds at the node's cited lines; its scope is the section's layers
(generated) or the layers whose forward code contains the cited lines. Dimensions come from serialized shapes.
Invariants are decided from the serialized structure (sections, edges, execution visits, cache states, numbers).
The pack is read only after its manifest digest checks; nothing here is imported by generation code.
"""

import ast
import copy
import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "reader"), str(ROOT / "src")]
PACK = ROOT / "build/6d6e4/evaluation/Inkling-2-Mini"
PACK_DIGEST = "00e11b0766eba7389e704be3c9a05261aafe4b423651ceaf519a3a71f6c7b71e"
PACKET = ROOT / "build/6d6e9/packet/extended.yaml"
GENERATED = ROOT / "build/6d6e9/generated/inkling-2-mini.yaml"
ORIGINAL = ROOT / "build/6d6e4/retry/response.json"
EXCHANGE = ROOT / "build/6d6e8/typed"
ANALYSIS = ROOT / "build/6d6e4/analysis/packet.yaml"
MAX_SPAN = 60

# Declared fusions (variants.yaml, as prose there): one node may stand for every operation in one of these groups.
FUSIONS = [
    {"dec.q_proj", "dec.q_clip", "dec.q_log_scale"},
    {"dec.k_proj", "dec.k_sconv", "dec.k_clip"},
    {"dec.v_proj", "dec.v_sconv", "dec.v_norm"},
    {"dec.rel_proj", "dec.rel_clip", "dec.rel_bias"},
]


# ---------------------------------------------------------------------------------------------- pack
def load_pack():
    manifest = (PACK / "MANIFEST.sha256").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != PACK_DIGEST:
        raise ValueError("evaluation pack manifest changed")
    for line in manifest.decode().splitlines():
        digest, name = line.split()
        if hashlib.sha256((PACK / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"evaluation pack file changed: {name}")
    return {p.stem: yaml.safe_load(p.read_text()) for p in PACK.glob("*.yaml")}


def layer_scope(text, sched):
    """The layers (or region) an expected operation applies to, from the pack's own wording."""
    n = sched["physical_layers"]
    if text.startswith(f"all {n}"):
        return set(range(n))
    if text.startswith(f"layers 1-{n - 1}"):
        return set(range(1, n))
    if text.startswith("full-attention"):
        return set(sched["full_attention_layers"])
    if text.startswith("looped layers"):
        return set(range(sched["loop"]["first"], sched["loop"]["last"] + 1)) | {"loop"}
    if text.startswith("after layer"):
        return {"loop"}
    if text.startswith("vision"):
        return {"vision"}
    if text.startswith("optional MTP"):
        return {"mtp"}
    return {text}  # input, output


# ---------------------------------------------------------------------------------------------- code oracle
def oracle():
    """Operations the static trace finds in the pinned code, by file basename and line span."""
    import arch_draft
    import arch_generate as gen
    import arch_ir as ir
    import arch_stack
    import arch_trace as tr
    import arch_visits as visits

    packet, sources, urls, titles, raw, *_ = gen.load(PACKET)
    src = ir.Source(sources)
    root = gen.find_root(src, raw)
    b = ir.Builder(src, ir.config_view(src, raw, root))
    inst = b.instantiate(root, [b.config], {}, "")
    stack = visits.sliced_stack(src, inst)
    b.repath(inst)
    rows = visits.Visits(src, b.config).trace(stack)["visits"]
    info = arch_stack.visit_arguments(src, stack[1], rows)
    ops = defaultdict(list)

    def name(path):
        url = urls.get(path) or path
        return Path(url).name

    def add(n):
        kind = src.leaf_kind(n.attrs["cls"]) if n.attrs.get("cls") in src.classes else None
        ops[name(n.file)].append((n.lines[0], n.lines[1], n.op, kind, tuple(n.attrs.get("shape") or ())))

    tracer = tr.Tracer(b)
    tracer.root(inst)
    for n in tracer.nodes:
        add(n)
    for st in tracer.stacks:
        for t in st.templates.values():
            for n in t["nodes"]:
                add(n)
    for j, layer in enumerate(stack[1]):
        t, _ = arch_stack.trace_layer(b, layer, info[j]["param"])
        for n in t.nodes:
            add(n)
    drafted = arch_draft.build(packet, None, raw, None, urls, titles)
    for n in drafted["nodes"]:
        ops[Path(drafted["urls"].get(n.file) or n.file).name].append(
            (n.lines[0], n.lines[1], n.op, None, tuple(n.attrs.get("shape") or ())))  # fmt: skip
    import arch_semantics

    for path, code in sources.items():  # definitions: a module class by what its forward does, a helper by its code
        tree = ast.parse(code)
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                kind = src.leaf_kind(node.name)
                if kind != "module":
                    ops[name(path)].append((node.lineno, node.end_lineno, kind, None, ()))
            elif isinstance(node, ast.FunctionDef):
                text = arch_semantics.reached_text(sources, node)
                for pattern, kind in ((r"\bconv1d\(|\.unfold\(-1, *\w*kernel", "conv"), (r"\*\s*cos\b", "rope"),
                                      (r"tanh\(\s*\w+\s*/", "softcap")):  # fmt: skip
                    if re.search(pattern, text):
                        ops[name(path)].append((node.lineno, node.end_lineno, kind, None, ()))
    layer_ids = {id(m) for x in stack[1] for m in visits.modules(x)}
    model_spans = []  # forwards of the modules above the layers: code there is model-level, elsewhere layer-level
    for m in visits.modules(inst):
        if id(m) not in layer_ids:
            fn, owner = src.method(m.cls, "forward")
            if (
                fn is not None
                and name(src.where[owner]) == "modeling_inkling2_loop.py"
                and m is not stack[0]
                or m is stack[0]
            ):
                if fn is not None:
                    model_spans.append((fn.lineno, fn.end_lineno))
    spans = sorted({tuple(r["span"]) + (r["layer"],) for r in rows if r.get("span")})
    return ops, spans, rows, model_spans


def code_types(ops, file, a, b):
    out = set()
    for lo, hi, op, kind, _ in ops.get(file, []):
        if lo <= b and hi >= a:
            out.add(op)
            if kind:
                out.add(kind)
    return out


SYNONYMS = {  # serialized operation kinds as the pack's accepted types spell them (one-to-one renames only)
    "conv": "conv", "rmsnorm": "rmsnorm", "projection": "projection", "lookup": "lookup", "l2_clip": "l2_clip",
    "log_scale": "log_scale", "attention": "attention", "cache": "cache", "concat": "concat", "sigmoid": "sigmoid",
    "multiply": "multiply", "add": "add", "topk": "topk", "layernorm": "layernorm", "rope": "rope",
    "rope_tables": "rope_tables", "activation": "activation", "softcap": "softcap", "tanh": "tanh",
    "select": "select", "gather": "gather", "slice": "slice", "replace": "replace", "masked_scatter": "masked_scatter",
}  # fmt: skip


# ---------------------------------------------------------------------------------------------- normalized graphs
class Graph:
    def __init__(self, label):
        self.label, self.nodes, self.meta = label, {}, {}

    def add(self, nid, **kw):
        self.nodes[nid] = dict(dict(id=nid, inputs=[], dims={}, scope=set(), types=set(), ctypes=set()), **kw)

    def succ(self):
        out = defaultdict(set)
        for n in self.nodes.values():
            for i in n["inputs"]:
                if i in self.nodes:
                    out[i].add(n["id"])
        return out

    def local(self, a, b, avoid=()):
        """Reachability through edges inside one section (sections reused by several layers do not loop back)."""
        sec = self.nodes[a]["section"]
        s = defaultdict(set)
        for n in self.nodes.values():
            if n["section"] == sec:
                for i in n["inputs"]:
                    if i in self.nodes and self.nodes[i]["section"] == sec:
                        s[i].add(n["id"])
        seen, stack = set(), [a]
        while stack:
            x = stack.pop()
            if x == b and x != a:
                return True
            for y in s[x]:
                if y not in seen and y not in avoid:
                    seen.add(y)
                    stack.append(y)
        return False

    def reach(self, a, b, avoid=()):
        s, seen, stack = self.succ(), set(), [a]
        while stack:
            x = stack.pop()
            if x == b and x != a:
                return True
            for y in s[x]:
                if y not in seen and y not in avoid:
                    seen.add(y)
                    stack.append(y)
        return a == b


def dims_of(op, shape):
    if not shape:
        return {}
    if op == "projection" and len(shape) >= 2:
        return {"out": shape[-2], "in": shape[-1]}
    if op in ("rmsnorm", "layernorm") and len(shape) == 1:
        return {"width": shape[0]}
    if op == "conv" and len(shape) >= 3:
        return {"channels": shape[0] * (shape[1] if shape[1] else 1), "kernel": shape[-1]}
    return {}


def from_generated(doc, ops, spans, sched):
    """The serialized Reader entry as a graph: sections stitched by layer rows, stack expansion and history inputs."""
    m = doc["models"][0]
    hy = m["graph"]["hybrid"]
    g = Graph("generated")
    use = defaultdict(set)
    for j, row in enumerate(hy["layers"]):
        for key in row:
            use[key].add(j)
    region = {"input": {"input"}, "output": {"output"}, "loop_state": {"loop"}}
    expands = {nd.get("expand") for sec in hy["sections"].values() for nd in sec["nodes"] if nd.get("expand")}
    sources, sinks = defaultdict(list), defaultdict(list)
    for key, sec in hy["sections"].items():
        scope = (
            set(use.get(key, ()))
            or region.get(key)
            or (
                {"mtp"} if key.startswith("draft") else {"vision"} if key in expands and key != "draft_layer" else {key}
            )
        )
        if key in hy.get("drafter", {}) or key.startswith("draft"):
            scope = {"mtp"}
        names = {nd["n"]: f"{key}/{nd['n']}" for nd in sec["nodes"]}
        vision_files = {"modeling_inkling2.py", "image_processing_inkling2.py", "processing_inkling2.py"}
        for nd in sec["nodes"]:
            s = nd["source"]
            nid = names[nd["n"]]
            file = Path(nd["cite"]["url"].split("#")[0]).name if nd.get("cite", {}).get("url") else Path(s["file"]).name
            rev = nd.get("cite", {}).get("url", "")
            a, b = s["lines"]
            shape = s["attrs"].get("shape") or []
            here = set(scope) | ({"vision"} if key == "input" and file in vision_files else set())
            g.add(nid, section=key, file=file, url=rev, lines=(a, b), scope=here, op=s["op"],
                  types={SYNONYMS.get(s["op"], s["op"])} | ({s["attrs"]["kind"]} if s["attrs"].get("kind") else set()),
                  dims=dims_of(s["op"], shape), attrs=s["attrs"],
                  guards=nd.get("d", ""), optional=bool(nd.get("optional")), expand=nd.get("expand"))  # fmt: skip
            g.nodes[nid]["ctypes"] = g.nodes[nid]["types"] | code_types(ops, file, a, b)
            ins = [names[e["n"]] for e in nd["from"] if e["n"] in names]
            ext = [e["n"] for e in nd["from"] if e["n"] not in names]
            g.nodes[nid]["inputs"] = ins
            g.nodes[nid]["external"] = ext
            if any(x == "in" for x in ext):
                sources[key].append(nid)
            if nd.get("output") or nd is sec["nodes"][-1]:
                sinks[key].append(nid)
    # stitch: layer rows in visit order (input -> rows -> output), stack expansions, history inputs from loop_state
    order = [("input", None)] + [(k, j) for j, row in enumerate(hy["layers"]) for k in row] + [("output", None)]
    prev = None
    for key, _ in order:
        if key not in hy["sections"]:
            continue
        if prev:
            for t in sources[key] or [g.nodes[n]["id"] for n in g.nodes if g.nodes[n]["section"] == key][:1]:
                g.nodes[t]["inputs"] = sorted(set(g.nodes[t]["inputs"]) | set(sinks[prev]))
        prev = key
    for nid, n in list(g.nodes.items()):
        if n.get("expand") and n["expand"] in hy["sections"]:
            inner = n["expand"]
            for t in sources[inner]:
                g.nodes[t]["inputs"] = sorted(set(g.nodes[t]["inputs"]) | set(n["inputs"]))
            n["inputs"] = sorted(set(n["inputs"]) | set(sinks[inner]))
    history = [nid for nid, n in g.nodes.items() if n["section"] == "loop_state"]
    for nid, n in g.nodes.items():
        if any(
            x.startswith("in:") and x[3:] in ("block_states", "messages", "previous_pass_output") for x in n["external"]
        ):
            n["inputs"] = sorted(set(n["inputs"]) | set(history))
    g.meta = dict(entry=m, hy=hy, execution=hy.get("execution", {}), drafter=hy.get("drafter", {}), use=use)
    return g


def from_draft(label, nodes, files, ops, spans, schedule=None, model_spans=()):
    """A research draft (original or corrected) as a graph. Types and scope come from the code it cites: lines
    in a layer's forward belong to the layers that run it, lines in a model-level forward to the model, and any
    other decoder code (attention, experts, convolutions, norms) to every layer."""
    g = Graph(label)
    every = {layer for _, _, layer in spans} | {"loop"}
    for n in nodes:
        file = files.get(n.get("source", "decoder"), files["decoder"])
        a, b = n["start_line"], n["end_line"]
        scope = {layer for lo, hi, layer in spans if file == "modeling_inkling2_loop.py" and lo <= a and b <= hi}
        if not scope and file == "modeling_inkling2_loop.py":
            model = any(lo <= a and b <= hi for lo, hi in model_spans)
            scope = {"input", "output", "loop"} if model else set(every)
        if not scope:
            scope = {"vision"} if file in ("modeling_inkling2.py", "image_processing_inkling2.py") else (
                {"mtp"} if file in ("inkling2_mtp.py", "dflash.py", "dspark.py") else {"input", "output", "loop"})  # fmt: skip
        shape = re.findall(r"\d+", n.get("output_shape", ""))
        g.add(n["id"], section=n.get("component", ""), file=file, url="", lines=(a, b), scope=scope, op=None,
              types=code_types(ops, file, a, b), dims={"out_shape": int(shape[-1])} if shape else {}, attrs={},
              guards="", optional=False, expand=None)  # fmt: skip
        g.nodes[n["id"]]["ctypes"] = g.nodes[n["id"]]["types"]
        g.nodes[n["id"]]["inputs"] = [i.removeprefix("previous:") for i in n["inputs"]]
        g.nodes[n["id"]]["previous"] = [i.removeprefix("previous:") for i in n["inputs"] if i.startswith("previous:")]
        g.nodes[n["id"]]["external"] = []
    g.meta = dict(schedule=schedule or {})
    return g


# ---------------------------------------------------------------------------------------------- operations
def windows(op):
    return [(Path(w["file"]).name, w["lines"][0], w["lines"][1]) for w in op["evidence_windows"]]


def match_operations(g, pack, strict=True):
    sched = pack["schedule"]

    def rev_ok(url):
        if not url:
            return g.label != "generated"
        return any("/" + rev + "/" in url for rev in pack["evidence_rules"]["pinned"].values())

    rows, used = {}, defaultdict(set)
    for op in pack["operations"]["operations"]:
        want = layer_scope(op["layers"], sched)
        cands, defects = [], []
        for n in g.nodes.values():
            types = n["types"] if strict else n["ctypes"]
            if not types & set(op["accepted_types"]):
                continue
            a, b = n["lines"]
            if b - a + 1 > MAX_SPAN or not rev_ok(n["url"]):
                continue
            if not any(f == n["file"] and lo <= b and hi >= a for f, lo, hi in windows(op)):
                continue
            if not (n["scope"] & want) and not ({"input", "output", "loop"} & n["scope"] & want):
                continue
            stated = {k: v for k, v in n["dims"].items() if k in op["dims"]}
            wrong = {
                k: (v, op["dims"][k])
                for k, v in stated.items()
                if isinstance(op["dims"][k], int) and v != op["dims"][k]
            }
            cands.append(n["id"])
            if wrong:
                defects.append((n["id"], wrong))
        bad = {d[0] for d in defects}
        cands = [c for c in cands if c not in bad] + [c for c in cands if c in bad]  # a correct node wins
        rows[op["id"]] = dict(candidates=cands, dim_defects=defects, severity=op["severity_if_missing"],
                              optional=op["optional"])  # fmt: skip
    # one node per operation unless a declared fusion
    for oid in sorted(rows, key=lambda k: len(rows[k]["candidates"])):
        group = next((f for f in FUSIONS if oid in f), {oid})
        free = [c for c in rows[oid]["candidates"] if not (used[c] - group)]
        rows[oid]["matched"] = free[:1]
        for c in free[:1]:
            used[c].add(oid)
        rows[oid]["status"] = ("defect" if any(d[0] in free[:1] for d in rows[oid]["dim_defects"]) else "matched") if free else (
            "absent (optional)" if rows[oid]["optional"] else "missing")  # fmt: skip
    return rows


def summarize_ops(rows):
    out = defaultdict(lambda: defaultdict(int))
    for r in rows.values():
        out[r["severity"]][r["status"]] += 1
    return {k: dict(v) for k, v in out.items()} | dict(
        matched=sum(r["status"] == "matched" for r in rows.values()),
        expected=len(rows),
        blocking_missing=sorted(k for k, r in rows.items() if r["severity"] == "blocking" and r["status"] != "matched"),
    )


# ---------------------------------------------------------------------------------------------- paths
def check_paths(g, pack, rows):
    rep = {k: r["candidates"] if r["status"] in ("matched", "defect") else [] for k, r in rows.items()}
    out = []
    for path in pack["paths"]["required"]:
        steps = [s.split("|")[0].split("@")[0] for s in path]
        broken = []
        reachable = rep.get(steps[0], [])
        for x, y in zip(steps, steps[1:]):
            if not rep.get(x) or not rep.get(y):
                broken.append([x, y, "unmatched"])
                reachable = []
            else:
                reachable = [b for b in rep[y] if any(g.reach(a, b) or a == b for a in reachable)]
                if not reachable:
                    broken.append([x, y, "no continuous path"])
                    break
        out.append(dict(path=path, ok=not broken, broken=broken))
    forbidden = []
    rope = [n for n, d in g.nodes.items() if d["types"] & {"rope", "rotary"} and d["scope"] - {"vision", "mtp"}]
    for a_op in ("dec.q_proj", "dec.k_proj", "dec.v_proj"):
        hit = any(g.reach(a, r) for a in rep.get(a_op, []) for r in rope)
        forbidden.append(dict(path=[a_op, "rope"], violated=hit))
    if g.label == "generated":
        shared = shared_experts(g)
        forbidden.append(dict(path=["dec.router", "shared_expert"], violated=bool(shared), nodes=shared))
    else:  # a draft groups nodes by component, not by section: the structural test does not apply
        forbidden.append(dict(path=["dec.router", "shared_expert"], violated=None, why="unverifiable for drafts"))
    tied = bool(g.meta.get("entry", {}).get("architecture", {}).get("tied_embeddings"))
    forbidden.append(dict(path=["out.lm_head", "in.embed (tied)"], violated=tied))
    mlp_in = [a for a in rep.get("dec.mlp_input", []) if any(g.local(a, m) for m in rep.get("dec.mlp_norm", [])
                                                          if g.nodes[m]["section"] == g.nodes[a]["section"])]  # fmt: skip
    same = any(g.nodes[a]["section"] == g.nodes[b]["section"] and g.local(a, b)
               for a in mlp_in for b in rep.get("dec.input_norm", []))  # fmt: skip
    forbidden.append(dict(path=["dec.mlp_input", "dec.input_norm (same layer)"], violated=same))
    return out, forbidden


def shared_experts(g):
    """A weighted projection in a routed section that no top-k selection feeds and that is not the router."""
    out = []
    by_sec = defaultdict(list)
    for n, d in g.nodes.items():
        by_sec[d["section"]].append(n)
    for sec, ids in by_sec.items():
        top = [n for n in ids if "topk" in g.nodes[n]["types"]]
        if not top:
            continue
        for n in ids:
            d = g.nodes[n]
            if (
                "projection" in d["types"]
                and not any(g.local(t, n) for t in top)
                and not any(g.local(n, t) for t in top)
            ):
                out.append(n)
    return out


def check_ports(g, rows):
    rep = {k: r["matched"] for k, r in rows.items()}
    res = {}
    attn = set(rep.get("dec.attention", []))
    gate = rep.get("dec.attn_gate", [])
    norm = rep.get("dec.input_norm", [])
    local_norm = lambda x: [nm for nm in norm if g.nodes[nm]["section"] == g.nodes[x]["section"]]  # noqa: E731
    res["dec.attn_gate"] = (
        all(any(g.local(nm, gt, avoid=attn) for nm in local_norm(gt)) for gt in gate) and bool(gate)
    ) or None
    res["dec.rel_proj"] = (
        bool(rep.get("dec.rel_proj"))
        and all(any(g.local(nm, r) for nm in local_norm(r)) for r in rep["dec.rel_proj"])
        or None
    )
    res["dec.sink"] = (
        bool(rep.get("dec.sink")) and all(any(g.local(nm, r) for nm in local_norm(r)) for r in rep["dec.sink"]) or None
    )
    ex = g.meta.get("execution") or {}
    gates = {tuple(sorted(v["messages"]["gates"].values())) for v in ex.get("visits", []) if v.get("messages")}
    res["loop.messages"] = (
        (gates == {("key_message", "mlp_message", "query_message", "value_message")}) if gates else None
    )
    return res


# ---------------------------------------------------------------------------------------------- invariants
def by_section(g):
    out = defaultdict(list)
    for n, d in g.nodes.items():
        out[d["section"]].append(n)
    return out


def layer_sections(g):
    use = g.meta.get("use") or {}
    return {k: v for k, v in use.items()}


def find(g, ids, op=None, **dims):
    return [
        n
        for n in ids
        if (op is None or op in g.nodes[n]["types"]) and all(g.nodes[n]["dims"].get(k) == v for k, v in dims.items())
    ]


def learned_mix(g, ids):
    """Softmax mixing of stored states with a learned query: an attention node whose query is a parameter."""
    return [n for n in ids if "attention" in g.nodes[n]["types"] and g.nodes[n]["attrs"].get("query")]


def invariants_generated(g, pack, rows):
    ex, hy, entry = g.meta["execution"], g.meta["hy"], g.meta["entry"]
    sched = pack["schedule"]
    visits = ex.get("visits", [])
    secs, use = by_section(g), layer_sections(g)
    first, last, passes = sched["loop"]["first"], sched["loop"]["last"], sched["loop"]["passes"]
    out = {}

    def decide(k, ok, why=""):
        out[k] = dict(result="pass" if ok else "fail", why=why)

    count = defaultdict(int)
    for v in visits:
        count[v["layer"]] += 1
    want = {j: passes if first <= j <= last else 1 for j in range(sched["physical_layers"])}
    decide(
        "LOOP-01",
        dict(count) == want and len(visits) == sched["visits"] and len(hy["layers"]) == sched["physical_layers"],
        f"visits per layer {dict(count)}",
    )
    pre = max(v["visit"] for v in visits if v["layer"] == first - 1)
    rs = ex.get("restarts", [])
    decide(
        "LOOP-02",
        bool(rs) and all(r["hidden"] == pre and r["hidden"] != r["visit"] - 1 for r in rs),
        f"restarts restore visit {[r['hidden'] for r in rs]}; state after layer {first - 1} is visit {pre}",
    )
    ok3, starts = bool(rs), [r["visit"] for r in rs]
    for v in visits:
        m = v.get("messages")
        if not m:
            continue
        earlier = [s for s in starts if s <= v["visit"]]
        if not earlier:  # a message before any restart has no previous pass to come from
            ok3 = False
            continue
        start = max(earlier)
        prev = start - (last - first + 1)
        carried = [b for b in m["blocks"] if b != "embedding"] + [m["final"]]
        ok3 &= all(prev <= c < start for c in carried) and len(m["gates"]) == 4
    queries = learned_mix(g, secs.get("loop_state", []))
    decide(
        "LOOP-03",
        ok3 and bool(queries),
        "message sources lie in the previous pass; learned-query attention in loop state"
        if ok3 and queries
        else "message sources or learned-query message attention missing",
    )
    looped = [k for k, ls in use.items() if ls & set(range(first, last + 1)) and k in secs]
    hidden = entry["architecture"]["hidden_size"]
    gates = {k: find(g, secs[k], "projection", out=64, **{"in": 2 * hidden}) for k in looped}
    tanh = {k: [n for n in secs[k] if g.nodes[n]["types"] & {"tanh"} or "tanh" in str(g.nodes[n]["attrs"].get("fn"))
                or "tanh" in str(g.nodes[n]["attrs"].get("post"))] for k in looped}  # fmt: skip
    pass1 = all(not v.get("messages") for v in visits if v["pass"] == 1)
    decide(
        "LOOP-04",
        pass1 and all(gates[k] and tanh[k] for k in looped),
        f"rank-64 gate projections per looped section {[len(gates[k]) for k in looped]}; pass 1 without messages: {pass1}",
    )
    attn_slots = [k for k in looped if any("topk" in g.nodes[n]["types"] for n in secs[k]) is False]
    decide(
        "LOOP-05",
        all(len(gates[k]) == 3 for k in attn_slots) and bool(attn_slots),
        f"gated streams per attention section {[len(gates[k]) for k in attn_slots]}",
    )
    absent = set(sched["attention_input_absent"])
    mixers = {k: learned_mix(g, secs[k]) for k in use if k in secs}
    need = [
        k
        for k in use
        if k in secs and not (use[k] <= absent and not any("topk" in g.nodes[n]["types"] for n in secs[k]))
    ]
    decide(
        "RES-01",
        all(mixers[k] for k in need),
        f"sections without a learned-query block mix: {[k for k in need if not mixers[k]]}",
    )
    boundary = sorted({v["layer"] for v in visits if v["mlp_history"] != v["attention_history"]})
    decide("RES-02", boundary == sched["block_boundaries"], f"boundaries from execution histories {boundary}")
    full_secs = [k for k, ls in use.items() if ls & set(sched["full_attention_layers"]) and k in secs
                 and not any("topk" in g.nodes[n]["types"] for n in secs[k])]  # fmt: skip
    ok = bool(full_secs)
    for k in full_secs:
        main = [n for n in secs[k] if "attention" in g.nodes[n]["types"] and not g.nodes[n]["attrs"].get("query")]
        qkv = [
            p
            for p in find(g, secs[k], "projection", out=3072) + find(g, secs[k], "projection", out=1024)
            if any(g.local(p, m) for m in main)
        ]  # projections that feed the token attention
        norms = {next((p for p in g.nodes[x]["inputs"] if "rmsnorm" in g.nodes[p]["types"]), None) for x in qkv}
        three = len(g.nodes[secs[k][0]]["attrs"].get("query") or [0]) == 3 or any(
            len(g.nodes[n]["attrs"].get("query") or []) == 2 and g.nodes[n]["attrs"]["query"][0] == 3 for n in secs[k]
        )
        ok &= len(qkv) == 3 and len(norms - {None}) == 3 and three
    decide("RES-03", ok, "three query rows and separate input norms for q, k, v in full sections")
    outs = secs.get("output", [])
    mix = learned_mix(g, outs)
    norm = [n for n in outs if "rmsnorm" in g.nodes[n]["types"] and g.nodes[n]["dims"].get("width") == hidden]
    decide(
        "RES-04",
        bool(mix and norm and any(g.reach(a, b) for a in mix for b in norm)),
        "output: learned-query mix then RMSNorm",
    )
    layer_keys = [k for k in use if k in secs]
    post = all(any("conv" in g.nodes[n]["types"] and g.nodes[n]["attrs"].get("cls") and not g.nodes[n]["dims"]
                   for n in secs[k]) for k in layer_keys)  # fmt: skip
    states = ex.get("cache_states", [])
    conv_ch = sorted({(r["channels"], r["kernel"]) for r in states if r["kind"] == "convolution"})
    decide(
        "CONV-01",
        post and (hidden, 4) in conv_ch,
        f"post-sublayer convolutions in every section; state widths {conv_ch}",
    )
    slid = [
        k
        for k, ls in use.items()
        if ls & set(sched["sliding_layers"]) and k in secs and not any("topk" in g.nodes[n]["types"] for n in secs[k])
    ]
    dyn = lambda k: [n for n in secs[k] if g.nodes[n]["op"] == "helper" and any(  # noqa: E731
        "projection" in g.nodes[p]["types"] and g.nodes[p]["dims"].get("in") == hidden and g.nodes[p]["dims"].get("out", 0) < 64
        for p in g.nodes[n]["inputs"])]  # fmt: skip
    decide(
        "CONV-02",
        all(len(dyn(k)) == 2 for k in full_secs) and not any(dyn(k) for k in slid) and (1024, 4) in conv_ch,
        "dynamic taps feed k/v convolutions only on full layers",
    )
    decoder = [n for k in layer_keys for n in secs[k]]
    rope = [n for n in decoder if g.nodes[n]["types"] & {"rope", "rotary"}]
    decide(
        "ATT-01",
        not rope
        and all(
            find(g, secs[k], "projection", out=384)
            for k in layer_keys
            if not any("topk" in g.nodes[n]["types"] for n in secs[k])
            and k not in [x for x in layer_keys if use[x] <= absent and False]
        ),
        f"rope nodes in decoder: {rope}",
    )
    ports = check_ports(g, rows)
    sinks = all(
        find(g, secs[k], "projection", out=entry["architecture"]["num_attention_heads"]) for k in full_secs + slid
    )
    decide(
        "ATT-02",
        bool(sinks and ports.get("dec.attn_gate")),
        f"sink projections everywhere: {sinks}; gate from q-side input: {ports.get('dec.attn_gate')}",
    )
    full_from_cache = sorted({r["layer"] for r in states if r["kind"] == "kv" and r["window"] is None})
    win = {r["window"] for r in states if r["kind"] == "kv" and r["window"] is not None}
    a = entry["architecture"]
    decide(
        "ATT-03",
        full_from_cache == sched["full_attention_layers"]
        and win <= {1023, 1024}
        and (a["num_attention_heads"], a["num_kv_heads"], a["head_dim"]) == (24, 8, 128),
        f"full layers {full_from_cache}, windows {win}",
    )
    ok4, notes = True, []
    for k in full_secs + slid:
        main = [n for n in secs[k] if "attention" in g.nodes[n]["types"] and not g.nodes[n]["attrs"].get("query")]
        q = [p for p in find(g, secs[k], "projection", out=3072) if any(g.local(p, m) for m in main)]
        kp = [p for p in find(g, secs[k], "projection", out=1024) if any(g.local(p, m) for m in main)]

        def clip_after(src, ids=secs[k]):
            return [c for c in ids if "l2_clip" in g.nodes[c]["types"] and any(g.local(x, c) for x in src)]

        def learned(c):  # a learned scale: the clip module's own parameter, or a product before it
            return bool(g.nodes[c]["attrs"].get("shape")) or any(
                "multiply" in g.nodes[p]["types"] for p in g.nodes[c]["inputs"]
            )

        qc, kc = clip_after(q), clip_after(kp)
        cache = [n for n in secs[k] if "cache" in g.nodes[n]["types"]]
        vn = [n for n in secs[k] if "rmsnorm" in g.nodes[n]["types"] and not g.nodes[n]["dims"]
              and any(g.local(n, c) for c in cache) and not any(n in kc for _ in [0])]  # fmt: skip
        k_only = [c for c in kc if c not in qc]
        good = (
            bool(qc)
            and all(learned(c) for c in qc[:1])
            and bool(k_only)
            and not any(learned(c) for c in k_only[:1])
            and bool(vn)
        )
        ok4 &= good
        if not good:
            notes.append(k)
    decide(
        "ATT-04", ok4, f"q scaled then clipped, k clipped without scale, weightless v norm; failing sections {notes}"
    )
    logs = {k: [n for n in secs[k] if "log_scale" in g.nodes[n]["types"]] for k in full_secs + slid}
    decide(
        "ATT-05", all(logs[k] for k in full_secs) and not any(logs[k] for k in slid), "log scale on full sections only"
    )
    moe = [k for k in layer_keys if any("topk" in g.nodes[n]["types"] for n in secs[k])]
    good = True
    for k in moe:
        ids = secs[k]
        sig = [n for n in ids if g.nodes[n]["attrs"].get("fn") == "sigmoid" or "sigmoid" in g.nodes[n]["types"]]
        top = [n for n in ids if "topk" in g.nodes[n]["types"]]
        gath = [n for n in ids if "gather" in g.nodes[n]["types"] and set(g.nodes[n]["inputs"]) & set(sig)]
        div = [n for n in ids if "divide" in g.nodes[n]["types"] and "scaling" in str(g.nodes[n]["attrs"].get("post"))]
        biased = any("bias" in str(g.nodes[s]["attrs"].get("post")) for s in sig)
        soft = [n for n in ids if g.nodes[n]["types"] & {"softmax", "score_softmax"}]
        good &= bool(sig and top and gath and div and biased) and not soft
    decide(
        "MOE-01",
        good and not shared_experts(g),
        "sigmoid scores, biased selection, unbiased gathered weights, normalized and scaled; no shared expert",
    )
    width = a.get("moe_expert_intermediate")
    acts = [n for k in moe for n in secs[k] if g.nodes[n]["types"] & {"activation", "multiply"}]
    decide("MOE-02", width == 1152 and bool(acts) and moe_activation_ok(g, moe, secs), f"expert width {width}")
    prov = g.meta.get("provenance") or {}
    formats = (prov.get("parameters") or {}).get("expert_formats")
    decide("MOE-03", formats == {"NVFP4": 40, "MXFP8": 8}, f"expert tensor groups by format {formats}")
    head = rows["out.lm_head"]["matched"] or []
    decide(
        "OUT-01",
        rows["in.embed_norm"]["status"] == "matched"
        and not a.get("tied_embeddings")
        and a.get("unpadded_vocab_size") == 200058
        and rows["out.softcap"]["status"] == "matched",
        f"embedding norm {rows['in.embed_norm']['status']}, head {head}, softcap {rows['out.softcap']['status']}",
    )
    vis_ops = [k for k in rows if k.startswith("vis.") and k != "vis.preprocess"]
    decide(
        "VIS-01",
        all(rows[k]["status"] == "matched" for k in vis_ops),
        f"vision ops not matched: {[k for k in vis_ops if rows[k]['status'] != 'matched']}",
    )
    image = rows["vis.preprocess"]
    expected_tile = next(
        op["dims"]["tile_px"] for op in pack["operations"]["operations"] if op["id"] == "vis.preprocess"
    )
    tile_ok = image["status"] == "matched" and all(
        g.nodes[n]["attrs"].get(axis) == expected_tile for n in image["matched"] for axis in ("height", "width")
    )
    decide("VIS-02", tile_ok, f"processor {image['status']}, expected square tile {expected_tile}")
    slots = {s for r in states for s in r["slots"]}
    per_slot = defaultdict(int)
    for r in states:
        if r["kind"] == "convolution":
            for s in r["slots"]:
                per_slot[s] += 1
    sliding_slots = {s for r in states if r["kind"] == "kv" and r["window"] for s in r["slots"]}
    decide(
        "CACHE-01",
        len(slots) == 48
        and entry["reader"]["cache"]["grow"] == 32768
        and len(sliding_slots) == 40
        and set(per_slot.values()) == {4},
        f"{len(slots)} cache layers, {len(sliding_slots)} windowed, conv states per layer {set(per_slot.values())}",
    )
    dr = g.meta.get("drafter") or {}
    dsecs = [k for k in secs if k.startswith("draft")]
    decide(
        "MTP-01",
        dr.get("layers") == 3
        and dr.get("block_size") == 8
        and dr.get("target_taps") == [5, 23, 41]
        and dr.get("final_tap") == 48
        and a.get("params_mtp") == 317897872
        and a["params_total"] == 26388638208
        and bool(dsecs),
        "drafter summary and sections",
    )
    pins = pack["evidence_rules"]["pinned"].values()
    pinned = all(
        any("/" + rev + "/" in n["url"] for rev in pins)
        and 0 <= n["lines"][1] - n["lines"][0] < MAX_SPAN
        and n["url"].endswith("#L%d-L%d" % n["lines"])
        for n in g.nodes.values()
    )
    decide("EVID-01", pinned, "every node cites a pinned file within 60 lines")
    unc = " ".join(dr.get("uncertain", [])).lower()
    causal_marked = dr.get("causal") is None or "causal" in unc
    tap_marked = "tap" in unc
    decide(
        "EVID-02",
        causal_marked and tap_marked,
        f"causality stated as {dr.get('causal')}; marked uncertain: {causal_marked}; tap meaning marked: {tap_marked}",
    )
    return out


def moe_activation_ok(g, moe, secs):
    """The expert path multiplies two different nonlinearities (gate and up), each read from its module code."""
    ok = bool(moe)
    for k in moe:
        joins = []
        for n in secs[k]:
            d = g.nodes[n]
            if "multiply" not in d["types"]:
                continue
            fns = [g.nodes[p]["attrs"].get("fn") for p in d["inputs"] if "activation" in g.nodes[p]["types"]]
            if len(fns) == 2 and len(set(fns)) == 2:
                joins.append(sorted(fns))
        ok &= bool(joins) and all("silu" not in j for j in joins)
    return ok


def invariants_draft(g, pack, rows, review=None):
    sched, s = pack["schedule"], g.meta.get("schedule") or {}
    out = {
        k: dict(result="unverifiable", why="not decidable from this output's structure")
        for k in pack["invariants"]["invariants"]
    }
    if s:
        order = s.get("visit_order", [])
        count = defaultdict(int)
        for j in order:
            count[j] += 1
        first, last, passes = sched["loop"]["first"], sched["loop"]["last"], sched["loop"]["passes"]
        want = {j: passes if first <= j <= last else 1 for j in range(sched["physical_layers"])}
        out["LOOP-01"] = dict(result="pass" if dict(count) == want else "fail", why=f"visit order of {len(order)}")
        rs = s.get("restarts", [])
        pre = max(i for i, j in enumerate(order) if j == first - 1) if order else None
        out["LOOP-02"] = dict(
            result="pass" if rs and all(r["hidden"] == pre for r in rs) else "fail", why=str([r["hidden"] for r in rs])
        )
        edges = [e for e in (review or {}).get("issues", []) if e.startswith("previous-pass edge")]
        ok = rs and all(r["previous_final"] == r["visit"] - 1 for r in rs) and not edges
        out["LOOP-03"] = dict(result="pass" if ok else "fail", why="; ".join(edges) or "schedule")
        out["ATT-03"] = dict(
            result="pass" if s.get("full_attention_layers") == sched["full_attention_layers"] else "fail",
            why=str(s.get("full_attention_layers")),
        )
    rope = [n for n, d in g.nodes.items() if d["types"] & {"rope", "rotary"} and d["scope"] - {"vision", "mtp"}]
    if rows["dec.rel_proj"]["status"] == "matched" or rope:
        out["ATT-01"] = dict(
            result="pass" if not rope and rows["dec.rel_proj"]["status"] == "matched" else "fail",
            why=f"rope typed nodes {rope}",
        )
    blocking = [k for k, r in rows.items() if r["severity"] == "blocking"]
    long = [n for n, d in g.nodes.items() if d["lines"][1] - d["lines"][0] >= MAX_SPAN]
    out["EVID-01"] = dict(
        result="pass" if not long and all(rows[k]["status"] == "matched" for k in blocking) else "fail",
        why=f"over-long citations {long[:5]}; blocking ops outside windows {[k for k in blocking if rows[k]['status'] != 'matched']}",
    )
    return out


# ---------------------------------------------------------------------------------------------- numbers and cache
def numbers_generated(g, pack):
    e = g.meta["entry"]
    a, r = e["architecture"], e["reader"]
    n = pack["numbers"]["exact"]
    got = dict(main_logical_parameters=a["params_total"], vision_parameters=a.get("params_vision"),
               text_logical_parameters=a["params_total"] - a.get("params_vision", 0), mtp_parameters=a.get("params_mtp"),
               stored_including_mtp=a.get("params_stored"), unique_weights_touched_per_token=a.get("params_active"),
               lm_head_padding_rows=a["vocab_size"] - a["unpadded_vocab_size"],
               effective_with_passes=a.get("weight_applications_per_token"))  # fmt: skip
    want = dict(n, effective_with_passes=pack["numbers"]["accepted_conventions"]["effective_with_passes"][0])
    rows = {k: dict(generated=got[k], expected=want[k], match=got[k] == want[k]) for k in got}
    attached = (
        r["params"]["total"] == a["params_total"]
        and r["params"].get("active") == a.get("params_active")
        and r["params"].get("mtp") == a.get("params_mtp")
        and r["params"]["total"] + (a.get("params_mtp") or 0) == a.get("params_stored")
    )
    rows["components"] = dict(
        generated="main excludes MTP; active excludes MTP" if attached else "mismatch",
        expected="separate",
        match=attached,
    )
    return rows


def cache_generated(g, pack):
    c = g.meta["entry"]["reader"]["cache"]
    spec = pack["cache"]["numbers"]
    total = lambda t: c["fixed"] + c["grow"] * t + c["window_full"] * min(1, t / c["window"])  # noqa: E731
    rows = dict(
        growth=dict(generated=c["grow"], expected=spec["growth_bytes_per_token_after_window"]),
        sliding_fixed=dict(generated=c["window_full"], expected=spec["sliding_fixed_bytes"]),
        conv_fixed=dict(generated=c["fixed"], expected=spec["conv_fixed_bytes_transformers"]),
    )
    for t, want in spec["totals_transformers"].items():
        rows[f"total@{t}"] = dict(generated=round(total(int(t))), expected=want)
    states = g.meta["execution"].get("cache_states", [])
    for st in pack["cache"]["states"]:
        if "channels" in st:
            hit = [
                r
                for r in states
                if r["kind"] == "convolution" and r["channels"] == st["channels"] and r["kernel"] == st["kernel"]
            ]
            per = defaultdict(int)
            for r in hit:
                per[r["state"]] += len(r["slots"])
            rows[st["name"]] = dict(generated=sorted(per.values()), expected=st["visits"])
            rows[st["name"]]["match"] = any(v == st["visits"] for v in per.values())
        else:
            grows = st["grows"]
            hit = [r for r in states if r["kind"] == "kv" and (r["window"] is None) == grows]
            slots = {s for r in hit for s in r["slots"]}
            per_token = {r["per_token_bytes"] * 2 for r in hit}
            rows[st["name"]] = dict(
                generated=dict(visits=len(slots), per_token=sorted(per_token)),
                expected=dict(visits=st["visits"], per_token=[st["per_token_bytes"]]),
            )
            rows[st["name"]]["match"] = len(slots) == st["visits"] and per_token == {st["per_token_bytes"]}
    for k, v in rows.items():
        v.setdefault("match", v["generated"] == v["expected"])
    return rows


# ---------------------------------------------------------------------------------------------- negatives
def _sec(doc):
    return doc["models"][0]["graph"]["hybrid"]["sections"]


def _layer_keys(doc):
    return {k for row in doc["models"][0]["graph"]["hybrid"]["layers"] for k in row}


def _drop(sec, pred):
    """Remove nodes and connect their consumers to the removed node's inputs."""
    gone = {n["n"]: n["from"] for n in sec["nodes"] if pred(n)}
    sec["nodes"] = [n for n in sec["nodes"] if n["n"] not in gone]
    for n in sec["nodes"]:
        new = []
        for e in n["from"]:
            new += gone.get(e["n"], [e])
        n["from"] = [e for i, e in enumerate(new) if e not in new[:i]]


def _is(n, op, **attrs):
    s = n["source"]
    return s["op"] == op and all(
        (s["attrs"].get(k) if k != "shape0" else (s["attrs"].get("shape") or [None])[0]) == v for k, v in attrs.items()
    )


def mutate(doc, mid):
    d = copy.deepcopy(doc)
    m = d["models"][0]
    hy, a, secs = m["graph"]["hybrid"], m["architecture"], _sec(d)
    ex = hy["execution"]
    layer = _layer_keys(d)
    attn_secs = [k for k in layer if not any(n["source"]["op"] == "topk" for n in secs[k]["nodes"])]
    full = [k for k in attn_secs if any(_is(n, "log_scale") for n in secs[k]["nodes"])]
    if mid == "N01":
        for k in layer:
            _drop(secs[k], lambda n: _is(n, "attention") and n["source"]["attrs"].get("query"))
        for k, sec in secs.items():  # reference-style labels do not change any decision
            names = {n["n"]: f"{k}.op{i}" for i, n in enumerate(sec["nodes"])}
            for n in sec["nodes"]:
                n["n"] = names[n["n"]]
                n["from"] = [dict(e, n=names.get(e["n"], e["n"])) for e in n["from"]]
    elif mid == "N02":
        for r in ex["restarts"]:
            r["hidden"] = r["visit"] - 1
            ex["visits"][r["visit"]]["hidden"] = r["visit"] - 1
    elif mid == "N03":
        for v in ex["visits"]:
            if v.get("messages"):
                v["messages"]["final"], v["messages"]["blocks"] = v["visit"], [v["visit"] - 1]
    elif mid == "N04":
        gates = next(v["messages"] for v in ex["visits"] if v.get("messages"))
        for v in ex["visits"]:
            if v["pass"] == 1 and 6 <= v["layer"] <= 17:
                v["messages"] = copy.deepcopy(gates)
    elif mid == "N05":
        for k in attn_secs:
            q = next((n for n in secs[k]["nodes"] if _is(n, "projection", shape0=3072)), None)
            if q is None:
                continue
            rope = dict(copy.deepcopy(q), n="RoPE", op="rope")
            rope["source"] = dict(q["source"], op="rope", attrs={})
            rope["from"] = [dict(n=q["n"])]
            secs[k]["nodes"].append(rope)
            for n in secs[k]["nodes"]:
                if _is(n, "attention") and not n["source"]["attrs"].get("query"):
                    n["from"].append(dict(n="RoPE"))
    elif mid == "N06":
        for k in attn_secs:
            _drop(secs[k], lambda n: _is(n, "projection", shape0=a["num_attention_heads"]))
    elif mid == "N07":
        for k in attn_secs:
            att = next(
                (n["n"] for n in secs[k]["nodes"] if _is(n, "attention") and not n["source"]["attrs"].get("query")),
                None,
            )
            for n in secs[k]["nodes"]:
                if _is(n, "projection", shape0=3072) and any(
                    x["source"]["op"] == "sigmoid" and any(e["n"] == n["n"] for e in x["from"])
                    for x in secs[k]["nodes"]
                ):
                    n["from"] = [dict(n=att)]
    elif mid == "N08":
        for r in ex["cache_states"]:
            if r["kind"] == "kv":
                r["window"] = None if r["layer"] in (6, 12, 18) else 1023
    elif mid == "N09":
        for k in layer - set(attn_secs):
            for n in secs[k]["nodes"]:
                if _is(n, "activation") and n["source"]["attrs"].get("fn") in ("situ", "softcap"):
                    n["source"]["attrs"]["fn"] = "silu" if n["source"]["attrs"]["fn"] == "situ" else "identity"
    elif mid == "N10":
        for k in layer - set(attn_secs):
            for n in secs[k]["nodes"]:
                if _is(n, "activation", fn="sigmoid"):
                    n["source"]["op"], n["source"]["attrs"]["fn"] = "score_softmax", "softmax"
    elif mid == "N11":
        for k in layer - set(attn_secs):
            norm = next(n for n in secs[k]["nodes"] if _is(n, "rmsnorm") and n["source"]["attrs"].get("shape"))
            sh = copy.deepcopy(norm)
            sh["n"], sh["source"]["op"], sh["source"]["attrs"] = "Shared expert", "projection", {"shape": [2304, 2304]}
            sh["from"] = [dict(n=norm["n"])]
            secs[k]["nodes"].append(sh)
    elif mid == "N12":
        a["tied_embeddings"] = True
    elif mid == "N13":
        _drop(
            secs["input"],
            lambda n: (
                _is(n, "rmsnorm")
                and n["source"]["lines"][0] <= 1335
                and n["source"]["lines"][1] >= 834
                and "inkling2_loop" in n["source"]["file"]
                and n["source"]["attrs"].get("shape") == [a["hidden_size"]]
            ),
        )
    elif mid == "N14":
        for k in layer:
            _drop(secs[k], lambda n: _is(n, "conv") and not n["source"]["attrs"].get("shape"))
    elif mid == "N15":
        for k in full:
            _drop(secs[k], lambda n: _is(n, "projection") and (n["source"]["attrs"].get("shape") or [99])[0] < 64)
    elif mid == "N16":
        for k in attn_secs:
            for n in secs[k]["nodes"]:
                if (
                    _is(n, "rmsnorm")
                    and not n["source"]["attrs"].get("shape")
                    and any(
                        x["source"]["op"] == "cache" and any(e["n"] == n["n"] for e in x["from"])
                        for x in secs[k]["nodes"]
                    )
                ):
                    n["source"]["attrs"]["shape"] = [128]
    elif mid == "N17":
        for k in full:
            for n in list(secs[k]["nodes"]):
                if _is(n, "log_scale"):
                    n["source"]["op"] = "l2_clip"
    elif mid == "N18":
        for r in ex["cache_states"]:
            r["slots"] = [r["layer"]]
    elif mid == "N19":
        m["reader"]["cache"]["grow"] = 196608
    elif mid == "N20":
        a["params_vision"] = 0
    elif mid == "N21":
        a["params_active"] += a["params_mtp"]
        m["reader"]["params"]["active"] += a["params_mtp"]
    elif mid == "N22":
        a["params_total"] -= 24461180928 // 2
        m["reader"]["params"]["total"] = a["params_total"]
    elif mid == "N23":
        for k in full:
            q = next(
                n["n"]
                for n in secs[k]["nodes"]
                if _is(n, "rmsnorm")
                and any(
                    _is(x, "projection", shape0=3072) and any(e["n"] == n["n"] for e in x["from"])
                    for x in secs[k]["nodes"]
                )
            )
            for n in secs[k]["nodes"]:
                if _is(n, "projection", shape0=1024):
                    n["from"] = [dict(n=q)]
    elif mid == "N24":
        _drop(secs["output"], lambda n: _is(n, "attention"))
    elif mid == "N25":
        for k in secs:
            if k == "vision_encoder_layer" or k == "input":
                _drop(
                    secs[k], lambda n: n["source"]["op"] in ("rope", "rope_tables") or "rotary" in n["source"]["name"]
                )
    elif mid == "N26":
        n = secs["output"]["nodes"][-1]
        n["source"]["lines"] = [1, 900]
        n["cite"]["url"] = n["cite"]["url"].split("#")[0] + "#L1-L900"
    elif mid == "N27":
        n = next(x for x in secs["output"]["nodes"] if "c7965fa96761e91b547751dadd3c65fb6d50dbb3" in x["cite"]["url"])
        n["cite"]["url"] = n["cite"]["url"].replace(
            "c7965fa96761e91b547751dadd3c65fb6d50dbb3", "0123456789abcdef0123456789abcdef01234567"
        )
    elif mid == "N28":
        for k in [k for k in secs if k.startswith("draft")]:
            del secs[k]
        hy["drafter"]["layers"] = 1
    elif mid == "N29":
        hy["drafter"]["causal"] = True
        hy["drafter"]["uncertain"] = [u for u in hy["drafter"]["uncertain"] if "causal" not in u.lower()]
    elif mid == "N30":
        for v in ex["visits"]:
            v["mlp_history"] = v["attention_history"] + ([v["hidden"]] if v["layer"] % 4 == 0 else [])
    return d


SUPPLEMENTARY_VERSION = "supplementary-v1"  # 6E.0 additions; frozen criteria and their results are unchanged


def supplementary_vision_rope(g, ops):
    """9C: when the pinned vision implementation applies a rotary embedding, the generated vision scope must draw
    one. The requirement comes from the static trace of the pinned code, never from the evaluation pack."""
    files = {d["file"] for d in g.nodes.values() if "vision" in d["scope"]}
    sites = sorted({(f, lo, hi) for f in files for lo, hi, op, kind, _ in ops.get(f, []) if "rope" in (op, kind)})
    drawn = sorted(n for n, d in g.nodes.items() if "vision" in d["scope"] and d["types"] & {"rope", "rotary"})
    return dict(id="SUPP-VIS-ROPE", version=SUPPLEMENTARY_VERSION, required=bool(sites),
                code_sites=[f"{f}:{lo}-{hi}" for f, lo, hi in sites], drawn=drawn,
                result="pass" if drawn or not sites else "fail")  # fmt: skip


def evaluate_generated(doc, pack, ops, spans, prov):
    g = from_generated(doc, ops, spans, pack["schedule"])
    g.meta["provenance"] = prov
    rows = match_operations(g, pack)
    inv = invariants_generated(g, pack, rows)
    nums = numbers_generated(g, pack)
    return g, rows, inv, nums


def negatives(doc, pack, ops, spans, prov, base_inv, base_nums, baseline, contract):
    out = []
    for mt in pack["negatives"]["mutations"]:
        d = mutate(doc, mt["id"])
        mg, mr, inv, nums = evaluate_generated(d, pack, ops, spans, prov)
        target = mt["must_fail"]
        if target == "numbers":
            failed = [k for k, v in nums.items() if not v["match"]]
            ok, base_ok = bool(failed), all(v["match"] for v in base_nums.values())
            reason = failed
        else:
            ok, base_ok = inv[target]["result"] != "pass", base_inv[target]["result"] == "pass"
            reason = inv[target]["why"]
        frozen_detected = ok and base_ok
        if target in baseline:
            base_ok = baseline[target]["adjudicated"] == "pass"
            if target == "VIS-01":
                reason = vision_gaps(mr, adjudicate(mg, mr, pack, ops))
                ok = bool(reason)
            elif target == "EVID-02":
                reason = evid02_adjudication(mg, contract, inv)
                ok = reason["adjudicated"] == "fail"
        ok = ok and d != doc
        changed = sorted(k for k in inv if inv[k]["result"] != base_inv[k]["result"])
        out.append(
            dict(
                id=mt["id"],
                mutation=mt["mutation"],
                must_fail=target,
                fails=ok,
                baseline_passes=base_ok,
                frozen_detected=frozen_detected,
                right_reason=ok and base_ok,
                reason=reason,
                other_changes=[c for c in changed if c != target],
            )
        )
    return out


# ---------------------------------------------------------------------------------------------- adjudication
def adjudicate(g, rows, pack, ops_index):
    """Operations the frozen criteria leave unmatched although a correctly typed node in scope draws the same
    operation: the window holds the node's callee or definition, a frame of its call path, or lies next to its
    citation (within one line, a window drawn one line off). Reported beside, never instead of, the frozen result."""
    out = {}
    sched = pack["schedule"]
    for op in pack["operations"]["operations"]:
        r = rows[op["id"]]
        if r["status"] in ("matched", "defect"):
            continue
        want = layer_scope(op["layers"], sched)
        best = None
        for n in g.nodes.values():
            if not n["types"] & set(op["accepted_types"]) or not (
                n["scope"] & want or {"input", "output", "loop"} & n["scope"] & want
            ):
                continue
            if any(c == n["id"] for c in sum((rr["matched"] for rr in rows.values()), [])):
                continue  # already the frozen match of another operation
            if any(key in op["dims"] and op["dims"][key] != value for key, value in n["dims"].items()):
                continue
            a, b = n["lines"]
            if not 0 < a <= b or b - a >= MAX_SPAN:
                continue
            evidence = []
            for f, lo, hi in windows(op):
                if f != n["file"]:
                    continue
                span = n["attrs"].get("callee_span")
                if span and span[0] <= hi and span[1] >= lo:
                    evidence.append(f"window {lo}-{hi} lies in the called code {span[0]}-{span[1]}")
                d = n["attrs"].get("defined")
                if d and d[0] <= hi and d[1] >= lo:
                    evidence.append(f"window {lo}-{hi} holds the module definition at {d[0]}-{d[1]}")
                for site in n["attrs"].get("sites") or []:
                    if Path(site[0]).name == f and site[1] <= hi and site[2] >= lo:
                        evidence.append(f"window {lo}-{hi} holds call-path frame {site[1]}-{site[2]}")
                        break
                if (
                    min(abs(a - hi), abs(lo - b)) == 1
                    and not (lo <= b and hi >= a)
                    and code_types(ops_index, f, a, b).intersection(op["accepted_types"])
                    and not code_types(ops_index, f, lo, hi).intersection(op["accepted_types"])
                ):
                    evidence.append(f"citation {a}-{b} is next to window {lo}-{hi}")
            if evidence:
                if best is None:
                    best = dict(
                        frozen=r["status"], adjudicated="matched", node=n["id"], nodes=[], evidence=evidence[:2]
                    )
                best["nodes"].append(n["id"])
        if best:
            out[op["id"]] = best
    return out


def mask_contract(packet):
    """Independently check explicit config, ternary and both runtime dispatch paths."""
    values = []
    selectors = {}
    calls = {}
    for entry in yaml.safe_load(packet.read_bytes())["drafter_sources"]:
        data = (ROOT / entry["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError("changed draft evidence")
        tree = ast.parse(data)
        for item in ast.walk(tree):
            if (
                isinstance(item, ast.keyword)
                and item.arg == "is_causal"
                and isinstance(item.value, ast.Constant)
                and type(item.value.value) is bool
            ):
                values.append((item.value.value, entry["url"], item.lineno))
            if not isinstance(item, ast.FunctionDef):
                continue
            for n in ast.walk(item):
                if (
                    isinstance(n, ast.IfExp)
                    and isinstance(n.test, ast.Name)
                    and isinstance(n.body, ast.Attribute)
                    and isinstance(n.orelse, ast.Attribute)
                ):
                    if (n.body.attr, n.orelse.attr) == ("DECODER", "ENCODER_ONLY") and any(
                        isinstance(x, ast.Assign)
                        and ast.unparse(x.targets[0]) == n.test.id
                        and isinstance(x.value, ast.Call)
                        and ast.unparse(x.value.func) == "getattr"
                        and len(x.value.args) >= 2
                        and isinstance(x.value.args[1], ast.Constant)
                        and x.value.args[1].value == "is_causal"
                        for x in ast.walk(item)
                    ):
                        selectors[item.name] = (entry["url"], n.lineno)
                if (
                    isinstance(n, ast.If)
                    and isinstance(n.test, ast.Compare)
                    and len(n.test.comparators) == 1
                    and isinstance(n.test.comparators[0], ast.Constant)
                ):
                    for stmt in n.body:
                        if (
                            isinstance(stmt, ast.Return)
                            and isinstance(stmt.value, ast.Tuple)
                            and isinstance(stmt.value.elts[-1], ast.Call)
                        ):
                            calls.setdefault(ast.unparse(stmt.value.elts[-1].func), set()).add(
                                n.test.comparators[0].value
                            )
    ((expected, url, line),) = values
    ((selector, site),) = [
        (name, location)
        for name, location in selectors.items()
        if {"sliding_attention", "full_attention"} <= calls.get(name, set())
    ]
    return dict(expected=expected, config=f"{url}#L{line}", dispatch=f"{site[0]}#L{site[1]}", selector=selector)


def evid02_adjudication(g, contract, inv):
    draft = g.meta["drafter"]
    uncertain = " ".join(draft.get("uncertain", [])).lower()
    src = draft.get("causal_source", {})
    file, line = contract["dispatch"].rsplit("#L", 1)
    lo, hi = src.get("lines", (0, 0))
    ok = (
        draft.get("causal") is contract["expected"]
        and "tap" in uncertain
        and draft.get("explicit_causality") is True
        and src.get("file") == Path(file).name
        and lo <= int(line) <= hi
        and hi - lo < MAX_SPAN
    )
    return dict(
        frozen=inv["EVID-02"]["result"],
        adjudicated="pass" if ok else "fail",
        evidence=contract,
        declared=draft.get("causal"),
        still_uncertain=draft.get("uncertain", []),
    )


def vision_gaps(rows, adj):
    return [
        key
        for key, r in rows.items()
        if key.startswith("vis.") and key != "vis.preprocess" and r["status"] != "matched" and key not in adj
    ]


# ---------------------------------------------------------------------------------------------- outputs and main
def hydrogen_graphs(ops, spans, model_spans=()):
    import inkling_review

    files = {}
    for label, e in json.loads((EXCHANGE / "inputs.json").read_text()).items():
        files[label] = Path(e["path"]).name.split("__")[-1]
    files["decoder"] = "modeling_inkling2_loop.py"
    original = json.loads(ORIGINAL.read_text())
    g0 = from_draft("original", original["nodes"], {"decoder": files["decoder"]}, ops, spans, model_spans=model_spans)
    trace = json.loads(subprocess.run([sys.executable, "-B", "-c", (
        "import sys,json;sys.path[:0]=['tools','reader','src'];import arch_generate as g;"
        f"print(json.dumps(g.main('{ANALYSIS}','/dev/null',analysis=True),default=str))")],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout)  # fmt: skip
    trace = json.loads(json.dumps(trace))
    review = inkling_review.review(EXCHANGE, trace)
    patch = json.loads((EXCHANGE / "response.json").read_text())
    prior = {n["id"]: dict(n, source="decoder") for n in original["nodes"]}
    for k in patch["remove"]:
        prior.pop(k, None)
    prior.update({n["id"]: n for n in patch["nodes"]})
    raw_files = dict(files)  # raw citations: labels exactly as emitted (an unknown label cites no supplied file)
    raw_nodes = [dict(n, source=n["source"] if n["source"] in raw_files else "__unknown__") for n in prior.values()]
    g_raw = from_draft("corrected (raw citations)", raw_nodes, raw_files | {"__unknown__": "__unknown__"}, ops, spans,
                       patch["schedule"], model_spans)  # fmt: skip
    g_rep = from_draft("corrected (repaired citations)", review["merged_nodes"], files, ops, spans, review["schedule"],
                       model_spans)  # fmt: skip
    return g0, g_raw, g_rep, review


def determinism():
    digests = []
    for i in range(2):
        out = Path(f"/tmp/arch-eval-det-{i}.yaml") if False else ROOT / f"build/6d6e9/det-{i}.yaml"
        subprocess.run([sys.executable, "-B", "tools/arch_generate.py", str(PACKET), str(out)], cwd=ROOT, check=True,
                       capture_output=True, env={"PYTHONHASHSEED": str(1000 + i), "PATH": "/usr/bin:/bin"})  # fmt: skip
        digests.append(hashlib.sha256(out.read_bytes()).hexdigest())
        out.unlink()
        out.with_suffix(".provenance.json").unlink()
    return dict(
        processes=2,
        hash_seeds=[1000, 1001],
        digests=digests,
        identical=len(set(digests)) == 1,
        matches_saved=digests[0] == hashlib.sha256(GENERATED.read_bytes()).hexdigest(),
    )


def main(out_path):
    pack = load_pack()
    ops, spans, _, model_spans = oracle()
    doc = yaml.safe_load(GENERATED.read_text())
    prov = json.loads(GENERATED.with_suffix(".provenance.json").read_text())
    g, rows, inv, nums = evaluate_generated(doc, pack, ops, spans, prov)
    loose = match_operations(g, pack, strict=False)
    paths, forbidden = check_paths(g, pack, rows)
    contract = mask_contract(PACKET)
    result = dict(
        pack=dict(manifest_prefix=PACK_DIGEST, files=sorted(p.name for p in PACK.glob("*.yaml"))),
        generated=dict(
            file=str(GENERATED.relative_to(ROOT)),
            sha256=hashlib.sha256(GENERATED.read_bytes()).hexdigest(),
            operations=summarize_ops(rows),
            operations_class_aware=summarize_ops(loose),
            operation_rows={
                k: dict(status=v["status"], matched=v["matched"], dim_defects=v["dim_defects"]) for k, v in rows.items()
            },
            invariants=inv,
            paths=dict(required=sum(p["ok"] for p in paths), of=len(paths), broken=[p for p in paths if not p["ok"]]),
            forbidden=forbidden,
            ports=check_ports(g, rows),
            numbers=nums,
            cache=cache_generated(g, pack),
            adjudicated=dict(operations=adjudicate(g, rows, pack, ops), EVID_02=evid02_adjudication(g, contract, inv)),
        ),
    )
    adj = result["generated"]["adjudicated"]
    unresolved = vision_gaps(rows, adj["operations"])
    adj["invariants"] = {
        "VIS-01": dict(
            frozen=inv["VIS-01"]["result"],
            adjudicated="pass" if not unresolved else "fail",
            why=f"vision ops neither matched nor adjudicated: {unresolved}",
        ),
        "EVID-02": dict(
            frozen=inv["EVID-02"]["result"],
            adjudicated=adj["EVID_02"]["adjudicated"],
            why="draft-layer causality is fixed by the pinned SGLang configuration builder",
        ),
    }
    result["generated"]["negatives"] = negatives(doc, pack, ops, spans, prov, inv, nums, adj["invariants"], contract)
    # Versioned supplementary checks, reported apart from the frozen results and never folded into their totals.
    without_rope = mutate(copy.deepcopy(doc), "N25")
    result["supplementary"] = dict(
        version=SUPPLEMENTARY_VERSION,
        generated=supplementary_vision_rope(g, ops),
        vision_rope_removed=supplementary_vision_rope(evaluate_generated(without_rope, pack, ops, spans, prov)[0], ops),
    )
    g0, g_raw, g_rep, review = hydrogen_graphs(ops, spans, model_spans)
    for key, h, rv in (
        ("hydrogen_original", g0, None),
        ("hydrogen_corrected_raw", g_raw, review),
        ("hydrogen_corrected_repaired", g_rep, review),
    ):
        hr = match_operations(h, pack)
        hp, hf = check_paths(h, pack, hr)
        result[key] = dict(operations=summarize_ops(hr), operation_rows={k: v["status"] for k, v in hr.items()},
                           invariants=invariants_draft(h, pack, hr, rv),
                           paths=dict(required=sum(p["ok"] for p in hp), of=len(hp)), forbidden=hf,
                           adjudicated=adjudicate(h, hr, pack, ops))  # fmt: skip
    result["hydrogen_review"] = dict(issues=review["issues"], citation_repairs=len(review["citation_repairs"]),
                                     raw_citation_errors=len(review["raw_citations"]))  # fmt: skip
    result["determinism"] = determinism()
    blocking = {k for k, v in pack["invariants"]["invariants"].items() if v["severity"] == "blocking"}
    gi = result["generated"]["invariants"]
    result["generated"]["blocking_defects"] = sorted(
        [k for k in blocking if gi[k]["result"] != "pass"]
        + result["generated"]["operations"]["blocking_missing"]
        + [f"path {p['path'][0]}→{p['path'][-1]}" for p in paths if not p["ok"]]
        + [f"forbidden {f['path']}" for f in forbidden if f["violated"]]
        + [f"number {k}" for k, v in nums.items() if not v["match"]]
    )
    adj_rows = copy.deepcopy(rows)
    for k, a_ in adj["operations"].items():
        adj_rows[k]["status"], adj_rows[k]["candidates"] = "matched", a_["nodes"]
    adj_paths, adj_forbidden = check_paths(g, pack, adj_rows)
    adj["paths"] = dict(
        required=sum(p["ok"] for p in adj_paths), of=len(adj_paths), broken=[p for p in adj_paths if not p["ok"]]
    )
    result["generated"]["blocking_defects_adjudicated"] = sorted(
        [k for k in blocking if (adj["invariants"].get(k, {}).get("adjudicated") or gi[k]["result"]) != "pass"]
        + [k for k in result["generated"]["operations"]["blocking_missing"] if k not in adj["operations"]]
        + [f"path {p['path'][0]}→{p['path'][-1]}" for p in adj_paths if not p["ok"]]
        + [f"forbidden {f['path']}" for f in adj_forbidden if f["violated"]]
        + [f"number {k}" for k, v in nums.items() if not v["match"]]
    )
    generated = result["generated"]
    generated["qualification_gaps"] = (
        generated["blocking_defects_adjudicated"]
        + [f"port {k}" for k, v in generated["ports"].items() if not v]
        + [f"cache {k}" for k, v in generated["cache"].items() if not v["match"]]
        + [n["id"] for n in generated["negatives"] if not n["right_reason"]]
        + [k for k, v in adj["invariants"].items() if v["adjudicated"] != "pass"]
        + [k for k in ("identical", "matches_saved") if not result["determinism"][k]]
    )
    Path(out_path).write_text(
        json.dumps(result, indent=1, default=lambda o: sorted(o) if isinstance(o, set) else str(o)) + "\n"
    )
    return result


if __name__ == "__main__":
    r = main(sys.argv[1])
    gen_ = r["generated"]
    print(
        json.dumps(
            dict(
                operations=gen_["operations"],
                class_aware=gen_["operations_class_aware"]["matched"],
                invariants={k: v["result"] for k, v in gen_["invariants"].items()},
                paths=gen_["paths"]["required"],
                of=gen_["paths"]["of"],
                negatives=sum(n["right_reason"] for n in gen_["negatives"]),
                blocking=gen_["blocking_defects"],
                qualification_gaps=gen_["qualification_gaps"],
                determinism=r["determinism"]["identical"],
            ),
            indent=1,
        )
    )

    if gen_["qualification_gaps"]:
        raise SystemExit(1)
