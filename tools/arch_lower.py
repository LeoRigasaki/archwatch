"""Lower a traced operation graph to Reader sections (graph spec v1 mechanisms) and compile them.

Structure comes from the trace: a layer stack's variants become per-layer sections; within a layer, weighted
submodules are blocks and pass-through adapters (modules that return their input stream unchanged) join the block
they feed. Text comes from the research draft's claims covering each operation's source lines, falling back to
code facts. Layout is computed from dependency depth. No model, family or checkpoint is named here.
"""

import ast
import re
import threading
from collections import Counter

from arch_ir import Instance, Leaf, Ref

import graph

DETAIL_HELPERS = re.compile(r"mask|pad|quant|broadcast|contiguous|device")  # implementation details by name
ICONS = {
    "projection": "ff", "lookup": "embed", "rmsnorm": "norm", "gated_rmsnorm": "norm", "layernorm": "norm",
    "attention": "full_attention", "matmul": "full_attention", "score_softmax": "gate", "sigmoid": "gate",
    "topk": "gate", "mask": "gate", "add": "add", "cache": "embed", "conv": "short_conv", "replace": "replace", "repeat": "embed",
}  # fmt: skip
EXAMPLES = {"projection": "projection", "rmsnorm": "rmsnorm", "silu": "silu", "activation": "silu",
            "multiply": "multiply", "lookup": "lookup", "concat": "split"}  # fmt: skip
GENERATION_LOCK = threading.Lock()
CLASS_PREFIX = ""  # shared class-name prefix of the model being lowered; empty keeps existing labels
FACTS = {}  # configuration facts of the model being lowered (set by the generator; read for example arguments)
MODULE_OPS = {"projection", "lookup", "rmsnorm", "gated_rmsnorm", "layernorm", "conv", "param"}
HELPER_KINDS = [  # what a helper does, read from words in its name; the generic vocabulary of these operations
    (r"rotary|rope", "rope"), (r"conv", "conv"), (r"delta", "delta"), (r"select|topk|top_k", "select"),
    (r"group|compress|pool", "mean"), (r"rotate|hadamard", "rotate"),
]  # fmt: skip


def scope_word(n):
    """The innermost named module a node runs in (numeric list indices skipped)."""
    parts = [x for x in (n.scope[-1] if n.scope else "").split(".") if x and not x.isdigit()]
    return parts[-1] if parts else ""


def lower_first(text):
    """Lower-case a label's first letter unless its first word is an acronym (QKV, MoE, RoPE)."""
    first = text.split()[0] if text else ""
    return text if not first or any(c.isupper() for c in first[1:]) or first.isupper() else text[:1].lower() + text[1:]


def example_for(n, section_nodes, routed, lib):
    """The worked example a part opens: a shared library example where one describes this operation, with
    arguments from the configuration, otherwise the operation itself on sample values (op_step)."""
    shape = [d for d in (n.attrs.get("shape") or []) if isinstance(d, int)]
    f = FACTS
    if n.op == "projection" and len(shape) >= 2:
        return dict(id="projection", args={"in": shape[-1], "out": shape[-2]})
    if n.op in ("rmsnorm", "gated_rmsnorm"):
        return dict(id="rmsnorm", args={})
    if n.op == "layernorm" and shape:
        return dict(id="layernorm", args={"width": shape[0]})
    if n.op == "lookup":
        return dict(id="lookup", args={})
    if n.op == "silu" or (n.op == "activation" and f.get("activation") == "silu"):
        return dict(id="silu", args={})
    if n.op == "multiply" and len({r.node for r in n.inputs}) > 1:
        return dict(id="multiply", args={})
    if routed and n.op in ("score_softmax", "sigmoid", "topk", "divide"):
        ops = [m.op for m in section_nodes]
        routing = f.get("moe_routing") or {}
        top = ops.index("topk") if "topk" in ops else len(ops)
        args = dict(k=f.get("moe_active_experts"), experts=f.get("moe_num_experts"),
                    norm="divide" in ops[top:], scale=routing.get("routed_scaling_factor", 1),
                    scoring="sigmoid" if "sigmoid" in ops[:top] else "softmax",
                    uses_bias=any(m.op == "add" and m.attrs.get("param") for m in section_nodes[:top]),
                    n_group=routing.get("n_group", 1), topk_group=routing.get("topk_group", 1))  # fmt: skip
        if all(v is not None for v in args.values()):
            name = {"score_softmax": "sigmoid", "sigmoid": "sigmoid", "topk": "topk", "divide": "normalize"}[n.op]
            return dict(id=f"router.{name}", args=args)
    if n.op == "attention" and f.get("num_kv_heads") and f.get("num_kv_heads") < f.get("num_attention_heads", 0):
        return dict(id="gqa_attention", args=dict(width=f.get("head_dim"), heads=f["num_attention_heads"],
                                                    kv_heads=f["num_kv_heads"]))  # fmt: skip
    op = n.op
    if n.op == "helper":
        callee = str(n.attrs.get("callee", "")).lower()
        op = next((kind for pattern, kind in HELPER_KINDS if re.search(pattern, callee)), "helper")
        rope = f.get("rope") or {}
        rot = f.get("mla_qk_rope_head_dim") or (
            int(f["head_dim"] * rope["partial_rotary_factor"]) if f.get("head_dim") and rope.get("partial_rotary_factor")
            else f.get("head_dim"))  # fmt: skip
        if op == "rope" and rot:
            return dict(id="rope", args={"rot": rot})
        budget = (n.attrs.get("args") or {}).get("budget") or f.get("dsa_index_topk")
        if op == "select" and budget:
            return dict(id="token_topk", args={"k": budget})
    if n.op == "topk" and not routed and f.get("dsa_index_topk"):
        return dict(id="token_topk", args={"k": f["dsa_index_topk"]})
    return dict(id="op_step", args={"op": op})


OP_WORDS = {"topk": "Top-k", "score_softmax": "Softmax", "matmul": "Matmul", "sum": "Sum", "mask": "Mask",
            "gather": "Gather", "add": "Add", "multiply": "Multiply", "divide": "Divide", "subtract": "Subtract",
            "sqrt": "Square root", "abs": "Absolute", "sign": "Sign", "exp": "Exp", "mean": "Mean",
            "sigmoid": "Sigmoid", "softplus": "Softplus", "relu": "ReLU", "silu": "SiLU", "activation": "Activation",
            "cache": "Cache write", "hash": "Hash", "cumsum": "Running sum", "concat": "Concat", "repeat": "Repeat",
            "replace": "Replace", "attention": "Attention", "rope_tables": "RoPE tables", "layers": "Layer stack",
            "call": "Call", "select": "Select", "power": "Power"}  # fmt: skip
# Vocabulary of trace primitives accepted by the generic node renderer. Extend only with
# reviewed lowering code. Free text from drafts cannot register a primitive or a handler.
DRAWING_OPS = (
    frozenset(OP_WORDS)
    | MODULE_OPS
    | {
        "helper",
        "draft",
        "rope",
        "loop_control",
        "l2_clip",
        "scatter",
        "split",
        "log_scale",
        "tanh",
        "reshape_concat",
        "image_preprocess",
        "prepend",
    }
)
EXAMPLE_OPS = DRAWING_OPS | {kind for _, kind in HELPER_KINDS} | {"groups", "write"}
MAX_COLS = 9  # the widest section the Reader draws legibly (approved sections use at most 9 columns)


def fmt(n):
    return f"{n:,}" if isinstance(n, int) else str(n)


ACRONYMS = {}  # lower-case word -> the spelling the sources use (QKV, MoE, IDs), learned per run


def learn_acronyms(texts):
    """Collect the short all-caps or mixed-case words the model's own code and comments use, so labels spell them
    the same way. Nothing is assumed beyond what the sources write."""
    ACRONYMS.clear()
    seen = {}
    for text in texts:
        for w in re.findall(
            r"(?<![A-Za-z0-9_])([A-Z][A-Z0-9]{1,4}|[A-Z][a-z]?[A-Z][A-Za-z]{0,2})(?![A-Za-z0-9_])", text
        ):
            seen.setdefault(w.lower(), {}).setdefault(w, 0)
            seen[w.lower()][w] += 1
    for low, forms in seen.items():
        if any(c.isalpha() for c in low) and low not in FUNCTION_WORDS:
            ACRONYMS[low] = max(forms, key=forms.get)


FUNCTION_WORDS = {"a", "an", "and", "any", "are", "as", "at", "be", "by", "do", "for", "if", "in", "is", "it", "no",
                  "not", "of", "on", "or", "so", "the", "to", "up", "we", "all", "but", "can", "may", "use"}  # fmt: skip


def abbreviation(w):
    """A word of two or more letters without vowels (kv, ffn, wq, fc1) is an abbreviation, not an English word."""
    letters = re.sub(r"[0-9]", "", w.lower())
    return len(letters) >= 2 and not re.search(r"[aeiouy]", letters)


JOINED = {}  # documented compounds written as one word (DeltaNet, DeepSeek, RoPE), by lower-case spelling
PHRASES = {}  # documented Title Case names, lower-case phrase -> (spelling, abbreviation or None)
SCOPE_TITLES = {}  # sub-module attribute -> its class name as the documents spell it (set by the generator)


def learn_documents(texts):
    """Spellings the publisher's own documents use: compounds, multi-word component names and their
    abbreviations. Used only to spell labels; never to decide structure."""
    JOINED.clear()
    PHRASES.clear()
    for text in texts:
        for w in re.findall(
            r"(?<![A-Za-z])([A-Z][a-z]+[A-Z][A-Za-z]*|[A-Z][a-z]?[A-Z][A-Za-z]{1,3})(?![A-Za-z])", text
        ):
            JOINED.setdefault(w.lower(), w)
        for m in re.finditer(
            r"(?<![A-Za-z])((?:[A-Z][A-Za-z0-9-]*\s){1,3}[A-Z][A-Za-z0-9-]*)(?:\s*\(([A-Z]{2,6})\))?", text
        ):
            phrase, abbr = m.group(1), m.group(2)
            key = phrase.lower().replace("-", " ")
            if key not in PHRASES or (abbr and not PHRASES[key][1]):
                PHRASES[key] = (phrase, abbr)


def documented(title):
    """The documents' spelling of a title (with its abbreviation), or None when they do not name it."""
    hit = PHRASES.get(str(title).lower().replace("-", " "))
    return (f"{hit[0]} ({hit[1]})" if hit[1] else hit[0]) if hit else None


def words_of(name):
    return re.findall(r"[A-Z]+(?![a-z])[0-9]*|[A-Z]?[a-z]+[0-9]+[a-z](?![a-z])|[A-Z]?[a-z]+[0-9]*|[0-9]+", str(name))


def human(name, lead=True):
    parts = words_of(name)
    joined, i = [], 0
    while i < len(parts):  # documented compounds stay one word: Delta + Net -> DeltaNet
        if i + 1 < len(parts) and (parts[i] + parts[i + 1]).lower() in JOINED:
            joined.append(JOINED[(parts[i] + parts[i + 1]).lower()])
            i += 2
            continue
        joined.append(parts[i])
        i += 1
    for j in range(len(joined) - 1):  # "TopK" -> "top-k", the usual spelling of the selection
        if joined[j].lower() == "top" and joined[j + 1] in ("K", "k"):
            joined[j : j + 2] = ["top-k", ""]
    joined = [w for w in joined if w]
    words = [w if w in JOINED.values() or w == "top-k" else ACRONYMS.get(w.lower())
             or (w.upper() if abbreviation(w) else w if w.isupper() and len(w) > 1 else w.lower())
             for w in joined]  # fmt: skip
    text = " ".join(words) or str(name)
    if lead and not (words and words[0] != words[0].lower()):
        text = text[:1].upper() + text[1:]
    return text


# ---------------------------------------------------------------------------------------------- graph cleanup
def simplify(nodes):
    """Fold scalar arithmetic and layout calls into their producer, merge identical runtime-branch copies, and pass
    implementation-detail helpers through. Returns the kept nodes with inputs rewritten."""
    alias = {}

    def resolve(ref):
        seen = 0
        out = [ref]
        while True:
            nxt = []
            changed = False
            for r in out:
                if r.node in alias and seen < 64:
                    nxt.extend(alias[r.node])
                    changed = True
                else:
                    nxt.append(r)
            out = nxt
            seen += 1
            if not changed:
                break
        uniq = []
        for r in out:
            if all(r.node != u.node for u in uniq):
                uniq.append(r)
        return uniq

    kept, keys = [], {}
    by_id = {}
    for n in nodes:
        by_id[n.id] = n
        n.inputs = [r for ref in n.inputs for r in resolve(ref)]
        detail = n.op == "helper" and DETAIL_HELPERS.search(n.label.lower())
        if n.attrs.get("minor") or detail or n.op in ("select",):
            alias[n.id] = n.inputs or [Ref(None, name="")]
            if n.attrs.get("expr") and len(n.inputs) == 1 and n.inputs[0].node in by_id:
                host = by_id[n.inputs[0].node]
                host.attrs.setdefault("post", []).append(n.attrs["expr"])
                if n.file == host.file:
                    host.attrs.setdefault("post_lines", []).append(list(n.lines))
            continue
        key = (n.op, n.label, n.file, tuple(n.lines), tuple(n.scope[-1:]),
               tuple(sorted(str(r.node) for r in n.inputs)))  # fmt: skip
        if key in keys:  # the same computation on both sides of a runtime branch
            other = keys[key]
            other.guards = [g for g in other.guards if g in n.guards]
            alias[n.id] = [Ref(other.id)]
            continue
        keys[key] = n
        kept.append(n)
    # A node whose only consumer folded it away and that produces nothing kept is dropped later by reachability.
    return kept, resolve


def scope_attr(n, layer_path):
    path = n.attrs.get("module") or (n.scope[-1] if n.scope else "")
    if not path.startswith(layer_path):
        return ""
    rest = path[len(layer_path) :].lstrip(".")
    return rest.split(".")[0] if rest else ""


def learnable(inst, depth=0):
    if depth > 6:
        return 0
    total = 0
    for v in inst.attrs.values():
        if isinstance(v, Leaf) and v.kind in ("param", "projection", "lookup", "conv"):
            total += 1
        elif isinstance(v, Instance):
            total += 1 if v.leaf is not None else learnable(v, depth + 1)
        elif isinstance(v, list):
            total += sum(learnable(w, depth + 1) for w in v if isinstance(w, Instance))
    return total


def adapter(src, inst):
    """A module whose forward returns its own input among its outputs: a pass-through stream adapter."""
    fn, _ = src.method(inst.cls, "forward")
    if fn is None:
        return False
    params = {a.arg for a in fn.args.args[1:]}
    for n in ast.walk(fn):
        if isinstance(n, ast.Return) and isinstance(n.value, ast.Tuple):
            if any(isinstance(e, ast.Name) and e.id in params for e in n.value.elts):
                return True
    return False


# ---------------------------------------------------------------------------------------------- layer blocks
def blocks(src, rep, nodes):
    """Split one layer variant into residual blocks: [(attr, nodes)] in execution order."""
    heavy = {}
    for k, v in rep.attrs.items():
        if isinstance(v, Instance) and v.leaf is None and learnable(v) >= 2 and not adapter(src, v):
            heavy[k] = v
    order = []
    for n in nodes:
        a = scope_attr(n, rep.path)
        if a and a not in order:
            order.append(a)
    produced_by = {}
    groups, pending, current = [], [], None
    for n in nodes:
        a = scope_attr(n, rep.path)
        if a and a not in heavy:  # a light submodule (a norm, a stream adapter) prepares the block it feeds
            pending.append(n)
            continue
        if a in heavy:
            if current is None or current[0] != a:
                current = (a, pending + [n])
                groups.append(current)
                pending = []
            else:
                current[1].append(n)
            produced_by[n.id] = a
        else:
            feeds_current = current is not None and any(produced_by.get(r.node) == current[0] for r in n.inputs)
            if feeds_current and not pending:
                current[1].append(n)
                produced_by[n.id] = current[0]
            else:
                pending.append(n)
                if current is not None and feeds_current:
                    produced_by[n.id] = current[0]
    if pending and groups:
        groups[-1][1].extend(pending)
    return groups, heavy


def residual_adds(group_nodes, stream_ids):
    """Adds that combine the incoming stream with the block's result: drawn by the Reader's residual Add."""
    out, stream = [], set(stream_ids)
    for n in group_nodes:
        if n.op == "add" and len(n.inputs) == 2 and any(r.node in stream for r in n.inputs):
            out.append(n)
            stream.add(n.id)
    return out


# ---------------------------------------------------------------------------------------------- text
class Claims:
    def __init__(self, draft, source_file):
        self.claims = [c for c in (draft or {}).get("nodes", [])]
        self.file = source_file

    def best(self, node):
        if node.file != self.file:
            return None
        spans = [tuple(node.lines)]
        if node.attrs.get("callee_span") and node.attrs.get("callee_file") == self.file:
            spans.append(tuple(node.attrs["callee_span"]))
        found = [c for c in self.claims for a, b in spans if c["start_line"] <= b and c["end_line"] >= a]
        if not found:
            return None
        # Prefer a claim about the node's own lines, then the narrowest one about its callee.
        own = [c for c in found if c["start_line"] <= node.lines[1] and c["end_line"] >= node.lines[0]]
        return min(own or found, key=lambda c: c["end_line"] - c["start_line"])


def describe(n):
    """A code-derived sub-label: widths for weighted operations, the function for helpers."""
    shape = n.attrs.get("shape")
    if n.op in ("projection",) and shape and len(shape) >= 2 and all(isinstance(d, int) for d in shape[-2:]):
        lead = f"{fmt(shape[0])} × " if len(shape) == 3 else ""
        return f"{lead}{fmt(shape[-1])} → {fmt(shape[-2])}" + (" + bias" if n.attrs.get("bias") is True else "")
    if n.op == "conv" and shape:
        groups = n.attrs.get("groups")
        dil = n.attrs.get("dilation")
        return (
            f"{fmt(shape[0])} ch · k {shape[-1]}"
            + (f" · d {dil}" if dil and dil != 1 else "")
            + (" · depthwise" if groups and groups == shape[0] else "")
        )
    if n.op == "lookup" and shape and len(shape) == 2:
        return f"{fmt(shape[0])} × {fmt(shape[1])}"
    if n.op in ("rmsnorm", "gated_rmsnorm", "layernorm") and shape:
        return fmt(shape[0])
    if n.op == "helper":
        return "" if n.label in ("return", "expr", "", n.attrs.get("callee")) else n.label
    if n.attrs.get("param"):
        return "learned " + " × ".join(fmt(d) for d in n.attrs["param"])
    if n.attrs.get("repeat"):
        return f"× {n.attrs['repeat']}" if isinstance(n.attrs["repeat"], int) else "repeated"
    if n.op == "activation" and FACTS.get("activation"):
        return FACTS["activation"]
    return "" if n.label in ("return", "expr", "") or n.op in MODULE_OPS else n.label


def code_text(n):
    bits = [f"{human(n.op)} `{n.label}`"]
    if n.op == "helper":
        bits = [f"Calls `{n.attrs.get('callee')}`"]
    if n.attrs.get("fn"):
        bits.append(f"({n.attrs['fn']})")
    if isinstance(n.attrs.get("repeat"), int):
        bits.append(f"for each of {n.attrs['repeat']} entries")
    return " ".join(bits) + "."


# ---------------------------------------------------------------------------------------------- layout
def layout(order, inputs_of):
    """Columns by dependency depth (wrapped into bands of MAX_COLS); lanes keep a producer's lane where free."""
    depth = {}
    for i in order:
        depth[i] = 1 + max((depth[p] for p in inputs_of[i] if p in depth), default=-1)
    # A value that is ready early but used late is drawn just before its first consumer, so it does not trail a
    # long edge back across the section (as-late-as-possible; the longest path keeps its columns).
    consumers = {i: [c for c in order if i in inputs_of[c]] for i in order}
    for i in reversed(order):
        if consumers[i]:
            depth[i] = max(depth[i], min(depth[c] for c in consumers[i]) - 1)
    used, at = set(), {}
    bands = max(depth.values(), default=0) // MAX_COLS + 1
    lane_count = [0] * bands
    for i in sorted(order, key=lambda k: (depth[k], order.index(k))):
        band, col = divmod(depth[i], MAX_COLS)
        pref = [at[p][0] - sum(lane_count[:band]) for p in inputs_of[i] if p in at]
        lane = next((x for x in pref if x >= 0 and (band, x, col) not in used), None)
        if lane is None:
            lane = 0
            while (band, lane, col) in used:
                lane += 1
        used.add((band, lane, col))
        at[i] = [lane, col, band]
        lane_count[band] = max(lane_count[band], lane + 1)
    offsets = [sum(lane_count[:b]) for b in range(bands)]
    return {i: [lane + offsets[band], col] for i, (lane, col, band) in at.items()}


# ---------------------------------------------------------------------------------------------- sections
def section(
    lib,
    key,
    title,
    kind,
    nodes,
    resolve,
    claims,
    cite,
    streams,
    side,
    marker=None,
    residual=None,
    outputs=None,
    main=None,
):
    """Build, validate and compile one mechanism section from traced nodes."""
    # op_step (one generated operation on sample values) is implemented by the Reader's candidate-only code; it is
    # declared here, for generated sections, so the reviewed library and approved builds stay unchanged.
    lib = {**lib, "examples": {**lib["examples"], "op_step": ["op"]}}
    ids = {n.id for n in nodes}
    residual = residual or set()
    keep = [n for n in nodes if n.id not in residual]
    inputs_of, edges = {}, {}
    for n in keep:
        srcs, es = [], []
        for r in n.inputs:
            if r.node in ids and r.node not in residual:
                srcs.append(r.node)
                es.append({"node": r.node, **({"label": r.name} if r.port is not None and r.name else {})})
            elif r.node is None and r.name and r.name not in streams:
                es.append({"input": slug(r.name)})
                side.setdefault(slug(r.name), human(r.name))
            elif r.node in side and DETAIL_HELPERS.search(side[r.node].lower()):
                continue  # masks and padding helpers are implementation details
            elif r.node in side:
                es.append({"input": slug(side[r.node])})
            else:
                es.append({"input": True})
        uniq = []
        for e in es:
            if e not in uniq:
                uniq.append(e)
        inputs_of[n.id], edges[n.id] = srcs, uniq or [{"input": True}]
    # Reachability: keep only operations on a path from the section input to an output or a state write.
    consumers = {i: [j for j in inputs_of if i in inputs_of[j]] for i in inputs_of}
    feeds_residual = {r.node for n in nodes if n.id in residual for r in n.inputs}
    outputs = set(outputs or [])
    sinks = [n.id for n in keep if n.op == "cache" or n.id in feeds_residual or n.id in outputs]
    if not sinks and keep:
        sinks = [keep[-1].id]
    useful, stack = set(), list(sinks)
    while stack:
        i = stack.pop()
        if i not in useful:
            useful.add(i)
            stack.extend(inputs_of[i])
    keep = [n for n in keep if n.id in useful]
    order = [n.id for n in keep]
    at = layout(order, {i: [p for p in inputs_of[i] if p in useful] for i in order})
    labels, mech_nodes, names, holder, bases = {}, [], {}, {}, {}
    for n in keep:
        var = "" if n.label in ("return", "expr", "") else n.label
        if n.op in MODULE_OPS:  # a weighted module is named by its attribute
            base = human(var or n.op)
        elif n.op == "helper":
            base = human(n.attrs.get("callee") or var)
        elif n.op in ("module", "l2_clip", "log_scale") and n.attrs.get("cls") and CLASS_PREFIX:
            base = human(n.attrs["cls"].removeprefix(CLASS_PREFIX))
        else:  # an operation is named by what it does; the variable it produces is the sub-label
            base = OP_WORDS.get(n.op, human(n.op))
        where = scope_word(n)
        if n.op not in MODULE_OPS and where != main and where in SCOPE_TITLES:  # inside a sub-module: say which
            base = f"{SCOPE_TITLES[where]} {lower_first(base)}"
        label = base
        if label in labels.values():  # a repeated name: say where this one lives or what it acts on
            first = holder[label]
            there = scope_word(first)
            producer = next((bases[r.node] for r in n.inputs if r.node in bases), None)
            options = [
                var and var != first.label and var != n.attrs.get("callee") and n.op not in MODULE_OPS
                and f"{base} ({human(var, lead=False)})",
                where and where != there and f"{SCOPE_TITLES.get(where) or human(where)} {lower_first(base)}",
                producer and producer != base and f"{base} on {lower_first(producer)}",
            ]  # fmt: skip
            label = next((o for o in options if o and o not in labels.values()), base)
        k = 2
        while label in labels.values():
            label, k = f"{base} {k}", k + 1
        labels[n.id], bases[n.id] = label, base
        holder.setdefault(label, n)
        holder.setdefault(base, n)
        names[n.id] = re.sub(r"[^a-z0-9_]", "_", f"{n.op}_{len(names)}".lower())
    values = {}  # section environment: non-integer example arguments
    best = {n.id: claims.best(n) for n in keep}
    shared = Counter(id(c) for c in best.values() if c)
    for n in keep:
        claim = best[n.id]
        text = claim["operation"] if claim else code_text(n)
        if claim and shared[id(claim)] > 1:  # several parts share one statement: say what this one does first
            text = code_text(n) + " " + text
        text = n.attrs.get("description", text)
        if n.attrs.get("post"):
            text += " Code then applies " + "; ".join(f"`{e}`" for e in dict.fromkeys(n.attrs["post"])) + "."
        if n.guards:
            text += " Runs when " + "; ".join(g for g in n.guards[-2:]) + "."
        node = dict(
            id=names[n.id],
            label=labels[n.id],
            sub=describe(n),
            text=text.replace("{", "(").replace("}", ")"),
            icon=ICONS.get(n.op, "ff"),
            op=n.op,
            at=at[n.id],
            **{
                "from": [
                    dict(node=names[e["node"]], **({"label": e["label"]} if e.get("label") else {}))
                    if "node" in e
                    else e
                    for e in edges[n.id]
                ]
            },  # fmt: skip
        )
        if n.guards and any(not g.startswith("for ") for g in n.guards):
            node["optional"] = True
        if n.op == "cache" or n.id in feeds_residual or n.id in outputs or (n.id == sinks[-1] and not consumers[n.id]):
            node["output"] = "State" if n.op == "cache" else "Residual branch"
        node["example"] = example_for(n, keep, marker == "experts", lib)
        for k, v in node["example"]["args"].items():  # graph expressions take integers and booleans; the rest by name
            if type(v) not in (int, bool):
                name = f"example_{len(values)}"
                values[name], node["example"]["args"][k] = v, name
        mech_nodes.append((n, node, claim))
    # Inputs that are not the main stream get their own lanes below the parts.
    top = max((nd["at"][0] for _, nd, _ in mech_nodes), default=0) + 1
    declared = {}
    labels_by_slug = {slug(v): v for v in side.values()}
    for _, nd, _ in mech_nodes:
        for e in nd["from"]:
            if isinstance(e.get("input"), str) and e["input"] not in declared:
                declared[e["input"]] = dict(source="per_layer_input", label=labels_by_slug.get(e["input"], human(e["input"])),
                                            lane=top + len(declared))  # fmt: skip
    mech = dict(
        title=title,
        kind=kind,
        label=title,
        input=human(sorted(streams)[0]) if streams else "Input",
        nodes=[nd for _, nd, _ in mech_nodes],
        lanes=[],
        marker=marker,
    )
    if declared:
        mech["inputs"] = declared
    if not any("output" in nd for _, nd, _ in mech_nodes):
        mech["nodes"][-1]["output"] = "Residual branch"
    graph.check_mechanism(lib, key_name(key), mech, resolved=True)
    out = graph.build_section(lib, key_name(key), mech, "default", values, {}, {}, key_name(key))
    for (n, nd, claim), compiled in zip(mech_nodes, out["nodes"]):
        a, b = n.lines
        compiled["cite"] = dict(url=cite(n.file) + f"#L{a}-L{b}", lines=f"{a}-{b}", title=cite(n.file, title=True))
        compiled["source"] = dict(file=n.file, lines=[a, b], scope=n.scope[-1] if n.scope else "",
                                  claim=claim["id"] if claim else None, op=n.op, name=n.label, attrs=_plain(n.attrs))  # fmt: skip
    out["kind"] = kind
    if marker:
        out["marker"] = marker
    return out


def slug(text):
    return re.sub(r"[^a-z0-9_]", "_", str(text).lower()).strip("_") or "input"


def key_name(key):
    return re.sub(r"[^a-z0-9_]", "_", key.lower()) or "section"


def _plain(attrs):
    out = {}
    for k, v in attrs.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            out[k] = v
        elif isinstance(v, list) and all(isinstance(x, (int, float, str)) for x in v):
            out[k] = v
        elif isinstance(v, list) and all(isinstance(x, list) for x in v):
            out[k] = [list(x) for x in v]
        elif isinstance(v, dict):
            out[k] = {a: b for a, b in v.items() if isinstance(b, (int, float, str, bool))}
    return out
