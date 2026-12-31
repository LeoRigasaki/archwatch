"""Name-agnostic static semantics for traced operations.

Every contract here is derived from the pinned code (the callee or module body that a node cites), from
resolved instance attributes or from the configuration keys that code reads. Nothing here keys on a model,
checkpoint or variable name, and nothing writes an expected value.
"""

import ast
import math
import re

import arch_ir as ir


def instances(inst):
    """Index every instantiated module by its dotted path."""
    out, stack = {}, [inst]
    while stack:
        x = stack.pop()
        if isinstance(x, ir.Instance):
            out[x.path] = x
            stack.extend(x.attrs.values())
        elif isinstance(x, (list, tuple)):
            stack.extend(x)
    return out


def scalar(index, scope, expr):
    """Evaluate an arithmetic expression over `self.<attr>` integers of the module at `scope`."""
    module = index.get(scope)

    def ev(e):
        if isinstance(e, ast.Constant) and isinstance(e.value, (int, float)):
            return e.value
        if isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id == "self" and module:
            v = module.attrs.get(e.attr)
            return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None
        if isinstance(e, ast.BinOp):
            a, b = ev(e.left), ev(e.right)
            if a is None or b is None:
                return None
            return {ast.Mult: lambda: a * b, ast.Add: lambda: a + b, ast.Sub: lambda: a - b,
                    ast.FloorDiv: lambda: a // b, ast.Div: lambda: a / b}.get(type(e.op), lambda: None)()  # fmt: skip
        if isinstance(e, ast.Call) and ast.unparse(e.func) == "math.sqrt" and len(e.args) == 1:
            v = ev(e.args[0])
            return v and math.sqrt(v)
        return None

    return ev(expr if isinstance(expr, ast.AST) else ast.parse(expr, mode="eval").body)


def body(sources, file, span):
    """The function or class body cited by a callee span."""
    if not span or file not in sources:
        return None
    tree = ast.parse(sources[file])
    return next((x for x in ast.walk(tree) if isinstance(x, (ast.FunctionDef, ast.ClassDef))
                 and x.lineno == span[0] and x.end_lineno == span[1]), None)  # fmt: skip


def norm_weight(fn):
    """`one_plus_w` when the forward scales by (1 + weight), `plain` when by weight alone."""
    one_plus = plain = False
    for x in ast.walk(fn):
        if isinstance(x, ast.BinOp) and isinstance(x.op, ast.Add):
            sides = (x.left, x.right)
            if any(isinstance(s, ast.Constant) and s.value == 1 for s in sides) and any(
                isinstance(y, ast.Attribute) and y.attr == "weight" for s in sides for y in ast.walk(s)
            ):
                one_plus = True
        if isinstance(x, ast.BinOp) and isinstance(x.op, ast.Mult):
            if any(isinstance(s, ast.Attribute) and s.attr == "weight" for s in (x.left, x.right)):
                plain = True
    return "one_plus_w" if one_plus else "plain" if plain else None


def flag_guard(tree, lines):
    """The `self.<flag>` test of the innermost `if` enclosing a node, if that is the whole test."""
    hit = None
    for x in ast.walk(tree):
        if isinstance(x, ast.If) and x.body[0].lineno <= lines[0] and lines[1] <= x.body[-1].end_lineno:
            t = x.test
            if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                if hit is None or x.lineno > hit[0]:
                    hit = (x.lineno, t.attr)
    return hit and hit[1]


def flag_value(name, config, sources):
    """A flag's configured value, else its annotated constructor default in the pinned code."""
    c = config.get("text_config", config)
    if name in c:
        return c[name]
    for code in sources.values():
        for x in ast.walk(ast.parse(code)):
            if isinstance(x, ast.AnnAssign) and isinstance(x.target, ast.Name) and x.target.id == name:
                if isinstance(x.value, ast.Constant):
                    return x.value.value
            if isinstance(x, ast.arguments):
                pos = x.args[len(x.args) - len(x.defaults) :]
                for a, d in zip(pos, x.defaults):
                    if a.arg == name and isinstance(d, ast.Constant):
                        return d.value
    return None


def grouped_selection(fn, args):
    """Selection that keeps whole groups within a budget and appends an unfinished tail outside it."""
    params = [a.arg for a in fn.args.args + fn.args.kwonlyargs]
    divisors = {x.right.id for x in ast.walk(fn) if isinstance(x, ast.BinOp) and isinstance(x.op, ast.FloorDiv)
                and isinstance(x.right, ast.Name) and x.right.id in params}  # fmt: skip
    if len(divisors) != 1:
        return None
    group = divisors.pop()
    budgets = {x.left.id for x in ast.walk(fn) if isinstance(x, ast.BinOp) and isinstance(x.op, ast.FloorDiv)
               and isinstance(x.right, ast.Name) and x.right.id == group and isinstance(x.left, ast.Name)
               and x.left.id in params}  # fmt: skip
    defaults = dict(zip([a.arg for a in fn.args.args][len(fn.args.args) - len(fn.args.defaults) :], fn.args.defaults))
    defaults |= {a.arg: d for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults) if d is not None}
    tails = [p for p, d in defaults.items() if isinstance(d, ast.Constant) and d.value is True
             and any(isinstance(x, ast.If) and isinstance(x.test, ast.Name) and x.test.id == p for x in ast.walk(fn))]  # fmt: skip
    if len(budgets) != 1 or len(tails) != 1:
        return None
    budget = budgets.pop()
    size, total = args.get(group), args.get(budget)
    if not isinstance(size, int) or not isinstance(total, int) or size < 2:
        return None
    if args.get(tails[0], True) is not True:
        return None
    return dict(complete_only=True, groups=total // size, group_size=size, tail_outside_budget=True)


def ancestors(by, nid):
    seen, stack = set(), [nid]
    while stack:
        x = stack.pop()
        for e in by[x]["from"]:
            if e["n"] in by and e["n"] not in seen:
                seen.add(e["n"])
                stack.append(e["n"])
    return seen


def annotate(g, sources, config, inst):
    """Attach derived contracts to graph nodes and gated frames to residual branches."""
    index = instances(inst)
    c = config.get("text_config", config)
    trees = {f: ast.parse(code) for f, code in sources.items()}
    for sec in g["sections"].values():
        by = {n["n"]: n for n in sec["nodes"]}
        for node in sec["nodes"]:
            s = node["source"]
            if s["scope"] == "mtp" or s["file"] not in sources:
                continue
            attrs, op, meta = s["attrs"], s["op"], {}
            fn = body(sources, s["file"], attrs.get("callee_span"))
            if op in ("rmsnorm", "gated_rmsnorm") and fn is not None:
                weight = norm_weight(fn)
                if weight:
                    meta = dict(weight=weight)
            elif op == "helper" and fn is not None and isinstance(fn, ast.FunctionDef):
                params = [a.arg for a in fn.args.args + fn.args.kwonlyargs]
                sel = grouped_selection(fn, attrs.get("args", {}))
                if sel:
                    meta = sel
                    size, groups = sel["group_size"], sel["groups"]
                    node["d"] = (f"Select up to {groups} complete groups of {size} by score. Append the unfinished "
                                 f"tail of 0–{size - 1} tokens outside the budget. A group that just closed must win "
                                 "selection to include its last token.")  # fmt: skip
                    node["s"] = f"{groups} groups + tail"
                    node["example"] = dict(id="op_step", args=dict(op="groups", size=size, budget=groups))
                elif {"cos", "sin"} <= set(params) and c.get("partial_rotary_factor") and c.get("head_dim"):
                    rope = c.get("rope_parameters") or c.get("rope_scaling") or {}
                    width = int(c["head_dim"] * c["partial_rotary_factor"])
                    meta = dict(width=width, interleaved=rope.get("mrope_interleaved"))
                    node["s"] = f"First {width} channels"
                elif attrs.get("args", {}).get("output_final_state") is True:
                    meta = dict(stage="chunk" if any("chunk" in p for p in params) else "recurrent", state="recurrent")
            elif op == "sum" and attrs.get("post"):
                for expr in attrs["post"]:
                    e = ast.parse(expr, mode="eval").body
                    if not (isinstance(e, ast.BinOp) and isinstance(e.op, ast.Div)):
                        continue
                    root = e.right.args[0] if isinstance(e.right, ast.Call) and e.right.args else e.right
                    dim = scalar(index, s["scope"], root)
                    up = ancestors(by, node["n"])
                    learned = any(by[a]["source"]["op"] == "multiply" and by[a]["source"]["scope"] == s["scope"]
                                  for a in up)  # fmt: skip
                    # the query operand's width: the first part of the fused projection that feeds the scores
                    splits = [by[a]["source"]["attrs"] for a in up
                              if by[a]["source"]["op"] == "projection" and by[a]["source"]["attrs"].get("split")]  # fmt: skip
                    width = None
                    for sp in splits:
                        call = ast.parse(sp["split"], mode="eval").body
                        sizes = next((a for a in getattr(call, "args", []) if isinstance(a, ast.List)), None)
                        scope = next(by[a]["source"]["scope"] for a in up if by[a]["source"]["attrs"] is sp)
                        width = sizes and scalar(index, scope, sizes.elts[0])
                    if dim and width:
                        meta = dict(heads=int(width // dim), weighted=learned, scale_dim=int(dim))
            if not meta and op in ("divide", "multiply", "add"):
                flag = flag_guard(trees[s["file"]], s["lines"])
                if flag:
                    meta = dict(flag=flag, enabled=flag_value(flag, config, sources))
            if meta:
                s["contract"] = meta
    for slot, branch in enumerate(g["branches"]):
        keys = {row[slot] for row in g["layers"] if slot < len(row)}
        gated = []
        for k in keys:
            nodes = g["sections"][k]["nodes"]
            by = {n["n"]: n for n in nodes}
            last = next((n for n in reversed(nodes) if n.get("out") == "Residual branch"), None)
            gated.append(bool(last) and last["op"] == "multiply" and any(
                e["n"] in by and by[e["n"]]["op"] == "sigmoid" for e in last["from"]))  # fmt: skip
        if keys and all(gated):
            branch["gated_residual"] = True


def callee_body(sources, node):
    """The function a helper or method call runs, when its code is pinned."""
    attrs = node["source"]["attrs"]
    file = attrs.get("callee_file") or node["source"]["file"]
    span = attrs.get("callee_span")
    if span and file in sources:
        return body(sources, file, span)
    return None


def reached_text(sources, fn, depth=2):
    """Code of a function and of the pinned module-level functions it calls, a bounded number of levels deep."""
    defs = {}
    for code in sources.values():
        for x in ast.parse(code).body:
            if isinstance(x, ast.FunctionDef):
                defs.setdefault(x.name, x)
    seen, frontier, parts = {fn.name}, [fn], [ast.unparse(fn)]
    for _ in range(depth):
        nxt = []
        for f in frontier:
            for c in ast.walk(f):
                if (
                    isinstance(c, ast.Call)
                    and isinstance(c.func, ast.Name)
                    and c.func.id in defs
                    and c.func.id not in seen
                ):
                    seen.add(c.func.id)
                    nxt.append(defs[c.func.id])
                    parts.append(ast.unparse(defs[c.func.id]))
        frontier = nxt
    return "\n".join(parts)


def kinds(sections, sources):
    """Semantic kinds read from structure and pinned code, stored as `source.attrs.kind`; the drawn op is kept.

    attention_residual  attention whose query is a learned parameter and whose keys and values are a concatenation
                        of stored hidden states (a softmax mix over earlier outputs)
    gate                a product with the output of a sigmoid or tanh
    expert_mlp          a projection whose weight is one slice of a stacked per-expert parameter, run per expert
    conv                a helper whose code calls a 1-D convolution
    softcap             a call whose code returns c * tanh(x / c)
    projection          a helper whose code applies a linear layer or matmul to its input
    decoder_layer       a stack node that expands into a section holding attention
    """
    for key, sec in sections.items():
        by = {n["n"]: n for n in sec["nodes"]}
        for n in sec["nodes"]:
            s = n["source"]
            op, attrs = s["op"], s["attrs"]
            kind = None
            ins = [by[e["n"]] for e in n["from"] if e["n"] in by]
            if op == "attention" and attrs.get("query"):
                seen, stack = set(), list(ins)
                while stack and kind is None:
                    m = stack.pop()
                    if m["n"] in seen:
                        continue
                    seen.add(m["n"])
                    if m["source"]["op"] == "concat":
                        kind = "attention_residual"
                    stack.extend(by[e["n"]] for e in m["from"] if e["n"] in by)
            elif op == "multiply" and any(
                m["source"]["op"] == "sigmoid" or m["source"]["attrs"].get("fn") in ("sigmoid", "tanh", "torch.tanh")
                or m["source"]["op"] == "tanh" for m in ins
            ):  # fmt: skip
                kind = "gate"
            elif op == "projection" and attrs.get("repeat") and attrs.get("fn") == "F.linear":
                kind = "expert_mlp"
            elif op in ("helper", "call"):
                fn = callee_body(sources, n)
                text = reached_text(sources, fn) if fn is not None else ""
                if re.search(r"\bconv1d\(|\.unfold\(-1, *\w*kernel", text):  # a 1-D convolution or its windowed form
                    kind = "conv"
                elif re.search(r"\*\s*cos\b", text) and re.search(r"\*\s*sin\b|rotate_half", text):
                    kind = "rope"  # rotates its input by cos and sin tables
                elif re.search(r"tanh\(\s*\w+\s*/\s*[\w.]+\s*\)", text):
                    kind = "softcap"
                elif re.search(r"\b(F\.linear|linear|matmul|addmm)\(", text):
                    kind = "projection"
            elif op == "activation" and isinstance(attrs.get("fn"), str) and re.fullmatch(r"[a-z_]+", attrs["fn"]):
                kind = attrs["fn"]  # the activation's registry name (softcap, situ, gelu, ...)
            elif op == "layers" and n.get("expand") in sections and any(
                m["source"]["op"] == "attention" for m in sections[n["expand"]]["nodes"]
            ):  # fmt: skip
                kind = "decoder_layer"
            if kind is None and isinstance(attrs.get("role"), str):
                kind = attrs["role"]  # the keyword it is passed to attention under (position_bias, sinks)
            if kind:
                attrs["kind"] = kind
