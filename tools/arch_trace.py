"""Lower instantiated modules to an operation graph by walking `forward` bodies statically.

Composite submodules are inlined; primitive modules (projections, norms, lookups, convolutions) and module-level
helper functions become single operations. Layout-only calls (view, transpose, casts, splits) pass values through.
Branches the configuration decides are resolved; runtime branches keep both paths with their guard. A loop over
a list of layers becomes a stack with one template per structural variant. Nothing here names a model.
"""

import ast
import re
from dataclasses import dataclass, field

from arch_ir import (
    GLUE,
    JOINS,
    OPAQUE,
    SIGNIFICANT,
    SPLITS,
    UNKNOWN,
    Instance,
    Leaf,
    Opaque,
    Ref,
    Tuple_,
    known,
    signature,
)

LAYOUT = {"float", "half", "to", "view", "reshape", "expand", "unsqueeze", "squeeze", "transpose", "contiguous"}
SHAPES = {"size", "shape", "dtype", "device", "ndim", "dim", "numel", "is_cuda", "element_size"}
ACTIVATIONS = {"sigmoid", "silu", "relu", "gelu", "softplus", "tanh", "exp", "score_softmax"}
MAX_DEPTH = 24


@dataclass
class Node:
    id: str
    op: str
    label: str
    file: str
    lines: list
    inputs: list
    scope: list
    guards: list
    attrs: dict = field(default_factory=dict)


@dataclass
class Stack:
    """A loop over a list of layers: per-index variant keys and one lowered template per variant."""

    id: str
    attr: str
    variants: list  # variant key per index
    templates: dict  # key -> {"nodes": [...], "input": param refs, "output": Ref}
    instances: dict  # key -> representative Instance
    scope: list


def widens(arg):
    """`k * t.shape[-1]` (or `t.shape[-1] * k`) with k a constant expression other than 1."""
    if not isinstance(arg, ast.BinOp) or not isinstance(arg.op, ast.Mult):
        return False
    sides = [arg.left, arg.right]
    width = [x for x in sides if re.fullmatch(r"[\w.]+\.shape\[-1\]", ast.unparse(x))]
    other = [x for x in sides if x not in width]
    return len(width) == 1 and len(other) == 1 and ast.unparse(other[0]) not in ("1",)


def input_embeddings(inst):
    """Transformers' default get_input_embeddings(): the nearest `embed_tokens` module under the model."""
    queue = [inst]
    while queue:
        x = queue.pop(0)
        hit = x.attrs.get("embed_tokens")
        if isinstance(hit, (Instance, Leaf)):
            return hit
        queue.extend(v for v in x.attrs.values() if isinstance(v, Instance))
    return None


class Tracer:
    def __init__(self, builder):
        self.b = builder
        self.src = builder.src
        self.nodes = []
        self.stacks = []
        self.scope = []
        self.guards = []
        self.file = ""
        self.depth = 0
        self.sites = []
        self.sink = self.nodes

    # ------------------------------------------------------------------ nodes
    def emit(self, op, label, x, inputs, **attrs):
        node = Node(
            f"n{len(self.nodes) + sum(len(t['nodes']) for s in self.stacks for t in s.templates.values())}_{len(self.sink)}",
            op,
            label,
            self.file,
            [x.lineno, getattr(x, "end_lineno", x.lineno)],
            [r for r in inputs if isinstance(r, Ref)],
            list(self.scope),
            list(self.guards),
            {k: v for k, v in {**attrs, "sites": list(self.sites) or None}.items() if v is not None},
        )
        self.sink.append(node)
        return Ref(node.id)

    def refs(self, value):
        if isinstance(value, Ref):
            return [value]
        if isinstance(value, (Tuple_, list, tuple)):
            return [r for v in value for r in self.refs(v)]
        if isinstance(value, dict):
            return [r for v in value.values() for r in self.refs(v)]
        return []

    # ------------------------------------------------------------------ entry points
    def module(self, inst, args, kwargs, method="forward"):
        fn, owner = self.src.method(inst.cls, method)
        if fn is None or self.depth > MAX_DEPTH:
            return OPAQUE
        self.depth += 1
        old_file = self.file
        self.file = self.src.where.get(owner, self.file)
        env = {"self": inst}
        params = [a.arg for a in fn.args.args][1:]
        for n_, d in zip(params[len(params) - len(fn.args.defaults) :], fn.args.defaults):
            env[n_] = self.b.ev(d, env)
        for k, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
            env[k.arg] = self.b.ev(d, env) if d is not None else OPAQUE
        for name, value in zip(params, args):
            env[name] = value
        for name, value in kwargs.items():
            if name in params or any(k.arg == name for k in fn.args.kwonlyargs):
                env[name] = value
        for p in params:
            env.setdefault(p, OPAQUE)
        if fn.args.kwarg:
            env[fn.args.kwarg.arg] = {k: v for k, v in kwargs.items() if k not in params}
        try:
            result = self.block(fn.body, env)
        finally:
            self.file = old_file
            self.depth -= 1
        return result

    def root(self, inst):
        """Lower the root forward. Parameters annotated as tensors are graph inputs; the rest stay unknown."""
        fn, _ = self.src.method(inst.cls, "forward")
        kwargs = {}
        for a in fn.args.args[1:] + fn.args.kwonlyargs:
            ann = ast.unparse(a.annotation) if a.annotation is not None else ""
            kwargs[a.arg] = Ref(None, name=a.arg) if "Tensor" in ann else UNKNOWN
        return self.module(inst, [], kwargs)

    # ------------------------------------------------------------------ statements
    def block(self, body, env):
        for s in body:
            result = self.stmt(s, env)
            if result is not None:
                return result[0]
        return None

    def stmt(self, s, env):
        if isinstance(s, ast.Return):
            return (self.expr(s.value, env, s) if s.value is not None else None,)
        if isinstance(s, (ast.Assign, ast.AnnAssign)):
            if s.value is None:
                return None
            value = self.expr(s.value, env, s)
            for t in s.targets if isinstance(s, ast.Assign) else [s.target]:
                self.store(t, value, env, s)
        elif isinstance(s, ast.AugAssign):
            cur = self.expr(s.target, env, s)
            val = self.expr(s.value, env, s)
            if self.refs(cur) or self.refs(val):
                op = {ast.Add: "add", ast.Mult: "multiply", ast.Div: "divide", ast.Sub: "subtract"}.get(
                    type(s.op), "math"
                )
                minor = not (self.refs(cur) and self.refs(val))
                name = ast.unparse(s.target).split("[")[0]
                ref = self.emit(op, name, s, self.refs(cur) + self.refs(val), minor=minor or None,
                                expr=self.annotate(s, env) if minor else None)  # fmt: skip
                self.store(s.target, ref, env, s)
            elif known(cur, val):
                self.b.assign(s.target, self.b.ev(ast.BinOp(s.target, s.op, s.value), env), env, env.get("self"))
        elif isinstance(s, ast.If):
            test = self.static(s.test, env)
            if test is not OPAQUE:
                return self.branch(s.body if test else s.orelse, env)
            cond = ast.unparse(s.test)
            if len(s.body) == 1 and isinstance(s.body[0], (ast.Continue, ast.Raise)) and not s.orelse:
                return None
            yes, no = dict(env), dict(env)
            self.guards.append(cond)
            ry = self.branch(s.body, yes)
            self.guards[-1] = "not (" + cond + ")"
            rn = self.branch(s.orelse, no)
            self.guards.pop()
            for k in set(yes) | set(no):
                a, b = yes.get(k, OPAQUE), no.get(k, OPAQUE)
                if a is b or a == b:
                    env[k] = a
                elif self.refs(a) and self.refs(b) and isinstance(a, Ref) and isinstance(b, Ref):
                    env[k] = self.emit("select", k, s, [a, b], minor=True, branches=[cond, "not (" + cond + ")"])
                elif self.refs(a) or self.refs(b):
                    env[k] = a if self.refs(a) else b
                else:
                    env[k] = OPAQUE  # runtime-dependent plain value
            if ry is not None and rn is not None:
                return (
                    ry
                    if not self.refs(rn[0])
                    else rn
                    if not self.refs(ry[0])
                    else (self.emit("select", "return", s, self.refs(ry[0])[:1] + self.refs(rn[0])[:1], minor=True),)
                )
            if ry is not None and not s.orelse:
                env["__pending_return__"] = ry
        elif isinstance(s, ast.For):
            self.loop(s, env)
        elif isinstance(s, ast.While):
            self.guards.append("while " + ast.unparse(s.test))
            self.branch(s.body, env)
            self.guards.pop()
        elif isinstance(s, ast.With):
            return self.branch(s.body, env)
        elif isinstance(s, ast.Try):
            return self.branch(s.body + s.orelse, env)
        elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
            call = s.value
            if (isinstance(call.func, ast.Attribute) and call.func.attr in ("append", "extend")
                    and isinstance(call.func.value, ast.Name) and call.args):  # fmt: skip
                value = self.expr(call.args[0], env, s)
                cur = env.get(call.func.value.id)
                if self.refs(value) and isinstance(cur, (list, Tuple_)):
                    env[call.func.value.id] = Tuple_([*cur, *(value if call.func.attr == "extend" else [value])])
                    return None
            self.expr(call, env, s)
        return None

    def branch(self, body, env):
        r = self.block(body, env)
        return (r,) if r is not None else None

    def static(self, test, env):
        """Evaluate a condition from configuration and module state only; runtime tensors make it unknown."""
        if (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], (ast.Is, ast.IsNot))
                and isinstance(test.left, ast.Name) and isinstance(test.comparators[0], ast.Constant)
                and test.comparators[0].value is None):  # fmt: skip
            value = env.get(test.left.id)
            producer = next((n for n in reversed(self.sink) if isinstance(value, Ref) and n.id == value.node), None)
            if producer is not None and not producer.guards and not self.guards:
                # An operation that always runs produces a tensor, never None. Conditional producers stay dynamic.
                return isinstance(test.ops[0], ast.IsNot)
        names = {n.id for n in ast.walk(test) if isinstance(n, ast.Name)}
        if any(self.refs(env.get(n)) or isinstance(env.get(n), Opaque) and n != "self" for n in names if n in env):
            return OPAQUE
        v = self.b.ev(test, {k: v for k, v in env.items() if not self.refs(v)})
        return v if known(v) else OPAQUE

    def store(self, target, value, env, s):
        if isinstance(target, ast.Name):
            env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, Ref) and value.node:
                vals = [Ref(value.node, i, getattr(e, "id", "")) for i, e in enumerate(target.elts)]
            elif isinstance(value, (Tuple_, list, tuple)):
                vals = [Ref(v.node, v.port, getattr(e, "id", "")) if isinstance(v, Ref) and v.port is not None
                        and not v.name else v for v, e in zip(list(value), target.elts)]  # fmt: skip
            else:
                vals = [value] * len(target.elts)
            for t, v in zip(target.elts, vals + [OPAQUE] * len(target.elts)):
                self.store(t, v, env, s)
        elif isinstance(target, ast.Subscript):
            base = target.value
            if isinstance(base, ast.Attribute) and ast.unparse(base.value) == "self":
                if self.refs(value):  # writing a module buffer: persistent state
                    self.emit("cache", base.attr, s, self.refs(value), state=base.attr)
            elif isinstance(base, ast.Name) and isinstance(env.get(base.id), dict):
                key = self.b.ev(target.slice, {k: v for k, v in env.items() if not self.refs(v)})
                if key is not OPAQUE:
                    env[base.id] = {**env[base.id], key: value}
            elif isinstance(base, ast.Name) and self.refs(value):
                env[base.id] = self.emit(
                    "scatter", base.id, s, self.refs(env.get(base.id)) + self.refs(value), minor=True
                )
        elif isinstance(target, ast.Attribute):
            if ast.unparse(target.value) == "self" and self.refs(value):
                self.emit("cache", target.attr, s, self.refs(value), state=target.attr)

    # ------------------------------------------------------------------ loops
    def loop(self, s, env):
        items = self.b.ev(s.iter, {k: v for k, v in env.items() if not self.refs(v)})
        seq = None
        it = s.iter
        if isinstance(it, ast.Call) and ast.unparse(it.func) == "enumerate":
            it = it.args[0]
        base = self.b.ev(it, {k: v for k, v in env.items() if not self.refs(v)})
        if isinstance(base, list) and base and all(isinstance(x, Instance) for x in base):
            seq = base
        if seq is not None and len(seq) > 1:
            self.stack(s, env, seq)
            return
        target_items = list(items) if isinstance(items, (list, range, tuple)) else []
        first = target_items[0] if target_items else OPAQUE
        self.b.bind(s.target, first, env)
        self.guards.append("for " + ast.unparse(s.target) + " in " + ast.unparse(s.iter))
        before = len(self.sink)
        self.block(s.body, env)
        for n in self.sink[before:]:
            n.attrs.setdefault("repeat", len(target_items) or "loop")
        self.guards.pop()

    def stack(self, s, env, seq):
        """A loop over modules: lower the body once per structural variant and expose the result as one value."""
        keys = [signature(x) + self.branch_state(x) for x in seq]
        uniq = list(dict.fromkeys(keys))
        carried = [n for n in self.assigned(s.body) if n in env]
        st = Stack(f"stack{len(self.stacks)}", ast.unparse(s.iter), keys, {}, {}, list(self.scope))
        st.members = list(seq)
        loop_vars = {n.id for n in ast.walk(s.target) if isinstance(n, ast.Name)}
        st.streams = []
        for n in ast.walk(ast.Module(body=s.body, type_ignores=[])):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in loop_vars:
                st.streams = [a.id for a in n.args if isinstance(a, ast.Name)]
                break
        self.stacks.append(st)
        outer = self.sink
        inputs = {k: env[k] for k in carried if self.refs(env[k])}
        for key in uniq:
            rep = seq[keys.index(key)]
            local = dict(env)
            for k in inputs:
                local[k] = Ref(None, name=k)
            tgt = s.target
            if isinstance(tgt, ast.Tuple) and len(tgt.elts) == 2:
                self.b.bind(tgt.elts[0], keys.index(key), local)
                self.b.bind(tgt.elts[1], rep, local)
            else:
                self.b.bind(tgt, rep, local)
            self.sink = []
            self.block(s.body, local)
            st.templates[key] = dict(nodes=self.sink, inputs=sorted(inputs), outputs={k: local.get(k) for k in inputs})
            st.instances[key] = rep
        self.sink = outer
        inner = {n.id for t in st.templates.values() for n in t["nodes"]}
        side = [
            r for t in st.templates.values() for n in t["nodes"] for r in n.inputs if r.node and r.node not in inner
        ]
        rep0 = st.instances[uniq[0]]
        fn, owner = self.src.method(rep0.cls, "forward")
        ref = self.emit("layers", st.attr, s, [r for v in inputs.values() for r in self.refs(v)] + side, stack=st.id,
                        repeat=len(seq), callee_span=[fn.lineno, fn.end_lineno] if fn else None,
                        callee_file=self.src.where.get(owner) if fn else None)  # fmt: skip
        for k in inputs:
            env[k] = ref

    def branch_state(self, inst):
        """Scalar attributes the module's own forward branches on (if/while/ternary tests). Two layers with the same
        submodules but different values take different static paths, so they need separate templates."""
        fn, _ = self.src.method(inst.cls, "forward")
        if fn is None:
            return ""
        used = sorted({n.attr for t in ast.walk(fn) if isinstance(t, (ast.If, ast.IfExp, ast.While))
                       for n in ast.walk(t.test)
                       if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self"})  # fmt: skip
        state = [f"{k}={inst.attrs[k]!r}" for k in used
                 if isinstance(inst.attrs.get(k), (bool, int, str)) and not isinstance(inst.attrs.get(k), Instance)]  # fmt: skip
        return "|branch:" + ",".join(state) if state else ""

    def assigned(self, body):
        out = []
        for n in ast.walk(ast.Module(body=body, type_ignores=[])):
            if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                    for x in ast.walk(t):
                        if isinstance(x, ast.Name):
                            out.append(x.id)
        return list(dict.fromkeys(out))

    # ------------------------------------------------------------------ expressions
    def expr(self, x, env, s):
        try:
            return self._expr(x, env, s)
        except RecursionError:
            return OPAQUE

    def _expr(self, x, env, s):
        if x is None:
            return None
        if isinstance(x, ast.Name):
            return env.get(x.id, self.src.globals.get(x.id, OPAQUE))
        if isinstance(x, ast.Constant):
            return x.value
        if isinstance(x, ast.Attribute):
            base = self._expr(x.value, env, s)
            if isinstance(base, Ref):
                return OPAQUE if x.attr in SHAPES else base  # T, mT, real: layout only
            if isinstance(base, dict) and x.attr in base:
                return base[x.attr]
            return self.b.ev(x, {k: v for k, v in env.items() if not self.refs(v)})
        if isinstance(x, ast.Subscript):
            base = self._expr(x.value, env, s)
            if isinstance(base, Ref):
                idx = self._expr(x.slice, env, s)
                if isinstance(idx, Ref):  # rows picked by a tensor of indices: a gather, not a view
                    return self.emit("select", self.target_name(s) if s is not None else "select", x, [base, idx],
                                     fn=ast.unparse(x))  # fmt: skip
                return base
            if isinstance(base, Leaf) and base.kind == "param" and len(base.shape) >= 2:
                return Leaf("param", base.shape[1:], base.cls, dict(base.attrs, stacked=base.shape[0]))
            if isinstance(base, Tuple_):
                idx = self.b.ev(x.slice, {k: v for k, v in env.items() if not self.refs(v)})
                return base[idx] if isinstance(idx, int) and -len(base) <= idx < len(base) else OPAQUE
            if isinstance(base, dict) and any(self.refs(v) for v in base.values()):
                idx = self.b.ev(x.slice, {k: v for k, v in env.items() if not self.refs(v)})
                if isinstance(idx, int):
                    vals = [v for v in base.values() if v is not None]
                    return vals[idx] if -len(vals) <= idx < len(vals) else OPAQUE
            if isinstance(base, (list, dict)):
                idx = self.b.ev(x.slice, {k: v for k, v in env.items() if not self.refs(v)})
                try:
                    return base[idx]
                except (KeyError, IndexError, TypeError):
                    return OPAQUE
            return self.b.ev(x, {k: v for k, v in env.items() if not self.refs(v)})
        if isinstance(x, (ast.Tuple, ast.List)):
            return Tuple_(self._expr(e, env, s) for e in x.elts)
        if isinstance(x, ast.Dict):
            return {
                self.b.ev(k, env) if k is not None else None: self._expr(v, env, s) for k, v in zip(x.keys, x.values)
            }
        if isinstance(x, ast.BinOp):
            a, b = self._expr(x.left, env, s), self._expr(x.right, env, s)
            ra, rb = self.refs(a), self.refs(b)
            if not ra and not rb:
                return self.b.ev(x, {k: v for k, v in env.items() if not self.refs(v)})
            op = {ast.Add: "add", ast.Sub: "subtract", ast.Mult: "multiply", ast.Div: "divide", ast.MatMult: "matmul",
                  ast.BitXor: "hash", ast.Mod: "hash", ast.Pow: "power"}.get(type(x.op), "math")  # fmt: skip
            label = self.target_name(s)
            param = next((v for v in (a, b) if isinstance(v, Leaf) and v.kind == "param"), None)
            both = bool(ra and rb) or param is not None
            return self.emit(op, label, x, ra + rb, minor=None if both else True, expr=None if both else ast.unparse(x),
                             param=param.shape if param is not None else None)  # fmt: skip
        if isinstance(x, ast.UnaryOp):
            v = self._expr(x.operand, env, s)
            if self.refs(v):
                return self.emit("negate", self.target_name(s), x, self.refs(v), minor=True)
            return self.b.ev(x, {k: v for k, v in env.items() if not self.refs(v)})
        if isinstance(x, ast.IfExp):
            test = self.static(x.test, env)
            if test is not OPAQUE:
                return self._expr(x.body if test else x.orelse, env, s)
            a, b = self._expr(x.body, env, s), self._expr(x.orelse, env, s)
            if self.refs(a) and self.refs(b):
                return self.emit("select", self.target_name(s), x, self.refs(a)[:1] + self.refs(b)[:1], minor=True,
                                 branches=[ast.unparse(x.test)])  # fmt: skip
            if self.refs(a) or self.refs(b):
                return a if self.refs(a) else b
            return a if a is b or (known(a, b) and a == b) else OPAQUE  # a runtime choice between plain values
        if isinstance(x, (ast.Compare, ast.BoolOp)):
            for part in ast.iter_child_nodes(x):
                if isinstance(part, ast.expr):
                    self._expr(part, env, s)
            return self.b.ev(x, {k: v for k, v in env.items() if not self.refs(v)})
        if isinstance(x, ast.Call):
            return self.call(x, env, s)
        if isinstance(x, ast.Starred):
            return self._expr(x.value, env, s)
        if isinstance(x, ast.ListComp) and len(x.generators) == 1:
            gen = x.generators[0]
            items = self.b.ev(gen.iter, {k: v for k, v in env.items() if not self.refs(v)})
            if isinstance(items, (range, list, tuple)) and len(items) <= 8:
                out = []
                for item in items:
                    local = dict(env)
                    self.b.bind(gen.target, item, local)
                    out.append(self._expr(x.elt, local, s))
                return Tuple_(out)
        if isinstance(x, ast.JoinedStr):
            return OPAQUE
        for part in ast.iter_child_nodes(x):
            if isinstance(part, ast.expr):
                self._expr(part, env, s)
        return OPAQUE

    def target_name(self, s):
        if isinstance(s, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            t = s.targets[0] if isinstance(s, ast.Assign) else s.target
            names = [n.id for n in ast.walk(t) if isinstance(n, ast.Name)]
            return names[0] if names else ast.unparse(t)
        if isinstance(s, ast.Return):
            return "return"
        return "expr"

    def call(self, x, env, s):
        f = x.func
        base, target, method = None, None, None
        me = env.get("self")
        if (isinstance(f, ast.Attribute) and f.attr == "forward" and ast.unparse(f.value) == "super()"
                and isinstance(me, Instance) and isinstance(me.attrs.get("weight"), Leaf)
                and self.src.method(me.cls, "forward")[1] == me.cls):  # fmt: skip
            # the inherited forward of a weighted base outside the pinned files (nn.Embedding, nn.Linear) applies it
            w = me.attrs["weight"]
            tensors = [r for a in x.args for r in self.refs(self._expr(a, env, s))]
            label = (me.path or "weight").split(".")[-1]
            return self.emit(w.kind, label, x, tensors, shape=w.shape or None, cls=me.cls, module=me.path)
        if isinstance(f, ast.Attribute):
            base = self._expr(f.value, env, s)  # evaluated exactly once
            if isinstance(base, Instance):
                sub = base.attrs.get(f.attr)
                if isinstance(sub, (Instance, Leaf)):
                    target = sub
                elif self.src.method(base.cls, f.attr)[0] is not None:
                    method = f.attr
        elif isinstance(f, ast.Name):
            v = env.get(f.id)
            if isinstance(v, (Instance, Leaf)):
                target = v
        elif isinstance(f, ast.Subscript):
            v = self._expr(f, env, s)
            if isinstance(v, (Instance, Leaf)):
                target = v
        elif isinstance(f, ast.Call) and isinstance(f.func, ast.Attribute) and f.func.attr == "get_input_embeddings":
            owner = self._expr(f.func.value, env, s)
            if isinstance(owner, Instance) and self.src.method(owner.cls, "get_input_embeddings")[0] is None:
                target = input_embeddings(owner)  # Transformers default: the base model's `embed_tokens` layer
        args = [self._expr(a, env, s) for a in x.args]
        kwargs = {k.arg: self._expr(k.value, env, s) for k in x.keywords if k.arg}
        for k in x.keywords:
            if k.arg is None:
                extra = self._expr(k.value, env, s)
                if isinstance(extra, dict):
                    kwargs.update({a: b for a, b in extra.items() if a not in kwargs})
        tensors = [r for v in [*args, *kwargs.values()] for r in self.refs(v)]
        name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else ast.unparse(f))
        static_env = {k: v for k, v in env.items() if not self.refs(v)}
        if isinstance(target, Leaf):
            return self.emit(target.kind, name, x, tensors, shape=target.shape or None, cls=target.cls,
                             **{k: v for k, v in target.attrs.items() if k != "bias"},
                             **({"bias": True} if target.attrs.get("bias") is True else {}))  # fmt: skip
        if isinstance(target, Instance):
            if target.leaf is not None:
                ports = self.returns(target.cls)
                fn, owner = self.src.method(target.cls, "forward")
                facts = {
                    k: v for k, v in target.attrs.items() if isinstance(v, (str, int, float, bool)) and k != "training"
                }
                ref = self.emit(target.leaf.kind, name, x, tensors, shape=target.leaf.shape or None,
                                cls=target.cls, module=target.path, ports=ports, facts=facts or None,
                                callee_span=[fn.lineno, fn.end_lineno] if fn else None,
                                callee_file=self.src.where.get(owner) if fn else None)  # fmt: skip
                return Tuple_(Ref(ref.node, i) for i in range(ports)) if ports else ref
            self.scope.append(target.path or name)
            self.sites.append([self.file, x.lineno, getattr(x, "end_lineno", x.lineno)])
            try:
                return self.module(target, args, kwargs)
            finally:
                self.scope.pop()
                self.sites.pop()
        if method is not None:
            return self.module(base, args, kwargs, method=method)
        if isinstance(f, ast.Name) and f.id in self.src.functions:
            fn = self.src.functions[f.id]
            if not tensors:
                return self.b.pure(fn, args, kwargs) if known(*args, *kwargs.values()) else OPAQUE
            ports = self.function_ports(fn)
            params = [a.arg for a in fn.args.args]
            static = {
                params[i]: v for i, v in enumerate(args) if i < len(params) and isinstance(v, (int, float, str, bool))
            }
            static.update({k: v for k, v in kwargs.items() if isinstance(v, (int, float, str, bool))})
            ref = self.emit("helper", f.id, x, tensors, callee=f.id, callee_span=[fn.lineno, fn.end_lineno],
                            callee_file=self.src.where.get(f.id), ports=ports or None, args=static or None)  # fmt: skip
            return Tuple_(Ref(ref.node, i) for i in range(ports)) if ports else ref
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and "cache" in f.value.id.lower():
            if name.startswith("update"):
                group = next(
                    (v for k, v in kwargs.items() if re.search(r"group|ratio", k) and isinstance(v, int)), None
                )
                ref = self.emit("cache", name, x, tensors, state=name, group=group)
                return Tuple_(Ref(ref.node, i) for i in range(len(tensors))) if len(tensors) > 1 else ref
            return OPAQUE
        base_refs = self.refs(base) if isinstance(base, (Ref, Tuple_)) else []
        if isinstance(base, Leaf) and base.kind == "param" and name in LAYOUT:
            # a learned tensor keeps its identity through casts and views (query tables, scales); after a view its
            # stored shape no longer describes the operand
            if name in ("float", "half", "to", "contiguous"):
                return base
            return Leaf("param", base.shape, base.cls, dict(base.attrs, reshaped=True))
        inputs = base_refs + tensors
        lname = name.lower()
        if name == "get" and isinstance(base, dict) and args:
            key = args[0]
            return base.get(key, args[1] if len(args) > 1 else None) if not isinstance(key, Ref) else OPAQUE
        if name in SPLITS and not base_refs and tensors:  # torch.chunk(t, ...) / torch.split(t, ...)
            base_refs = tensors[:1]
            x_args = x.args[1:]
        else:
            x_args = x.args
        if name in SPLITS and base_refs:
            n = self.b.ev(x_args[0], static_env) if x_args and name == "chunk" else None
            ref = base_refs[0]
            producer = next((m for m in self.sink if m.id == ref.node), None)
            if producer is not None:
                producer.attrs.setdefault("split", ast.unparse(x))
            return Tuple_(Ref(ref.node, i) for i in range(n if isinstance(n, int) else 3))
        if name in SHAPES:
            return OPAQUE
        if name.endswith("_") and not name.startswith("_") and base_refs and isinstance(f.value, ast.Name) and tensors:
            op = {"index_add_": "add", "scatter_add_": "add", "add_": "add", "mul_": "multiply", "div_": "divide",
                  "copy_": "copy"}.get(name)  # fmt: skip
            if op:
                ref = self.emit(op, f.value.id, x, inputs, minor=True if op == "copy" else None, fn=ast.unparse(f))
                env[f.value.id] = ref
                return ref
        if name in SIGNIFICANT and inputs:
            label = self.target_name(s)
            weight = next((a for a in args if isinstance(a, Leaf) and a.kind == "param" and not a.attrs.get("reshaped")),
                          None)  # fmt: skip
            return self.emit(SIGNIFICANT[name], label, x, inputs, fn=ast.unparse(f),
                             shape=weight.shape if weight is not None and weight.shape else None)  # fmt: skip
        learned = [a for a in args if isinstance(a, Leaf) and a.kind == "param"]
        positions = sum(isinstance(a, (Ref, Leaf)) for a in args)  # operands by position (keys may equal values)
        if (
            ("attention" in lname or "attn" in lname)
            and "mask" not in lname
            and max(len(inputs) + len(learned), positions) >= 3
        ):
            # a learned query or key passed as a parameter counts as an operand (attention over stored states)
            for k, v in kwargs.items():  # an operand passed by keyword keeps the code's name for its role
                for r in self.refs(v):
                    producer = next((m for m in self.sink if m.id == r.node), None)
                    if producer is not None:
                        producer.attrs.setdefault("role", k)
            return self.emit("attention", name, x, inputs, fn=ast.unparse(f),
                             query=learned[0].shape if learned and learned[0].shape else None)  # fmt: skip
        if name in JOINS and len({r.node for r in inputs}) > 1:
            # A mask or selector computed elsewhere changes which values survive: keep it as a node.
            ref = self.emit(JOINS[name], self.target_name(s), x, inputs, fn=ast.unparse(f))
            if name.endswith("_") and isinstance(f.value, ast.Name):
                env[f.value.id] = ref
            return ref
        if name in ("reshape", "view") and base_refs and x.args and widens(x.args[-1]):
            # the last axis becomes an integer multiple of the input width: neighbouring rows are concatenated
            return self.emit("reshape_concat", name, x, inputs, fn=ast.unparse(f), factor=ast.unparse(x.args[-1]))
        if name in GLUE or lname.startswith(("new_", "get_", "is_")):
            return inputs[0] if inputs else self.b.ev(x, static_env)
        if name[:1].isupper() and kwargs and not args and name not in self.src.classes:
            return dict(kwargs)  # an external result record: keep its fields apart
        if inputs:
            return self.emit("call", name, x, inputs, minor=True, fn=ast.unparse(f))
        return self.b.ev(x, static_env)

    def annotate(self, s, env):
        """Source text of a minor step, with configuration scalars it reads shown as their values."""
        text = ast.unparse(s)
        values = []
        for n in ast.walk(s):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self":
                v = self.b.ev(n, {k: v for k, v in env.items() if not self.refs(v)})
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    values.append(f"{ast.unparse(n)} = {v:g}")
        return text + (f" ({', '.join(values)})" if values else "")

    def returns(self, cls):
        fn, _ = self.src.method(cls, "forward")
        if fn is None:
            return None
        for n in ast.walk(fn):
            if isinstance(n, ast.Return) and isinstance(n.value, ast.Tuple):
                return len(n.value.elts)
        return None

    def function_ports(self, fn):
        sizes = {
            len(n.value.elts) for n in ast.walk(fn) if isinstance(n, ast.Return) and isinstance(n.value, ast.Tuple)
        }
        return max(sizes) if sizes else 0
