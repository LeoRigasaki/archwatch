"""Drafter (speculative decoding) graph from pinned runtime source, statically.

The drafter's runtime classes are instantiated with the static evaluator (no publisher code runs). Their
entry methods are then walked statement by statement, def-use style, emitting one operation per call to a
submodule, a pinned helper function or a tensor primitive. Unknown branches follow one policy:

* a test with no tensor operand (hardware, kernel or backend capability) follows the portable path, the
  `else` side, and the skipped alternative is recorded with its lines;
* a test on tensor data traces both sides, and the operations carry the test as a guard;
* a branch that only returns its inputs unchanged (empty-batch guards) is skipped.

Masking and windows come from evaluating the drafter's configuration builder on the checkpoint config.
Parameters are reconciled against the drafter's tensor header. Nothing here names a model or checkpoint.
"""

import ast
import hashlib
from pathlib import Path

import arch_ir as ir

PRIMITIVES = {
    "softmax": "softmax", "sigmoid": "sigmoid", "tanh": "tanh", "cat": "concat", "stack": "concat",
    "addmm": "projection", "matmul": "matmul", "bmm": "matmul", "einsum": "matmul", "silu": "activation",
    "gelu": "activation", "relu": "activation", "where": "select", "index_copy_": "write", "index_select": "read",
    "split": "split", "chunk": "split", "linear": "projection", "embedding": "lookup", "store": "cache_write",
    "store_prefix": "cache_write",
}  # fmt: skip
PASS = {"view", "reshape", "to", "float", "contiguous", "clone", "expand", "unsqueeze", "squeeze", "transpose",
        "flatten", "unflatten", "view_as", "long", "permute", "type", "new_zeros", "new_empty"}  # fmt: skip


def library_kind(name):
    """The operation an imported runtime module performs, read from its library name."""
    low = name.lower()
    for words, kind in ((("attention",), "attention"), (("rope", "rotary"), "rope"),
                        (("silu", "gelu", "act"), "activation"), (("norm",), "rmsnorm")):  # fmt: skip
        if any(w in low for w in words):
            return kind
    return "module"


class Multi(list):
    """Per-element values of a returned tuple."""


class Node:
    def __init__(self, nid, op, name, file, lines, inputs, scope, guards, **attrs):
        self.id, self.op, self.name, self.file, self.lines = nid, op, name, file, lines
        self.inputs, self.scope, self.guards, self.attrs = inputs, scope, guards, attrs


class Flow:
    """Def-use walk of method bodies over instantiated modules."""

    def __init__(self, src, builder, files):
        self.src, self.b, self.files = src, builder, files
        self.nodes, self.alternates, self.depth, self.params, self.stopped = [], [], 0, {}, False
        self.done, self.pending, self.calls = {}, set(), {}
        self.where = {}  # function node -> file
        for path, text in files.items():
            for x in ast.walk(ast.parse(text)):
                if isinstance(x, ast.FunctionDef):
                    self.where[(path, x.lineno)] = x

    def file_of(self, fn):
        return next(p for (p, line), f in self.where.items() if line == fn.lineno and f.name == fn.name
                    and ast.unparse(f) == ast.unparse(fn))  # fmt: skip

    def emit(self, op, name, file, x, inputs, scope, guards, **attrs):
        n = Node(len(self.nodes), op, name, file, [x.lineno, x.end_lineno], sorted(set(inputs)), scope,
                 list(guards), **attrs)  # fmt: skip
        self.nodes.append(n)
        return {("node", n.id)}

    # ------------------------------------------------------------------ values
    def refs(self, value):
        if isinstance(value, set):
            return value
        if isinstance(value, ir.Leaf) and value.kind == "param":
            return set()
        if isinstance(value, (list, tuple)):
            out = set()
            for v in value:
                out |= self.refs(v)
            return out
        return set()

    def tensors(self, x, env):
        """Producers of the tensors an expression reads."""
        out = set()
        for n in ast.walk(x):
            if isinstance(n, ast.Name) and n.id in env:
                out |= self.refs(env[n.id])
        return out

    def static(self, x, env):
        if isinstance(x, ast.Compare) and len(x.ops) == 1 and isinstance(x.comparators[0], ast.Constant):
            left, right = x.left, x.comparators[0].value
            if right is None and isinstance(x.ops[0], (ast.Is, ast.IsNot)) and isinstance(left, ast.Name):
                if isinstance(env.get(left.id), set) and env[left.id]:  # a produced tensor is never None
                    return isinstance(x.ops[0], ast.IsNot)
            if right is None and isinstance(x.ops[0], (ast.Is, ast.IsNot)):
                value = self.static(left, env)
                if not ir.known(value) and not isinstance(value, (ir.Instance, ir.Leaf)):
                    return ir.OPAQUE  # an unknown value is not known to be None, or not None
                return (value is None) == isinstance(x.ops[0], ast.Is)
            if (right == 0 and isinstance(left, ast.Call) and isinstance(left.func, ast.Attribute)
                    and left.func.attr == "numel" and isinstance(x.ops[0], (ast.Eq, ast.NotEq))):  # fmt: skip
                return isinstance(x.ops[0], ast.NotEq)  # empty-batch guards: the batch holds tokens
        if isinstance(x, ast.BoolOp):
            parts = [self.static(v, env) for v in x.values]
            if isinstance(x.op, ast.And) and any(ir.known(p) and not p for p in parts):
                return False
            if isinstance(x.op, ast.Or) and any(ir.known(p) and p for p in parts):
                return True
            if all(ir.known(p) for p in parts):
                return all(parts) if isinstance(x.op, ast.And) else any(parts)
            return ir.OPAQUE
        if isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.Not):
            v = self.static(x.operand, env)
            return (not v) if ir.known(v) else ir.OPAQUE
        if isinstance(x, ast.IfExp):
            t = self.static(x.test, env)
            if ir.known(t):
                return self.static(x.body if t else x.orelse, env)
            return self.static(x.orelse, env) if self.capability(x.test, env) else ir.OPAQUE
        values = {k: v for k, v in env.items() if not isinstance(v, set)}
        for n in ast.walk(x):
            if isinstance(n, ast.Name) and isinstance(env.get(n.id), set):
                return ir.OPAQUE
        return self.b.ev(x, values)

    def capability(self, x, env):
        """A test whose unknown part reads no tensor: hardware, kernel or backend selection."""
        if isinstance(x, ast.BoolOp) and isinstance(x.op, ast.And):
            return any(not ir.known(self.static(v, env)) and not self.tensors(v, env) for v in x.values)
        return not self.tensors(x, env)

    def target(self, call, env):
        """What a call invokes: ('leaf', Leaf, owner), ('module', Instance), ('method', fn, Instance),
        ('function', fn) or None."""
        f = call.func
        if isinstance(f, ast.Attribute):
            base = self.static(f.value, env)
            if isinstance(base, ir.Instance):
                value = base.attrs.get(f.attr)
                if isinstance(value, ir.Leaf):
                    return ("leaf", value, base, f.attr)
                if isinstance(value, ir.Instance):
                    return ("module", value, f.attr)
                if isinstance(value, ir.External):
                    return ("external", value.name, base, f.attr)
                fn, _ = self.src.method(base.cls, f.attr)
                if fn is not None:
                    return ("method", fn, base)
                return None
            if isinstance(f.value, ast.Name) and f.value.id in self.src.classes and call.args:
                fn, _ = self.src.method(f.value.id, f.attr)
                first = self.static(call.args[0], env)
                if fn is not None and isinstance(first, ir.Instance):
                    return ("method", fn, first, "unbound")
            if isinstance(base, ir.Leaf) and f.attr in ("forward", "__call__"):
                return ("leaf", base, None, f.attr)
        if isinstance(f, ast.Name):
            value = env.get(f.id)
            if isinstance(value, ir.Instance):
                return ("module", value, f.id)
            if f.id in self.src.functions:
                return ("function", self.src.functions[f.id])
        return None

    # ------------------------------------------------------------------ walking
    def call(self, x, env, scope, guards, file):
        t = self.target(x, env)
        args = [a.value if isinstance(a, ast.Starred) else a for a in x.args]
        kwargs = {k.arg: k.value for k in x.keywords if k.arg}
        flows = set()
        for a in args + list(kwargs.values()):
            flows |= self.tensors(a, env)
        if isinstance(x.func, ast.Attribute):
            flows |= self.tensors(x.func.value, env)  # the receiver of a tensor method
        flows |= self.pending
        self.pending = set()
        name = ast.unparse(x.func).split(".")[-1]
        if t is None and isinstance(x.func, ast.Attribute):
            base = self.static(x.func.value, env)
            if (
                isinstance(base, ir.Instance)
                and base.attrs.get(x.func.attr, ...) is None
                and self.shared(base, x.func.attr)
            ):
                return self.emit("shared", x.func.attr, file, x, flows, base.path or scope, guards)
        if t and t[0] == "leaf":
            leaf, owner, attr = t[1], t[2], t[3]
            return self.emit(leaf.kind, attr, file, x, flows, (owner.path if owner else scope), guards,
                             shape=leaf.shape, cls=leaf.cls, bias=leaf.attrs.get("bias"))  # fmt: skip
        if t and t[0] == "external":
            return self.emit(library_kind(t[1]), t[3], file, x, flows, t[2].path, guards, cls=t[1])
        if t and t[0] == "module":
            inst = t[1]
            self.calls.setdefault(inst.path, (file, [x.lineno, x.end_lineno]))
            if inst.leaf is not None:
                return self.emit(inst.leaf.kind, t[2], file, x, flows, inst.path, guards,
                                 shape=inst.leaf.shape, cls=inst.cls)  # fmt: skip
            fn, _ = self.src.method(inst.cls, "forward")
            return self.descend(fn, inst, x, args, kwargs, env, guards, skip_self=True) if fn else flows
        if t and t[0] == "method":
            fn, inst = t[1], t[2]
            if len(t) > 3:  # Base.method(self, ...)
                args = args[1:]
            return self.descend(fn, inst, x, args, kwargs, env, guards, skip_self=True)
        if t and t[0] == "function":
            fn = t[1]
            path = self.src.where[fn.name]
            return self.emit("helper", fn.name, file, x, flows, scope, guards, callee=fn.name,
                             callee_file=path, callee_span=[fn.lineno, fn.end_lineno])  # fmt: skip
        if name in PRIMITIVES and flows:
            return self.emit(PRIMITIVES[name], name, file, x, flows, scope, guards, fn=ast.unparse(x.func))
        if isinstance(x.func, ast.Name) and x.func.id in self.src.imported and flows and not name[:1].isupper():
            return self.emit("helper", name, file, x, flows, scope, guards, callee=name, external=True)
        return flows

    def shared(self, inst, attr):
        """An attribute assigned from a method argument (a module the host model attaches at run time)."""
        for c in self.src.mro(inst.cls):
            for fn in self.src.classes[c].body:
                if not isinstance(fn, ast.FunctionDef) or fn.name == "__init__":
                    continue
                params = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
                for st in ast.walk(fn):
                    if isinstance(st, ast.Assign):
                        targets = [e for t in st.targets for e in (t.elts if isinstance(t, ast.Tuple) else [t])]
                        values = st.value.elts if isinstance(st.value, ast.Tuple) else [st.value] * len(targets)
                        for t, v in zip(targets, values):
                            if (isinstance(t, ast.Attribute) and ast.unparse(t.value) == "self" and t.attr == attr
                                    and isinstance(v, ast.Name) and v.id in params):  # fmt: skip
                                return True
        return False

    def descend(self, fn, inst, x, args, kwargs, env, guards, skip_self):
        if self.depth > 12:
            return set()
        params = [a.arg for a in fn.args.args][1 if skip_self else 0 :]
        sub = {"self": inst}
        defaults = fn.args.defaults
        for p, d in zip(params[len(params) - len(defaults) :], defaults):
            sub[p] = self.b.ev(d, {})
        for p, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
            if d is not None:
                sub[p.arg] = self.b.ev(d, {})
        for p, a in zip(params, args):
            sub[p] = self.value(a, env)
        for k, a in kwargs.items():
            sub[k] = self.value(a, env)
        for p in params + [a.arg for a in fn.args.kwonlyargs]:
            sub.setdefault(p, ir.OPAQUE)
        self.depth += 1
        out = self.body(fn.body, sub, inst.path, guards, self.file_of(fn))
        self.depth -= 1
        self.stopped = False
        return out

    def value(self, a, env):
        produced = self.tensors(a, env) | self.done.get(id(a), set())
        if produced:
            return produced
        return self.static(a, env)

    def expr(self, x, env, scope, guards, file):
        """Evaluate an expression for its producers, emitting calls inside it in evaluation order."""
        if isinstance(x, ast.Call):
            inner = set()
            parts = [a.value if isinstance(a, ast.Starred) else a for a in x.args] + [k.value for k in x.keywords]
            for a in parts:
                if any(isinstance(c, ast.Call) for c in ast.walk(a)):
                    got = self.expr(a, env, scope, guards, file)
                    got = set().union(*[g for g in got if isinstance(g, set)]) if isinstance(got, Multi) else got
                    self.done[id(a)] = got
                    inner |= got
            if isinstance(x.func, ast.Attribute):
                got = self.expr(x.func.value, env, scope, guards, file)
                inner |= set().union(*[g for g in got if isinstance(g, set)]) if isinstance(got, Multi) else got
            self.pending = inner
            result = self.call(x, env, scope, guards, file)
            if isinstance(result, Multi):
                return result
            if isinstance(x.func, ast.Attribute) and x.func.attr in PASS:
                return result | inner
            return result if result else inner
        if isinstance(x, ast.IfExp):
            test = self.static(x.test, env)
            if ir.known(test):
                return self.expr(x.body if test else x.orelse, env, scope, guards, file)
            if self.capability(x.test, env):
                self.alternates.append(dict(file=file, lines=[x.lineno, x.end_lineno], test=ast.unparse(x.test)))
                return self.expr(x.orelse, env, scope, guards, file)
            return self.expr(x.body, env, scope, guards, file) | self.expr(x.orelse, env, scope, guards, file)
        out = set()
        for c in ast.iter_child_nodes(x):
            if isinstance(c, ast.expr):
                out |= self.expr(c, env, scope, guards, file)
        if isinstance(x, ast.Name) and isinstance(env.get(x.id), set):
            out |= env[x.id]
        if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name) and x.value.id == "self":
            owner = env.get("self")
            leaf = owner.attrs.get(x.attr) if isinstance(owner, ir.Instance) else None
            if isinstance(leaf, ir.Leaf) and leaf.kind == "param":
                key = (owner.path, x.attr)
                if key not in self.params:
                    self.params[key] = self.emit("param", x.attr, file, x, set(), owner.path or scope, guards,
                                                 shape=leaf.shape)  # fmt: skip
                out |= self.params[key]
        return out

    def assign(self, target, value, env, static):
        if isinstance(target, ast.Name):
            env[target.id] = value if value else static
        elif isinstance(target, (ast.Tuple, ast.List)):
            parts = value if isinstance(value, Multi) and len(value) == len(target.elts) else [value] * len(target.elts)
            for t, v in zip(target.elts, parts):
                self.assign(t, v if isinstance(v, set) else set(), env, v if not isinstance(v, set) else ir.OPAQUE)
        elif isinstance(target, ast.Subscript):  # writing into part of a tensor keeps its earlier producers
            root = target.value
            while isinstance(root, (ast.Subscript, ast.Attribute)):
                root = root.value
            if isinstance(root, ast.Name) and isinstance(value, set):
                env[root.id] = (env[root.id] if isinstance(env.get(root.id), set) else set()) | value

    def body(self, stmts, env, scope, guards, file):
        returned = set()
        for st in stmts:
            if isinstance(st, ast.Return):
                if isinstance(st.value, ast.Tuple):
                    value = Multi(self.expr(e, env, scope, guards, file) or self.static(e, env) for e in st.value.elts)
                else:
                    value = self.expr(st.value, env, scope, guards, file) if st.value is not None else set()
                self.stopped = True  # after the value: evaluating it may call methods that return
                return merge(returned, value)
            if isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                v = st.value
                if v is None:
                    continue
                produced = self.expr(v, env, scope, guards, file)
                targets = st.targets if isinstance(st, ast.Assign) else [st.target]
                for t in targets:
                    if isinstance(st, ast.AugAssign) and isinstance(t, ast.Name) and isinstance(env.get(t.id), set):
                        produced |= env[t.id]
                    self.assign(t, produced, env, self.static(v, env) if not produced else ir.OPAQUE)
            elif isinstance(st, ast.Expr):
                self.expr(st.value, env, scope, guards, file)
            elif isinstance(st, ast.If):
                test = self.static(st.test, env)
                if ir.known(test):
                    returned = merge(returned, self.body(st.body if test else st.orelse, env, scope, guards, file))
                    if self.stopped:
                        return returned
                    continue
                data = not self.capability(st.test, env)
                trivial = all(isinstance(s, (ast.Return, ast.Assign, ast.Pass)) for s in st.body) and any(
                    isinstance(s, ast.Return) for s in st.body) and not any(
                    isinstance(c, ast.Call) for s in st.body for c in ast.walk(s))  # fmt: skip
                if trivial:
                    continue
                if not data:
                    self.alternates.append(dict(file=file, lines=[st.lineno, st.body[-1].end_lineno],
                                                test=ast.unparse(st.test)))  # fmt: skip
                    returned = merge(returned, self.body(st.orelse, env, scope, guards, file))
                    if self.stopped:
                        return returned
                    continue
                a, b = dict(env), dict(env)
                ra = self.body(st.body, a, scope, guards + [ast.unparse(st.test)], file)
                stop_a, self.stopped = self.stopped, False
                rb = self.body(st.orelse, b, scope, guards + [f"not ({ast.unparse(st.test)})"], file)
                stop_b, self.stopped = self.stopped, False
                returned = merge(returned, merge(ra, rb))
                if stop_a and stop_b:
                    self.stopped = True
                    return returned
                if stop_a:
                    a = b
                if stop_b:
                    b = a
                for k in set(a) | set(b):
                    va, vb = a.get(k), b.get(k)
                    env[k] = (va if isinstance(va, set) else set()) | (vb if isinstance(vb, set) else set()) or (
                        va if va is not None else vb)  # fmt: skip
            elif isinstance(st, ast.For):
                items = self.static(st.iter, env)
                if isinstance(items, (list, tuple, range)):
                    for item in items:
                        self.bind(st.target, item, env)
                        self.body(st.body, env, scope, guards, file)
                else:
                    self.body(st.body, env, scope, guards, file)
            elif isinstance(st, ast.With):
                returned = merge(returned, self.body(st.body, env, scope, guards, file))
        return returned

    def bind(self, target, value, env):
        if isinstance(target, ast.Name):
            env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (list, tuple)):
            for t, v in zip(target.elts, value):
                self.bind(t, v, env)


def merge(a, b):
    if isinstance(a, Multi) or isinstance(b, Multi):
        if not a:
            return b
        if not b:
            return a
        if isinstance(a, Multi) and isinstance(b, Multi) and len(a) == len(b):
            return Multi(x | y if isinstance(x, set) and isinstance(y, set) else (x if isinstance(x, set) else y)
                         for x, y in zip(a, b))  # fmt: skip
        return a if isinstance(a, Multi) else b
    return (a or set()) | (b or set())


# ---------------------------------------------------------------------------------------------- configuration
def lenient(x, env):
    """Evaluate a pure expression over JSON-like values; raise KeyError on anything unknown."""
    if isinstance(x, ast.Constant):
        return x.value
    if isinstance(x, ast.Name):
        if x.id in env:
            return env[x.id]
        if x.id in ("True", "False", "None"):
            return {"True": True, "False": False, "None": None}[x.id]
        raise KeyError(x.id)
    if isinstance(x, ast.Attribute):
        base = lenient(x.value, env)
        if isinstance(base, dict) and x.attr in base:
            return base[x.attr]
        raise KeyError(x.attr)
    if isinstance(x, ast.Subscript):
        base, idx = lenient(x.value, env), lenient(x.slice, env)
        return base[idx]
    if isinstance(x, ast.Slice):
        return slice(*(lenient(p, env) if p else None for p in (x.lower, x.upper, x.step)))
    if isinstance(x, (ast.List, ast.Tuple)):
        return [lenient(e, env) for e in x.elts]
    if isinstance(x, ast.Dict):
        return {lenient(k, env): lenient(v, env) for k, v in zip(x.keys, x.values)}
    if isinstance(x, ast.ListComp) and len(x.generators) == 1 and not x.generators[0].ifs:
        g = x.generators[0]
        out = []
        for item in lenient(g.iter, env):
            out.append(lenient(x.elt, env | {g.target.id: item}))
        return out
    if isinstance(x, ast.IfExp):
        return lenient(x.body, env) if lenient(x.test, env) else lenient(x.orelse, env)
    if isinstance(x, ast.Compare) and len(x.ops) == 1:
        a, b = lenient(x.left, env), lenient(x.comparators[0], env)
        op = type(x.ops[0])
        return {ast.In: lambda: a in b, ast.NotIn: lambda: a not in b, ast.Eq: lambda: a == b,
                ast.NotEq: lambda: a != b, ast.Lt: lambda: a < b, ast.Gt: lambda: a > b,
                ast.LtE: lambda: a <= b, ast.GtE: lambda: a >= b}[op]()  # fmt: skip
    if isinstance(x, ast.BinOp):
        a, b = lenient(x.left, env), lenient(x.right, env)
        return {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b,
                ast.FloorDiv: lambda: a // b}[type(x.op)]()  # fmt: skip
    if isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.Not):
        return not lenient(x.operand, env)
    if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and not x.keywords:
        fns = dict(dict=dict, list=list, int=int, bool=bool, len=len, range=range, sorted=sorted, set=set,
                   min=min, max=max)  # fmt: skip
        if x.func.id in fns:
            return fns[x.func.id](*[lenient(a, env) for a in x.args])
    if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "dict" and not x.args:
        return {k.arg: lenient(k.value, env) for k in x.keywords}
    raise KeyError(ast.unparse(x))


def derive_config(files, raw):
    """Run a drafter configuration builder (a function that copies a nested checkpoint config and updates it)."""
    for path, text in files.items():
        for fn in ast.walk(ast.parse(text)):
            if not isinstance(fn, ast.FunctionDef) or len(fn.args.args) < 2:
                continue
            param = fn.args.args[-1].arg
            copied = [
                (st.targets[0].id, st.value.args[0].attr)
                for st in fn.body
                if isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Name)
                and isinstance(st.value, ast.Call) and ast.unparse(st.value.func) == "dict" and st.value.args
                and isinstance(st.value.args[0], ast.Attribute) and ast.unparse(st.value.args[0].value) == param
                and isinstance(raw.get(st.value.args[0].attr), dict)
            ]  # fmt: skip
            if not copied:
                continue
            name, key = copied[0]
            env = {param: raw, name: dict(raw[key])}
            unknown = []
            for st in fn.body:
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    if st.targets[0].id == name:
                        continue
                    try:
                        env[st.targets[0].id] = lenient(st.value, env)
                    except (KeyError, TypeError, IndexError):
                        unknown.append(st.targets[0].id)
                elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                    c = st.value
                    if ast.unparse(c.func) == f"{name}.update":
                        for k in c.keywords:
                            try:
                                env[name][k.arg] = lenient(k.value, env)
                            except (KeyError, TypeError, IndexError):
                                env[name][k.arg] = None
                                unknown.append(k.arg)
                    elif ast.unparse(c.func) == f"{name}.setdefault" and len(c.args) == 2:
                        env[name].setdefault(lenient(c.args[0], env), lenient(c.args[1], env))
            return dict(values=env[name], source=key, file=path, lines=[fn.lineno, fn.end_lineno], unknown=unknown)
    return None


def causality(files, config):
    """Where the pinned code honours an explicit `is_causal`, and what that means for every draft layer."""
    for path, text in files.items():
        for fn in ast.walk(ast.parse(text)):
            if isinstance(fn, ast.FunctionDef) and any(
                isinstance(c, ast.Call) and ast.unparse(c.func) == "getattr" and len(c.args) >= 2
                and isinstance(c.args[1], ast.Constant) and c.args[1].value == "is_causal"
                for c in ast.walk(fn)
            ):  # fmt: skip
                value = config.get("is_causal")
                return dict(file=path, lines=[fn.lineno, fn.end_lineno], explicit=value is not None,
                            causal=value)  # fmt: skip
    return None


# ---------------------------------------------------------------------------------------------- build
def entry_class(src, weight_file):
    """The class that names the drafter's weight file."""
    hits = [c for c, node in src.classes.items()
            if any(isinstance(x, ast.Constant) and x.value == weight_file for x in ast.walk(node))]  # fmt: skip
    return hits[0] if len(hits) == 1 else None


def fill_dims(inst, header):
    """Dimensions the pinned code leaves to an unpinned config property, read from the stored tensor."""
    filled = []

    def walk(x, path):
        if isinstance(x, ir.Instance):
            for k, v in x.attrs.items():
                walk(v, f"{path}.{k}".strip("."))
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{path}.{i}")
        elif isinstance(x, ir.Leaf) and x.shape and any(not isinstance(d, int) for d in x.shape):
            stored = header.get(f"{path}.weight", header.get(path))
            if (
                stored
                and len(stored["shape"]) == len(x.shape)
                and all(not isinstance(d, int) or d == s for d, s in zip(x.shape, stored["shape"]))
            ):
                x.shape[:] = stored["shape"]
                filled.append(path)

    walk(inst, "")
    return filled


def params_of(inst, seen=None):
    seen = seen if seen is not None else set()
    total = 0
    if id(inst) in seen:
        return 0
    seen.add(id(inst))
    if isinstance(inst, ir.Instance):
        for v in inst.attrs.values():
            total += params_of(v, seen)
    elif isinstance(inst, list):
        for v in inst:
            total += params_of(v, seen)
    elif isinstance(inst, ir.Leaf) and inst.kind not in ("buffer", "activation") and inst.shape:
        n = 1
        for d in inst.shape:
            n *= d if isinstance(d, int) else 0
        total += n
        if inst.attrs.get("bias") is True and inst.kind == "projection":
            total += inst.shape[0]
    return total


def build(packet, read, raw, acct, urls, titles):
    entries = packet["drafter_sources"]
    files = {}
    for e in entries:
        data = Path(e["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != e["sha256"]:
            raise ValueError(f"drafter source digest mismatch: {e['path']}")
        files[e["path"]] = data.decode()
    header_entry = packet["headers"].get(packet.get("drafter_header", "mtp"))
    header = __import__("json").loads(Path(header_entry["path"]).read_text())
    weight_file = Path(header_entry["url"]).name.removesuffix(".header.json") if "url" in header_entry else None
    src = ir.Source(files)
    cls = entry_class(src, weight_file)
    if cls is None:
        raise ValueError("no drafter class names the drafter weight file")
    derived = derive_config(files, raw)
    if derived is None:
        raise ValueError("no drafter configuration builder found")
    values = dict(derived["values"])
    cfg = ir.Config(values)
    builder = ir.Builder(src, cfg)
    inst = builder.instantiate(cls, [cfg], {}, "")
    filled = fill_dims(inst, header)
    flow = Flow(src, builder, files)
    own = [n for n in src.classes[cls].body if isinstance(n, ast.FunctionDef)]
    methods = sorted((m for m in own if not m.name.startswith("__") and m.name not in ("load_weights",)),
                     key=lambda m: m.lineno)  # fmt: skip
    traced = {}
    for m in methods:
        before = len(flow.nodes)
        params = [a.arg for a in m.args.args[1:]] + [a.arg for a in m.args.kwonlyargs]
        env = {"self": inst} | {p: {("input", p)} for p in params}
        flow.params = {}  # parameter reads are drawn once per entry method
        flow.body(m.body, env, inst.path or "draft", [], src.where[cls])
        flow.stopped = False
        if len(flow.nodes) > before:
            traced[m.name] = list(range(before, len(flow.nodes)))
    head_owner = next((k for k, v in inst.attrs.items() if isinstance(v, ir.Instance)
                       and any(src.method(v.cls, n)[0] for n in ("step_bias", "init_state"))), None)  # fmt: skip
    if head_owner:
        head = inst.attrs[head_owner]
        for name in ("init_state", "step_bias"):
            fn, _ = src.method(head.cls, name)
            if fn is None:
                continue
            before = len(flow.nodes)
            params = [a.arg for a in fn.args.args[1:]] + [a.arg for a in fn.args.kwonlyargs]
            flow.body(fn.body, {"self": head} | {p: {("input", p)} for p in params}, head.path, [],
                      src.where[head.cls])  # fmt: skip
            flow.stopped = False
            if len(flow.nodes) > before:
                traced[f"{head_owner}.{name}"] = list(range(before, len(flow.nodes)))
    stored = sum(int(__import__("math").prod(v["shape"])) for k, v in header.items() if k != "__metadata__")
    runtime = params_of(inst)
    layer_types = values.get("layer_types") or []
    window = values.get("sliding_window")
    causal = causality(files, values)
    taps = (values.get("dflash_config") or {}).get("target_layer_ids")
    sentinel = (values.get("dspark_target_layer_ids") or [None])[-1]
    return dict(
        cls=cls, files=files, urls={e["path"]: e.get("url") for e in entries}, nodes=flow.nodes, traced=traced,
        calls=flow.calls, source=src,
        alternates=flow.alternates, instance=inst, config=values, derived=derived,
        masking=dict(causality=causal, layer_types=layer_types, window=window,
                     block=values.get("block_size"), drafted=values.get("dspark_block_size"),
                     mask_token=values.get("mask_token_id")),
        taps=dict(visits=taps, sentinel=sentinel),
        parameters=dict(header=stored, runtime=runtime, match=stored == runtime),
        provenance=dict(entry=cls, sources={e["path"]: e["sha256"] for e in entries}, config_builder=derived["file"],
                        config_lines=derived["lines"], unknown_config=derived["unknown"],
                        header_params=stored, runtime_params=runtime, alternates=len(flow.alternates),
                        dims_from_header=filled),
    )  # fmt: skip


# ---------------------------------------------------------------------------------------------- lowering
BOOKKEEPING = {"read", "write", "select"}  # request-pool staging copies, not model computation


def as_trace(nodes, keep, rename=None, extra=None):
    """Drafter nodes as tracer nodes for the shared section builder."""
    import arch_trace as tr

    rename = rename or {}
    ids = {n.id for n in keep}
    out = []
    for n in keep:
        refs = []
        for kind, value in n.inputs:
            if kind == "node":
                value = rename.get(value, value)
                if value in ids or value in (extra or {}):
                    refs.append(ir.Ref(f"d{value}"))
            else:
                refs.append(ir.Ref(None, None, value))
        op = {"shared": n.attrs.get("shared_op", "lookup"), "cache_write": "cache"}.get(n.op, n.op)
        attrs = {k: v for k, v in n.attrs.items() if v is not None}
        out.append(tr.Node(f"d{n.id}", op, n.name, n.file, n.lines, refs, [n.scope], list(n.guards), attrs))
    return out


def sections(result, lib, cite):
    """Reader sections: the draft model, one draft layer and the context K/V each layer writes."""
    import arch_lower as lo

    nodes = result["nodes"]
    traced = result["traced"]
    by = {n.id: n for n in nodes}
    claims = lo.Claims(None, None)
    layers = sorted({n.scope.split(".")[1] for n in nodes if n.scope.startswith("layers.")}, key=int)
    count = len(layers)
    out, meta = {}, {}

    def layer_of(n):
        return n.scope.split(".")[1] if n.scope.startswith("layers.") else None

    forward = [by[i] for i in traced.get("forward", [])]
    template = [n for n in forward if layer_of(n) == (layers[1] if count > 1 else layers[0])]
    first = [n for n in forward if layer_of(n) == layers[0]]
    if template:
        tnodes = as_trace(nodes, template)
        streams = {name for n in template for kind, name in n.inputs if kind == "input"}
        side = {f"d{n.id}": "Previous draft layer" for n in forward if layer_of(n) not in (None, layer_of(template[0]))}
        side |= {f"d{n.id}": lo.human(n.name) for n in forward if layer_of(n) is None}
        sec = lo.section(lib, "draft_layer", "Draft layer", "attention", tnodes, None, claims, cite, streams, side,
                         residual=set(), outputs={tnodes[-1].id})  # fmt: skip
        differs = [n.name for n in first if n.name not in {m.name for m in template}] or [
            n.name for n in first if not any(m.name == n.name and m.guards == n.guards for m in template)]  # fmt: skip
        sec["overview"] = (f"Runs {count} times; one copy of the layer is drawn."
                           + (" The first layer has no residual input yet, so its first norm adds nothing."
                              if differs else ""))  # fmt: skip
        out["draft_layer"] = sec
    context = [by[i] for i in traced.get("write_target_hidden_kv", []) if layer_of(by[i]) in (None, layers[0])]
    context = [n for n in context if n.op not in BOOKKEEPING]
    # nodes in the layer-0 iteration: everything up to the second mixture
    if context:  # the layer-0 iteration: up to the second call of the first operation
        again = [i for i, n in enumerate(context) if i and n.name == context[0].name and n.op == context[0].op]
        context = context[: again[0]] if again else context
    if context:
        cnodes = as_trace(nodes, context)
        streams = {name for n in context for kind, name in n.inputs if kind == "input"}
        sec = lo.section(lib, "draft_context", "Target features to draft K/V", "attention", cnodes, None, claims,
                         cite, streams, {}, residual=set(), outputs={cnodes[-1].id})  # fmt: skip
        sec["overview"] = f"Each of the {count} draft layers mixes the tapped target states with its own weights."
        out["draft_context"] = sec
    top = [n for n in forward if layer_of(n) is None and n.op not in BOOKKEEPING]
    stack_inputs = {x for n in forward if layer_of(n) == layers[0] for x in n.inputs if x[0] == "node"
                    and layer_of(by[x[1]]) is None}  # fmt: skip
    last = max((n.id for n in forward if layer_of(n) == layers[-1]), default=None)
    import arch_trace as tr

    stack = None
    if last is not None:
        file, lines = result["calls"].get(f"layers.{layers[0]}") or (forward[0].file, forward[0].lines)
        stack = tr.Node("dstack", "layers", "layers", file, lines,
                        [ir.Ref(f"d{v}") for _, v in sorted(stack_inputs)], [""], [], dict(repeat=count))  # fmt: skip
    main = []
    feeds = max((v for _, v in stack_inputs), default=None)
    for n in top:
        main.extend(as_trace(nodes, [n], extra={i: 1 for i in by}))
        if stack and n.id == feeds:
            main.append(stack)  # the layers run after the last operation that feeds them
    if stack and stack not in main:
        main.insert(0, stack)
    for m in main:
        m.inputs = [ir.Ref("dstack") if r.node and int(r.node[1:]) in by and layer_of(by[int(r.node[1:])])
                    else r for r in m.inputs if not (r.node and r.node != "dstack" and int(r.node[1:]) in by
                                                    and by[int(r.node[1:])].op in BOOKKEEPING)]  # fmt: skip
    for key in ("compute_base_logits",) + tuple(k for k in traced if k.endswith(".step_bias")):
        steps = [by[i] for i in traced.get(key, []) if by[i].op not in BOOKKEEPING]
        main.extend(as_trace(nodes, steps))
    if main:
        ids = [m.id for m in main]
        dedup = []
        for m in main:
            if m.id not in {d.id for d in dedup}:
                dedup.append(m)
        ends = {f"d{traced[k][-1]}" for k in traced} & {d.id for d in dedup}
        sec = lo.section(lib, "draft_model", "Draft model", "attention", dedup, None, claims, cite,
                         {"input_ids"}, {}, residual=set(), outputs=ends | {dedup[-1].id})  # fmt: skip
        for node in sec["nodes"]:
            if node["source"]["op"] == "layers" and "draft_layer" in out:
                node["expand"] = "draft_layer"
        out["draft_model"] = sec
        meta["entry_nodes"] = len(ids)
    return out, meta


def summary(result, visits):
    """What the Reader states about the drafter, each item tied to the code or header it came from."""
    m = result["masking"]
    features = list(result["config"].get("dspark_target_layer_ids") or [])
    causal = m["causality"] or {}
    uncertain = []
    if features and features[-1] != visits:
        uncertain.append(f"The last tap ({features[-1]}) should equal the {visits} execution visits.")
    uncertain.append("Whether a tap at visit v reads the input or the output of that visit is set by target-model "
                     "capture code outside the pinned drafter files.")  # fmt: skip
    if result["alternates"]:
        uncertain.append(f"{len(result['alternates'])} accelerated or unresolved branches were not drawn; the "
                         "portable path is shown.")  # fmt: skip
    if result["provenance"]["dims_from_header"]:
        uncertain.append("Read from the drafter tensor header because a config property is outside the pinned "
                         "files: " + ", ".join(result["provenance"]["dims_from_header"]) + ".")  # fmt: skip
    layer_types = m["layer_types"]

    def named(file):  # the upstream file name from its pinned URL, not the local copy's name
        return Path(result["urls"].get(file) or file).name

    return dict(
        entry=result["cls"],
        layers=len(layer_types) or None,
        layer_types=layer_types,
        causal=causal.get("causal"),
        causal_source=dict(file=named(causal["file"]), lines=causal["lines"]) if causal else None,
        explicit_causality=causal.get("explicit"),
        sliding_window=m["window"],
        sliding_layers=[i for i, t in enumerate(layer_types) if t == "sliding_attention"],
        block_size=m["block"],
        drafted_per_block=m["drafted"],
        mask_token_id=m["mask_token"],
        target_taps=features[:-1] if features else None,
        final_tap=features[-1] if features else None,
        config_source=dict(
            file=named(result["derived"]["file"]),
            lines=result["derived"]["lines"],
            checkpoint_key=result["derived"]["source"],
        ),  # fmt: skip
        parameters=result["parameters"],
        alternates=[dict(file=named(a["file"]), lines=a["lines"], test=a["test"]) for a in result["alternates"]],
        uncertain=uncertain,
    )
