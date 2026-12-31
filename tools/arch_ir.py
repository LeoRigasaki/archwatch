"""Static architecture IR for PyTorch modeling sources.

Source files are parsed as data with `ast`; nothing is imported or executed. Module structure comes from evaluating
each `__init__` against the checkpoint configuration, and operations come from walking `forward` bodies with
submodule calls inlined. Weight shapes come from constructor arguments, so the IR works whether or not tensor names
match attribute names. No model, family or checkpoint is named anywhere in this file.
"""

import ast
import math
import operator
import re
from dataclasses import dataclass, field

ACT_NAMES = {"silu", "swish", "gelu", "relu", "sigmoid", "tanh", "softplus", "quick", "leaky"}


class Opaque:
    """A value the static evaluator cannot know (runtime tensors, unsupported constructs)."""

    def __repr__(self):
        return "?"


OPAQUE = Opaque()


class External(Opaque):
    """A class or function imported from outside the pinned files: unknown, but its name is known."""

    def __init__(self, name):
        self.name = name


UNKNOWN = Opaque()  # a runtime input whose value the static evaluator must not assume


class Config:
    """Attribute view of a config dict, falling back to the config class defaults found in the sources."""

    def __init__(self, values, defaults=None, subs=None, cls=None):
        self.values, self.defaults, self.subs, self.cls = values, defaults or {}, subs or {}, cls

    def get(self, key, default=OPAQUE):
        if key in self.values:
            value = self.values[key]
        elif key in self.defaults:
            value = self.defaults[key]
        else:
            return default
        if isinstance(value, dict) and key in self.subs:
            return self.subs[key](value)
        return value


@dataclass
class Leaf:
    """A primitive module: a projection, lookup, convolution, normalisation, activation or parameter."""

    kind: str
    shape: list
    cls: str
    attrs: dict = field(default_factory=dict)


@dataclass
class Instance:
    cls: str
    attrs: dict
    path: str
    leaf: Leaf | None = None


@dataclass
class Ref:
    """A tensor produced by node `node` (output `port`), or a forward parameter when node is None."""

    node: str | None
    port: int | None = None
    name: str = ""


class Tuple_(tuple):
    pass


SIGNIFICANT = {
    "softmax": "score_softmax",
    "sigmoid": "sigmoid",
    "silu": "silu",
    "relu": "relu",
    "gelu": "gelu",
    "softplus": "softplus",
    "exp": "exp",
    "topk": "topk",
    "sort": "topk",
    "einsum": "matmul",
    "matmul": "matmul",
    "sum": "sum",
    "mean": "mean",
    "cumsum": "cumsum",
    "cat": "concat",
    "concat": "concat",
    "repeat": "repeat",
    "repeat_interleave": "repeat",
    "masked_scatter": "replace",
    "scatter": "scatter",
    "scatter_add_": "scatter",
    "gather": "gather",
    "argmax": "select_token",
    "multinomial": "select_token",
    "polar": "rope_tables",
    "outer": "outer",
    "rsqrt": "rsqrt",
    "sqrt": "sqrt",
    "abs": "abs",
    "sign": "sign",
    "layer_norm": "layernorm",
    "linear": "projection",
    "embedding": "lookup",
    "conv1d": "conv",
    "conv3d": "conv",
    "bitwise_xor": "hash",
    "remainder": "hash",
    "tanh": "tanh",
    "max": "max",
    "amax": "max",
    "solve_triangular": "solve",
}
GLUE = {
    "view",
    "reshape",
    "transpose",
    "permute",
    "contiguous",
    "float",
    "to",
    "type_as",
    "unsqueeze",
    "squeeze",
    "flatten",
    "unflatten",
    "expand",
    "clone",
    "detach",
    "size",
    "dim",
    "new_zeros",
    "new_full",
    "new_ones",
    "masked_fill",
    "masked_fill_",
    "clamp_min",
    "clamp",
    "long",
    "int",
    "bool",
    "half",
    "bfloat16",
    "item",
    "tolist",
    "numel",
    "copy_",
    "fill_",
    "zero_",
    "index_select",
    "narrow",
    "atleast_2d",
    "expand_as",
    "squeeze_",
    "unsqueeze_",
    "chunk",
    "split",
    "unbind",
    "tensor_split",
    "split_with_sizes",
    "pad",
    "diff",
    "where",
    "ne",
    "eq",
    "ge",
    "gt",
    "le",
    "lt",
    "any",
    "all",
    "nonzero",
    "arange",
    "zeros",
    "ones",
    "empty",
    "full",
    "zeros_like",
    "ones_like",
    "empty_like",
    "full_like",
    "tensor",
    "stack",
    "triu",
    "triu_",
    "tril",
    "cummax",
    "searchsorted",
    "isinstance",
    "len",
    "range",
    "enumerate",
    "zip",
    "min",
    "list",
    "tuple",
    "dict",
    "int",
    "float",
    "str",
    "print",
    "getattr",
    "hasattr",
    "next",
    "iter",
    "sorted",
    "set",
    "slice",
    "super",
}
JOINS = {"masked_fill": "mask", "masked_fill_": "mask", "where": "mask", "index_select": "gather"}
SPLITS = {"chunk", "split", "unbind", "tensor_split", "split_with_sizes"}
BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.BitXor: operator.xor,
}
CMPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
}


def known(*values):
    return all(not isinstance(v, Opaque) and not isinstance(v, (Ref, Tuple_)) for v in values)


def constant(x):
    """A literal or constant arithmetic expression (for example `4096 * 4`); OPAQUE otherwise."""
    try:
        return ast.literal_eval(x)
    except (ValueError, SyntaxError, TypeError):
        pass
    if isinstance(x, ast.BinOp) and type(x.op) in BINOPS:
        a, b = constant(x.left), constant(x.right)
        if known(a, b):
            return BINOPS[type(x.op)](a, b)
    return OPAQUE


class Source:
    """All classes and module-level functions of the pinned files, keyed by name."""

    def __init__(self, files):
        self.files = files  # {path: text}
        self.classes, self.functions, self.where, self.globals = {}, {}, {}, {}
        self.imported = set()
        for path, text in files.items():
            tree = ast.parse(text)
            self.imported |= {a.asname or a.name.split(".")[-1] for n in ast.walk(tree)
                              if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}  # fmt: skip
            for node in tree.body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)):  # the first definition wins, with its file
                    table = self.classes if isinstance(node, ast.ClassDef) else self.functions
                    if node.name not in table:
                        table[node.name] = node
                        self.where[node.name] = path
                elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    try:
                        self.globals.setdefault(node.targets[0].id, ast.literal_eval(node.value))
                    except ValueError:
                        pass

    def mro(self, cls):
        """Pinned classes in Python's C3 method resolution order (bases outside the pinned files are skipped)."""
        if cls not in self.classes:
            return []
        bases = [b for b in (ast.unparse(x).split(".")[-1] for x in self.classes[cls].bases) if b in self.classes]
        seqs = [self.mro(b) for b in bases] + [bases]
        out = [cls]
        while any(seqs):
            for seq in seqs:
                head = seq[0] if seq else None
                if head and not any(head in s[1:] for s in seqs):
                    break
            else:
                head = next(s[0] for s in seqs if s)  # inconsistent hierarchy: fall back to depth-first order
            out.append(head)
            seqs = [s[1:] if s and s[0] == head else s for s in seqs]
        return out

    def method(self, cls, name):
        for c in self.mro(cls):
            for item in self.classes[c].body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return item, c
        return None, None

    def model_for(self, config_cls):
        """The base model class declared for a config class (`config: <Class>`), not a wrapper that adds a head."""
        found = []
        for name, node in self.classes.items():
            for item in node.body:
                if (
                    isinstance(item, ast.AnnAssign)
                    and ast.unparse(item.target) == "config"
                    and ast.unparse(item.annotation).split(".")[-1] == config_cls
                ):
                    found.append(name)
        wraps = {a for a in found for b in found if a != b and re.search(rf"\b{b}\(", ast.unparse(self.classes[a]))}
        base = [c for c in found if c not in wraps]
        return base[0] if len(base) == 1 else None

    def defaults(self, cls):
        """Annotated class-level defaults (dataclasses and Transformers config classes)."""
        out = {}
        chain = []
        while cls in self.classes:
            chain.append(self.classes[cls])
            bases = [ast.unparse(b).split(".")[-1] for b in self.classes[cls].bases]
            cls = next((b for b in bases if b in self.classes), None)
        for node in reversed(chain):
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.value is not None:
                    value = constant(item.value)
                    if value is not OPAQUE:
                        out[item.target.id] = value
                elif isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name):
                    value = constant(item.value)
                    if value is not OPAQUE:
                        out[item.targets[0].id] = value
        return out

    def is_primitive(self, cls, inst=None):
        """A leaf module: a norm, or one weighted operation with no submodules, loop or routing."""
        fn, _ = self.method(cls, "forward")
        if fn is None:
            return False
        if inst is not None and any(
            isinstance(v, Instance) or (isinstance(v, list) and any(isinstance(w, Instance) for w in v))
            for v in inst.attrs.values()
        ):
            return False
        if self.leaf_kind(cls) in ("rmsnorm", "gated_rmsnorm", "layernorm"):
            return True
        weighted = [
            k for k, v in (inst.attrs.items() if inst else [])
            if isinstance(v, Leaf) and v.kind in ("param", "projection", "lookup", "conv", "layernorm") and k != "bias"
        ]  # fmt: skip
        if len(weighted) >= 2 or any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(fn)):
            return False
        return not re.search(r"\b(softmax|sigmoid|topk|sort|scatter_?|gather|einsum|cumsum|matmul)\(", ast.unparse(fn))

    def leaf_kind(self, cls):
        fn, _ = self.method(cls, "forward")
        text = ast.unparse(fn) if fn else ""
        if "layer_norm" in text:
            return "layernorm"
        if "rsqrt" in text and ("pow(2)" in text or "square()" in text or "x * x" in text):
            return "gated_rmsnorm" if len(fn.args.args) > 2 and "gate" in text else "rmsnorm"
        if re.search(r"\bembedding\(", text):
            return "lookup"
        if re.search(r"\blinear\(", text):
            return "projection"
        if "conv" in text:
            return "conv"
        if ".cos()" in text and ".sin()" in text:
            return "rope_tables"
        if "vector_norm" in text and "clamp" in text:  # scale a vector down to a maximum norm
            return "l2_clip"
        if "torch.log(" in text and "position" in text:  # position-dependent logarithmic scale
            return "log_scale"
        return "module"


class Builder:
    """Instantiates modules from config and lowers forward bodies to an operation graph."""

    def __init__(self, source, config):
        self.src = source
        self.config = config
        self.nodes = []
        self.layer_variants = {}
        self.unresolved = set()

    # ------------------------------------------------------------------ evaluation of __init__ expressions
    def ev(self, x, env):
        try:
            return self._ev(x, env)
        except (TypeError, ValueError, KeyError, IndexError, AttributeError, ZeroDivisionError, RecursionError):
            return OPAQUE

    def _ev(self, x, env):
        if isinstance(x, ast.Constant):
            return x.value
        if isinstance(x, ast.Name):
            if x.id in env:
                return env[x.id]
            if x.id in self.src.classes:
                return self.src.classes[x.id]
            if x.id in self.src.globals:
                return self.src.globals[x.id]
            if x.id in self.src.imported:
                return External(x.id)
            return {"True": True, "False": False, "None": None}.get(x.id, OPAQUE)
        if isinstance(x, ast.Attribute):
            base = self._ev(x.value, env)
            if isinstance(base, Config):
                return base.get(x.attr)
            if isinstance(base, Instance):
                if x.attr in base.attrs:
                    return base.attrs[x.attr]
                return self.class_attr(base.cls, x.attr, env)
            if isinstance(base, ast.ClassDef):
                return self.class_attr(base.name, x.attr, env)
            if isinstance(base, dict):
                return base.get(x.attr, OPAQUE)
            return OPAQUE
        if isinstance(x, ast.Subscript):
            base, idx = self._ev(x.value, env), self._ev(x.slice, env)
            if isinstance(base, Opaque) and isinstance(idx, str) and idx.split("_")[0] in ACT_NAMES:
                return Leaf("activation", [], "activation", dict(fn=idx))  # activation registries such as ACT2FN[name]
            if isinstance(base, (list, tuple, dict, str)) and known(idx):
                return base[idx]
            return OPAQUE
        if isinstance(x, ast.Slice):
            return slice(*(self._ev(p, env) if p else None for p in (x.lower, x.upper, x.step)))
        if isinstance(x, ast.BinOp):
            a, b = self._ev(x.left, env), self._ev(x.right, env)
            if isinstance(x.op, ast.Mult):
                for scalar, tensor in ((a, b), (b, a)):
                    if isinstance(scalar, (float, int)) and isinstance(tensor, Leaf) and tensor.kind == "param":
                        return tensor
            if known(a, b) and type(x.op) in BINOPS:
                return BINOPS[type(x.op)](a, b)
            return OPAQUE
        if isinstance(x, ast.UnaryOp):
            v = self._ev(x.operand, env)
            if not known(v):
                return OPAQUE
            return {ast.USub: operator.neg, ast.Not: operator.not_, ast.UAdd: operator.pos}[type(x.op)](v)
        if isinstance(x, ast.BoolOp):  # Python semantics: the deciding operand, not a bool
            last = None
            for v in x.values:
                last = self._ev(v, env)
                if not known(last):
                    return OPAQUE
                if isinstance(x.op, ast.Or) and last:
                    return last
                if isinstance(x.op, ast.And) and not last:
                    return last
            return last
        if isinstance(x, ast.Compare):
            left = self._ev(x.left, env)
            for op, comp in zip(x.ops, x.comparators):
                right = self._ev(comp, env)
                if isinstance(op, (ast.Is, ast.IsNot)) and (left is None or right is None):
                    ok = (left is right) if isinstance(op, ast.Is) else (left is not right)
                elif not known(left, right):
                    return OPAQUE
                elif isinstance(op, ast.In):
                    ok = left in right
                elif isinstance(op, ast.NotIn):
                    ok = left not in right
                else:
                    ok = CMPS[type(op)](left, right)
                if not ok:
                    return False
                left = right
            return True
        if isinstance(x, ast.IfExp):
            test = self._ev(x.test, env)
            if not known(test):
                return OPAQUE
            return self._ev(x.body if test else x.orelse, env)
        if isinstance(x, (ast.List, ast.Tuple)):
            items = [self._ev(e, env) for e in x.elts]
            return tuple(items) if isinstance(x, ast.Tuple) else items
        if isinstance(x, ast.NamedExpr):
            value = self._ev(x.value, env)
            self.bind(x.target, value, env)
            return value
        if isinstance(x, ast.Dict):
            return {self._ev(k, env): self._ev(v, env) for k, v in zip(x.keys, x.values) if k is not None}
        if isinstance(x, ast.ListComp) and len(x.generators) == 1:
            gen = x.generators[0]
            items = self._ev(gen.iter, env)
            if not isinstance(items, (list, range, tuple)):
                return OPAQUE
            out = []
            for item in items:
                local = dict(env)
                self.bind(gen.target, item, local)
                if all(self._ev(c, local) for c in gen.ifs):
                    out.append(self._ev(x.elt, local))
            return out
        if isinstance(x, ast.Call):
            return self.call(x, env)
        return OPAQUE

    def class_attr(self, cls, attr, env):
        """A class-body assignment found along the pinned base classes (class-level attributes)."""
        for c in self.src.mro(cls):
            for item in self.src.classes[c].body:
                if isinstance(item, ast.Assign) and any(isinstance(t, ast.Name) and t.id == attr for t in item.targets):
                    return self.ev(item.value, {})
        return OPAQUE

    def pure(self, fn, args, kwargs, budget=None):
        """Evaluate a module-level helper on known numbers (bounded); anything unsupported yields OPAQUE."""
        budget = budget if budget is not None else [3_000_000]
        env = {}
        params = [a.arg for a in fn.args.args]
        for n_, d in zip(params[len(params) - len(fn.args.defaults) :], fn.args.defaults):
            env[n_] = self.ev(d, env)
        env.update(zip(params, args))
        env.update(kwargs)
        env["__budget__"] = budget

        class Done(Exception):
            pass

        def go(body):
            for st in body:
                budget[0] -= 1
                if budget[0] < 0:
                    raise Done(OPAQUE)
                if isinstance(st, ast.Return):
                    raise Done(self.ev(st.value, env) if st.value else None)
                if isinstance(st, (ast.Assign, ast.AnnAssign)):
                    val = self.ev(st.value, env)
                    for t in st.targets if isinstance(st, ast.Assign) else [st.target]:
                        self.bind(t, val, env)
                elif isinstance(st, ast.AugAssign):
                    cur, val = self.ev(st.target, env), self.ev(st.value, env)
                    if not known(cur, val) or type(st.op) not in BINOPS:
                        raise Done(OPAQUE)
                    self.bind(st.target, BINOPS[type(st.op)](cur, val), env)
                elif isinstance(st, ast.If):
                    t = self.ev(st.test, env)
                    if not known(t):
                        raise Done(OPAQUE)
                    go(st.body if t else st.orelse)
                elif isinstance(st, ast.While):
                    while True:
                        t = self.ev(st.test, env)
                        if not known(t):
                            raise Done(OPAQUE)
                        if not t:
                            break
                        budget[0] -= 1
                        if budget[0] < 0:
                            raise Done(OPAQUE)
                        go(st.body)
                elif isinstance(st, ast.For):
                    items = self.ev(st.iter, env)
                    if not isinstance(items, (range, list, tuple)):
                        raise Done(OPAQUE)
                    for item in items:
                        self.bind(st.target, item, env)
                        go(st.body)
                elif isinstance(st, ast.Expr):
                    continue
                else:
                    raise Done(OPAQUE)

        try:
            go(fn.body)
        except Done as d:
            return d.args[0]
        return None

    def bind(self, target, value, env):
        if isinstance(target, ast.Name):
            env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            vals = list(value) if isinstance(value, (list, tuple)) else [OPAQUE] * len(target.elts)
            for t, v in zip(target.elts, vals + [OPAQUE] * len(target.elts)):
                self.bind(t, v, env)

    def call(self, x, env):
        func = ast.unparse(x.func)
        name = func.split(".")[-1]
        args = []
        for a in x.args:
            if isinstance(a, ast.Starred):
                seq = self._ev(a.value, env)
                if not isinstance(seq, (list, tuple)):
                    return OPAQUE
                args.extend(seq)
            else:
                args.append(self._ev(a, env))
        if isinstance(env.get(func), ast.ClassDef):
            name = env[func].name
        elif isinstance(env.get(func), External):
            name = env[func].name
        if (isinstance(x.func, ast.Attribute) and isinstance(x.func.value, ast.Name) and x.func.value.id == "self"
                and isinstance(env.get("self"), Instance)):  # fmt: skip
            fn, _ = self.src.method(env["self"].cls, x.func.attr)
            if fn is not None and not any(isinstance(d, ast.Name) and d.id in ("property", "staticmethod")
                                          for d in fn.decorator_list):  # fmt: skip
                kw = {k.arg: self._ev(k.value, env) for k in x.keywords if k.arg}
                built = self.pure(fn, [env["self"], *args], kw)  # a helper method that builds a module
                if isinstance(built, (Leaf, Instance)):
                    return built
        kwargs = {k.arg: self._ev(k.value, env) for k in x.keywords if k.arg}
        if name == "from_config" and args and isinstance(args[0], Config):
            cls = self.src.model_for(args[0].cls)
            if not cls:
                self.unresolved.add(f"from_config at line {x.lineno} ({args[0].cls or 'missing config class'})")
                return OPAQUE
            return self.instantiate(cls, args, {}, env.get("__path__", ""))
        if name == "_from_config" and isinstance(x.func, ast.Attribute):
            name, func = ast.unparse(x.func.value).split(".")[-1], ast.unparse(x.func.value)
        if name == "getattr" and len(args) >= 2:
            base = args[0]
            if isinstance(base, Config):
                return base.get(args[1], args[2] if len(args) > 2 else OPAQUE)
            if isinstance(base, Instance):
                return base.attrs.get(args[1], args[2] if len(args) > 2 else OPAQUE)
            return args[2] if len(args) > 2 else OPAQUE
        if name == "range" and known(*args):
            span = range(*args)
            return span if len(span) <= 100000 else OPAQUE
        if name == "enumerate" and isinstance(x.func, ast.Name) and args and isinstance(args[0], (list, tuple, range)):
            return list(enumerate(args[0]))
        if (
            name == "zip"
            and isinstance(x.func, ast.Name)
            and args
            and all(isinstance(a, (list, tuple, range)) for a in args)
        ):
            return list(zip(*args))
        if name in ("len",) and args and isinstance(args[0], (list, tuple, dict, str)):
            return len(args[0])
        if name in ("int", "float", "str", "bool") and len(args) == 1 and known(args[0]):
            return {"int": int, "float": float, "str": str, "bool": bool}[name](args[0])
        if name in ("max", "min", "sum") and args and known(*args):
            vals = args[0] if len(args) == 1 else args
            return {"max": max, "min": min, "sum": sum}[name](vals)
        if name in ("isqrt", "ceil", "floor", "prod") and known(*args):
            return getattr(math, name)(*args)
        if isinstance(x.func, ast.Attribute) and name in ("index", "get", "count", "keys", "values", "items"):
            base = self._ev(x.func.value, env)
            if isinstance(base, Config) and name == "get":
                return base.get(*args)
            if isinstance(base, (list, tuple, dict)) and known(*args):
                return getattr(base, name)(*args)
            return OPAQUE
        if name in ("ModuleList", "Sequential"):
            return list(args[0]) if args and isinstance(args[0], list) else []
        if isinstance(x.func, ast.Attribute) and not isinstance(x.func.value, ast.Name):
            base = self._ev(x.func.value, env)
            if isinstance(base, Instance) and name in ("to", "float", "half"):
                base.attrs["__cast__"] = next((ast.unparse(k.value) for k in x.keywords if k.arg == "dtype"), name)
                return base
            if isinstance(base, Leaf) and base.kind == "param":
                return base  # in-place initialisers keep the shape (uniform_, normal_, fill_, ...)
        if func.startswith("torch.") and args and isinstance(args[0], Leaf) and args[0].kind == "param":
            return args[0]  # elementwise transforms of an initial tensor (log, exp, ...)
        if name == "Buffer" and args and isinstance(args[0], Leaf):
            return Leaf("buffer", args[0].shape, name)
        if name == "Parameter":
            return args[0] if isinstance(args[0], Leaf) else Leaf("param", [], "Parameter")
        if name in ("empty", "zeros", "ones", "randn", "full") and func.startswith("torch"):
            shape = args[0] if len(args) == 1 and isinstance(args[0], (list, tuple)) else args
            if name == "full":
                shape = args[0] if isinstance(args[0], (list, tuple)) else args[:1]
            return Leaf("param", list(shape), "Parameter")
        if name in self.src.classes:
            return self.instantiate(name, args, kwargs, env.get("__path__", ""))
        if name in self.src.functions and isinstance(x.func, ast.Name) and known(*args, *kwargs.values()):
            return self.pure(self.src.functions[name], args, kwargs)
        if name.endswith("ParallelLinear") or name == "ReplicatedLinear":  # tensor-parallel layers: logical shape
            bias = kwargs.get("bias", True)
            bias = dict(bias=bool(bias) if known(bias) else False)
            if "head_size" in kwargs or name.startswith("QKV"):
                names = ("hidden_size", "head_size", "total_num_heads", "total_num_kv_heads")
                vals = dict(zip(names, args)) | {k: kwargs[k] for k in names if k in kwargs}
                kv = vals.get("total_num_kv_heads", vals.get("total_num_heads"))
                if known(*(vals.get(k) for k in names[:3]), kv):
                    out = (vals["total_num_heads"] + 2 * kv) * vals["head_size"]
                    return Leaf("projection", [out, vals["hidden_size"]], name, bias)
                return OPAQUE
            size_in = kwargs.get("input_size", args[0] if args else OPAQUE)
            size_out = kwargs.get("output_sizes", kwargs.get("output_size", args[1] if len(args) > 1 else OPAQUE))
            if isinstance(size_out, (list, tuple)) and known(*size_out):
                size_out = sum(size_out)
            if known(size_in, size_out):
                return Leaf("projection", [size_out, size_in], name, bias)
            return OPAQUE
        if name.endswith("RMSNorm") and name not in self.src.classes and args:  # library norm classes
            return Leaf("rmsnorm", [args[0]], name)
        if name == "VocabParallelEmbedding" or name == "ParallelLMHead":
            if len(args) >= 2 and known(args[0], args[1]):
                return Leaf("lookup" if "Embedding" in name else "projection", [args[0], args[1]], name)
        if name.endswith("Linear") and len(args) >= 2:
            bias = kwargs.get("bias", args[2] if len(args) > 2 else True)
            return Leaf("projection", [args[1], args[0]], name, dict(bias=bool(bias) if known(bias) else False))
        if name.endswith("Embedding") and len(args) >= 2:
            return Leaf("lookup", [args[0], args[1]], name)
        if name.startswith("Conv") and (len(args) >= 2 or "in_channels" in kwargs):
            args = [kwargs.get("in_channels", args[0] if args else OPAQUE),
                    kwargs.get("out_channels", args[1] if len(args) > 1 else OPAQUE), *args[2:]]  # fmt: skip
            k = kwargs.get("kernel_size", args[2] if len(args) > 2 else OPAQUE)
            groups = kwargs.get("groups", 1)
            kk = list(k) if isinstance(k, (list, tuple)) else [k]
            inner = args[0] // groups if known(args[0], groups) else OPAQUE
            bias = kwargs.get("bias", True)
            return Leaf("conv", [args[1], inner, *kk], name,
                        dict(groups=groups, dilation=kwargs.get("dilation", 1), bias=bool(bias) if known(bias) else False))  # fmt: skip
        if name in ("GELU", "SiLU", "ReLU", "Tanh", "Sigmoid", "GELUTanh", "Softplus") and not args:
            return Leaf("activation", [], name, dict(fn=name.lower()))
        if name == "LayerNorm":
            affine = kwargs.get("elementwise_affine", True)
            return Leaf(
                "layernorm", [args[0]] if args else [], name, dict(bias=bool(affine) if known(affine) else False)
            )
        if func.startswith("ACT2FN") or name == "ACT2FN":
            return Leaf("activation", [], "activation")
        if (
            isinstance(x.func, ast.Subscript) and ast.unparse(x.func.value) == "ACT2CLS"
        ):  # class registry: build with kwargs
            key = self._ev(x.func.slice, env)
            opts = {k: v for k, v in kwargs.items() if isinstance(v, (int, float, str, bool))}
            return Leaf("activation", [], "activation", dict(fn=key, **opts))
        if isinstance(x.func, ast.Subscript) and ast.unparse(x.func.value) == "ACT2FN":
            return Leaf("activation", [], "activation", dict(fn=self._ev(x.func.slice, env)))
        if isinstance(x.func, ast.Name) and name in self.src.imported:
            return External(name)  # an imported class or factory: unknown internals, known name
        return OPAQUE

    def instantiate(self, cls, args, kwargs, path):
        fn, owner = self.src.method(cls, "__init__")
        inst = Instance(cls, {}, path)
        if fn is None:
            return inst
        env = {"self": inst, "__path__": path, "__class__": cls}
        params = [a.arg for a in fn.args.args][1:]
        defaults = fn.args.defaults
        for name, d in zip(params[len(params) - len(defaults) :], defaults):
            env[name] = self.ev(d, env)
        for name, value in zip(params, args):
            env[name] = value
        for name, value in kwargs.items():
            env[name] = value
        for p in params:
            env.setdefault(p, OPAQUE)
        self.run(fn.body, env, inst, cls)
        if self.src.is_primitive(cls, inst):
            shape = next((v.shape for k, v in inst.attrs.items() if k == "weight" and isinstance(v, Leaf)), None)
            learned = [v for v in inst.attrs.values() if isinstance(v, Leaf) and v.kind == "param"]
            if shape is None:  # a single learned tensor under another name (a scale) is the module's shape
                shape = learned[0].shape if len(learned) == 1 else []
            inst.leaf = Leaf(self.src.leaf_kind(cls), shape, cls)
            inner = [
                v for v in inst.attrs.values() if isinstance(v, Leaf) and v.kind in ("projection", "lookup", "conv")
            ]
            if inst.leaf.kind == "module" and len(inner) == 1:
                inst.leaf = Leaf(inner[0].kind, inner[0].shape, cls, dict(inner[0].attrs))
            elif inst.leaf.kind == "module" and isinstance(inst.attrs.get("weight"), Leaf):
                inst.leaf.kind = "projection"
        return inst

    def run(self, body, env, inst, cls):
        for s in body:
            if isinstance(s, ast.Assign):
                value = self.ev(s.value, env)
                if isinstance(value, Leaf) and value.kind != "param" and isinstance(s.targets[0], ast.Attribute):
                    value.attrs.setdefault("defined", [s.lineno, s.end_lineno])  # where the module is built
                for t in s.targets:
                    self.assign(t, value, env, inst)
            elif isinstance(s, ast.AnnAssign) and s.value is not None:
                self.assign(s.target, self.ev(s.value, env), env, inst)
            elif isinstance(s, ast.AugAssign):
                cur = self.ev(s.target, env)
                val = self.ev(s.value, env)
                if known(cur, val) and type(s.op) in BINOPS:
                    self.assign(s.target, BINOPS[type(s.op)](cur, val), env, inst)
            elif isinstance(s, ast.If):
                test = self.ev(s.test, env)
                if known(test):
                    self.run(s.body if test else s.orelse, env, inst, cls)
            elif isinstance(s, ast.For):
                items = self.ev(s.iter, env)
                if isinstance(items, (range, list, tuple)):
                    for item in items:
                        self.bind(s.target, item, env)
                        self.run(s.body, env, inst, cls)
            elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
                call = s.value
                f = ast.unparse(call.func)
                explicit = (isinstance(call.func, ast.Attribute) and call.func.attr == "__init__"
                            and isinstance(call.func.value, ast.Name) and call.func.value.id in self.src.classes
                            and call.args and ast.unparse(call.args[0]) == "self")  # fmt: skip
                if explicit:  # Base.__init__(self, ...): run the named base initialiser on this instance
                    base = call.func.value.id
                    fn, _ = self.src.method(base, "__init__")
                    if fn:
                        sub = {"self": inst, "__path__": env.get("__path__", "")}
                        params = [a.arg for a in fn.args.args][1:]
                        for n_, d in zip(params[len(params) - len(fn.args.defaults) :], fn.args.defaults):
                            sub[n_] = self.ev(d, sub)
                        sub.update(zip(params, [self.ev(a, env) for a in call.args[1:]]))
                        sub.update({k.arg: self.ev(k.value, env) for k in call.keywords if k.arg})
                        for p_ in params:
                            sub.setdefault(p_, OPAQUE)
                        self.run(fn.body, sub, inst, base)
                elif f.startswith("super()") or f.endswith("super().__init__"):
                    base = next(
                        (ast.unparse(b).split(".")[-1] for b in self.src.classes[cls].bases
                         if ast.unparse(b).split(".")[-1] in self.src.classes),
                        None,
                    )  # fmt: skip
                    if True:  # HF base classes (often outside the pinned file) keep the config as self.config
                        for a in call.args:
                            v = self.ev(a, env)
                            if isinstance(v, Config):
                                inst.attrs.setdefault("config", v)
                    if any(ast.unparse(parent).split(".")[-1] == "Embedding" for parent in self.src.classes[cls].bases):
                        inst.attrs["weight"] = Leaf("lookup", [self.ev(a, env) for a in call.args[:2]], "Embedding")
                    if base:
                        fn, _ = self.src.method(base, "__init__")
                        if fn:
                            args = [self.ev(a, env) for a in call.args]
                            kw = {k.arg: self.ev(k.value, env) for k in call.keywords if k.arg}
                            sub = {"self": inst, "__path__": env.get("__path__", "")}
                            params = [a.arg for a in fn.args.args][1:]
                            for n_, d in zip(params[len(params) - len(fn.args.defaults) :], fn.args.defaults):
                                sub[n_] = self.ev(d, sub)
                            sub.update(zip(params, args))
                            sub.update(kw)
                            self.run(fn.body, sub, inst, base)
                elif isinstance(call.func, ast.Attribute) and call.func.attr == "append":
                    target = self.ev(call.func.value, env)
                    if isinstance(target, list):
                        target.append(self.ev(call.args[0], env))
                elif isinstance(call.func, ast.Attribute) and call.func.attr == "register_buffer":
                    name = self.ev(call.args[0], env)
                    if isinstance(name, str):
                        value = self.ev(call.args[1], env) if len(call.args) > 1 else OPAQUE
                        dtype = next((ast.unparse(k.value) for a in call.args[1:2] if isinstance(a, ast.Call)
                                      for k in a.keywords if k.arg == "dtype"), None)  # fmt: skip
                        shape = value.shape if isinstance(value, Leaf) else []
                        persistent = next((self.ev(k.value, env) for k in call.keywords if k.arg == "persistent"), True)
                        inst.attrs[name] = Leaf("buffer", shape, "buffer", dict(dtype=dtype, persistent=persistent))

    def assign(self, target, value, env, inst):
        if isinstance(target, ast.Attribute) and ast.unparse(target.value) == "self":
            if isinstance(value, Instance):
                value.path = (env.get("__path__", "") + "." + target.attr).strip(".")
                self.repath(value)
            if isinstance(value, list):
                for i, v in enumerate(value):
                    if isinstance(v, Instance):
                        v.path = (env.get("__path__", "") + f".{target.attr}.{i}").strip(".")
                        self.repath(v)
            inst.attrs[target.attr] = value
        elif isinstance(target, ast.Attribute):
            base = self.ev(target.value, env)
            if isinstance(base, Instance):
                base.attrs[target.attr] = value
        else:
            self.bind(target, value, env)

    def repath(self, inst):
        for k, v in inst.attrs.items():
            if isinstance(v, Instance):
                v.path = inst.path + "." + k
                self.repath(v)
            elif isinstance(v, list):
                for i, w in enumerate(v):
                    if isinstance(w, Instance):
                        w.path = f"{inst.path}.{k}.{i}"
                        self.repath(w)


def signature(inst, depth=0):
    """Structural identity of an instance: submodule classes and leaf shapes, recursively."""
    if depth > 8:
        return inst.cls
    parts = [inst.cls]
    for k in sorted(inst.attrs):
        v = inst.attrs[k]
        if isinstance(v, Instance):
            parts.append(f"{k}:{signature(v, depth + 1)}")
        elif isinstance(v, Leaf):
            parts.append(f"{k}:{v.kind}{v.shape}")
        elif v is None:
            parts.append(f"{k}:None")
        elif isinstance(v, list) and v and isinstance(v[0], Instance):
            parts.append(f"{k}:[{len(v)}×{signature(v[0], depth + 1)}]")
    return "|".join(parts)


def params(inst, seen=None):
    """Stored parameter count of an instance from its constructor-derived leaf shapes."""
    total = 0
    for k, v in inst.attrs.items():
        if isinstance(v, Leaf) and v.kind not in ("buffer", "activation") and v.shape and known(*v.shape):
            if all(isinstance(d, int) for d in v.shape):
                total += math.prod(v.shape)
                if v.attrs.get("bias"):
                    total += v.shape[0]
        elif isinstance(v, Instance):
            total += params(v)
        elif isinstance(v, list):
            total += sum(params(w) for w in v if isinstance(w, Instance))
    return total


def config_view(source, raw, root):
    """Build the Config the root module receives: JSON values over the annotated defaults of its config class."""
    fn, _ = source.method(root, "__init__")
    ann = None
    if fn is not None:
        for a in fn.args.args[1:]:
            if a.annotation is not None:
                ann = ast.unparse(a.annotation).split(".")[-1]
                break
    return make_config(source, raw, ann)


def make_config(source, raw, cls):
    defaults = source.defaults(cls) if cls else {}
    subs = {}
    if cls:
        for node in ast.walk(source.classes[cls]) if cls in source.classes else []:
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and any(
                ast.unparse(t).startswith("sub_configs")
                for t in (node.targets if isinstance(node, ast.Assign) else [node.target])
            ):
                if isinstance(node.value, ast.Dict):
                    for k, v in zip(node.value.keys, node.value.values):
                        key, sub = ast.literal_eval(k), ast.unparse(v).split(".")[-1]
                        if isinstance(v, ast.Call):
                            opts = {k.arg: constant(k.value) for k in v.keywords}
                            sub = next(
                                (
                                    n
                                    for n in source.classes
                                    if opts.get("model_type")
                                    and source.defaults(n).get("model_type") == opts["model_type"]
                                ),
                                None,
                            )
                            init = opts.get("init_kwargs", {})
                        else:
                            init = {}
                        subs[key] = lambda values, sub=sub, init=init: make_config(source, {**init, **values}, sub)
    values = dict(raw)
    aliases = defaults.get("attribute_map", {})
    for alias, key in aliases.items():
        if alias in values:
            if key in values and values[key] != values[alias]:
                raise ValueError(f"conflicting config fields {alias}, {key}")
            values[key] = values[alias]
    cfg = Config(values, defaults, subs, cls)
    fn, _ = source.method(cls, "__post_init__") if cls in source.classes else (None, None)
    if fn:
        builder = Builder(source, cfg)
        env = {"self": cfg}
        if fn.args.kwarg:
            env[fn.args.kwarg.arg] = dict(raw)

        def derive(body):
            for stmt in body:
                if isinstance(stmt, ast.If):
                    flag = builder.ev(stmt.test, env)
                    if known(flag):
                        derive(stmt.body if flag else stmt.orelse)
                elif isinstance(stmt, ast.Assign):
                    val = builder.ev(stmt.value, env)
                    if not known(val):
                        continue
                    for target in stmt.targets:
                        if (
                            isinstance(target, ast.Attribute)
                            and ast.unparse(target.value) == "self"
                            and target.attr not in subs
                        ):
                            values[target.attr] = val
                        elif isinstance(target, ast.Name):
                            env[target.id] = val

        derive(fn.body)
    for alias, key in aliases.items():
        if key in values or key in defaults:
            values[alias] = cfg.get(key)
    return cfg
