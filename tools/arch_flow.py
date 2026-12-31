"""Conservative local dataflow for cache writes. Interpret only the expression reaching a call."""

import ast


def argument(call, index, name):
    if len(call.args) > index:
        return call.args[index]
    return next((k.value for k in call.keywords if k.arg == name), None)


def resolve(fn, expr, at, bindings):
    """Return symbolic origin. An assignment in a sibling branch cannot establish a fact."""
    if expr is None:
        return None
    if isinstance(expr, ast.Name):
        defs = [
            s
            for s in ast.walk(fn)
            if isinstance(s, ast.stmt)
            and s.lineno < at.lineno
            and any(
                isinstance(t, ast.Name) and t.id == expr.id and isinstance(t.ctx, ast.Store)
                for t in ast.iter_child_nodes(s)
            )
        ]
        if not defs:
            return bindings.get(expr.id)
        last = max(defs, key=lambda s: s.lineno)
        if not isinstance(last, (ast.Assign, ast.AnnAssign)):
            return None
        if not any(
            last in body and any(at in ast.walk(n) for n in body)
            for parent in ast.walk(fn)
            for body in (getattr(parent, "body", None), getattr(parent, "orelse", None))
            if isinstance(body, list)
        ):
            return None
        return resolve(fn, last.value, last, bindings)
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id == "self":
        return expr.attr
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return ("+", resolve(fn, expr.left, at, bindings), resolve(fn, expr.right, at, bindings))
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Attribute):
            base = resolve(fn, expr.func.value, at, bindings)
            if expr.func.attr in ("transpose", "contiguous", "view", "reshape"):
                return base
            if expr.func.attr == "float" and base in ("float16", "bfloat16", "float32"):
                return "float32"
        if isinstance(expr.func, ast.Name) and expr.func.id == "apply_mask_to_padding_states":
            return resolve(fn, expr.args[0], at, bindings)
    return None


def check_write(fn, call, dtype, helper=None, write=None):
    env = {fn.args.args[1].arg: dtype, "cache_offset": "offset"}
    if helper:
        bound = {arg.arg: resolve(fn, argument(call, i, arg.arg), call, env) for i, arg in enumerate(helper.args.args)}
        state = resolve(helper, argument(write, 0, "conv_states"), write, bound)
        if state not in ("float16", "bfloat16", "float32"):
            raise ValueError("unresolved convolution dtype")
        for op in ast.walk(helper):
            if (
                not isinstance(op, ast.Call)
                or not isinstance(op.func, ast.Attribute)
                or op.func.attr not in ("get_conv_state", "update_conv_state")
            ):
                continue
            index = int(op.func.attr == "update_conv_state")
            if resolve(helper, argument(op, index, "layer_idx"), op, bound) != ("+", "layer_idx", "offset"):
                raise ValueError("convolution cache ownership lost")
            if resolve(helper, argument(op, index + 1, "state_idx"), op, bound) != "conv_idx":
                raise ValueError("lost convolution slot")
        return state
    if resolve(fn, argument(call, 2, "layer_idx"), call, env) != ("+", "layer_idx", "offset"):
        raise ValueError("KV cache ownership lost")


def propagation(src, layer):
    """Check offset forwarding across each module boundary on the repeated path."""

    def walk(obj):
        fn, _ = src.method(obj.cls, "forward")
        required = "conv_idx" in obj.attrs or "sliding_window" in obj.attrs
        for key, child in obj.attrs.items():
            if not hasattr(child, "cls") or not hasattr(child, "path"):
                continue
            if not walk(child):
                continue
            required = True
            calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and ast.unparse(n.func) == f"self.{key}"]
            if not calls or any(
                resolve(fn, argument(n, len(n.args), "cache_offset"), n, {"cache_offset": "offset"}) != "offset"
                for n in calls
            ):
                raise ValueError(f"missing cache offset into {key}")
        return required

    walk(layer)


def conv_retention(code):
    """Extract the retained suffix of a non-recording convolution update."""
    sizes = set()
    for n in ast.walk(ast.parse(code)):
        if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Attribute) or n.func.attr != "copy_":
            continue
        if not isinstance(n.func.value, ast.Subscript) or not isinstance(n.args[0], ast.Subscript):
            continue
        if not ast.unparse(n.func.value.value).endswith(".conv_states"):
            continue
        axis = n.args[0].slice.elts[-1] if isinstance(n.args[0].slice, ast.Tuple) else n.args[0].slice
        if not isinstance(axis, ast.Slice) or axis.upper or axis.step:
            raise ValueError("unsupported convolution retention")

        def linear(x):
            if isinstance(x, ast.Subscript) and ast.unparse(x.value).endswith(".conv_kernel_size"):
                return (1, 0)
            if isinstance(x, ast.Constant) and type(x.value) is int:
                return (0, x.value)
            if isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.USub):
                return tuple(-v for v in linear(x.operand))
            if isinstance(x, ast.BinOp) and isinstance(x.op, (ast.Add, ast.Sub)):
                sign = 1 if isinstance(x.op, ast.Add) else -1
                return tuple(a + sign * b for a, b in zip(linear(x.left), linear(x.right)))
            raise ValueError("unknown convolution retention")

        factor, shift = linear(axis.lower)
        if factor != -1:
            raise ValueError("non-kernel convolution retention")
        sizes.add(shift)
    if len(sizes) != 1:
        raise ValueError("unverified convolution retention")
    return sizes.pop()
