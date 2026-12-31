"""Static visit trace for sliced stacks with append-only block histories. No tensor execution."""

import ast
from collections import Counter
from dataclasses import dataclass

import arch_ir as ir


@dataclass(frozen=True)
class History:
    outputs: tuple = ()


@dataclass(frozen=True)
class Message:
    blocks: tuple
    final: int
    index: int
    line: int
    span: tuple = ()  # the method that builds the messages


def modules(obj):
    yield obj
    for value in obj.attrs.values():
        for child in value if isinstance(value, list) else [value]:
            if isinstance(child, ir.Instance):
                yield from modules(child)


def sliced_stack(src, root):
    matches = []
    for obj in modules(root):
        fn, _ = src.method(obj.cls, "forward")
        if not fn:
            continue
        for name, items in obj.attrs.items():
            if not isinstance(items, list):
                continue
            if (
                sum(
                    isinstance(n, ast.Subscript)
                    and isinstance(n.slice, ast.Slice)
                    and ast.unparse(n.value) == f"self.{name}"
                    for n in ast.walk(fn)
                )
                > 1
            ):
                if not items or any(not isinstance(v, ir.Instance) for v in items):
                    raise ValueError(
                        f"opaque layer in {obj.path}.{name}. Check config derivation and constructor dispatch"
                    )
                matches.append((obj, items, fn))
    if len(matches) > 1:
        raise ValueError("multiple sliced stacks require separate traces")
    return matches[0] if matches else None


class Visits(ir.Builder):
    """Track immutable histories and producer visit IDs through assignments, restarts and slice loops."""

    def ev(self, x, env):
        # A layer invocation is a checked transition, never an optional expression.
        if isinstance(x, ast.Call) and id(env.get(ast.unparse(x.func))) in self.indices:
            return self._ev(x, env)
        return super().ev(x, env)

    def trace(self, stack):
        owner, layers, fn = stack
        self.indices = {id(v): j for j, v in enumerate(layers)}
        self.rows = []
        self.cache_layers = list(range(len(layers)))
        self.counts = Counter()
        self.final = None
        env = {"self": owner, "inputs_embeds": "embedding", "cache": {"layers": self.cache_layers}}
        self.steps(fn.body, env)
        if len(self.cache_layers) != len(self.rows):
            raise ValueError("cache allocation differs from visits")
        if set(self.counts) != set(range(len(layers))):
            raise ValueError("incomplete physical stack")
        if sorted(r["cache"] for r in self.rows) != list(range(len(self.rows))):
            raise ValueError("overlapping or missing cache slots")
        if not self.final or self.final["hidden"] != len(self.rows) - 1:
            raise ValueError("unresolved final residual")
        if any(self.cache_layers[r["cache"]] != r["layer"] for r in self.rows) or len(self.cache_layers) != len(
            self.rows
        ):
            raise ValueError("cache copies disagree with visits")
        return dict(visits=self.rows, final=self.final)

    def steps(self, body, env):
        for s in body:
            if isinstance(s, ast.Assign):
                val = self.ev(s.value, env)
                for t in s.targets:
                    self.bind(t, val, env)
            elif isinstance(s, ast.For):
                it = self.ev(s.iter, env)
                if not isinstance(it, (range, list, tuple)):
                    raise ValueError(f"unresolved schedule at {s.lineno}")
                for item in it:
                    self.bind(s.target, item, env)
                    self.steps(s.body, env)
            elif isinstance(s, ast.AugAssign) and ast.unparse(s.target) == "cache.layers":
                if (
                    not isinstance(s.op, ast.Add)
                    or not isinstance(s.value, ast.ListComp)
                    or not ast.unparse(s.value.elt).startswith("copy.deepcopy(")
                ):
                    raise ValueError("cache slots must be independent copies")
                (gen,) = s.value.generators
                if gen.ifs or ast.unparse(s.value.elt.args[0]) != ast.unparse(gen.target):
                    raise ValueError("invalid cache copy")
                self.cache_layers.extend(self._ev(gen.iter, env))
            elif isinstance(s, ast.If):
                cond = self.ev(s.test, env)
                if ir.known(cond):
                    self.steps(s.body if cond else s.orelse, env)
                elif any(
                    isinstance(n, ast.For)
                    or isinstance(n, ast.Name)
                    and n.id in ("hidden_states", "block_states")
                    and isinstance(n.ctx, ast.Store)
                    for n in ast.walk(s)
                ):
                    raise ValueError(f"conditional schedule at {s.lineno}")

    def _ev(self, x, env):
        if isinstance(x, ast.Attribute) and ast.unparse(x) == "cache.layers":
            return self.cache_layers
        if isinstance(x, (ast.Attribute, ast.Subscript)) and isinstance(x.value, ast.Name):
            h = env.get(x.value.id)
            if isinstance(h, History):
                if isinstance(x, ast.Attribute) and x.attr == "shape":
                    return (len(h.outputs), None)
                if isinstance(x, ast.Subscript):
                    idx = self._ev(x.slice, env)
                    if (
                        isinstance(idx, tuple)
                        and idx[0] is Ellipsis
                        and isinstance(idx[-2], slice)
                        and idx[-1] == slice(None)
                    ):
                        return History(h.outputs[idx[-2]])
        if isinstance(x, ast.Call):
            name = ast.unparse(x.func)
            if name == "enumerate":
                return list(enumerate(*(self._ev(a, env) for a in x.args)))
            if name.endswith(".new_zeros") and len(x.args) >= 2 and self.ev(x.args[-2], env) == 0:
                return History()
            if name.endswith((".to", ".unsqueeze")):
                return self._ev(x.func.value, env)
            if name == "torch.cat":
                h, item = self._ev(x.args[0], env)
                if isinstance(h, History):
                    return History((*h.outputs, item))
            if name.startswith("self.") and len(x.args) in (2, 3):
                h = self.ev(x.args[0], env)
                if isinstance(h, History):
                    last = self.ev(x.args[1], env)
                    if len(x.args) == 3:
                        owner = env.get("self")
                        fn = None
                        if isinstance(owner, ir.Instance):
                            module = owner.attrs.get(x.func.attr)  # a called sub-module runs its forward
                            fn, _ = (self.src.method(module.cls, "forward") if isinstance(module, ir.Instance)
                                     else self.src.method(owner.cls, x.func.attr))  # fmt: skip
                        span = (fn.lineno, fn.end_lineno) if fn else ()
                        return Message(h.outputs, last, self.ev(x.args[2], env), x.lineno, span)
                    self.final = dict(hidden=last, blocks=h.outputs, line=x.lineno)
                    return [last]
            layer = env.get(name)
            if id(layer) in self.indices:
                args = [self.ev(a, env) for a in x.args]
                off = next((self.ev(k.value, env) for k in x.keywords if k.arg == "cache_offset"), 0)
                return self.visit(layer, args, off, x.lineno)
        return super()._ev(x, env)

    def visit(self, layer, args, offset, line):
        pos = len(self.rows)
        if pos >= 100000:
            raise ValueError("visit budget exceeded")
        i = self.indices[id(layer)]
        hidden, h, *rest = args
        if not isinstance(h, History) or not isinstance(hidden, (int, str)) or type(offset) is not int:
            raise ValueError("opaque visit inputs")
        boundary = layer.attrs.get("is_block_boundary")
        if type(boundary) is not bool:
            raise ValueError("unresolved block boundary")
        fn, _ = self.src.method(layer.cls, "forward")
        hidden_arg, block_arg = fn.args.args[1].arg, fn.args.args[2].arg
        residuals = {
            target.id
            for n in fn.body
            if isinstance(n, ast.Assign) and ast.unparse(n.value) == hidden_arg
            for target in n.targets
            if isinstance(target, ast.Name)
        }
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
        reads = {ast.unparse(n.func): n.lineno for n in calls if any(ast.unparse(a) == block_arg for a in n.args)}
        required = {
            f"self.{key}" for key, val in layer.attrs.items() if isinstance(val, ir.Instance) and key.endswith("_input")
        }
        if not reads or not required.issubset(reads):
            raise ValueError("missing block residual inputs")
        if boundary and not any(
            ast.unparse(n.func) == "torch.cat"
            and any(isinstance(v, ast.Name) and v.id in residuals for v in ast.walk(n))
            for n in calls
        ):
            raise ValueError("unsupported block append")
        self.counts[i] += 1
        row = dict(
            visit=pos,
            layer=i,
            ordinal=self.counts[i],
            cache=i + offset,
            hidden=hidden,
            blocks=h.outputs,
            mlp_blocks=(*h.outputs, hidden) if boundary else h.outputs,
            reads={k: v for k, v in reads.items() if layer.attrs.get(k.split(".")[-1]) is not None},
            line=line,
            span=[fn.lineno, fn.end_lineno],  # the layer code that produces this visit's output
        )
        if pos and not rest and hidden != pos - 1:
            raise ValueError("broken visit chain")
        if not pos and hidden != "embedding":
            raise ValueError("missing input embedding")
        if rest:
            (msg,) = rest
            if not isinstance(msg, Message) or not isinstance(msg.index, int) or not isinstance(msg.final, int):
                raise ValueError("missing message")
            start = pos - msg.index
            if not 0 < start <= pos:
                raise ValueError("invalid message position")
            first = self.rows[start]["layer"] if msg.index else i
            prior = next((v for v in reversed(self.rows[:start]) if v["layer"] == first), None)
            if msg.index and (hidden != pos - 1 or self.rows[pos - 1].get("message", {}).get("index") != msg.index - 1):
                raise ValueError("broken pass")
            if not msg.index and prior and prior["blocks"] != h.outputs:
                raise ValueError("wrong restart blocks")
            if not prior or msg.final != start - 1 or (not msg.index and hidden != prior["hidden"]):
                raise ValueError("invalid restart or previous pass")
            if any(block != "embedding" and (type(block) is not int or not 0 <= block < start) for block in msg.blocks):
                raise ValueError("message references current or future block")
            channels = next(
                (
                    [a.id for a in n.targets[0].elts]
                    for n in ast.walk(fn)
                    if isinstance(n, ast.Assign)
                    and isinstance(n.targets[0], ast.Tuple)
                    and ast.unparse(n.value).startswith(fn.args.args[3].arg + ".unbind(")
                ),
                [],
            )
            gates = {
                ast.unparse(n.func): ast.unparse(n.args[-1])
                for n in calls
                if n.args and ast.unparse(n.args[-1]) in channels
            }
            if not channels or len(channels) != len(gates) or set(gates.values()) != set(channels):
                raise ValueError("missing message gate")
            row["message"] = dict(vars(msg), gates=gates)
        elif self.counts[i] > 1:
            raise ValueError("missing cross-pass dependency")
        self.rows.append(row)
        return pos
