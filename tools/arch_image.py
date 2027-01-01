"""Static recognition of pad-to-grid image processors and indexed class-token insertion."""

import ast
import json
import sys
from pathlib import Path

import yaml
from arch_ir import Ref
from arch_trace import Node


def extend(packet, inputs):
    """Pair a pinned processor with the modelling file in the same upstream module."""
    image = inputs["image"]
    name = Path(image["path"]).name.split("__")[-1]
    model = name.replace("image_processing_", "modeling_", 1)
    (source,) = [s for s in packet["sources"] if Path(s["url"]).name == model]
    return {**packet, "image_processor": dict(image, url=source["url"].rsplit("/", 1)[0] + "/" + name, title=name)}


def processor(data):
    tree = ast.parse(data)
    ((cls, fn),) = [
        (c, f)
        for c in tree.body
        if isinstance(c, ast.ClassDef)
        for f in c.body
        if isinstance(f, ast.FunctionDef) and f.name == "_preprocess"
    ]
    defaults = {
        ast.unparse(s.targets[0]): ast.literal_eval(s.value)
        for s in cls.body
        if isinstance(s, ast.Assign)
        and ast.unparse(s.targets[0]) in {"size", "image_mean", "image_std", "do_rescale", "do_normalize"}
    }
    calls = [x for x in ast.walk(fn) if isinstance(x, ast.Call)]

    def one(name):
        (c,) = [x for x in calls if isinstance(x.func, ast.Attribute) and x.func.attr == name]
        return c

    pad, norm, reshape, flatten = map(one, ("pad", "rescale_and_normalize", "reshape", "flatten"))
    if not (
        pad.lineno < norm.lineno < reshape.lineno < flatten.lineno
        and not any(isinstance(c.func, ast.Attribute) and c.func.attr == "resize" for c in calls)
        and defaults["do_rescale"]
        and defaults["do_normalize"]
    ):
        raise ValueError("unsupported image transform sequence")
    h, w = (defaults["size"][key] for key in ("height", "width"))
    if min(h, w) <= 0 or sum(ast.unparse(c.func) == "math.ceil" for c in calls) != 2:
        raise ValueError("unsupported tile grid")
    (fill,) = [ast.literal_eval(k.value) for k in pad.keywords if k.arg == "fill_value"]
    outputs = {k.value for d in ast.walk(fn) if isinstance(d, ast.Dict) for k in d.keys if isinstance(k, ast.Constant)}
    text = (
        f"Pad to a multiple of {h} × {w} pixels with {fill:g}, without resizing. Rescale and normalize "
        f"with channel means {defaults['image_mean']} and standard deviations {defaults['image_std']}. "
        "Flatten the tile grid in row order."
    )
    return outputs, [fn.lineno, fn.end_lineno], dict(height=h, width=w, fill=fill, description=text)


def connect(nodes, entry, read, vision):
    outputs, lines, attrs = processor(read(entry))
    slots = [(n, i, r) for n in nodes for i, r in enumerate(n.inputs) if r.node is None and r.name in outputs]
    if len(outputs) != 2 or {r.name for _, _, r in slots} != outputs:
        raise ValueError("incomplete image processor connection")
    tile = vision.get("patch_size") * vision.get("spatial_merge_size")
    if tile != attrs["height"] or tile != attrs["width"]:
        raise ValueError("processor grid contradicts patch merger")
    nd = Node(
        "image_grid", "image_preprocess", "image_grid", entry["path"], lines, [Ref(None, name="images")], [], [], attrs
    )
    for n, i, r in slots:
        n.inputs[i] = Ref(nd.id, sorted(outputs).index(r.name), r.name)
    nodes.insert(0, nd)


def classify_insertions(nodes, sources):
    for node in nodes:
        if node.op != "scatter":
            continue
        tree = ast.parse(sources[node.file])
        assignments = {s.lineno: s for s in ast.walk(tree) if isinstance(s, ast.Assign)}
        write = assignments.get(node.lines[0])
        if not write or not isinstance(write.targets[0], ast.Subscript):
            continue
        dest = write.targets[0]
        block = next((f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and write in f.body), None)
        if not block:
            continue
        defs = {
            ast.unparse(s.targets[0]): s for s in block.body if isinstance(s, ast.Assign) and s.lineno < write.lineno
        }
        init = defs.get(ast.unparse(dest.value))
        if (
            not init
            or not isinstance(init.value, ast.Call)
            or not isinstance(init.value.func, ast.Attribute)
            or init.value.func.attr != "repeat"
        ):
            continue
        seed = defs.get(ast.unparse(init.value.func.value))
        if not seed or not isinstance(seed.value, ast.Call) or "class_embedding" not in ast.unparse(seed.value):
            continue
        index = ast.unparse(dest.slice)
        offsets = [
            s
            for s in assignments.values()
            if ast.unparse(s.targets[0]) == index
            and isinstance(s.value, ast.BinOp)
            and isinstance(s.value.op, ast.Add)
            and "repeat_interleave" in ast.unparse(s.value)
        ]
        if len(offsets) != 1:
            raise ValueError("unverified class token offsets")
        start, counts = offsets[0].value.right.args[:2]
        (init_ids,) = [
            a
            for a in assignments.values()
            if ast.unparse(a.targets[0]) == ast.unparse(start)
            and isinstance(a.value, ast.Call)
            and ast.unparse(a.value.func) == "torch.arange"
        ]
        if not (
            len(init_ids.value.args) == 2
            and ast.literal_eval(init_ids.value.args[0]) == 1
            and isinstance(init_ids.value.args[1], ast.BinOp)
            and isinstance(init_ids.value.args[1].op, ast.Add)
            and ast.literal_eval(init_ids.value.args[1].right) == 1
            and isinstance(offsets[0].value.left, ast.Call)
            and ast.unparse(offsets[0].value.left.func) == "torch.arange"
            and isinstance(init.value.args[0], ast.BinOp)
            and isinstance(init.value.args[0].op, ast.Add)
            and ast.unparse(write.value) in ast.unparse(init.value.args[0])
            and isinstance(counts, ast.Name)
        ):
            raise ValueError("unsupported class token layout")
        node.lines = [seed.lineno, write.end_lineno]
        node.op = "prepend"
        node.attrs.update(
            index_line=offsets[0].lineno,
            description="Start each image with its learned class token and position embedding. Write patches into the remaining slots using the offset patch indices.",
        )


if __name__ == "__main__":
    packet, inputs, out = map(Path, sys.argv[1:])
    out.write_text(yaml.safe_dump(extend(yaml.safe_load(packet.read_bytes()), json.loads(inputs.read_bytes()))))
