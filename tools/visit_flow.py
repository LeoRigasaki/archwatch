"""Lower individual stack modules into branch-labelled port graphs without running publisher code."""

from pathlib import Path

import arch_generate as gen
import arch_ir as ir
import arch_trace as tr
import arch_visits as visits


def graph(builder, obj, sources):
    tracer = tr.Tracer(builder)
    tracer.root(obj)
    rows = []
    ids = {}
    for n in tracer.nodes:
        # Branch merges may be emitted in hash-dependent order. Key by location and label.
        base = f"{n.lines[0]}:{n.label}"
        key = base
        index = 1
        while key in ids.values():
            index += 1
            key = f"{base}:{index}"
        ids[n.id] = key
        inputs = [dict(node=ids[x.node] if x.node else None, port=x.port, name=x.name) for x in n.inputs]
        rows.append(
            dict(
                id=key,
                kind=n.op,
                label=n.label,
                source=sources[Path(n.file).name],
                lines=n.lines,
                scope=n.scope,
                guards=n.guards,
                inputs=inputs,
                module=n.attrs.get("cls"),
                shape=n.attrs.get("shape"),
                learned_query=bool(n.attrs.get("query")),  # attention over stored states with a learned query
                sites=[[sources[Path(f).name], start, end] for f, start, end in n.attrs.get("sites", [])],
            )
        )
    return sorted(rows, key=lambda r: r["id"])


def extract(packet_path, entries):
    _, sources, _, _, raw, *_ = gen.load(packet_path)
    src = ir.Source(sources)
    root = gen.find_root(src, raw)
    cfg = ir.config_view(src, raw, root)
    b = ir.Builder(src, cfg)
    inst = b.instantiate(root, [cfg], {}, "")
    b.repath(inst)
    _, layers, _ = visits.sliced_stack(src, inst)
    roles = {Path(e["path"]).name: k for k, e in entries.items()}
    graphs = {}
    for obj in visits.modules(inst):
        name = Path(src.where.get(obj.cls, "")).name
        role = roles.get(name)
        if role == "vision" and not obj.cls.endswith(("EncoderLayer", "Embeddings", "Merger")):
            continue
        if role != "vision" and not any(obj is layer for layer in layers) and not obj.cls.endswith("AttentionResidual"):
            continue
        if role not in ("decoder", "vision"):
            continue
        graphs[obj.path] = dict(source=role, cls=obj.cls, nodes=graph(b, obj, roles))
    return dict(layers=[obj.path for obj in layers], modules=graphs)


def draft_methods(index):
    """Materialize local def-use chains including side-effecting KV stores and helper calls."""
    groups = {}
    for row in index:
        if row["source"] == "drafter":
            groups.setdefault(row["scope"], []).append(row)
    result = {}
    for name, rows in groups.items():
        nodes = []
        for r in rows:
            helpers = [name.rsplit(".", 1)[0] + call[4:] for call in r["calls"] if call.startswith("self.")]
            nodes.append(
                dict(
                    id=str(r["line"]),
                    lines=[r["line"], r["end"]],
                    label=r["target"],
                    source=r["source"],
                    kind=" / ".join(r["kinds"]) or "expression",
                    expression=r["expression"],
                    guards=r["guards"],
                    scope=[name],
                    inputs=[dict(node=str(line), port=None) for line in r["dependencies"]],
                    helpers=sorted(set(helpers) & groups.keys()),
                )
            )
        result[name] = dict(source="drafter", cls=name, nodes=nodes)
    return result
