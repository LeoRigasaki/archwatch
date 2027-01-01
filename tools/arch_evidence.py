"""Evidence discovery from static instantiation and tracing, replacing hand-picked source ranges.

For a packet, every definition the generator actually reaches is collected: the `__init__` and `forward` of
each instantiated module class (along its pinned bases), every helper a traced operation calls, the cache
write sites the accounting verified and the drafter methods walked. Overlapping and adjacent spans merge into
ranges. Each generated node already cites only its own statement; this tool reports how narrow those are.

    python tools/arch_evidence.py PACKET GENERATED.yaml OUT.json [--compare INPUTS.json]

Reads pinned inputs only. No reference or evaluation material, no network, no publisher code execution.
"""

import ast
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import arch_generate as gen  # noqa: E402
import arch_ir as ir  # noqa: E402
import arch_trace as tr  # noqa: E402
import arch_visits as visits  # noqa: E402

GAP = 3  # spans this close merge into one range


def merge(spans):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + GAP:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def class_spans(src, cls):
    spans = []
    for c in src.mro(cls):
        for item in src.classes[c].body:
            if isinstance(item, ast.FunctionDef) and item.name in ("__init__", "forward"):
                spans.append((src.where[c], item.lineno, item.end_lineno))
    return spans


def discover(packet_path, generated_path):
    packet, sources, urls, titles, raw, *_ = gen.load(packet_path)
    src = ir.Source(sources)
    root = gen.find_root(src, raw)
    b = ir.Builder(src, ir.config_view(src, raw, root))
    inst = b.instantiate(root, [b.config], {}, "")
    spans = {}
    if image := packet.get("image_processor"):
        gen.read(image)
        urls[image["path"]] = image["url"]

    def add(file, a, z, why):
        spans.setdefault(file, []).append((a, z, why))

    for m in visits.modules(inst):
        for file, a, z in class_spans(src, m.cls):
            add(file, a, z, "module")
    tracer = tr.Tracer(b)
    tracer.root(inst)
    for n in tracer.nodes:
        if n.attrs.get("callee_span"):
            add(n.attrs.get("callee_file") or n.file, *n.attrs["callee_span"], "callee")
    doc = yaml.safe_load(Path(generated_path).read_text())
    g = doc["models"][0]["graph"]["hybrid"]
    cites = {}
    for sec in g["sections"].values():
        for node in sec["nodes"]:
            s = node["source"]
            add(s["file"], *s["lines"], "node")
            cites.setdefault(s["file"], []).append(s["lines"][1] - s["lines"][0] + 1)
            if s["attrs"].get("callee_span"):
                add(s["attrs"].get("callee_file") or s["file"], *s["attrs"]["callee_span"], "callee")
    cache_file = packet.get("cache_source", {}).get("path", "")
    if cache_file:
        tree = ast.parse(Path(cache_file).read_text())
        for row in (g.get("execution") or {}).get("cache_states", []):
            line = row.get("write_line")
            inner = [
                f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.lineno <= (line or 0) <= f.end_lineno
            ]
            if inner:  # the method that performs the verified write
                f = max(inner, key=lambda f: f.lineno)
                add(cache_file, f.lineno, f.end_lineno, "cache write")
    if packet.get("drafter_sources"):
        import arch_draft

        drafted = arch_draft.build(packet, None, raw, None, urls, titles)
        dsrc = drafted["source"]
        for m in visits.modules(drafted["instance"]):
            for file, a, z in class_spans(dsrc, m.cls):
                add(file, a, z, "drafter module")
        for n in drafted["nodes"]:
            add(n.file, *n.lines, "drafter node")
            if n.attrs.get("callee_span"):
                add(n.attrs.get("callee_file") or n.file, *n.attrs["callee_span"], "drafter callee")
        for e in packet["drafter_sources"]:
            urls.setdefault(e["path"], e.get("url"))
    out = {}
    for file, items in sorted(spans.items()):
        if not file:
            continue
        widths = cites.get(file, [])
        out[file] = dict(
            url=urls.get(file),
            ranges=merge([(a, z) for a, z, _ in items]),
            lines=sum(z - a + 1 for a, z in merge([(a, z) for a, z, _ in items])),
            citations=len(widths),
            widest_citation=max(widths) if widths else None,
            citations_over_60=sum(w > 60 for w in widths),
        )
    return out


def compare(found, curated_path):
    """How the discovered ranges relate to a hand-picked selection, per file."""
    import hashlib

    curated = json.loads(Path(curated_path).read_text())
    by_digest = {hashlib.sha256(Path(f).read_bytes()).hexdigest(): f for f in found if Path(f).exists()}
    rows = {}
    for label, e in curated.items():
        path, picked = e["path"], e.get("ranges")
        if not picked:
            continue
        same = by_digest.get(e.get("sha256")) or path  # the same bytes may sit at another path
        mine = (found.get(same) or {}).get("ranges", [])
        covered = lambda line, rs: any(a <= line <= z for a, z in rs)  # noqa: E731
        want = [x for a, z in picked for x in range(a, z + 1)]
        have = [x for a, z in mine for x in range(a, z + 1)]
        rows[label] = dict(
            curated_lines=len(want),
            discovered_lines=len(have),
            curated_covered=round(sum(covered(x, mine) for x in want) / len(want), 3) if want else None,
            discovered_outside_curated=sum(not covered(x, picked) for x in have),
        )
    return rows


if __name__ == "__main__":
    args = sys.argv[1:]
    cmp = None
    if "--compare" in args:
        i = args.index("--compare")
        cmp = args[i + 1]
        del args[i : i + 2]
    packet_path, generated, out_path = args
    found = discover(packet_path, generated)
    result = dict(files=found)
    if cmp:
        result["compared_with_curated"] = compare(found, cmp)
    Path(out_path).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: {a: v[a] for a in ("lines", "citations", "widest_citation", "citations_over_60")}
                      for k, v in found.items()}, indent=1))  # fmt: skip
    if cmp:
        print(json.dumps(result["compared_with_curated"], indent=1))
