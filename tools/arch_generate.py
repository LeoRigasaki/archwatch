"""Generate a qualification Reader entry from an evidence packet. Offline; never imports or runs publisher code.

A packet (YAML) lists pinned files with SHA-256 digests: the modeling sources, the configuration and, optionally,
a configuration source, safetensors headers and a research draft. Everything in the generated entry is derived
from those files by tools/arch_ir.py, tools/arch_trace.py and tools/arch_lower.py. The generator never reads the
independent references or evaluation packs (tests/test_arch_generate.py enforces this).

Usage: python tools/arch_generate.py <packet.yaml> <out.yaml>
"""

import gzip
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ROLE_TITLES = {"experts": "Routed experts", "dense": "Dense feed-forward"}
REGISTRY = ROOT / "config/mechanisms.yaml"  # shared mechanism registry: layer kind -> diagram mechanism
CATALOG = ROOT / "reader/catalog/archwatch.yaml"  # read only for the shared layer-kind vocabulary
for p in (ROOT / "reader", ROOT / "src", ROOT / "tools"):
    sys.path.insert(0, str(p))

import arch_account as accounting  # noqa: E402
import arch_ir as ir  # noqa: E402
import arch_lower as lo  # noqa: E402
import arch_trace as tr  # noqa: E402
import arch_visits as visits  # noqa: E402
import research_guard as guard  # noqa: E402

import graph  # noqa: E402
from archwatch import extract  # noqa: E402

BYTES = {"float8": 1, "fp8": 1, "e4m3": 1, "bfloat16": 2, "bf16": 2, "float16": 2, "half": 2, "float32": 4,
         "fp32": 4, "float": 4, "int64": 8, "long": 8, "int32": 4}  # fmt: skip


def read(entry):
    path = ROOT / entry["path"]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"changed evidence {entry['path']}")
    return gzip.decompress(data) if path.suffix == ".gz" else data


def load(packet_path):
    packet = yaml.safe_load(Path(packet_path).read_text())
    sources = {e["path"]: read(e).decode() for e in packet["sources"]}
    urls = {e["path"]: e["url"] for e in packet["sources"]}
    titles = {e["path"]: e.get("title", Path(e["path"]).name) for e in packet["sources"]}
    raw = json.loads(read(packet["config"]))
    model_config = json.loads(read(packet["model_config"])) if packet.get("model_config") else raw
    tensors = json.loads(read(packet["tensors"])) if packet.get("tensors") else None
    draft = None
    if packet.get("draft"):
        source = sources[packet.get("draft_source", packet["sources"][0]["path"])]
        draft = guard.validate(read(packet["draft"]), packet["checkpoint"], model_config, source)
    return packet, sources, urls, titles, raw, model_config, tensors, draft


def find_root(src, raw):
    """The configured architecture class, else the module class no other class instantiates."""
    for name in raw.get("architectures") or []:
        if name in src.classes:
            return name
    made = set()
    for node in src.classes.values():
        for c in re.findall(r"\b([A-Z]\w+)\(", __import__("ast").unparse(node)):
            if c != node.name:
                made.add(c)
    cands = [c for c in src.classes if src.method(c, "forward")[0] is not None and c not in made]
    return max(cands, key=lambda c: len(__import__("ast").unparse(src.classes[c])))


def facts_of(config):
    return {k: (v[0] if isinstance(v, tuple) else v) for k, v in extract.extract(config).items()}


def bytes_of(dtype, default=2):
    if not dtype:
        return default
    d = str(dtype).lower()
    return next((v for k, v in BYTES.items() if k in d), default)


def main(packet_path, out_path, *, analysis=False, manifest=None):
    """Isolate the lowering vocabulary across packets, including failed attempts.

    A packet built by tools/packet_builder.py sits beside its ``manifest.json``; it is verified first (digest,
    checkpoint, every evidence file) and the output gets a lineage record (``<out>.lineage.json``)."""
    import packet_builder

    manifest = Path(manifest) if manifest else Path(packet_path).with_name("manifest.json")
    bound = packet_builder.verify(packet_path, manifest)[1] if manifest.is_file() else None
    with lo.GENERATION_LOCK:
        names = ("SCOPE_TITLES", "FACTS", "ACRONYMS", "JOINED", "PHRASES", "CLASS_PREFIX")
        prior = {name: getattr(lo, name) for name in names}
        try:
            for name, value in prior.items():
                setattr(lo, name, type(value)())
            result = _generate(packet_path, out_path, analysis=analysis)
            if bound is not None and not analysis:
                write_lineage(out_path, packet_path, manifest, bound)
            return result
        finally:
            for name, value in prior.items():
                setattr(lo, name, value)


def _generate(packet_path, out_path, *, analysis=False):
    packet, sources, urls, titles, raw, model_config, tensors, draft = load(packet_path)
    src = ir.Source(sources)
    documents = [read(e).decode() for e in packet.get("documents", [])]  # publisher cards: spelling only
    lo.learn_acronyms([*sources.values(), *documents])
    lo.learn_documents(documents)
    root = find_root(src, raw)
    cfg = ir.config_view(src, raw, root)
    b = ir.Builder(src, cfg)
    inst = b.instantiate(root, [cfg], {}, "")
    stack = visits.sliced_stack(src, inst)
    if stack:
        if b.unresolved:
            raise ValueError("unresolved module source: " + ", ".join(sorted(b.unresolved)))
        b.repath(inst)
        trace = visits.Visits(src, cfg).trace(stack)
        missing = {"headers", "cache_source", "mapping_source", "quantization"} - packet.keys()
        if missing:
            raise ValueError(f"missing pinned evidence: {sorted(missing)}")
        result = accounting.analyze(
            packet,
            src,
            inst,
            stack,
            trace,
            raw,
            tensors,
            draft,
            sources[packet.get("draft_source", packet["sources"][0]["path"])],
            read,
        )
        result["loop_config_origin"] = (
            "checkpoint"
            if raw.get("text_config", raw).get("loop_config") is not None
            else "class defaults or top-level fields"
        )
        result["checkpoint"] = packet["checkpoint"]
        result["packet_sha256"] = hashlib.sha256(Path(packet_path).read_bytes()).hexdigest()
        if analysis:
            Path(out_path).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            return result
        import arch_draft
        import arch_stack

        drafter = arch_draft.build(packet, read, raw, result, urls, titles) if packet.get("drafter_sources") else None
        entry, labels = arch_stack.build(packet, src, b, inst, stack, trace, result, raw, model_config, urls, titles,
                                         draft, drafter)  # fmt: skip
        known = yaml.safe_load(CATALOG.read_text())["shared"].get("kinds") or {}
        rows = entry["graph"]["hybrid"]["layers"]
        new_kinds = {k: arch_stack.short_kind(labels[k], k, known) for row in rows for k in row
                     if k not in known and k in labels}  # fmt: skip
        for key in {k for row in rows for k in row}:  # captions use the short label; headers keep the title
            sec = entry["graph"]["hybrid"]["sections"][key]
            sec["label"] = arch_stack.short_kind(sec["title"], key, known)
        doc = dict(version=2, models=[entry], **({"kinds": new_kinds} if new_kinds else {}))
        write_candidate(doc, out_path)
        provenance = dict(packet=str(packet_path), packet_sha256=result["packet_sha256"], root=root,
                          cache_runtime=cache_runtime(src, root, urls, titles, result["cache"]),
                          parameters=result["parameters"], cache=result["cache"], draft_state=result["draft_state"],
                          loop_config_origin=result["loop_config_origin"], visits=len(trace["visits"]),
                          drafter=(drafter or {}).get("provenance"),
                          draft=hashlib.sha256(json.dumps(draft, sort_keys=True).encode()).hexdigest() if draft else None)  # fmt: skip
        provenance_path(out_path).write_text(json.dumps(provenance, indent=1, sort_keys=True, default=str) + "\n")
        return dict(doc, generated=provenance)
    if analysis:
        raise ValueError("no sliced decoder stack found")
    tracer = tr.Tracer(b)
    tracer.root(inst)
    facts = facts_of(model_config)
    lo.FACTS.clear()
    lo.FACTS.update(facts)
    n_layers = facts["num_layers"]
    stack = max((s for s in tracer.stacks if len(s.variants) == n_layers), key=lambda s: len(s.templates), default=None)
    if stack is None:
        raise ValueError("no layer stack matches the configured layer count")
    claims = lo.Claims(draft, packet.get("draft_source", packet["sources"][0]["path"]))

    def cite(file, title=False):
        return titles.get(file, file) if title else urls.get(file, "")

    lib = graph.load_library()
    vocab, hidden = facts.get("vocab_size"), facts.get("hidden_size")
    cfg_types = (raw.get("text_config", raw)).get("layer_types")
    layer_kind = cfg_types if isinstance(cfg_types, list) and len(cfg_types) == n_layers else facts["layer_types"]

    lo.SCOPE_TITLES.clear()
    for rep_inst in stack.instances.values():
        for attr, child in named_instances(rep_inst):
            t = human_title(child.cls, common_prefix([inst.cls]))
            # The documents' name for the class if they give one; a bare acronym class (MLP) is named by its role.
            t = lo.documented(t) or (lo.human(attr) if t.isupper() else t)
            lo.SCOPE_TITLES.setdefault(attr, t)

    # ---- per-variant blocks
    variant_blocks, heavy_count = {}, {}
    for key, tpl in stack.templates.items():
        rep = stack.instances[key]
        kept, _ = lo.simplify(tpl["nodes"])
        groups, heavy = lo.blocks(src, rep, kept)
        variant_blocks[key] = (groups, rep)
        for a, _ in groups:
            heavy_count[a] = heavy_count.get(a, 0) + stack.variants.count(key)
    slots = min(len(g) for g, _ in variant_blocks.values())
    sections, layers, labels = {}, [None] * n_layers, {}
    prefix = common_prefix([inst.cls] + [v.cls for g, _ in variant_blocks.values() for _, ns in g for v in []])
    for key, (groups, rep) in variant_blocks.items():
        groups = list(groups)
        while len(groups) > slots:  # a block present in only some layers joins the block it feeds
            j = min(range(len(groups) - 1), key=lambda i: heavy_count[groups[i][0]])
            groups[j + 1] = (groups[j + 1][0], groups[j][1] + groups[j + 1][1], groups[j][0])
            del groups[j]
        layer_ids = [i for i, k in enumerate(stack.variants) if k == key]
        row = []
        for slot, grp in enumerate(groups):
            attr, nodes = grp[0], grp[1]
            extra = grp[2] if len(grp) > 2 else None
            cls = rep.attrs[attr].cls
            if slot == 0:
                kinds = {layer_kind[i] for i in layer_ids}
                base = kinds.pop() if len(kinds) == 1 else attr
                skey = base + (f"+{extra}" if extra else "")
            else:
                routed = any(n.op == "topk" for n in nodes)
                skey = ("experts" if routed else "dense") + (f"+{extra}" if extra else "")
            if skey not in sections:
                stream_ids = {r.node for n in nodes for r in n.inputs if r.node is None}
                stream_ids |= {n.id for g in groups for n in g[1] if g is not grp}
                residual = {n.id for n in lo.residual_adds(nodes, stream_ids | {None})}
                title = human_title(cls, prefix, extra and rep.attrs[extra].cls)
                kind_names = {facts["layer_types"][i] for i in layer_ids} if slot == 0 else set()
                named = lo.documented(lo.human(kind_names.pop())) if len(kind_names) == 1 else None
                if named:  # the publisher's name for this layer kind
                    title = f"{human_title(rep.attrs[extra].cls, prefix)} + {named}" if extra else named
                if slot > 0:  # the feed-forward slot is named by the role the generator found, not its class
                    role = ROLE_TITLES["experts" if routed else "dense"]
                    title = f"{human_title(rep.attrs[extra].cls, prefix)} + {role}" if extra else role
                side = {n.id: n.label for n in tracer.nodes}
                tpl = stack.templates[key]
                mine = {n.id for n in nodes}
                later = [n for g2 in groups if g2 is not grp for n in g2[1]]
                outside = {r.node for n in later for r in n.inputs} | {
                    r.node for v in tpl["outputs"].values() for r in lo_refs(v)
                }
                sections[skey] = lo.section(
                    lib, skey, title, "ffn" if slot > 0 else "attention", nodes, None, claims, cite,
                    set(getattr(stack, "streams", []) or tpl_streams(stack)), side,
                    marker="experts" if (slot > 0 and routed_nodes(nodes)) else None, residual=residual,
                    outputs=(outside & mine) - residual, main=attr,
                )  # fmt: skip
                sections[skey]["layer_type"] = skey if slot == 0 else None
                if slot == 0:
                    registered(sections[skey], skey.split("+")[0], facts)
                labels[skey] = title
            row.append(skey)
        for i in layer_ids:
            layers[i] = row

    # ---- input and output stages from the root graph
    root_nodes, _ = lo.simplify(tracer.nodes)
    layer_node = next(n for n in root_nodes if n.attrs.get("stack") == stack.id)
    pos = root_nodes.index(layer_node)
    head = next((n for n in root_nodes[pos:] if n.op == "projection" and (n.attrs.get("shape") or [None])[0] == vocab),
                None)  # fmt: skip
    ancestors = set()
    if head is not None:
        by = {n.id: n for n in root_nodes}
        st = [head.id]
        while st:
            i = st.pop()
            if i in ancestors:
                continue
            ancestors.add(i)
            st.extend(r.node for r in by[i].inputs if r.node in by)
    endpoint = lambda n: n.op in ("lookup", "projection") and (n.attrs.get("shape") or [None])[0] == vocab  # noqa: E731
    pre = [n for n in root_nodes[:pos] if not endpoint(n) and n.attrs.get("stack") is None or vision_stack(n, tracer)]
    post = [n for n in root_nodes[pos + 1 :] if n.id in ancestors and not endpoint(n)]
    g = dict(layers=layers, sections=sections, branches=[{} for _ in range(slots)])
    if pre:
        feeds = {r.node for r in layer_node.inputs} | {r.node for t in stack.templates.values() for n in t["nodes"]
                                                       for r in n.inputs}  # fmt: skip
        g["sections"]["input"] = lo.section(lib, "input", "Input", "input" if "input" in graph.KINDS else "embedding",
                                            pre, None, claims, cite, set(), {},
                                            outputs={n.id for n in pre if n.id in feeds})  # fmt: skip
        g["input"] = "input"
    if post:
        g["sections"]["output"] = lo.section(lib, "output", "Output", "output", post, None, claims, cite,
                                             set(getattr(stack, "streams", [])), {layer_node.id: "Layers"},
                                             outputs={r.node for r in head.inputs} if head else None)  # fmt: skip
        g["output"] = "output"

    # ---- architecture facts, parameters and cache
    kinds = [layers[i][0] for i in range(n_layers)]
    stored = ir.params(inst)
    p = dict(
        model_type=facts.get("model_type", raw.get("model_type")),
        num_layers=n_layers,
        schedule=[dict(pattern=kinds, repeat=1)],
        layer_type_counts=dict(Counter(kinds)),
        context_length=facts.get("context_length"),
        hidden_size=hidden,
        vocab_size=vocab,
        params_total=stored,
        params_stored=stored,
        num_attention_heads=facts.get("num_attention_heads"),
        num_kv_heads=facts.get("num_kv_heads", facts.get("num_attention_heads")),
        head_dim=facts.get("head_dim"),
        activation=facts.get("activation"),
        tied_embeddings=bool(facts.get("tied_embeddings")),
        attention_type=attention_label(facts, kinds),
        **structure_flags(g, facts, layers),
    )
    # Every other fact the extractor read from this checkpoint's configuration; values derived from code win.
    attested = {k: v for k, v in facts.items() if not k.startswith("_") and v is not None
                and k not in ("layer_types", "layer_type_counts", "architecture_class", "dense_layers")}  # fmt: skip
    p = {**attested, **p}
    if facts.get("moe_num_experts"):
        p["moe_shared_experts"] = facts.get("moe_shared_experts", shared_experts(stack, facts))
        p["dense_layers"] = sum(1 for row in layers if any(k.startswith("dense") for k in row))
        p["params_active"] = active_params(stack, facts, inst)
        # The output head: projections onto the vocabulary (embedding lookups are already outside the active count).
        heads = sum(math.prod(shape) for shape in {
            n.attrs.get("module", n.id): tuple(n.attrs["shape"]) for n in tracer.nodes
            if n.op == "projection" and list(n.attrs.get("shape") or []) == [vocab, hidden]}.values())  # fmt: skip
        if heads:
            p["params_active_non_embedding"] = p["params_active"] - heads
    p = {k: v for k, v in p.items() if v is not None}
    cache = cache_model(stack, tracer, draft, claims, layer_kind)
    counts = header_counts(tensors) if tensors else None
    mid, rev = packet["checkpoint"].split("@")
    url = f"https://huggingface.co/{mid}"
    params = dict(total=stored)
    if p.get("params_active"):
        params["active"] = p["params_active"]
    if p.get("params_active_non_embedding"):
        params["active_non_embedding"] = p["params_active_non_embedding"]
    spec = ["vocabulary", "embedding"]
    unbuilt = counts - stored if counts else 0
    mtp = None
    if packet.get("mtp_sources"):
        import arch_mtp

        if facts.get("num_mtp_layers") != 1 or unbuilt <= 0:
            raise ValueError("unsupported draft layer count")
        mtp = arch_mtp.build(packet, read, model_config, tensors, g, unbuilt, header_counts)
    if facts.get("num_mtp_layers") and unbuilt > 0:
        # Checkpoint tensors the inference code does not construct: the declared multi-token-prediction layers.
        params["mtp"] = p["params_mtp"] = unbuilt
        p["params_stored"] = counts
        spec += ["mtp-params", "stored-params"]
    reader = dict(
        title=mid.split("/")[1],
        publisher=packet.get("publisher", mid.split("/")[0]),
        profile=profile(facts, sections, layers, draft, p, cache["reader"], params),
        context=p["context_length"],
        context_detail=dict(configured=p["context_length"]),
        params=params,
        cache=cache["reader"],
        source_commit=rev,
        source_url=f"{url}/tree/{rev}",
        card=f"{url}/blob/{rev}/README.md",
        config=f"{url}/blob/{rev}/config.json",
        bench=[],
        spec=spec,
        spec_note="Generated from pinned code, configuration and a research draft. " + cache["note"],
    )
    if mtp:
        reader["profile"]["intro"] = reader["profile"]["intro"].replace(
            "is stored but not constructed by the pinned code.",
            "supports optional speculative decoding. Its separate draft cache is excluded from the main memory estimate.",
        )
    import arch_semantics

    arch_semantics.annotate(g, sources, model_config, inst)
    card = " ".join(documents).lower()
    profile_data = reader["profile"]
    profile_data["use"] = (
        "Generate text from text, images or video."
        if "vision_config" in model_config
        else "Generate text from a prompt."
    )
    if "non-thinking" in card:
        profile_data["reason"] = "The model card describes both thinking and non-thinking modes."
    if "tool calling" in card or "function calling" in card:
        profile_data["tools"] = "The model card describes calling external tools. The host application executes them."
    if "built-in tools" in card:
        profile_data["tools"] = (
            "The publisher documents built-in tools for its hosted service. Local tool availability depends on the runtime."
        )
    entry = dict(
        id=mid,
        revision=rev,
        reader=reader,
        diagram=dict(extra=True, dense=p.get("dense_layers", 0), tags={}),
        architecture=p,
        qualification=True,
        graph=dict(
            hybrid=g, inputs={e["path"]: e["sha256"] for e in packet["sources"] + packet.get("mtp_sources", [])}
        ),
    )
    provenance = dict(
        mtp=mtp,
        packet=str(packet_path),
        root=root,
        cache_runtime=cache_runtime(src, root, urls, titles, cache),
        params_from_constructors=stored,
        params_from_headers=counts,
        stack=dict(variants=len(stack.templates), layers=n_layers),
        cache=cache,
        draft=hashlib.sha256(json.dumps(draft, sort_keys=True).encode()).hexdigest() if draft else None,
        kinds={k: labels.get(k, k) for k in set(kinds)},
    )
    # Layer kinds the approved vocabulary has never drawn get their section title as display label; existing kinds
    # keep the approved label (the catalog refuses relabelling).
    known = yaml.safe_load(CATALOG.read_text())["shared"].get("kinds") or {}
    new_kinds = {k: sections[k]["label"] for row in layers for k in row if k not in known and k in sections}
    doc = dict(version=2, models=[entry], **({"kinds": new_kinds} if new_kinds else {}))
    write_candidate(doc, out_path)
    provenance_path(out_path).write_text(json.dumps(provenance, indent=1, default=str) + "\n")
    return dict(doc, generated=provenance)


def write_candidate(doc, out_path):
    """Unknown operations are data-only review proposals, never new rendering instructions."""
    (model,) = doc["models"]
    if model.get("qualification") is not True:
        raise ValueError("missing qualification marker")
    lib = graph.load_library()
    proposals = []
    for section in model["graph"]["hybrid"]["sections"].values():
        for node in section["nodes"]:
            example = node.get("example") or {}
            handler = example.get("id")
            checks = {"operation": (node.get("op"), lo.DRAWING_OPS), "icon": (node.get("ic"), lib["icons"])}
            if handler == "op_step":
                checks["example operation"] = (example["args"].get("op"), lo.EXAMPLE_OPS)
            else:
                checks["example"] = (handler, lib["examples"])
            for field, (value, allowed) in checks.items():
                if not isinstance(value, str) or value not in allowed:
                    proposals.append(dict(field=field, value=value, node=node["id"], citation=node.get("cite")))
    if proposals:
        record = dict(status="review_required", checkpoint=model["id"] + "@" + model["revision"], proposals=proposals)
        raw = json.dumps(record, sort_keys=True, indent=2).encode()
        path = Path(out_path).parent / "proposals"
        path.mkdir(exist_ok=True)
        (path / (guard.sha(raw) + ".json")).write_bytes(raw)
        raise ValueError("unregistered drawing operation; see isolated proposals")
    Path(out_path).write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=120))


def lineage_path(out_path):
    return Path(out_path).with_suffix(".lineage.json")


def lineage_record(out_path, manifest_path, manifest):
    """The complete lineage of one output, computed only from the verified manifest and the output bytes.
    ``trust`` is ``registered`` when the ledger is in config/trusted_ledgers.yaml, else ``local`` research."""
    import packet_builder

    return dict(
        generator="arch_generate", checkpoint=manifest["checkpoint"], builder=manifest["builder"],
        output_sha256=hashlib.sha256(Path(out_path).read_bytes()).hexdigest(),
        packet_sha256=manifest["packet_sha256"], ledger=manifest["ledger"], ledger_sha256=manifest["ledger_sha256"],
        manifest_sha256=hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
        evidence=manifest["files"], untrusted=manifest["untrusted"],
        trust=packet_builder.trust_level(manifest),
    )  # fmt: skip


def write_lineage(out_path, packet_path, manifest_path, manifest):
    """Bind an output to the exact packet, manifest, ledger and evidence it was generated from."""
    record = lineage_record(out_path, manifest_path, manifest)
    lineage_path(out_path).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")


def verify_lineage(out_path, packet_path, manifest_path=None, *, require_trusted=False):
    """Refuse a generated file unless its lineage record is exactly the one the verified packet, manifest, ledger and
    output imply: every field, no extra or missing field."""
    import packet_builder

    manifest_path = Path(manifest_path) if manifest_path else Path(packet_path).with_name("manifest.json")
    _, manifest = packet_builder.verify(packet_path, manifest_path, require_trusted=require_trusted)
    path = lineage_path(out_path)
    if not path.is_file():
        raise ValueError(f"{out_path}: no lineage record")
    record = json.loads(path.read_text())
    expected = lineage_record(out_path, manifest_path, manifest)
    wrong = sorted(k for k in set(expected) | set(record) if record.get(k, object()) != expected.get(k))
    if wrong:
        raise ValueError(f"{out_path}: lineage does not match ({', '.join(wrong)})")
    return record


def provenance_path(out_path):
    """Where the derivation record sits beside a generated catalog file (catalog files hold only catalog keys)."""
    return Path(out_path).with_suffix(".provenance.json")


def lo_refs(value):
    if isinstance(value, ir.Ref):
        return [value]
    if isinstance(value, (list, tuple)):
        return [r for v in value for r in lo_refs(v)]
    return []


def tpl_streams(stack):
    return next(iter(stack.templates.values()))["inputs"]


def vision_stack(n, tracer):
    return n.attrs.get("stack") is not None


def routed_nodes(nodes):
    return any(n.op == "topk" for n in nodes)


def main_param(src, rep):
    fn, _ = src.method(rep.cls, "forward")
    return fn.args.args[1].arg if fn and len(fn.args.args) > 1 else "hidden_states"


def common_prefix(names):
    names = [n for n in names if n]
    if not names:
        return ""
    words = [re.findall(r"[A-Z][a-z0-9]*|[0-9]+", n) for n in names]
    out = []
    for parts in zip(*words):
        if len(set(parts)) == 1:
            out.append(parts[0])
        else:
            break
    return "".join(out)


def registered(sec, kind, facts):
    """Tag a section with the diagram mechanism the shared registry names for its layer kind, when it names exactly
    one, and state grouped linear-attention heads (fewer key heads than value heads) from the configuration."""
    entry = (yaml.safe_load(REGISTRY.read_text())["layer_kinds"].get(kind) or {}).get("diagram") or []
    if len(entry) == 1 and ":" in entry[0]:
        sec["mechanism"] = entry[0].split(":", 1)[1]
    kh, vh = facts.get("linear_num_key_heads"), facts.get("linear_num_value_heads")
    if kh and vh and kh != vh and kind == "linear_attention":
        sec["head_groups"] = [kh, vh]
        sec["overview"] = (f"{kh} query and key heads; each is shared by {vh // kh} of the {vh} value heads, "
                           "so every value head has its own recurrent state.")  # fmt: skip


def human_title(cls, prefix, extra_cls=None):
    mixed = sorted((v for v in lo.ACRONYMS.values() if not v.isupper()), key=len, reverse=True)
    token = "|".join([*map(re.escape, mixed), r"[A-Z]+(?![a-z])[0-9]*|[A-Z][a-z0-9]*|[0-9]+"])

    def strip(c):
        words = re.findall(token, c)
        pref = re.findall(token, prefix)
        i = 0
        while i < len(pref) and i < len(words) - 1 and words[i] == pref[i]:
            i += 1
        for w in ("Text", "Model"):
            if i < len(words) - 1 and words[i] == w:
                i += 1
        text = " ".join(lo.ACRONYMS.get(w.lower(), w) for w in words[i:]) or c
        return re.sub(r"\bTop K\b", "Top-k", text)

    t = strip(cls)
    return f"{strip(extra_cls)} + {t}" if extra_cls else t


def attention_label(facts, kinds):
    reg = [k for k in facts.get("layer_types", []) if "attention" in k or "mla" in k]
    plain = {"full_attention", "sliding_attention"}
    special = [k for k in dict.fromkeys(reg) if k not in plain]
    if special:
        return " / ".join(lo.documented(lo.human(k)) or lo.human(k) for k in special)
    return facts.get("attention_type", "attention")


def active_params(stack, facts, inst):
    """Parameters a token passes through: stored parameters minus lookup tables, the unselected share of routed
    expert banks and encoders outside the decoder (modules that hold a layer stack of their own)."""
    inactive = 0
    e, k = facts.get("moe_num_experts"), facts.get("moe_active_experts")
    for key, rep in stack.instances.items():
        count = stack.variants.count(key)
        for v in walk(rep):
            if isinstance(v, ir.Leaf) and v.kind == "param" and len(v.shape) == 3 and v.shape[0] == e:
                inactive += count * math.prod(v.shape) * (e - k) // e
            if isinstance(v, list) and len(v) == e and all(isinstance(w, ir.Instance) for w in v):
                inactive += count * sum(ir.params(w) for w in v) * (e - k) // e
    total = ir.params(inst)
    rep = next(iter(stack.instances.values()))
    layers_path = rep.path.rsplit(".", 1)[0]
    encoders = [v for v in walk(inst) if isinstance(v, ir.Instance) and v.path and not layers_path.startswith(v.path)
                and not v.path.startswith(layers_path)
                and any(isinstance(w, list) and len(w) > 1 and all(isinstance(x, ir.Instance) for x in w)
                        for w in v.attrs.values())]  # fmt: skip
    encoders = [e for e in encoders if not any(o is not e and e.path.startswith(o.path + ".") for o in encoders)]
    inside = lambda v: any(v.path.startswith(e.path + ".") or v.path == e.path for e in encoders)  # noqa: E731
    tables = 0
    for v in walk(inst):
        leaf = v.leaf if isinstance(v, ir.Instance) and v.leaf else v
        owner = v if isinstance(v, ir.Instance) else None
        if isinstance(leaf, ir.Leaf) and leaf.kind == "lookup" and all(isinstance(d, int) for d in leaf.shape):
            if owner is None or not inside(owner):
                tables += math.prod(leaf.shape)
    for e in encoders:  # lookups that live directly on an encoder were counted with it
        tables -= sum(math.prod(v.shape) for k, v in e.attrs.items() if isinstance(v, ir.Leaf) and v.kind == "lookup")
    return total - tables - inactive - sum(ir.params(e) for e in encoders)


def structure_flags(g, facts, layers):
    """Flags read from the lowered layer sections rather than assumed."""
    secs = [g["sections"][k] for k in {k for row in layers for k in row}]
    head = facts.get("head_dim")
    width = lambda nd: (nd["source"]["attrs"].get("shape") or [None])[0]  # noqa: E731
    is_norm = lambda nd: "norm" in nd["source"]["op"]  # noqa: E731
    qk = any(sum(1 for nd in sec["nodes"] if is_norm(nd) and head and width(nd) == head) >= 2 for sec in secs)
    sandwich = any(is_norm(nd) and nd.get("out") == "Residual branch" for sec in secs for nd in sec["nodes"])
    gated = False
    for sec in secs:
        by = {nd["n"]: nd for nd in sec["nodes"]}

        def from_projection(name, seen=()):
            nd = by.get(name)
            if nd is None or name in seen:
                return None
            if nd["source"]["op"] == "projection":
                return name
            ups = [e["n"] for e in nd.get("from", []) if e["n"] in by]
            return from_projection(ups[0], (*seen, name)) if len(ups) == 1 else None

        for nd in sec["nodes"]:
            if nd["source"]["op"] == "multiply":
                roots = {from_projection(e["n"]) for e in nd.get("from", []) if e["n"] in by}
                gated |= len(roots - {None}) >= 2
    return dict(ffn_gated=gated, qk_norm=qk, sandwich_norm=sandwich)


def shared_experts(stack, facts):
    """Always-on expert modules beside the routed bank: weighted sub-modules of the block that holds the bank,
    other than the bank and the router."""
    e = facts.get("moe_num_experts")

    def leaves(w):
        return [x for x in [w.leaf, *w.attrs.values()] if isinstance(x, ir.Leaf) and x.shape]

    def bank(w):  # a list of experts, or fused weights with a leading expert axis
        return (isinstance(w, list) and len(w) == e) or (
            isinstance(w, ir.Instance) and any(len(x.shape) == 3 and x.shape[0] == e for x in leaves(w))
        )

    def router(w):
        return isinstance(w, ir.Instance) and any(len(x.shape) == 2 and x.shape[0] == e for x in leaves(w))

    for rep in stack.instances.values():
        for v in [rep, *walk(rep)]:
            if isinstance(v, ir.Instance) and any(bank(w) for w in v.attrs.values()):
                return sum(1 for w in v.attrs.values() if isinstance(w, ir.Instance) and not bank(w) and not router(w)
                           and sum(isinstance(x, ir.Leaf) for x in walk(w)) >= 2)  # fmt: skip
    return None


def stack_owner(inst, stack):
    rep = next(iter(stack.instances.values()))
    owner = rep.path.rsplit(".", 2)[0] if rep.path.count(".") >= 2 else ""
    return next((v for v in walk(inst) if isinstance(v, ir.Instance) and v.path == owner), inst)


def contains(inst, stack):
    rep = next(iter(stack.instances.values()))
    return rep.path.startswith(inst.path + ".") or not inst.path


def named_instances(inst, depth=0):
    """(attribute, sub-module) pairs below an instance."""
    if depth > 12:
        return
    for k, v in inst.attrs.items():
        for w in v if isinstance(v, list) else [v]:
            if isinstance(w, ir.Instance):
                yield k, w
                yield from named_instances(w, depth + 1)


def walk(inst, depth=0):
    if depth > 12:
        return
    for v in inst.attrs.values():
        yield v
        if isinstance(v, ir.Instance):
            yield from walk(v, depth + 1)
        elif isinstance(v, list):
            for w in v:
                if isinstance(w, ir.Instance):
                    yield w
                    yield from walk(w, depth + 1)


def cache_runtime(src, root, urls, titles, cache):
    """Which implementation the cache figures describe (9E): the pinned source that builds the root module and its
    cache state. Other runtimes (for example serving engines with different cache layouts) are not derived here and
    are reported as unknown rather than described."""
    path = src.where.get(root)
    rows = (cache or {}).get("rows") if isinstance(cache, dict) else None
    sources = sorted({r.get("source") for r in rows or [] if isinstance(r, dict) and r.get("source")})
    return dict(implementation=titles.get(path, Path(path).name) if path else None, url=urls.get(path),
                basis=sources or ["not recorded"], other_runtimes="unknown: not derived from pinned evidence")  # fmt: skip


def cache_model(stack, tracer, draft, claims, layer_kind):
    """Per-token growth and fixed state from registered buffers, else from the draft's declared states."""
    grow, fixed, rows = 0, 0, []
    for key, rep in stack.instances.items():
        count = stack.variants.count(key)
        for path, leaf in buffers(rep):
            dims = list(leaf.shape)
            if len(dims) >= 2 and all(isinstance(d, int) for d in dims):
                per = math.prod(dims[2:]) * bytes_of(leaf.attrs.get("dtype"))
                grow += count * per
                rows.append(dict(state=path, layers=count, per_token_bytes=per, source="buffer"))
    note = "Cache from registered buffers."
    if not rows and draft:
        lines = {}
        for key, tpl in stack.templates.items():
            for n in tpl["nodes"]:
                if n.op == "cache":
                    lines.setdefault((n.file, n.lines[0]), set()).add(key)
                span = n.attrs.get("callee_span")
                if span:  # a write inside a helper the layer calls
                    for ln in range(span[0], span[1] + 1):
                        lines.setdefault((n.file, ln), set()).add(key)
        for s in draft.get("state", []):
            ln = s["source_line"]
            keys = set().union(*[v for (f, l0), v in lines.items() if l0 == ln]) if any(
                l0 == ln for (_, l0) in lines) else set()  # fmt: skip
            count = sum(stack.variants.count(k) for k in keys)
            if not count:
                continue
            parts = [p.strip() for p in s["shape"].strip("()[]").split(",")]
            ints = [int(p) for p in parts if p.isdigit()]
            seq = [p for p in parts[1:] if not p.isdigit()]
            group = next((n.attrs.get("group") for k in keys for n in stack.templates[k]["nodes"]
                          if n.op == "cache" and n.lines[0] == ln and n.attrs.get("group")), None)  # fmt: skip
            dtype = s["dtype"].lower().removeprefix("torch.")
            if dtype not in BYTES or not ints or min(ints) < 1 or len(seq) > 1:
                raise ValueError("unresolved cache shape or dtype")
            per = math.prod(ints) * BYTES[dtype]
            if seq:
                rate = per / (group or 1) if any(re.search(r"group", p, re.I) for p in seq) else per
                grow += count * rate
            else:
                fixed += count * per
            rows.append(dict(state=s["name"], layers=count, bytes=per, sequence_axis=bool(seq), source="draft"))
        note = "Cache from the draft's declared states, checked against traced cache writes."
    return dict(reader=dict(grow=round(grow), fixed=fixed, window=0, window_full=0), rows=rows, note=note)


def buffers(inst, depth=0):
    if depth > 8:
        return
    for k, v in inst.attrs.items():
        if isinstance(v, ir.Leaf) and v.kind == "buffer":
            yield f"{inst.path}.{k}", v
        elif isinstance(v, ir.Instance):
            yield from buffers(v, depth + 1)


def header_counts(tensors):
    total = 0
    for name, row in tensors.items():
        dtype, shape = (row[0], row[1]) if isinstance(row, list) else (row["dtype"], row["shape"])
        if str(dtype).startswith(("BF", "F", "f", "bf")) and "scale" not in name:
            total += math.prod(shape)
    return total


def plural(n, word):
    return f"{n:,} {word}" + ("" if n == 1 else "s")


def profile(facts, sections, layers, draft, p, cache, params):
    """Overview text assembled only from derived structure and figures."""
    kinds = Counter(r[0] for r in layers)
    parts = [f"{plural(n, 'layer')} of {sections[k]['label']}" for k, n in kinds.items()]
    intro = [f"{facts['num_layers']} decoder layers: " + ", ".join(parts) + "."]
    if p.get("moe_num_experts"):
        dense, routed = p.get("dense_layers", 0), facts["num_layers"] - p.get("dense_layers", 0)
        shared = p.get("moe_shared_experts")
        route = (f"route each token to {p['moe_active_experts']} of {p['moe_num_experts']} experts"
                 + (f" plus {shared} shared" if shared else ""))  # fmt: skip
        intro.append((f"The first {plural(dense, 'layer')} use a dense feed-forward block; the other {routed} " + route
                      if dense else "Every layer's feed-forward block " + route.replace("route ", "routes ", 1)) + ".")  # fmt: skip
    if facts.get("vision_hidden_size"):
        intro.append("A vision encoder places image and video embeddings into the decoder input.")
    if params.get("mtp"):
        intro.append(
            f"{plural(facts['num_mtp_layers'], 'extra layer')} for multi-token prediction "
            f"({params['mtp']:,} parameters) is stored but not constructed by the pinned code."
        )
    use = f"Each token adds {cache['grow']:,} bytes of cache across the decoder"
    use += f", plus {cache['fixed']:,} bytes of fixed state per sequence." if cache.get("fixed") else "."
    unknowns = (draft or {}).get("unknowns", [])
    return dict(
        intro=" ".join(intro),
        use=use,
        risk="Generated research preview: structure and figures come from pinned code, configuration and tensor "
        "headers; descriptions come from an unreviewed research draft."
        + (f" {plural(len(unknowns), 'question')} remain open in the draft." if unknowns else "")
        + " Capabilities and evaluation results have not been reviewed.",
        input="Text, images and video" if facts.get("vision_hidden_size") else "Text",
        reason="",
        tools="",
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], analysis="--analysis" in sys.argv[3:])
