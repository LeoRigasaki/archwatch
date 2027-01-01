"""Build the offline Reader from a versioned catalog. No service credentials needed."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from catalog import CATALOG, load_catalog
from integrated.render import javascript, palette
from validation import validate_linear_attention, validate_vision_adapter

ROOT = Path(__file__).resolve().parent
KINDS = {
    "full_attention",
    "sliding_attention",
    "short_conv",
    "linear_attention",
    "mamba2",
    "mlp",
    "gated_dsa_mla",
    "full_attention_mla",
    "kda_linear",
}
MODULES = "gemma draw core examples canvas inline app muse components bridge".split()
# Content-driven modules, placed before the API bridge so their wrappers are the functions the bridge exposes:
# diagram/graph.js renders models described by a compiled graph (graph spec v1); src/runtimes.js adds the runtime
# cache choice to the memory calculator. A catalog without such models renders byte-identically.


def check_stack(p, kinds):
    layers = p["layer_types"]
    if not layers or len(layers) != p["num_layers"] or dict(Counter(layers)) != p["layer_type_counts"]:
        raise ValueError("Layer count or order inventory mismatch")
    if not set(layers) <= kinds:
        raise ValueError(f"Unsupported mechanisms {set(layers) - kinds}")
    if "sliding_attention" in layers and not p.get("sliding_window"):
        raise ValueError("Window size missing")


def validate(data, diagram):
    records = {m["id"]: m for m in diagram["models"]}
    if data.get("counting_convention") != COUNTING_CONVENTION:
        raise ValueError(f"The Reader implements counting convention {COUNTING_CONVENTION}")
    ids = [m["id"] for m in data["models"]]
    if "startModel" in data and data["startModel"] not in ids:
        raise ValueError(f"Unknown start model {data['startModel']}")
    if len(set(ids)) != len(ids) or len(records) != len(diagram["models"]) or set(ids) != set(records):
        raise ValueError("Catalog ID mismatch or duplicate")
    for model in data["models"]:
        rec = records[model["id"]]
        p = rec["p"]
        check_stack(p, KINDS | set(data.get("kinds") or {}))  # kinds a version-2 spec added (catalog.load_catalog)
        if not re.fullmatch("[0-9a-f]{40}", model["source_commit"]):
            raise ValueError("Unpinned profile")
        if model["context"] != p["context_length"]:
            raise ValueError("Context length mismatch")
        if not re.fullmatch("[0-9a-f]{40}", rec["sha"]) or rec["sha"] != model["diagram_commit"]:
            raise ValueError("Unpinned diagram")
        if model["layers"] != p["layer_types"] or model["params"]["total"] != p["params_total"]:
            raise ValueError("Reader and diagram disagree")
        if "vision" in rec:
            check_stack(rec["vision"]["p"], {"window_attention", "full_attention"})
        if set(rec["tags"]) - set(diagram["tags"]):
            raise ValueError("Missing component explanation")
        for key in model["pub"].keys() & p.keys():
            # A Reader attention label can describe a hybrid, while p names the kernel.
            if key != "attention_type" and p[key] != model["pub"][key]:
                raise ValueError(f"Profile field mismatch: {key}")
        validate_config_link(model, p)
        validate_spec(model, rec)
        validate_linear_attention(p, model["cache"])
        if "vision" in rec:
            validate_vision_adapter(p, rec["vision"]["p"])
        if p.get("model_type") == "muse_glimmer":
            validate_muse(rec, model)


# Derived specification rows (src/architecture.js SPEC). Each key lists the verified fields it reads; the build
# refuses a catalog that asks for a row whose inputs are missing or inconsistent.
SPEC_FIELDS = {
    "local-global": ("layer_type_counts",),
    "per-head": ("head_dim",),
    "attention-gate": ("attention_output_gate", "num_attention_heads", "head_dim"),
    "ffn": ("ffn_intermediate",),
    "vision-encoder": (),
    "vision-schedule": (),
    "vision-adapter": (),
    "vocabulary": ("vocab_size", "tied_embeddings"),
    "embedding": ("vocab_size", "tied_embeddings"),
    "cache": (),
    "text-params": ("params_vision", "params_mtp"),
    "vision-params": ("params_vision",),
    "mtp-params": ("params_mtp",),
    "stored-params": ("params_stored", "params_mtp"),
}
COUNTING_CONVENTION = 2  # config/counting-conventions.yaml version the Reader implements
# Fields a specialized renderer reads, by model_type (diagram/gemma.js gemma12()).
RENDERER_FIELDS = {
    "qwen3_5": (
        "num_attention_heads", "num_kv_heads", "head_dim", "hidden_size", "vocab_size", "rope",
        "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim",
        "linear_attn_conv_kernel",
    ),
    "gemma4_unified": (
        "num_attention_heads", "num_kv_heads", "head_dim", "num_global_kv_heads", "global_head_dim",
        "hidden_size", "ffn_intermediate", "sliding_window", "context_length", "rms_norm_eps", "rope",
    ),
}  # fmt: skip


def positive_int(v):
    return type(v) is int and v > 0


CONFIG_FILES = {"config.json", "params.json"}


def validate_config_link(model, p):
    """The configuration link names the file the checkpoint ships, at the profile's own pinned revision."""
    mid, name = model["id"], p.get("config_file")
    if name not in CONFIG_FILES:
        raise ValueError(f"{mid}: config_file must be one of {sorted(CONFIG_FILES)}")
    expected = f"https://huggingface.co/{mid}/blob/{model['source_commit']}/{name}"
    if model.get("config") != expected:
        raise ValueError(f"{mid}: config link must be {expected}")


def validate_counts(model, p):
    """Counting convention 2: the main total excludes MTP; MTP and the stored checkpoint are reported apart, once."""
    mid, params = model["id"], model["params"]
    if params["total"] != p["params_total"]:
        raise ValueError(f"{mid}: params.total and params_total disagree")
    mtp = params.get("mtp")
    if mtp is not None and (not positive_int(mtp) or p.get("params_mtp") != mtp):
        raise ValueError(f"{mid}: params.mtp must be positive and equal params_mtp")
    if p.get("params_mtp") is not None and mtp is None:
        raise ValueError(f"{mid}: params_mtp is declared but params.mtp is not; MTP must be reported apart")
    stored = p.get("params_stored")
    if stored is not None and stored != params["total"] + (mtp or 0):
        raise ValueError(f"{mid}: params_stored must equal the main total plus MTP (each module counted once)")
    if mtp and stored is None:
        raise ValueError(f"{mid}: a model with MTP needs params_stored, the complete checkpoint count")


def validate_spec(model, rec):
    """Every derived row must be computable from this model's own verified fields."""
    p, mid, spec = rec["p"], model["id"], model.get("spec", [])
    if not isinstance(spec, list) or len(set(spec)) != len(spec) or set(spec) - SPEC_FIELDS.keys():
        raise ValueError(f"{mid}: unknown or repeated spec rows {spec}")
    for key in spec:
        missing = [f for f in SPEC_FIELDS[key] if f not in p]
        if missing:
            raise ValueError(f"{mid}: spec row {key} needs {missing}")
    if "local-global" in spec and not {"sliding_attention", "full_attention"} <= p["layer_type_counts"].keys():
        raise ValueError(f"{mid}: local-global needs sliding and full attention layers")
    if "attention-gate" in spec:
        gates = [
            m["tensors"].get("self_attn.gate_proj.weight") for m in p.get("block_shapes", {}).get("mixers", {}).values()
        ]
        width = p["num_attention_heads"] * p["head_dim"]
        if p["attention_output_gate"] is not True or not gates or any(g is None or g[0] != width for g in gates):
            raise ValueError(f"{mid}: attention gate width is not confirmed by the gate projection shapes")
    if {"vocabulary", "embedding"} & set(spec) and type(p["tied_embeddings"]) is not bool:
        raise ValueError(f"{mid}: tied_embeddings must be true or false")
    if {"vision-encoder", "vision-schedule", "vision-adapter"} & set(spec):
        if "vision" not in rec:
            raise ValueError(f"{mid}: vision rows need a vision architecture")
        v = rec["vision"]["p"]
        if "vision-schedule" in spec and set(v["layer_type_counts"]) != {"window_attention", "full_attention"}:
            raise ValueError(f"{mid}: vision schedule needs window and full attention layers")
        if "vision-adapter" in spec and not v.get("block_shapes", {}).get("adapter"):
            raise ValueError(f"{mid}: vision-adapter row needs block_shapes.adapter tensors")
    if "cache" in spec:
        c = model["cache"]
        if not positive_int(c.get("window")) or c["window_full"] % c["window"]:
            raise ValueError(f"{mid}: cache row needs a sliding window whose full size divides evenly")
    if "text-params" in spec and not 0 < p["params_vision"] < p["params_total"]:
        raise ValueError(f"{mid}: vision parameters must be positive and below the main model total")
    validate_counts(model, p)
    note = model.get("spec_note")
    if note is not None:
        used = set(re.findall(r"{(\w+)}", note)) if isinstance(note, str) else {None}
        if used - {"params_total", "weight_files", "card_params"} or note.count("{") != note.count("}"):
            raise ValueError(f"{mid}: spec_note supports only {{params_total}}, {{weight_files}}, {{card_params}}")
        if "weight_files" in used and not positive_int(model.get("weight_files")):
            raise ValueError(f"{mid}: weight_files must be a positive integer")
        if "card_params" in used and not (
            positive_int(model.get("card_params")) and abs(model["card_params"] / model["params"]["total"] - 1) < 0.02
        ):
            raise ValueError(f"{mid}: card_params must be within 2% of the counted total")
    # A specialized renderer reads these fields; a model described by a compiled graph is drawn by graph.js instead.
    for field in () if "graph" in rec else RENDERER_FIELDS.get(p.get("model_type"), ()):
        if field not in p:
            raise ValueError(f"{mid}: the {p['model_type']} renderer needs {field}")
    if "linear_attention" in p["layer_types"] and p.get("linear_num_key_heads") != p.get("linear_num_value_heads"):
        keys, values = p.get("linear_num_key_heads"), p.get("linear_num_value_heads")
        g = rec.get("graph", {})
        if not keys or not values or values % keys or len(g.get("layers", [])) != len(p["layer_types"]):
            raise ValueError(f"{mid}: linear attention text assumes equal key and value heads and widths")
        for i, kind in enumerate(p["layer_types"]):
            if kind == "linear_attention":
                section = g["sections"][g["layers"][i][0]]
                if section.get("mechanism") != "delta_recurrence" or section.get("head_groups") != [keys, values]:
                    raise ValueError(f"{mid}: missing grouped Q/K explanation")
    if "linear_attention" in p["layer_types"] and (p.get("linear_key_head_dim") != p.get("linear_value_head_dim")):
        # core.js describes Q, K and V as one set of heads; unequal key/value shapes need their own wording
        raise ValueError(f"{mid}: linear attention text assumes equal key and value heads and widths")


def validate_muse(rec, model):
    p = rec["p"]
    vision = rec["vision"]["p"]
    if p["layer_types"] != (["sliding_attention"] * 3 + ["full_attention"]) * 13:
        raise ValueError("Muse schedule mismatch")
    if vision["layer_types"] != (["window_attention"] * 3 + ["full_attention"]) * 12 + [
        "window_attention",
        "full_attention",
    ]:
        raise ValueError("Vision schedule mismatch")
    # These invariants also protect the original annotated examples in muse.js.
    constraints = dict(
        hidden_size=6656,
        num_attention_heads=32,
        num_kv_heads=2,
        head_dim=128,
        activation="silu",
        ffn_gated=True,
        ffn_intermediate=19968,
        vocab_size=202048,
        context_length=1048576,
        qk_norm=True,
        attention_output_gate=True,
        sandwich_norm=True,
        sliding_window=2048,
        softcap=20,
        output_multiplier=0.19611613513818404,
        tied_embeddings=False,
    )
    if any(p.get(k) != v for k, v in constraints.items()) or vision["hidden_size"] != 1536:
        raise ValueError("Muse example and record disagree")
    if model["context"] != p["context_length"] or model["cache"] != dict(
        fixed=0, grow=13 * 1024, window=2048, window_full=39 * 2048 * 1024
    ):
        raise ValueError("Muse cache or context mismatch")
    w = p["hidden_size"]
    mixers = p["block_shapes"]["mixers"]
    if set(mixers) != set(p["layer_types"]):
        raise ValueError("Missing attention shapes")
    for mixer in mixers.values():
        for axis, heads in [
            ("q", "num_attention_heads"),
            ("gate", "num_attention_heads"),
            ("k", "num_kv_heads"),
            ("v", "num_kv_heads"),
            ("o", "num_attention_heads"),
        ]:
            dims = [p[heads] * p["head_dim"], w]
            if mixer["tensors"][f"self_attn.{axis}_proj.weight"] != (dims[::-1] if axis == "o" else dims):
                raise ValueError("Projection mismatch")
    ffn = p["block_shapes"]["ffns"][0]["tensors"]
    for axis in ["gate", "up", "down"]:
        dims = [p["ffn_intermediate"], w]
        if ffn[f"mlp.{axis}_proj.weight"] != (dims[::-1] if axis == "down" else dims):
            raise ValueError("FFN mismatch")


def js(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


GLYPH_SLOTS = {"core": ("kind", "palette"), "app": ("icon",), "graph": ("graph-icon",)}


def diagram_source(name, directory=ROOT / "diagram"):
    """Expand only declared whole-line slots, preserving the reviewed script order."""
    lines = (directory / f"{name}.js").read_text().splitlines(keepends=True)
    for part in GLYPH_SLOTS.get(name, ()):
        filename = f"glyph-{part}.js"
        slot = f"// @include {filename}\n"
        if lines.count(slot) != 1:
            raise ValueError(f"{name}.js needs exactly one {filename} slot")
        lines[lines.index(slot)] = (directory / filename).read_text()
    if name == "graph":
        for extension in ("operations", "stack"):
            lines.extend(["\n", (directory / f"{extension}.js").read_text()])
    source = "".join(lines)
    if "// @include " in source:
        raise ValueError(f"Undeclared include in {name}.js")
    return source


def slot(template, name, value):
    marker = f"/*@{name}*/"
    if template.count(marker) != 1:
        raise ValueError(f"Expected one {name} slot")
    return template.replace(marker, value)


def reader_library(data, diagram):
    by_id = {d["id"]: d for d in diagram["models"]}
    return dict(data, concepts=diagram["tags"], models=[dict(m, diagram=by_id[m["id"]]) for m in data["models"]])


def render(data, diagram, *, site=False):
    validate(data, diagram)

    def read(path):
        return (ROOT / path).read_text()

    markup = "<style>" + read("diagram/skin.css") + "</style>" + read("diagram/frame.html")
    graphs = any("graph" in m for m in diagram["models"])
    names = MODULES[:-1] + (["graph"] if graphs else []) + MODULES[-1:]
    hybrid = any(
        "delta_recurrence" == sec.get("mechanism")
        for m in diagram["models"]
        for sec in m.get("graph", {}).get("sections", {}).values()
    )
    if hybrid:
        names.insert(-1, "hybrid")
    # A version-2 spec added a layer kind no approved model uses (catalog.load_catalog): the renderer's candidate
    # code (layer names from the data, worked examples of new operations) is selected. Otherwise byte-identical.
    candidate = bool(set(data.get("kinds") or {}) - KINDS)
    modules = [javascript(diagram_source(name), site=site, candidate=candidate) for name in names]
    if site:
        modules[:0] = [
            "const compactIcon=false;",
            palette(data["models"]),
            read("diagram/block-facts.js"),
        ]
    panel = read("integrated/layout.js") + read("integrated/panel.js") if site else ""
    code = slot("\n".join(modules), "panel", panel)
    extra = "\n" + read("src/runtimes.js") if any("runtimes" in m.get("cache", {}) for m in data["models"]) else ""
    library = reader_library(data, diagram)
    viewer = (
        'function createDiagram(host,readerToken,onFull,library){\nconst document=host.attachShadow({mode:"open"});\n'
        + f"document.innerHTML={js(markup)};\nconst D={{models:library.models.map(m=>m.diagram),tags:library.concepts"
        + (",kinds:library.kinds" if candidate else "")
        + "};\n"
        + code
        + "\n}\n"
    )
    app = javascript(read("src/app.js"), site=site, hybrid=hybrid)
    app = slot(app, "publishers", read("src/publisher-fallbacks.js") if graphs else "")
    navigation = javascript(read("src/architecture.js"), site=site)
    return (
        slot(read("src/frame.html"), "phone", read("integrated/phone.css") if site else "")
        .replace("CSSHERE", read("src/theme.css"))
        .replace("JSHERE", viewer + navigation + "\n" + app + extra)
        .replace("DATAHERE", js(library))
    )


def write(path, content):
    if not path.exists() or path.read_bytes() != content:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(content)
        tmp.replace(path)


def build(out, variants=(), *, catalog=CATALOG, model_id=None, extra=(), qualification=False, production=False):
    data, diagram = load_catalog(catalog, extra, qualification=qualification, production=production)
    for record in variants:
        from admission import compile_record

        model, drawing = compile_record(record, diagram)
        data["models"].append(model)
        diagram["models"].append(drawing)
    if model_id is not None:
        if not any(m["id"] == model_id for m in data["models"]):
            raise ValueError(f"Unknown model {model_id}")
        data["startModel"] = model_id
    content = render(data, diagram).encode()
    write(out, content)
    print(f"{len(data['models'])} models · {hashlib.sha256(content).hexdigest()} · {out}")

    return data, diagram


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "index.html")
    parser.add_argument("--catalog", type=Path, default=CATALOG, help="ArchWatch YAML file")
    parser.add_argument("--model", help="Open this model's diagram first, keeping the complete library")
    parser.add_argument("--record", type=Path, action="append", default=[])
    parser.add_argument(
        "--add", type=Path, action="append", default=[], help="Version-2 YAML with graph-described models"
    )
    parser.add_argument(
        "--qualification",
        action="store_true",
        help="also load qualification previews of held model types (review only)",
    )
    opts = parser.parse_args()
    if opts.output.resolve() == opts.catalog.resolve():
        parser.error("Choose a different output from the YAML source")
    if (opts.record or opts.add or opts.catalog.resolve() != CATALOG.resolve()) and opts.output.resolve() == (
        ROOT / "index.html"
    ).resolve():
        parser.error("Use a separate --output for preview catalogs or records")
    build(
        opts.output,
        [json.loads(path.read_text()) for path in opts.record],
        catalog=opts.catalog,
        model_id=opts.model,
        extra=opts.add,
        qualification=opts.qualification,
    )
