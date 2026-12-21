"""Build the offline Reader from a versioned catalog. No service credentials needed."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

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
MODULES = "gemma draw core examples canvas inline app muse components atlas bridge".split()


def load(name):
    return json.loads((ROOT / "catalog" / f"{name}.json").read_text())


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
    ids = [m["id"] for m in data["models"]]
    if len(set(ids)) != len(ids) or len(records) != len(diagram["models"]) or set(ids) != set(records):
        raise ValueError("Catalog ID mismatch or duplicate")
    for model in data["models"]:
        rec = records[model["id"]]
        p = rec["p"]
        check_stack(p, KINDS)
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
        if p.get("model_type") == "muse_glimmer":
            validate_muse(rec, model)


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


def render(data, diagram):
    validate(data, diagram)

    def read(path):
        return (ROOT / path).read_text()

    markup = "<style>" + read("diagram/skin.css") + read("diagram/atlas.css") + "</style>" + read("diagram/frame.html")
    code = "\n".join(read(f"diagram/{name}.js") for name in MODULES)
    viewer = (
        'function createDiagram(host,readerToken,onFull){\nconst document=host.attachShadow({mode:"open"});\n'
        + f"document.innerHTML={js(markup)};\nconst D={js(diagram)};\n"
        + code
        + "\n}\n"
    )
    return (
        read("src/frame.html")
        .replace("CSSHERE", read("src/theme.css"))
        .replace("JSHERE", viewer + read("src/architecture.js") + "\n" + read("src/app.js"))
        .replace("DATAHERE", js(data))
    )


def write(path, content):
    if not path.exists() or path.read_bytes() != content:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(content)
        tmp.replace(path)


def build(out, variants=()):
    data, diagram = load("profiles"), load("diagrams")
    for record in variants:
        from admission import compile_record

        model, drawing = compile_record(record, diagram)
        data["models"].append(model)
        diagram["models"].append(drawing)
    content = render(data, diagram).encode()
    write(out, content)
    print(f"{len(data['models'])} models · {hashlib.sha256(content).hexdigest()} · {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "index.html")
    parser.add_argument("--record", type=Path, action="append", default=[])
    opts = parser.parse_args()
    if opts.record and opts.output.resolve() == (ROOT / "index.html").resolve():
        parser.error("Use a separate --output for previews with additional records")
    build(opts.output, [json.loads(path.read_text()) for path in opts.record])
