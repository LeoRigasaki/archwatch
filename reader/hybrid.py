"""Pinned hybrid decoder adapter for qualification builds."""

import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import yaml

import graph
from archwatch import extract, weights
from archwatch.verify import TO_WEIGHT_KIND
from hybrid_oracle import state_layout, verify_decoder

ROOT = Path(__file__).resolve().parents[1]


def read(folder, name):
    return gzip.decompress((folder / (name + ".gz")).read_bytes())


def compile_section(layout, hidden):
    lib = graph.load_library()
    name = "delta_recurrence"
    lib["mechanisms"].update(
        yaml.load((ROOT / "reader/catalog/hybrid-review.yaml").read_text(), Loader=graph._StrictLoader)
    )
    variant = layout["mechanism"]
    mechanism = graph.resolve(lib, name, variant)
    heads, key, value = layout["state"]
    env = dict(
        hidden=hidden,
        width=heads * value,
        heads=heads,
        key=key,
        value=value,
        channels=layout["conv_channels"],
        kernel=layout["kernel"],
    )
    return graph.build_section(lib, name, mechanism, variant, env, {}, {}, name)


def inspect(folder):
    config = json.loads(read(folder, "config.json"))
    headers = json.loads(read(folder, "_tensors.json"))
    facts = extract.extract(config)
    layers = facts["layer_types"][0]
    t = config.get("text_config", config)
    if len(layers) != t["num_hidden_layers"] or not layers:
        raise ValueError("invalid schedule")
    actual = weights.layer_kinds(headers, num_layers=len(layers))
    if actual != [TO_WEIGHT_KIND.get(k, k) for k in layers]:
        raise ValueError("config and header sequences differ")
    groups = {}
    for name, spec in headers.items():
        m = re.fullmatch(r"model\.(?:language_model\.)?layers\.(\d+)\.(linear_attn|self_attn)\.(.+)", name)
        if m:
            groups.setdefault(int(m[1]), {})[m[3]] = spec["shape"]
    recurrent = [i for i, k in enumerate(actual) if k == "linear_delta"]
    if not recurrent:
        raise ValueError("no delta layers")
    layouts = [state_layout(t, groups[i]) for i in recurrent]
    layout = layouts[0]
    if not all(x == layout for x in layouts):
        raise ValueError("mixed state shapes")
    return dict(
        status="review-only",
        source_sha256={n: hashlib.sha256(read(folder, n)).hexdigest() for n in ("config.json", "_tensors.json")},
        schedule=layers,
        linear_layers=len(recurrent),
        per_layer=layout,
        section=compile_section(layout, t["hidden_size"]),
    )


R = ROOT / "reader"
PINS = yaml.safe_load((R / "evidence/hybrid-review.yaml").read_text())
BLOCKS = yaml.load((R / "catalog/hybrid-blocks.yaml").read_text(), Loader=graph._StrictLoader)


def block(key, env, kimi):
    lib = graph.load_library()
    desc = BLOCKS[key]
    nodes = []
    for uid, row, col, icon, label, inputs, text in desc["nodes"]:
        if kimi and key == "experts":
            if uid in ("m", "gate"):
                continue
            if uid == "add":
                inputs = ["sum", "shared"]
        edges = [{"input": True} if k == "in" else {"node": k} for k in inputs]
        if key == "gated_gqa" and uid == "gate":
            edges[0]["route"] = {"track": 2.56}
        if key == "nope_mla" and uid == "cache":
            edges[1]["route"] = {"track": 1.58}
        nodes.append(dict(id=uid, at=[row, col], icon=icon, op=uid, label=label, text=text, **{"from": edges}))
    nodes[-1]["output"] = "Residual branch"
    mech = dict(
        title=desc["title"],
        kind="ffn" if "marker" in desc else "attention",
        lanes=desc["lanes"][:3] if kimi and key == "experts" else desc["lanes"],
        nodes=nodes,
        input="Normalized stream",
        marker=desc.get("marker"),
    )
    graph.check_mechanism(lib, key, mech, resolved=True)
    return graph.build_section(lib, key, mech, "default", env, {}, {}, key)


def spec(mid, pin):
    rev = pin["revision"]
    folder = R / "checks/fixtures/hybrid" / mid.replace("/", "__")
    for name, sha in pin["inputs"].items():
        if name.endswith(".json") and hashlib.sha256(read(folder, name)).hexdigest() != sha:
            raise ValueError(f"Changed {mid} {name}")
    summary = inspect(folder)
    raw = json.loads(read(folder, "config.json"))
    t = raw.get("text_config", raw)
    hdr = json.loads(read(folder, "_tensors.json"))
    layers = summary["schedule"]
    verify_decoder(t, hdr, layers)
    layout = summary["per_layer"]
    kimi = layout["mechanism"] == "kda"
    n = len(layers)
    counts = weights.count(hdr, None, num_layers=n)
    hidden = t["hidden_size"]
    heads = t["num_attention_heads"]
    kv = t["num_key_value_heads"]
    dim = t["qk_nope_head_dim"] + t["qk_rope_head_dim"] if kimi else t["head_dim"]
    ctx = t.get("max_position_embeddings", t.get("model_max_length"))
    experts = t.get("num_experts", 0)
    top = t.get("num_experts_per_tok", t.get("num_experts_per_token"))
    prefix = t.get("first_k_dense_replace", 0) if experts else n
    vh, kd, vd = layout["state"]
    kh = t.get("linear_num_key_heads", vh)
    kernel = layout["kernel"]
    att = "full_attention_mla" if kimi else "full_attention"
    linear = "kda_linear" if kimi else "linear_attention"
    cache = dict(
        grow=layers.count(att) * kv * (dim + t.get("v_head_dim", dim)) * 2,
        fixed=layers.count(linear) * (4 * layout["state_elements"] + 2 * layout["conv_channels"] * kernel),
        window=0,
        window_full=0,
    )
    pref = "model.language_model." if "model.language_model.norm.weight" in hdr else "model."
    shapes = {}
    for k in sorted(set(layers)):
        start = pref + f"layers.{layers.index(k)}."
        shapes[k] = {
            "tensors": {
                name[len(start) :]: v["shape"]
                for name, v in hdr.items()
                if name.startswith((start + "linear_attn.", start + "self_attn.")) and "scale" not in name
            }
        }
    rope = t.get("rope_parameters") or {}
    fraction = rope.get("partial_rotary_factor", t.get("partial_rotary_factor", 0))
    env = dict(
        hidden=hidden,
        heads=heads,
        dim=dim,
        kv=kv,
        group=heads // kv,
        rot=int(dim * fraction),
        width=dim * heads,
        ff=t.get("intermediate_size"),
        inner=t.get("moe_intermediate_size"),
        shared_ff=t.get("shared_expert_intermediate_size", t.get("moe_intermediate_size")),
        experts=experts,
        top=top,
        scale=t.get("routed_scaling_factor", 1),
        score="Sigmoid + bias" if kimi else "Softmax",
        rule="The checkpoint adds correction bias in place to a view of the sigmoid scores. The gather reads those modified scores."
        if kimi
        else "Softmax across all experts before top-k selection.",
        latent=t.get("kv_lora_rank"),
        plain=t.get("qk_nope_head_dim"),
        value=t.get("v_head_dim"),
        shared=t.get("qk_rope_head_dim"),
    )
    sections = {linear: summary["section"], att: block("nope_mla" if kimi else "gated_gqa", env, kimi)}
    sections[linear]["head_groups"] = [kh, vh]
    if experts:
        sections["experts"] = block("experts", env, kimi)
    if prefix:
        sections["dense"] = block("dense", env, kimi)
    url = f"https://huggingface.co/{mid}"
    source = (
        url + f"/blob/{rev}/modeling_kimi.py"
        if kimi
        else "https://github.com/huggingface/transformers/blob/c23aa74ff04364e6fcf88e97c5a4a256f0bbeb70/src/transformers/models/"
        + t["model_type"].removesuffix("_text")
        + "/modeling_"
        + t["model_type"].removesuffix("_text")
        + ".py"
    )
    desc = dict(
        qkv=f"Project the normalized stream into {kh} query and key heads and {vh} value heads.",
        conv=f"Depthwise causal filter over {kernel} positions, then SiLU.",
        norm=f"Normalize Q and K to unit length. Each of {kh} Q/K heads serves {vh // kh} value heads.",
        decay="Control how much of the previous matrix state survives per "
        + ("key channel." if kimi else "value head."),
        beta="Sigmoid controls the strength of the corrective write.",
        state=f"Decay the prior state, apply a key-weighted correction for the prediction error, then read with the scaled query. {vh} matrices of {kd} × {vd}.",
        z="Supply the output gate independently of the recurrent update.",
        gate="RMS normalize the readout and multiply by " + ("sigmoid" if kimi else "SiLU") + " of the output gate.",
        out=f"Project {vh * vd} channels to {hidden}.",
        ba="Split the paired projection into update and decay inputs.",
    )
    for name, sec in sections.items():
        sec["kind"] = "attention" if name in (linear, att) else "ffn"
        if sec["kind"] == "attention":
            sec["layer_type"] = name
        for node in sec["nodes"]:
            if name == linear:
                node["d"] = desc[node["id"]]
            node["cite"] = dict(url=source, title="Pinned implementation")
            node["example"] = dict(
                id="hybrid_step", args=dict(op=node["op"], kind=sec["mechanism"], kimi=kimi, scale=env["scale"])
            )
    g = dict(layers=[[k, "dense" if i < prefix else "experts"] for i, k in enumerate(layers)], sections=sections)
    p = dict(
        model_type=t["model_type"],
        num_layers=n,
        schedule=[dict(pattern=layers, repeat=1)],
        layer_type_counts=dict(Counter(layers)),
        context_length=ctx,
        hidden_size=hidden,
        vocab_size=t["vocab_size"],
        params_total=counts["headline_total"],
        params_stored=counts["total"],
        attention_type="MLA" if kimi else "Gated GQA",
        num_attention_heads=heads,
        num_kv_heads=kv,
        head_dim=dim,
        attention_output_gate=not kimi,
        linear_num_key_heads=kh,
        linear_num_value_heads=vh,
        linear_key_head_dim=kd,
        linear_value_head_dim=vd,
        linear_attn_conv_kernel=kernel,
        linear_attn_num_heads=vh,
        linear_head_dim=kd,
        activation="silu",
        ffn_gated=True,
        ffn_intermediate=t.get("intermediate_size") or t.get("moe_intermediate_size"),
        tied_embeddings=t.get("tie_word_embeddings", raw.get("tie_word_embeddings", False)),
        rope=dict(partial_rotary_factor=fraction, rope_theta=rope.get("rope_theta", t.get("rope_theta"))),
        block_shapes=dict(mixers=shapes),
        qk_norm=not kimi,
        sandwich_norm=False,
    )
    params = dict(total=p["params_total"])
    if counts["mtp_params"]:
        params["mtp"] = p["params_mtp"] = counts["mtp_params"]
    if experts:
        p.update(
            moe_num_experts=experts,
            moe_active_experts=top,
            moe_expert_intermediate=t["moe_intermediate_size"],
            moe_shared_experts=1,
        )
        if counts["routed_expert_params"]:
            params["active"] = weights.active_params(counts, experts, top)["active"]
    if kimi:
        p.update(
            mla_use_nope=True,
            kv_lora_rank=env["latent"],
            qk_nope_head_dim=env["plain"],
            qk_rope_head_dim=env["shared"],
            v_head_dim=env["value"],
            short_conv_kernel=kernel,
        )
    title = mid.split("/")[1]
    profile = dict(
        intro=f"{layers.count(linear)} {sections[linear]['label']} layers update a fixed-size memory. {layers.count(att)} {sections[att]['label']} layers attend over the prefix.",
        use=f"Compare layer 1 with layer {layers.index(att) + 1} to see how state updates differ from attention.",
        risk="Qualification only. Main text decoder. Auxiliary prediction and visual paths are excluded from the diagram. Examples use illustrative values.",
        input="Text decoder",
        reason="",
        tools="",
    )
    if experts:
        profile["intro"] += f" Each routed layer selects {top} of {experts} experts and also computes a shared expert."
    if kimi:
        profile["intro"] += " The reference caches expanded keys and values without rotary encoding."
    view = dict(
        title=title,
        publisher="Moonshot AI" if kimi else "Alibaba Qwen",
        profile=profile,
        context=ctx,
        params=params,
        cache=cache,
        source_commit=rev,
        source_url=url + "/tree/" + rev,
        card=url + "/blob/" + rev + "/README.md",
        config=url + "/blob/" + rev + "/config.json",
        bench=[],
        spec=["embedding"],
        spec_note="Review only · Main text decoder. Theoretical cache with FP32 matrix state, a full kernel of 16-bit convolution history and 16-bit expanded keys and values. Auxiliary prediction is excluded.",
    )
    tags = {"hybrid-attention": dict(scope=profile["intro"], status="Verified", fields=["layer_types"])}
    return dict(id=mid, revision=rev, reader=view, diagram=dict(extra=True, dense=prefix, tags=tags), architecture=p), g


def record(mid):
    pin = PINS[mid]
    return dict(id=mid, source_commit=pin["revision"], hybrid_inputs=pin["inputs"].copy())


def admit(r, qualification):
    mid = r["id"]
    if not qualification or mid not in PINS or r != record(mid):
        raise ValueError("Hybrid qualification requires the exact pinned input record")
    entry, g = spec(mid, PINS[mid])
    entry.update(qualification=True, graph={"hybrid": g, "inputs": r["hybrid_inputs"]})
    if mid == "Qwen/Qwen3.5-0.8B-Base":
        entry["replaces"] = r["source_commit"]
    return entry


def compile_hybrid(entry, concepts, approved):
    from catalog import compile_model

    mid = entry["id"]
    if mid not in PINS or entry != admit(record(mid), True):
        raise ValueError("Hybrid graph, evidence or dimensions differ from pinned inputs")
    if bool(approved) != bool(entry.get("replaces")):
        raise ValueError("Invalid hybrid migration")
    base = {k: v for k, v in entry.items() if k not in ("graph", "qualification", "replaces")}
    model, drawing = compile_model(base, concepts=concepts)
    if approved and any(model[k] != approved[0][k] for k in ("layers", "context", "params")):
        raise ValueError("Hybrid migration conflict")
    drawing["graph"] = entry["graph"]["hybrid"]
    return model, drawing
