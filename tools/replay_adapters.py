"""Offline adapters for existing reviewed inputs. Never publish or admit an unknown checkpoint."""

import csv
import hashlib
import json
from itertools import groupby
from pathlib import Path

import coverage_audit as audit
import yaml
from evidence_status import MissingEvidence

import candidate_import as common
import catalog
import hybrid
import hybrid_oracle
import implementation_conflicts
import release_policy
import specgen
from archwatch import extract, weights
from archwatch.pipeline import native_expert_bits_of

ROOT = common.ROOT
DEEP = "deepseek-ai/DeepSeek-V2-Lite"
QWEN = "Qwen/Qwen3-30B-A3B"
GEMMA = "google/gemma-4-26B-A4B-it"
NEXT = "Qwen/Qwen3-Next-80B-A3B-Instruct"
KIMI = "moonshotai/Kimi-K3"
# Explicit scope. Paths are trusted inputs, never supplied by a manifest.
QWEN_BASE = "Qwen/Qwen3.5-0.8B-Base"


def reviewed_routes():
    from reader_verify import SUITES

    import llama_import

    routes = {
        m: str(Path(path).parent.relative_to("checks/fixtures")) for m, path in SUITES["popular"]["records"].items()
    }
    for path in (ROOT / "reader/checks/fixtures/qualification").glob("google*.json"):
        mid = json.loads(path.read_bytes())["id"]
        if mid in routes:
            raise ValueError(f"Duplicate route: {mid}")
        routes[mid] = "qualification"
    for mid in hybrid.PINS:
        if mid in routes:
            raise ValueError(f"Duplicate route: {mid}")
        routes[mid] = "hybrid"
    for mid in common.unique(base_catalog()["models"]):
        routes.setdefault(mid, "base")
    del routes[llama_import.MID]
    return routes


LAYOUTS = {
    frozenset(["short_conv", "full_attention"]): "shortconv-moe-v1",
    frozenset(["short_conv", "full_attention", "sliding_attention"]): "shortconv-window-v1",
    frozenset(["sliding_attention"]): "window-v1",
    frozenset(["mamba2", "mlp", "full_attention"]): "mamba-hybrid-v1",
    frozenset(["kda_linear", "gated_dsa_mla"]): "kda-dsa-v1",
    frozenset(["full_attention_mla"]): "mla-moe-v1",
    frozenset(["full_attention"]): "gqa-moe-v1",
    frozenset(["sliding_attention", "full_attention"]): "local-global-moe-v1",
    frozenset(["linear_attention", "full_attention"]): "delta-gqa-moe-v1",
    frozenset(["kda_linear", "full_attention_mla"]): "kda-mla-moe-v1",
}
HOLDS = {
    NEXT: "Output gate dimensions do not establish execution semantics.",
    KIMI: "Residual mixing is shape-checked only. Preserve the custom diagram.",
}


def base_catalog():
    return yaml.load(catalog.CATALOG.read_bytes(), Loader=catalog.CatalogLoader)


ROUTES = reviewed_routes()


def operation(name, mechanism, dims, tensors, state, inputs):
    return dict(
        id=name,
        mechanism=mechanism,
        dimensions=dims,
        tensors=tensors,
        state=state,
        inputs=inputs,
        evidence=["config", "inventory", "source"],
    )


def mixer(kind, f, tensors):
    if kind in ("short_conv", "mamba2", "mlp"):
        return operation(
            kind,
            kind,
            {"hidden_size": f["hidden_size"]},
            tensors,
            {"mamba2": ["ssm", "convolution"], "short_conv": ["convolution"], "mlp": []}[kind],
            ["input"],
        )
    if kind == "linear_attention":
        keys = (
            "linear_num_key_heads",
            "linear_num_value_heads",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_attn_conv_kernel",
        )
        name = "gated_delta_net"
        state = ["recurrent", "convolution"]
    elif kind == "kda_linear":
        keys = ("linear_attn_num_heads", "linear_attn_head_dim", "linear_attn_conv_kernel")
        name = "kda"
        state = ["recurrent", "convolution"]
    else:
        keys = ("num_attention_heads", "num_kv_heads", "head_dim")
        name = "mla" if kind.endswith("mla") else f["attention_type"].lower()
        state = ["latent", "rope"] if name == "mla" else ["key", "value"]
        if name == "mla":
            keys += ("mla_kv_lora_rank", "mla_qk_rope_head_dim", "v_head_dim")
        if kind == "sliding_attention":
            keys += ("sliding_window",)
    dims = {k: f[k] for k in keys if f.get(k)}
    if kind == "full_attention" and f.get("global_head_dim"):
        dims.update(head_dim=f["global_head_dim"], num_kv_heads=f.get("num_global_kv_heads", f["num_kv_heads"]))
    dims["hidden_size"] = f["hidden_size"]
    return operation(kind, name, dims, tensors, state, ["input"])


def decoder(f, shapes):
    layers = f["layer_types"]
    ops = [mixer(k, f, shapes["mixers"][k]["tensors"]) for k in dict.fromkeys(layers)]
    by_layer = {}
    for group in shapes["ffns"]:
        for start, end in group["layer_ranges"]:
            for i in range(start, end + 1):
                if i in by_layer:
                    raise ValueError("Overlapping FFN ranges")
                by_layer[i] = group["tensors"]
    if "mamba2" in layers:
        # Nemotron interleaves separate MLP, Mamba and attention layers.
        return dict(
            id="decoder",
            role="decoder",
            scope="drawn",
            layers=len(layers),
            schedule=[dict(repeat=1, pattern=[[k] for k in layers])],
            operations=ops,
        )
    if set(by_layer) != set(range(len(layers))):
        raise ValueError("Incomplete FFN shapes")
    pairs = []
    blocks = {}
    for i, kind in enumerate(layers):
        dense = not f.get("moe_num_experts") or i < f["dense_layers"]
        block = "dense" if dense else "experts"
        name = kind + "_" + block
        dims = {
            k: f[k]
            for k in ("moe_num_experts", "moe_active_experts", "moe_expert_intermediate", "moe_shared_experts")
            if f.get(k)
        }
        if dense:
            width = f.get("ffn_intermediate") or f.get("dense_ffn_intermediate")
            actual = by_layer[i].get("mlp.down_proj.weight", [None, width])[1]
            if actual != width:
                if not f.get("double_wide_mlp") or actual != 2 * width:
                    raise ValueError("Unexpected FFN width")
                name += "_wide"
            dims = {"intermediate": actual}
        elif f.get("moe_parallel_block"):
            dims["parallel_dense"] = f["dense_ffn_intermediate"]
        op = operation(name, block, dims, by_layer[i], [], [kind])
        if blocks.setdefault(name, op) != op:
            raise ValueError("Mixed FFN signatures")
        pairs.append([kind, name])
    schedule = [dict(repeat=len(list(group)), pattern=[pair]) for pair, group in groupby(pairs)]
    return dict(
        id="decoder",
        role="decoder",
        scope="drawn",
        layers=len(layers),
        schedule=schedule,
        operations=ops + list(blocks.values()),
    )


def native_shapes(headers, f):
    """Check each native MLA layer and collapse identical routed experts."""
    layers = [{} for _ in f["layer_types"]]
    for key, t in headers.items():
        if key.startswith("layers."):
            _, i, name = key.split(".", 2)
            layers[int(i)][name] = t["shape"]
    mixers = {}
    ffns = []
    for i, local in enumerate(layers):
        attn = {key: local.pop(key) for key in list(local) if key.startswith("attention")}
        kind = f["layer_types"][i]
        if not attn or mixers.setdefault(kind, {"tensors": attn})["tensors"] != attn:
            raise ValueError("Inconsistent native attention")
        if i >= f["dense_layers"]:
            for w in ("w1", "w2", "w3"):
                ref = local[f"experts.0.{w}.weight"]
                for j in range(1, f["moe_num_experts"]):
                    if local.pop(f"experts.{j}.{w}.weight", None) != ref:
                        raise ValueError("Inconsistent native experts")
        ffns.append(dict(layer_ranges=[[i, i]], tensors=local))
    return dict(
        mixers=mixers,
        ffns=ffns,
        globals={key: headers[key]["shape"] for key in ("tok_embeddings.weight", "output.weight", "norm.weight")},
    )


def snapshot(mid):
    route = ROUTES[mid]
    slug = mid.replace("/", "__")
    with (ROOT / "docs/architecture-coverage-46.csv").open() as file:
        pin = next(r for r in csv.DictReader(file) if r["model"] == mid)
    rev = pin["revision"]
    cs, hs, c, h, ch, hh = audit.inputs(mid, rev, slug, route == "hybrid")
    if "missing" in (cs, hs):
        raise MissingEvidence(f"Missing evidence: {mid} (tools/reader_candidate.py fetch-sources)")
    if (
        cs not in {"manifest", "fixture", "hybrid"}
        or hs not in {"fixture", "hybrid"}
        or (ch, hh) != (pin["config_sha256"], pin["headers_sha256"])
    ):
        raise ValueError(f"Missing or stale evidence: {mid}")
    native = "n_layers" in c and "dim" in c
    facts = extract.extract_mistral_params(c)[0] if native else extract.extract(c)
    f = {k: v[0] for k, v in facts.items()}
    if f.get("model_type") == "lfm2_moe":
        f["dense_layers"] = c["num_dense_layers"]
    if route == "hybrid" and "linear_attention" in f["layer_types"]:
        f["linear_attn_conv_kernel"] = c.get("text_config", c)["linear_conv_kernel_dim"]
    n = f["num_layers"]
    layers = f["layer_types"]
    adapter = LAYOUTS.get(frozenset(layers))
    moe = f.get("moe_num_experts")
    if not moe and adapter:
        adapter = adapter.replace("-moe-", "-dense-").replace("gqa-dense", f["attention_type"].lower() + "-dense")
    if not adapter or len(layers) != n or (moe and not 0 < f["moe_active_experts"] <= moe):
        raise ValueError("Unsupported layout")
    bits = f.get("_quant_bits")
    counts = weights.count(h, bits, native_expert_bits=native_expert_bits_of(c), num_layers=n)
    active = weights.active_params(counts, moe, f["moe_active_experts"])["active"] if moe else None
    totals = dict(
        policy=2,
        total=counts["headline_total"],
        active=active,
        embedding=counts["by_component"]["embedding"],
        mtp=counts["mtp_params"],
        evidence=["inventory"],
    )
    if totals["total"] != int(pin["params"]) or totals["mtp"] != int(pin["mtp"]):
        raise ValueError("Parameter mismatch")
    shapes = native_shapes(h, f) if native else weights.block_shapes(h, layers, num_layers=n, quant_bits=bits)
    if not shapes:
        raise ValueError("Missing tensor shapes")
    if route == "base":
        raw = next(e for e in base_catalog()["models"] if e["id"] == mid)
        if c.get("model_type") in ("kimi_k3", "kimi_k31", "lfm3"):
            oracle = hybrid_oracle.inventory(c, h)
            if [("short_conv" if k == "conv" else k) for k in oracle["schedule"]] != layers or any(
                oracle[k] != totals[k] for k in ("total", "active", "embedding", "mtp")
            ):
                raise ValueError("Independent inventory mismatch")
        source = catalog.CATALOG
    elif route == "hybrid":
        raw = hybrid.record(mid)
        hybrid_oracle.verify_decoder(c.get("text_config", c), h, layers)
        source = ROOT / "reader/evidence/hybrid-review.yaml"
    else:
        source = ROOT / "reader/checks/fixtures" / route / (slug + ".json")
        raw = json.loads(source.read_bytes())
    if raw["id"] != mid or raw.get("revision", raw.get("source_commit")) != rev:
        raise ValueError("Source revision mismatch")
    checkpoint = dict(repo=mid, revision=rev)
    if route != "base" and any(m["id"] == mid for m in base_catalog()["models"]):
        checkpoint["replaces"] = rev
    components = [decoder(f, shapes)]
    for role in ("embedding", "head"):
        tensors = {
            k: v
            for k, v in shapes["globals"].items()
            if ("embed_tokens" in k or k in ("tok_embeddings.weight", "embeddings.weight")) == (role == "embedding")
        }
        op = operation(role, role, dict(hidden_size=f["hidden_size"], vocab_size=f["vocab_size"]), tensors, [], [])
        components.append(dict(id=role, role=role, scope="drawn", layers=0, schedule=[], operations=[op]))
    for name, role, present in [
        ("vision", "encoder", counts["by_component"].get("vision")),
        ("mtp", "mtp", totals["mtp"]),
    ]:
        if present:
            components.append(dict(id=name, role=role, scope="counted_only", layers=0, schedule=[], operations=[]))
    evidence = [
        dict(
            id="config",
            kind="config",
            source=mid,
            revision=rev,
            sha256=ch,
            locator="params.json" if native else "config.json",
            claims=["/components"],
        ),
        dict(
            id="inventory",
            kind="inventory",
            source=mid,
            revision=rev,
            sha256=hh,
            locator="tensor headers",
            claims=["/counts", "/components"],
        ),
        dict(
            id="source",
            kind="legacy",
            source=str(source.relative_to(ROOT)),
            revision=rev,
            sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            locator=mid,
            claims=["/components"],
        ),
    ]
    holds = []
    if mid in HOLDS:
        holds.append(HOLDS[mid])
    # Recorded stored-versus-implementation disagreements (reader/evidence/conflicts.yaml) always hold the record.
    holds.extend(implementation_conflicts.holds(f"{mid}@{rev}"))
    # Configured vocabulary against the stored embedding and head (blocks outright when rows are missing).
    inputs, heads, biases = weights.vocabulary_matrices(h, num_layers=n)
    tied = f["tied_embeddings_invalid"] if "tied_embeddings_invalid" in f else f.get("tied_embeddings")
    if vocab := common.vocabulary_hold(f.get("vocab_size"), f.get("hidden_size"), h, inputs, heads, tied, biases):
        holds.append(vocab)
    if mid.endswith("/Kimi-K3.1-Pro"):
        holds.append("Routing, DSA and residual mixing require implementation evidence")
    if route == "hybrid" and mid.startswith("Qwen/"):
        holds.append("Gate and expert semantics require review")
    if pin["code"] != "implementation":
        holds.append("Independent implementation mapping incomplete")
    review = dict(status="held" if holds else "ready_for_review", holds=holds)
    return dict(
        version=1,
        checkpoint=checkpoint,
        adapter=adapter,
        components=components,
        counts=totals,
        evidence=evidence,
        review=review,
    ), raw


def import_candidate(mid):
    """Build a manifest without consuming any generated YAML."""
    return snapshot(mid)[0]


def importer(mid):
    """The reviewed candidate-v1 route for a released checkpoint: (build manifest, compile manifest text), or None.

    The 45 replay routes and the Llama 3 pilot share one table so every caller covers all 46 released models.
    """
    import llama_import

    if mid == llama_import.MID:
        return llama_import.import_candidate, common.compile_candidate
    if mid in ROUTES:
        return (lambda: import_candidate(mid)), compile_replay
    return None


def project(candidate):
    decoder = candidate["components"][0]
    ops = common.unique(decoder["operations"])
    layers = [layer for group in decoder["schedule"] for layer in group["pattern"] * group["repeat"]]
    kinds = [pair[0] for pair in layers]
    full = next(
        ops[k]
        for k in kinds
        if k.startswith("full_attention") or k in ("gated_dsa_mla", "sliding_attention") and "full_attention" not in ops
    )
    dims = full["dimensions"]
    local = ops.get("sliding_attention", full)["dimensions"]
    experts = next((op["dimensions"] for op in ops.values() if op["mechanism"] == "experts"), {})
    fields = dict(
        num_layers=len(kinds),
        hidden_size=dims["hidden_size"],
        num_attention_heads=dims["num_attention_heads"],
        num_kv_heads=local["num_kv_heads"],
        head_dim=local["head_dim"],
        vocab_size=candidate["components"][1]["operations"][0]["dimensions"]["vocab_size"],
        params_total=candidate["counts"]["total"],
        params_active=candidate["counts"]["active"],
        params_mtp=candidate["counts"]["mtp"],
        dense_layers=sum(len(pair) > 1 and ops[pair[1]]["mechanism"] == "dense" for pair in layers),
        **{k: v for k, v in experts.items() if k.startswith("moe_")},
    )
    if "parallel_dense" in experts:
        fields["dense_ffn_intermediate"] = experts["parallel_dense"]
    for op in ops.values():
        if op["mechanism"] == "dense":
            fields.setdefault(
                "dense_ffn_intermediate" if experts else "ffn_intermediate", op["dimensions"]["intermediate"]
            )
    for k in ("mla_kv_lora_rank", "mla_qk_rope_head_dim", "v_head_dim"):
        if k in dims:
            fields[k] = dims[k]
    if "sliding_attention" in ops and "sliding_window" in local:
        fields.update(
            global_head_dim=dims["head_dim"],
            num_global_kv_heads=dims["num_kv_heads"],
            sliding_window=local["sliding_window"],
        )
    for name in ("linear_attention", "kda_linear"):
        if name in ops:
            fields.update(ops[name]["dimensions"])
    return kinds, fields


def reconcile(target, fields):
    for key, value in fields.items():
        if key in target and target[key] is not None and value is not None:
            if target[key] != value:
                raise ValueError(f"Source disagrees on {key}")
            target[key] = value


def compile_replay(text):
    """Re-derive trusted facts before projecting to the legacy renderer. No approval path."""
    candidate = common.load_candidate(text)
    common.check_data(candidate)
    common.VALIDATOR.validate(candidate)
    mid = candidate["checkpoint"]["repo"]
    if mid not in ROUTES:
        raise ValueError("Outside reviewed replay set")
    route = ROUTES[mid]
    base = common.unique(base_catalog()["models"])
    # A base-only replay edits its own slot in a temporary copy, never an extra entry.
    revisions = {m: e["revision"] for m, e in base.items() if route != "base" or m != mid}
    common.validate(candidate, revisions, replay=True)
    expected, raw = snapshot(mid)
    if common.canonical(candidate) != common.canonical(expected):
        raise common.EvidenceMismatch("Replay differs from pinned evidence")
    kinds, fields = project(candidate)
    if route == "base":
        doc = {"version": 1, "models": [raw]}
    elif route == "hybrid":
        doc = specgen.generate(raw, qualification=True)
    else:
        reconcile(raw["published"], dict(fields, layer_types=kinds))
        doc = specgen.generate(raw, qualification=route == "qualification")
    entry = doc["models"][0]
    arch = entry["architecture"]
    reconcile(arch, fields)
    # Reconstruct each original compression group from the validated layer order.
    offset = 0
    for group in arch["schedule"]:
        width = len(group["pattern"])
        pattern = kinds[offset : offset + width]
        if pattern != group["pattern"]:
            raise ValueError("Changed layer pattern")
        group["pattern"] = pattern
        offset += width * group["repeat"]
    if catalog.stack(arch)["layer_types"] != kinds:
        raise ValueError("Layer order mismatch")
    if entry.get("replaces") != candidate["checkpoint"].get("replaces"):
        raise ValueError("Replacement mismatch")
    if route in ("hybrid", "qualification") and not (entry.get("qualification") and release_policy.approved(entry)):
        raise ValueError("Stale qualification exception")
    return doc
