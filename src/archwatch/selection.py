"""Model Selection V2: architecture-first, evidence-backed candidate assessment (experimental, opt-in).

Nothing here writes tracked state, calls an LLM, loads weights or runs remote code.

Three independent judgements are made for every candidate:
  priority      how significant it is (P0-P4, Review, Excluded), from named reasons A-G;
  confidence    how well the evidence supports the architecture facts (high, medium, low);
  readiness     whether the existing pipeline can analyse it now, or it first needs architecture
                research (extractor, verifier or Reader work), plus predicted publication blockers.

Architecture facts come only from the existing extractor (extract.extract_with_usage /
extract_mistral_params), cross-checked by the existing verifier against card and code. A
mechanism is never inferred from an absent field. Publisher statements (model cards) count as
publisher-reported evidence of significance, never as verified architecture.

Parameter counts are never estimated from config dimensions: they come from the existing
safetensors-header counter (weights.count, via pipeline.analyze) for analysed models, or from the
publisher's card with its provenance; otherwise they are unavailable and play no role.
Popularity, size, benchmark presence and publisher never raise priority.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta
from pathlib import Path

import yaml

from . import card, codescan, concepts, extract, verify
from .publication import held, render_cache, render_values
from .watcher import _structural, derivative_relation, family

SCHEMA = "archwatch-selection/2"
REASONS = ("innovation", "evolution", "comparison", "efficiency", "capability", "educational", "research")
REASON_TITLES = {
    "innovation": "A · Architectural innovation",
    "evolution": "B · Architectural evolution",
    "comparison": "C · Comparative value",
    "efficiency": "D · Efficiency and hardware relevance",
    "capability": "E · Capability significance",
    "educational": "F · Historical and educational significance",
    "research": "G · Research significance",
}
PRIORITY_ORDER = ("P0", "P1", "P2", "P3", "P4", "Review", "Excluded")
CONFIDENCE = {"low": 0, "medium": 1, "high": 2}
FULL_GLOBAL = {"full_attention", "full_attention_mla"}
KNOWN_MIXERS = {
    "full_attention",
    "sliding_attention",
    "full_attention_mla",
    "gated_dsa_mla",
    "indexed_mla",
    "indexed_mla_shared_index",
    "qwen_sparse_attention",
    "compressed_attention",
    "short_conv",
    "kda_linear",
    "mamba2",
    "linear_attention",
    "gated_delta_net",
}
BLOCK_KINDS = {"mlp", "moe"}
NOVEL_PREFIXES = (
    "mixer:",
    "attention:",
    "cache:",
    "position:nope",
    "norm:",
    "gate:",
    "ffn:",
    "head:",
    "residual:",
    "memory:",
    "generation:",
    "depth:",
    "modality:",
)
TOKEN_CONCEPTS = {
    "mixer:gated_dsa_mla": "dsa",
    "mixer:indexed_mla": "dsa",
    "mixer:indexed_mla_shared_index": "index-sharing",
    "mixer:compressed_attention": "csa-hca",
    "mixer:qwen_sparse_attention": "qwen-sparse-attention",
    "mixer:gated_delta_net": "linear-attention",
    "mixer:kda_linear": "linear-attention",
    "mixer:linear_attention": "linear-attention",
    "mixer:mamba2": "mamba2",
    "mixer:short_conv": "short-convolution",
    "mixer:sliding_attention": "sliding-window",
    "mixer:full_attention_mla": "mla",
    "attention:MLA": "mla",
    "attention:GQA": "gqa",
    "attention:MQA": "gqa",
    "attention:MHA": "mha",
    "ffn:moe": "moe",
    "ffn:moe-latent": "latent-moe",
    "head:multi-token-prediction": "mtp",
    "residual:hyper-connections": "mhc",
    "residual:attention-residual-blocks": "attention-residuals",
    "cache:cross-layer-kv-sharing": "kv-sharing",
    "gate:attention-output": "gated-attention",
    "depth:looped": "looped-transformer",
    "norm:qk-norm": "qk-norm",
    "position:nope": "nope",
}
NON_STRUCTURAL = re.compile(
    r"^(?:_.*|transformers_version|torch_dtype|dtype|quantization_config|auto_map|bos_token_id|eos_token_id|"
    r"pad_token_id|use_cache|initializer_range|output_.*|return_dict|tokenizer.*|chat_template|generation_config|"
    r"architectures|model_type|id2label|label2id|problem_type|torchscript|pruned_heads|tie_encoder.*|"
    r"is_encoder_decoder|task_specific.*|finetuning_task|.*dropout.*|.*_eps|.*_epsilon|.*_bias|"
    r"image_token_id|video_token_id|.*_token_index|.*_dtype|language_model_only|"
    # Initialisation ranges, training losses, kernel switches and runtime toggles: not architecture.
    r".*_init.*|.*_floor|time_step_.*|linear_dt_.*|.*_loss_.*|.*aux_loss.*|use_.*_kernels?|num_logits_to_keep|"
    r"residual_in_fp32|rescale_prenorm_residual|chunk_size.*|make_.*divisible.*|max_window_layers|use_sliding_window|"
    # Vision/audio towers are described separately from the decoder; quantization recipes are packaging.
    r"vision_config|audio_config|vision_.*_token_id|per_tensor_quantization|compression_config|.*quantiz.*)$"
)
IDENTITY_PACKAGING = re.compile(
    r"(?i)quantiz|per_tensor_quantization|compression_config|^_|transformers_version|torch_dtype|^dtype$"
)


def structural_noise(path: str) -> bool:
    """Config paths that are packaging/runtime rather than architecture (checked by leaf and by root key)."""
    return bool(NON_STRUCTURAL.match(path.split(".")[-1]) or NON_STRUCTURAL.match(path.split(".")[0].split("[")[0]))


def load_policy(path: Path) -> dict:
    value = yaml.safe_load(path.read_text())
    if value.get("schema_version") != 1 or not value.get("publishers") or not value.get("budgets"):
        raise ValueError("Invalid selection policy")
    if value["budgets"]["detailed_processing"] < 1:
        raise ValueError("detailed_processing must be positive")
    return value


def stable_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def publisher_of(repo: str, policy: dict) -> str | None:
    org = repo.split("/")[0].casefold()
    for name, namespaces in policy["publishers"].items():
        if org in {n.casefold() for n in namespaces}:
            return name
    return None


def config_identity(config: dict | None) -> str | None:
    """Verified architectural identity: the whole structural config (packaging keys removed), as the watcher's
    architecture_hash uses it. Equal configs are the same architecture whatever the extractor models."""
    if not isinstance(config, dict):
        return None

    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if not IDENTITY_PACKAGING.search(k)}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value

    return stable_hash(strip(_structural(config)))


# ---------------------------------------------------------------- extraction and light verification


def extract_config(config: dict | None, config_file: str | None) -> dict:
    if not isinstance(config, dict):
        return {"error": "no readable config.json or params.json"}
    try:
        if config_file == "params.json":
            facts, coverage = extract.extract_mistral_params(config)
        else:
            facts, coverage = extract.extract_with_usage(config)
    except Exception as error:
        return {"error": f"extractor: {type(error).__name__}: {str(error)[:120]}"}
    return {
        "facts": facts,
        "values": {k: v[0] for k, v in facts.items() if not k.startswith("_")},
        "evidence": {k: v[1] for k, v in facts.items() if not k.startswith("_")},
        "unconsumed_structural": sorted(p for p in coverage.get("unconsumed", []) if not structural_noise(p)),
        "identity": config_identity(config),
    }


STATUS = {
    "verified": "verified",
    "single source": "publisher-reported",
    "conflict": "contradictory",
    "missing": "unresolved",
}


def light_verify(facts: dict, readme: str | None, code_texts: dict | None) -> dict:
    """The existing verifier with config, card and static code scan (no weights).

    Statuses: verified (independent sources agree), publisher-reported (one publisher source),
    inferred (derived), contradictory (sources disagree), unresolved (no value). Weight-derived
    candidates are dropped because no weight headers were read at this stage.
    """
    scan = codescan.scan({k: v for k, v in (code_texts or {}).items() if v})
    claims = card.parse_card(readme or "")
    try:
        rows = verify.verify(facts, {"total": None}, {}, None, scan, claims, None, None)
        mode = "verify.verify (config, card, code; no weights)"
    except (KeyError, TypeError):
        rows, mode = [], "verify.check (config vs card; the full verifier needs weight headers for this layout)"
        fields = (
            "num_layers",
            "hidden_size",
            "vocab_size",
            "context_length",
            "num_attention_heads",
            "num_kv_heads",
            "moe_num_experts",
            "moe_active_experts",
        )
        for field in fields:
            cands = []
            if field in facts and facts[field][0] is not None:
                cands.append({"value": facts[field][0], "evidence": facts[field][1]})
            if field in claims and "value" in claims[field]:
                e = claims[field]
                cands.append(
                    {
                        "value": e["value"],
                        "evidence": f"card:{field}",
                        "tol": e.get("tolerance", 0),
                        "k_suffix": e.get("k_suffix", False),
                    }
                )
            rows.append(verify.check(field, cands))
    out = {}
    for row in rows:
        if any(c["evidence"].startswith("weights:") for c in row.get("candidates", [])):
            kept = []
            for c in row["candidates"]:
                if c["evidence"].startswith("weights:"):
                    continue
                key = c["evidence"].split(":", 1)[1] if c["evidence"].startswith("card:") else None
                extra = (
                    {"tol": claims[key].get("tolerance", 0), "k_suffix": claims[key].get("k_suffix", False)}
                    if key in claims
                    else {}
                )
                kept.append({**c, **extra})
            row = verify.check(row["field"], kept)
        status = STATUS.get(row["status"], row["status"])
        sources = [c["evidence"] for c in row.get("candidates", [])]
        if status == "publisher-reported" and sources and all(s.startswith("derived:") for s in sources):
            status = "inferred"
        out[row["field"]] = {"value": row.get("value"), "status": status, "sources": sources}
    reported = {
        k: {"value": claims[k].get("value"), "raw": claims[k].get("raw")}
        for k in ("params_total", "params_active")
        if k in claims
    }
    return {
        "claims": out,
        "mode": mode,
        "code_classes": scan["classes"],
        "card_fields": sorted(claims),
        "card_params": reported,
    }


def parameters(analysis: dict | None, verification: dict | None) -> dict:
    """Parameter counts with provenance: safetensors headers (existing counter) > publisher card > unavailable."""
    counted = ((analysis or {}).get("params") or {}).get("counted_from_weights") or {}
    if counted.get("total"):
        active = ((analysis or {}).get("params") or {}).get("active") or {}
        return {
            "total": counted.get("headline_total", counted["total"]),
            "active": active.get("active") if isinstance(active, dict) else None,
            "mtp": counted.get("mtp_params") or None,
            "vision": (counted.get("by_component") or {}).get("vision"),
            "source": "safetensors headers counted by ArchWatch (weights.count via pipeline.analyze)",
        }
    reported = (verification or {}).get("card_params") or {}
    if (reported.get("params_total") or {}).get("value"):
        return {
            "total": reported["params_total"]["value"],
            "active": (reported.get("params_active") or {}).get("value"),
            "source": "publisher-reported in the model card: " + str(reported["params_total"].get("raw"))[:80],
        }
    return {"total": None, "active": None, "source": "unavailable (no header count or publisher figure captured)"}


# ---------------------------------------------------------------- fingerprints


def schedule_recipe(layer_types: list[str] | None) -> list[dict]:
    if not layer_types:
        return []
    out, i, n = [], 0, len(layer_types)
    while i < n:
        best = (1, 1)
        for period in range(1, min(8, n - i) + 1):
            unit = layer_types[i : i + period]
            reps = 1
            while layer_types[i + reps * period : i + (reps + 1) * period] == unit:
                reps += 1
            if reps > 1 and period * reps > best[0] * best[1]:
                best = (period, reps)
        period, reps = best
        out.append({"repeat": reps, "pattern": layer_types[i : i + period]})
        i += period * reps
    return out


def schedule_shape(schedule: list[dict]) -> list[list[str]]:
    out = []
    for block in schedule:
        if not out or out[-1] != block["pattern"]:
            out.append(block["pattern"])
    return out


def fingerprint(values: dict, evidence: dict | None = None, *, files=(), unconsumed=()) -> dict:
    evidence = evidence or {}
    tokens, unknown = {}, []
    layer_types = values.get("layer_types")
    schedule_ev = evidence.get("layer_types", "") or "layer_types"
    assumed = "assumed" in schedule_ev
    counts = values.get("layer_type_counts") or (
        {k: layer_types.count(k) for k in sorted(set(layer_types))} if isinstance(layer_types, list) else {}
    )
    if counts and not assumed:
        mixers = [k for k in counts if counts[k] and k not in BLOCK_KINDS and k != "unknown"]
        for kind in sorted(counts):
            if kind == "unknown":
                unknown.append("some layers have no mixer kind in config")
            elif kind in BLOCK_KINDS:
                tokens[f"block:{kind}"] = schedule_ev
            elif kind in KNOWN_MIXERS:
                tokens[f"mixer:{kind}"] = schedule_ev
            else:
                tokens[f"unmodelled:{kind}"] = schedule_ev
                unknown.append(f"layer kind '{kind}' is passed through raw; the extractor does not model it")
        if len(mixers) > 1:
            tokens["schedule:mixed"] = schedule_ev
    elif counts:
        unknown.append("per-layer schedule not stated in config (the extractor assumed a uniform stack)")
    else:
        unknown.append("no layer schedule extracted")
    if values.get("attention_type"):
        tokens[f"attention:{values['attention_type']}"] = evidence.get("attention_type", "attention_type")
    if values.get("sliding_window") and any("sliding" in k for k in counts) and not assumed:
        tokens["window:sliding"] = evidence.get("sliding_window", "sliding_window")
    if values.get("shared_kv_layers"):
        tokens["cache:cross-layer-kv-sharing"] = evidence.get("shared_kv_layers", "kv_source_layers")
    rope = values.get("rope")
    if isinstance(rope, dict) and rope:
        paths = rope if all(isinstance(v, dict) for v in rope.values()) else {"all": rope}
        for kind in sorted(
            {str((v or {}).get("rope_type") or "default") for v in paths.values() if isinstance(v, dict)}
        ):
            tokens[f"position:rope-{kind}"] = evidence.get("rope", "rope")
        if len(paths) > 1:
            tokens["position:per-mixer-rope"] = evidence.get("rope", "rope")
        if any((v or {}).get("partial_rotary_factor", 1) not in (1, 1.0, None) for v in paths.values()):
            tokens["position:partial-rotary"] = evidence.get("rope", "rope")
    else:
        unknown.append("positional encoding not stated in config")
    for field, token in (
        ("qk_norm", "norm:qk-norm"),
        ("sandwich_norm", "norm:sandwich"),
        ("attention_output_gate", "gate:attention-output"),
        ("mla_use_nope", "position:nope"),
    ):
        if values.get(field) is True:
            tokens[token] = evidence.get(field, field)
    if values.get("decoder_type") == "MoE":
        tokens["ffn:moe"] = evidence.get("decoder_type", "decoder_type")
        for field, token in (
            ("moe_shared_experts", "ffn:moe-shared-experts"),
            ("dense_layers", "ffn:dense-prefix"),
            ("moe_latent_dim", "ffn:moe-latent"),
        ):
            if values.get(field):
                tokens[token] = evidence.get(field, field)
    if values.get("num_mtp_layers"):
        tokens["head:multi-token-prediction"] = evidence.get("num_mtp_layers", "num_mtp_layers")
    if values.get("vision_encoder_layers"):
        tokens["modality:vision-encoder"] = evidence.get("vision_encoder_layers", "vision_config")
    if values.get("hyper_connection_multiplier"):
        tokens["residual:hyper-connections"] = evidence.get("hyper_connection_multiplier", "hc_mult")
    if values.get("attn_res_block_size"):
        tokens["residual:attention-residual-blocks"] = evidence.get("attn_res_block_size", "attn_res_block_size")
    if values.get("ngram_layer_ids") is not None:
        tokens["memory:ngram-layers"] = evidence.get("ngram_layer_ids", "engram_layer_ids")
    if values.get("generation_type"):
        tokens[f"generation:{values['generation_type']}"] = evidence.get("generation_type", "generation_type")
    if values.get("recurrent_loops"):
        tokens["depth:looped"] = evidence.get("recurrent_loops", "n_recurrent_loops")
    if values.get("block_layout"):
        tokens[f"layout:{values['block_layout']}"] = evidence.get("block_layout", "block_layout")
    layers, loops = values.get("num_layers"), values.get("recurrent_loops")
    if layers and loops and values.get("recurrent_layers") is not None:
        executed = (
            (values.get("input_layers") or 0) + values["recurrent_layers"] * loops + (values.get("output_layers") or 0)
        )
    elif layers and loops:
        executed = layers * loops
    else:
        executed = layers
    raw = any(t.startswith("unmodelled:") for t in tokens)
    return {
        "tokens": dict(sorted(tokens.items())),
        "schedule": schedule_recipe(layer_types) if isinstance(layer_types, list) and not assumed else [],
        "schedule_status": "explicit" if counts and not assumed else ("assumed" if counts else "unknown"),
        "unknown": unknown,
        "unconsumed_structural": list(unconsumed),
        "understood": bool(counts) and not assumed and not raw and not list(unconsumed),
        "custom_code": sorted(f for f in files if f.endswith(".py") and "/" not in f and f.startswith("modeling_")),
        "depth": {
            "stored": layers,
            "executed": executed,
            "executed_basis": "config loop fields" if loops else "no recurrence in config",
        },
        "dims": {
            k: values.get(k)
            for k in (
                "num_layers",
                "hidden_size",
                "num_attention_heads",
                "num_kv_heads",
                "head_dim",
                "moe_num_experts",
                "moe_active_experts",
                "sliding_window",
                "vocab_size",
                "context_length",
            )
        },
        "model_type": values.get("model_type"),
        "architecture_class": values.get("architecture_class"),
        "quantized": values.get("released_weights_format") not in (None, "bfloat16", "float16", "float32"),
    }


def structural_key(fp: dict) -> str:
    """Extracted-structure similarity key. Equal keys are an identity only when both configs are fully understood;
    otherwise they mark related models to investigate."""
    return stable_hash({"t": sorted(fp["tokens"]), "s": fp["schedule"], "d": fp["dims"]})


# ---------------------------------------------------------------- catalog and concept coverage


def catalog_union(
    root: Path,
    wpolicy: dict,
    *,
    reader_entries=None,
    configs: dict | None = None,
    hidden=frozenset(),
    before: str | None = None,
) -> dict:
    """Pipeline records, Reader entries and seen state, tagged displayed / verified / held / seen.

    Fingerprints use config-level extractor facts, the level candidates are judged at. `configs` maps
    repo -> {config, file, created_at} at the catalogued revision, for verified identity.
    """
    out = {}
    reader = (
        reader_entries
        if reader_entries is not None
        else yaml.safe_load((root / "reader/catalog/archwatch.yaml").read_text())["models"]
    )
    displayed = {m["id"] for m in reader}
    configs = configs or {}
    for path in sorted((root / "data/models").glob("*.json")):
        record = json.loads(path.read_text())
        repo = record.get("id")
        relation = derivative_relation(record.get("hub_metadata") or {})
        if not repo or repo in hidden or (relation and repo not in displayed):
            continue
        try:
            render_cache(render_values(record))
            status = "verified" if not relation else f"derivative ({relation})"
            linked = [c["key"] for c in concepts.for_record(record)] if not relation else None
        except Exception:
            status, linked = "held", None
        facts = record.get("facts", {})
        values = {k: v.get("value") for k, v in facts.items()}
        evidence = {k: v.get("evidence", "") for k, v in facts.items()}
        counted = (record.get("params") or {}).get("counted_from_weights") or {}
        out[repo] = {
            "id": repo,
            "status": {status},
            "revision": record.get("source_commit"),
            "created_at": record.get("hub_created_at"),
            "family": family(repo, wpolicy),
            "values": values,
            "params_total": counted.get("headline_total") or counted.get("total"),
            "identity": config_identity((configs.get(repo) or {}).get("config")),
            "fingerprint": fingerprint(values, evidence, files=record.get("code_scan", {}).get("files", [])),
            "concepts": linked if linked is not None else [h["key"] for h in concept_associations(values)],
        }
    for entry in reader:
        repo = entry["id"]
        if repo in hidden:
            continue
        captured = configs.get(repo) or {}
        if repo not in out or (reader_entries is not None and out[repo]["revision"] != entry["revision"]):
            if captured.get("config") is not None:
                ext = extract_config(captured["config"], captured.get("file"))
                values, fp = ext.get("values", {}), fingerprint(ext.get("values", {}), ext.get("evidence"))
            else:
                values = dict(entry["architecture"])
                values["layer_types"] = [
                    k for b in values.get("schedule", []) for _ in range(b["repeat"]) for k in b["pattern"]
                ]
                fp = fingerprint(values, {"layer_types": "reader:architecture.schedule"})
            out[repo] = {
                "id": repo,
                "status": set(),
                "revision": entry.get("revision"),
                "created_at": captured.get("created_at"),
                "family": family(repo, wpolicy),
                "values": values,
                "params_total": (entry.get("reader", {}).get("params") or {}).get("total"),
                "identity": config_identity(captured.get("config")),
                "fingerprint": fp,
                "concepts": [],
            }
        out[repo]["status"].add("displayed")
        out[repo]["reader_revision"] = entry.get("revision")
        out[repo]["concepts"] = sorted(set(out[repo]["concepts"]) | set(entry.get("reader", {}).get("tags", [])))
    seen = json.loads((root / "data/seen.json").read_text())["models"]
    for repo, e in seen.items():
        if repo in hidden or e.get("status") == "rejected" or repo in out:
            continue
        out[repo] = {
            "id": repo,
            "status": {"seen"},
            "revision": e.get("last_observed_commit"),
            "created_at": e.get("created_at"),
            "family": e.get("family") or family(repo, wpolicy),
            "values": {},
            "params_total": None,
            "identity": None,
            "fingerprint": None,
            "concepts": [],
            "seen_status": e.get("status"),
        }
    for item in out.values():
        item["status"] = sorted(item["status"])
    if before:
        out = {r: i for r, i in out.items() if i.get("created_at") and str(i["created_at"]) < str(before)}
    return dict(sorted(out.items()))


def _live(item) -> bool:
    return bool(set(item["status"]) & {"displayed", "verified", "held"}) and item.get("fingerprint") is not None


def concept_associations(values: dict) -> list[dict]:
    try:
        return [{"key": h["key"], "fields": h["fields"], "scope": h["scope"]} for h in concepts.from_values(values)]
    except Exception:
        return []


def concept_coverage(catalog: dict, policy: dict, now: str) -> dict:
    """Representative, introductory (small by counted or catalogued parameters) and modern examples per concept."""
    reg = concepts.registry()
    cut = (
        datetime.fromisoformat(now.replace("Z", "+00:00")) - timedelta(days=30 * policy["modern_months"])
    ).isoformat()
    cover = {k: {"models": [], "introductory": [], "modern": []} for k in reg}
    for repo, item in catalog.items():
        if not _live(item):
            continue
        for key in item["concepts"]:
            c = cover.setdefault(key, {"models": [], "introductory": [], "modern": []})
            c["models"].append(repo)
            if item.get("params_total") and item["params_total"] <= policy["introductory_params"]:
                c["introductory"].append(repo)
            if item.get("created_at") and str(item["created_at"]) >= cut:
                c["modern"].append(repo)
    gaps = {}
    for key, c in cover.items():
        g = []
        if not c["models"]:
            g.append("no representative model")
        else:
            if not c["introductory"]:
                g.append("no introductory (small) example")
            if not c["modern"]:
                g.append("no modern implementation")
        if g:
            gaps[key] = g
    pairs = [
        {"pair": [a, b], "thin": [k for k in (a, b) if len(cover.get(k, {}).get("models", [])) < 2]}
        for a, b in policy["concept_pairs"]
    ]
    return {
        "coverage": {k: {kk: sorted(v) for kk, v in c.items()} for k, c in sorted(cover.items())},
        "gaps": gaps,
        "pairs": [p for p in pairs if p["thin"]],
    }


def known_tokens(catalog: dict) -> dict[str, list[str]]:
    seen = {}
    for repo, item in catalog.items():
        if _live(item):
            for token in item["fingerprint"]["tokens"]:
                seen.setdefault(token, []).append(repo)
    return seen


def nearest(fp: dict, catalog: dict, exclude: str | None = None) -> dict | None:
    best, a = None, set(fp["tokens"])
    for repo, item in catalog.items():
        if repo == exclude or not _live(item):
            continue
        other = item["fingerprint"]
        b = set(other["tokens"])
        jac = len(a & b) / len(a | b) if a | b else 0.0
        dims = sum(1 for k, v in fp["dims"].items() if v is not None and other["dims"].get(k) == v)
        key = (-round(jac, 6), -dims, repo)
        if best is None or key < best[0]:
            best = (key, repo, jac, sorted(a & b), sorted(a - b), sorted(b - a), item)
    if not best:
        return None
    _, repo, jac, shared, added, removed, item = best
    return {
        "id": repo,
        "status": item["status"],
        "created_at": item.get("created_at"),
        "similarity": round(jac, 3),
        "shared": shared,
        "added": added,
        "removed": removed,
        "changed_dims": {
            k: [item["fingerprint"]["dims"].get(k), v]
            for k, v in fp["dims"].items()
            if v is not None and item["fingerprint"]["dims"].get(k) not in (None, v)
        },
        "schedule_changed": bool(fp["schedule"])
        and schedule_shape(fp["schedule"]) != schedule_shape(item["fingerprint"]["schedule"]),
        "similar_structure": structural_key(fp) == structural_key(item["fingerprint"]),
    }


# ---------------------------------------------------------------- assessment


def scope_exclusion(candidate: dict, wpolicy: dict) -> str | None:
    info = candidate.get("info") or {}
    if candidate.get("error"):
        return f"Hub lookup failed: {candidate['error']}"
    files = info.get("files") or []
    if "adapter_config.json" in files:
        return "adapter repository; associated with its base model"
    if not ("config.json" in files or "params.json" in files):
        return "no root config.json or params.json"
    if not any(f.endswith(".safetensors") and "/" not in f for f in files):
        return "no root safetensors (GGUF/ONNX/MLX-only conversion or non-checkpoint repo)"
    if info.get("pipeline_tag") not in (None, *wpolicy["tasks"]):
        return f"task {info.get('pipeline_tag')} outside the language/text-backbone scope"
    return None


def derivative(candidate: dict, policy: dict | None = None) -> str | None:
    info = candidate.get("info") or {}
    relation = derivative_relation(info)
    if relation:
        return relation
    tags = info.get("tags") or []
    if any(t.startswith("base_model:drafter:") for t in tags) or info.get("base_model_relation") == "drafter":
        return "drafter"
    if policy and set(tags) & set(policy.get("auxiliary_tags", [])):
        return "auxiliary"
    return None


def already_catalogued(candidate: dict, catalog: dict) -> str | None:
    item = catalog.get(candidate["id"])
    sha = (candidate.get("info") or {}).get("sha")
    if item and sha and _live(item) and sha in {item.get("revision"), item.get("reader_revision")}:
        return "already catalogued at this revision (" + ", ".join(item["status"]) + ")"
    return None


def readiness(fp: dict | None, values: dict, policy: dict, extraction_error: str | None = None) -> dict:
    """Analysis readiness (can the existing pipeline analyse it now?) and predicted publication blockers."""
    blockers = []
    if fp is None:
        blockers.append(f"config not understood by the extractor ({extraction_error})")
    else:
        if fp["schedule_status"] != "explicit":
            blockers.append("per-layer schedule not stated in config")
        blockers += [f"unmodelled layer kind {t.split(':', 1)[1]}" for t in fp["tokens"] if t.startswith("unmodelled:")]
        if len(fp["unconsumed_structural"]) >= policy["research_unmodelled_keys"]:
            blockers.append(f"{len(fp['unconsumed_structural'])} structural config keys the extractor does not model")
    publication = []
    hold = held(values) if values else None
    if hold:
        publication.append("publication hold: " + hold)
    publication.append("Reader admission requires verified evidence and a reviewed specification")
    return {
        "analysis": "needs architecture research" if blockers else "ready for detailed analysis",
        "research_needed": blockers,
        "publication": publication or ["no predicted publication blocker before detailed analysis"],
    }


def _relatives(repo, fam, fp, catalog, policy):
    """Same-publisher lineage: same family name first; otherwise the publisher's closest catalogued model."""
    mine = publisher_of(repo, policy) or repo.split("/")[0].casefold()
    same_pub = {
        r: i
        for r, i in catalog.items()
        if r != repo and _live(i) and (publisher_of(r, policy) or r.split("/")[0].casefold()) == mine
    }
    fam_rel = {r: i for r, i in same_pub.items() if i["family"] == fam}
    if fam_rel:
        return nearest(fp, fam_rel), "family"
    if same_pub:
        rel = nearest(fp, same_pub)
        if rel and rel["similarity"] >= 0.4:
            return rel, "publisher lineage (different product name)"
    return None, None


def assess(
    candidate: dict, catalog: dict, coverage: dict, policy: dict, wpolicy: dict, evidence: dict | None = None
) -> dict:
    """Named reasons (A-G), priority, confidence and readiness for one inspected candidate.

    `evidence` (second stage): report relationships with statement polarity, card mechanism statements,
    comparable evaluation summary, verifier claims, analysis record (header counts) and canonical source.
    """
    repo, info = candidate["id"], candidate.get("info") or {}
    ext = candidate.get("extraction") or {}
    values, ev = ext.get("values", {}), ext.get("evidence", {})
    fp = (
        fingerprint(values, ev, files=info.get("files") or [], unconsumed=ext.get("unconsumed_structural", []))
        if values
        else None
    )
    fam = family(repo, wpolicy)
    evidence = evidence or {}
    reasons, flags = {}, []
    near = nearest(fp, catalog) if fp else None
    relation = derivative(candidate, policy)
    mine = info.get("created_at")
    params = parameters(evidence.get("analysis"), evidence.get("verification"))
    if fp is not None:
        known = known_tokens(catalog)
        raw_kinds = [t for t in fp["tokens"] if t.startswith("unmodelled:")]
        novel = [t for t in fp["tokens"] if t not in known and t.startswith(NOVEL_PREFIXES)]
        if novel and fp["schedule_status"] == "explicit" and not raw_kinds:
            reasons["innovation"] = [
                f"{t} (from {fp['tokens'][t]}) is absent from every displayed, verified or held entry" for t in novel
            ]
        same = catalog.get(repo)
        if same and _live(same):
            if info.get("sha") in {same.get("revision"), same.get("reader_revision")}:
                flags.append("catalogued repository: already catalogued at this revision")
            elif (same.get("identity") and same["identity"] == ext.get("identity")) or (
                fp["understood"]
                and same["fingerprint"]["understood"]
                and structural_key(fp) == structural_key(same["fingerprint"])
            ):
                flags.append("catalogued repository: new revision with an unchanged architecture")
            else:
                reasons["evolution"] = [f"same repository, new revision {str(info.get('sha'))[:7]} changes the config"]
        else:
            rel, kind = _relatives(repo, fam, fp, catalog, policy)
            if rel:
                theirs = catalog[rel["id"]].get("created_at")
                older = bool(mine and theirs and str(mine) < str(theirs))
                dropped = rel["removed"] if fp["understood"] else []
                structural = rel["added"] or dropped or rel["schedule_changed"]
                if older and (structural or rel["changed_dims"]):
                    reasons["comparison"] = [
                        f"earlier checkpoint than catalogued {rel['id']} ({str(mine)[:10]} < {str(theirs)[:10]}): predecessor comparison"
                    ]
                elif structural:
                    reasons["evolution"] = [
                        f"{kind}: vs {rel['id']} adds {rel['added'] or 'nothing'}, "
                        + (
                            f"drops {dropped or 'nothing'}"
                            if fp["understood"]
                            else f"{rel['removed'] or 'nothing'} not found in config ({len(fp['unconsumed_structural'])} unmodelled keys may describe them)"
                        )
                        + ("; layer schedule changed" if rel["schedule_changed"] else "")
                    ]
                elif rel["changed_dims"]:
                    reasons["comparison"] = [
                        f"scale or shape variant of {rel['id']}: {json.dumps(rel['changed_dims'])}"
                    ]
                    flags.append("variant")
        distinctive = [t for t in (near or {}).get("shared", []) if t not in policy.get("generic_tokens", [])]
        if (
            near
            and "comparison" not in reasons
            and not near["similar_structure"]
            and near["similarity"] >= 0.6
            and len(distinctive) >= 2
        ):
            if catalog[near["id"]]["family"] != fam and (near["added"] or near["removed"] or near["changed_dims"]):
                reasons["comparison"] = [
                    f"shares {', '.join(distinctive[:5])} with {near['id']} but differs in {', '.join((near['added'] + near['removed'])[:4]) or 'dimensions'}"
                ]
        eff, why = policy["efficiency"], []
        counts = values.get("layer_type_counts") or {}
        mixers = {k: n for k, n in counts.items() if k not in BLOCK_KINDS and k != "unknown"}
        total = sum(mixers.values())
        sub = sum(n for k, n in mixers.items() if k in KNOWN_MIXERS and k not in FULL_GLOBAL) / total if total else 0
        if params["total"] and params["total"] <= eff["small_total_params"]:
            why.append(f"{params['total'] / 1e9:.2f}B parameters ({params['source'].split(':')[0]})")
        experts, active = values.get("moe_num_experts"), values.get("moe_active_experts")
        if experts and active and active / experts <= eff["sparse_active_ratio"]:
            why.append(f"{active}/{experts} experts active per token (config)")
        if fp["schedule_status"] == "explicit" and sub >= eff["subquadratic_fraction"]:
            why.append(f"{sub:.0%} of sequence-mixing layers are windowed, sparse, compressed or recurrent (config)")
        h, kv = values.get("num_attention_heads"), values.get("num_kv_heads")
        if h and kv and h // kv >= eff["kv_group_ratio"]:
            why.append(f"{h}:{kv} query:key-value heads (config)")
        if (values.get("context_length") or 0) >= eff["long_context"]:
            why.append(f"{values['context_length']:,}-token configured context")
        if values.get("shared_kv_layers"):
            why.append("key-value cache shared across layers (config)")
        if why:
            reasons["efficiency"] = why
        assoc = concept_associations(values)
        filled = []
        for hit in assoc:
            for gap in coverage.get("gaps", {}).get(hit["key"], []):
                if gap == "no introductory (small) example" and not (
                    params["total"] and params["total"] <= policy["introductory_params"]
                ):
                    continue
                filled.append(f"{hit['key']}: {gap}")
        for pair in coverage.get("pairs", []):
            filled += [
                f"{k}: thin comparison partner for {' vs '.join(pair['pair'])}"
                for k in pair["thin"]
                if k in {h["key"] for h in assoc}
            ]
        if filled:
            reasons["educational"] = sorted(set(filled))
        if raw_kinds:
            flags += [f"{t.split(':', 1)[1]} layers are not modelled by the extractor" for t in raw_kinds]
    covered = coverage.get("coverage", {})
    described = [
        m
        for m in evidence.get("card_mechanisms", [])
        if m["polarity"] == "affirmative" and not covered.get(m["concept"], {}).get("models")
    ]
    if described and "innovation" not in reasons:
        reasons["innovation"] = [
            f"{m['concept']}: described by the publisher ({m['where']}); not represented in the catalog; publisher-reported"
            for m in described
        ]
    cap = evidence.get("capability") or {}
    if cap.get("significant"):
        reasons["capability"] = [cap["summary"]]
    own = [r for r in evidence.get("reports", []) if r.get("relationship", "").startswith("exact")]
    if own:
        reasons["research"] = ["own technical report or release documentation: " + ", ".join(r["id"] for r in own)]
    canonical = evidence.get("canonical")
    if canonical:
        flags.append(f"follows the architecture of {canonical['name']} (publisher statement)")
    # Reusing another publisher's model class (config model_type) means following that publisher's architecture.
    mtype = values.get("model_type")
    owners = (
        sorted(
            {
                publisher_of(r, policy) or r.split("/")[0]
                for r, i in catalog.items()
                if _live(i) and i["values"].get("model_type") == mtype
            }
        )
        if mtype
        else []
    )
    mine_pub = publisher_of(repo, policy) or repo.split("/")[0]
    if owners and mine_pub not in owners and not canonical:
        canonical = {
            "name": f"{', '.join(owners)} ({mtype})",
            "where": f"config model_type {mtype} is used by catalogued models from {', '.join(owners)}",
        }
        flags.append(f"reuses the {mtype} model class of {', '.join(owners)}")
    if fp is None or fp["schedule_status"] != "explicit" or any(t.startswith("unmodelled:") for t in fp["tokens"]):
        confidence = "low"
    elif fp["unconsumed_structural"] or fp["custom_code"]:
        confidence = "medium"
    else:
        confidence = "high"
    claims = (evidence.get("verification") or {}).get("claims", {})
    contradictions = [k for k, c in claims.items() if c["status"] == "contradictory"]
    if contradictions:
        flags.append("contradictory claims: " + ", ".join(contradictions))
        confidence = "low" if confidence == "medium" else confidence
    corroborated = []
    if "innovation" in reasons:
        want = {TOKEN_CONCEPTS.get(t.split(" ")[0]) for t in reasons["innovation"]} | {m["concept"] for m in described}
        for r in evidence.get("reports", []):
            if r.get("relationship", "").startswith(("exact", "family")):
                hits = want & set(r.get("affirmative_concepts", []))
                if hits:
                    corroborated.append(f"{r['id']} describes {', '.join(sorted(hits))}")
    priority, basis = prioritize(reasons, flags, confidence, corroborated, relation, bool(canonical))
    return {
        "id": repo,
        "family": fam,
        "publisher": publisher_of(repo, policy),
        "created_at": mine,
        "revision": info.get("sha"),
        "likes": info.get("likes") or 0,
        "downloads": info.get("downloads") or 0,
        "relation": relation,
        "identity": ext.get("identity"),
        "fingerprint": fp,
        "reasons": {k: reasons[k] for k in REASONS if k in reasons},
        "flags": flags,
        "corroboration": corroborated,
        "priority": priority,
        "priority_basis": basis,
        "confidence": confidence,
        "readiness": readiness(fp, values, policy, ext.get("error")),
        "nearest": near,
        "params": params,
        "concepts": concept_associations(values) if values else [],
        "canonical": canonical,
        "config_file": candidate.get("config_file"),
    }


def prioritize(reasons, flags, confidence, corroborated, relation, follows_canonical=False) -> tuple[str, str]:
    """Significance only: readiness and confidence are separate fields. First matching rule wins."""
    if relation in ("quantized", "adapter", "merge", "drafter", "auxiliary"):
        return "Excluded", f"derivative ({relation}); associated with its base or target model"
    if relation == "finetune":
        if "research" in reasons or "capability" in reasons:
            return (
                "P3",
                "derivative (finetune) with its own report or comparable capability evidence: specialized reference",
            )
        return "Excluded", "derivative (finetune) without evidence of an independent contribution"
    if "catalogued repository: already catalogued at this revision" in flags:
        return "Excluded", "already catalogued at this revision"
    if "catalogued repository: new revision with an unchanged architecture" in flags and "research" not in reasons:
        return "Excluded", "already catalogued; the new revision has the same structural config"
    if follows_canonical and "research" not in reasons and "capability" not in reasons:
        return "P3", "follows another model's architecture; the canonical source is assessed separately"
    if "innovation" in reasons:
        if corroborated:
            return "P0", "innovation corroborated by " + "; ".join(corroborated)
        return "P1", "innovation not yet corroborated by an affirmative report statement or code" + (
            " (evidence confidence low)" if confidence == "low" else ""
        )
    if "evolution" in reasons:
        return "P1", "architectural evolution"
    if "capability" in reasons:
        return "P1", "capability significance in comparable publisher evaluations"
    if {"comparison", "educational"} & set(reasons):
        return "P2", "comparative or educational value"
    if "research" in reasons:
        return "P3", "research reference (own report)"
    if "variant" in flags:
        return "P4", "related architecture variant"
    if "efficiency" in reasons:
        return "P4", "efficiency signals only"
    rest = [f for f in flags if not f.startswith(("catalogued", "variant"))]
    if rest:
        return "Review", "; ".join(rest)
    return "Excluded", "no selection reason: structure already represented and no supporting signal"


def redundancy(assessments: list[dict], catalog: dict) -> dict[str, str]:
    """Definitive de-duplication uses verified identity only: identical structural config, or equal extracted
    structure when both configs are fully understood. Partly understood look-alikes are related, never removed."""
    out, seen_id, seen_fp = {}, {}, {}
    cat_id = {i["identity"]: r for r, i in catalog.items() if _live(i) and i.get("identity")}
    cat_fp = {
        structural_key(i["fingerprint"]): r for r, i in catalog.items() if _live(i) and i["fingerprint"]["understood"]
    }

    def order(a):
        fp = a["fingerprint"]
        return (fp is None, bool(fp and fp["quantized"]), a.get("created_at") or "9999", a["id"])

    for a in sorted(assessments, key=order):
        if not a["fingerprint"] or "evolution" in a["reasons"]:
            continue
        ident, fp = a.get("identity"), a["fingerprint"]
        key = structural_key(fp) if fp["understood"] else None
        if ident and ident in cat_id and cat_id[ident] != a["id"]:
            out[a["id"]] = f"identical structural config to catalogued {cat_id[ident]}"
        elif key and key in cat_fp and cat_fp[key] != a["id"]:
            out[a["id"]] = f"identical fully-understood architecture to catalogued {cat_fp[key]}"
        elif ident and ident in seen_id:
            out[a["id"]] = f"identical structural config to earlier upload {seen_id[ident]}"
        elif key and key in seen_fp:
            out[a["id"]] = f"identical fully-understood architecture to earlier upload {seen_fp[key]}"
        else:
            if ident:
                seen_id[ident] = a["id"]
            if key:
                seen_fp[key] = a["id"]
    return out


def related_lookalikes(assessments: list[dict]) -> list[dict]:
    """Equal extracted structure without verified identity: pairs to investigate, never merged."""
    groups = {}
    for a in assessments:
        if a["fingerprint"] and not a["fingerprint"]["understood"]:
            groups.setdefault(structural_key(a["fingerprint"]), []).append(a["id"])
    return [
        {"models": sorted(v), "note": "same extracted structure, configs not fully understood: investigate"}
        for v in groups.values()
        if len(v) > 1
    ]


def rank(assessments: list[dict], budget: int) -> dict:
    """Priority, then architecture reasons, then gaps filled, then confidence; popularity only breaks exact ties."""

    def key(a):
        return (
            PRIORITY_ORDER.index(a["priority"]),
            -len([r for r in a["reasons"] if r != "capability"]),
            -len(a["reasons"].get("educational", [])),
            -CONFIDENCE[a["confidence"]],
            -a["likes"],
            -a["downloads"],
            a["id"],
        )

    ordered = sorted(assessments, key=key)
    qualified = [a for a in ordered if a["priority"] in PRIORITY_ORDER[:5]]
    selected, families, skipped = [], set(), []
    for a in qualified:
        if len(selected) == budget:
            break
        if a["family"] in families:
            skipped.append({"id": a["id"], "why": f"family {a['family']} already selected this run"})
            continue
        selected.append(a)
        families.add(a["family"])
    rest = [a for a in qualified if a not in selected]
    picks = []
    for a in selected:
        runner = next((r for r in rest if key(r) > key(a)), None)
        tie = runner is not None and key(runner)[:4] == key(a)[:4]
        picks.append(
            {
                "id": a["id"],
                "priority": a["priority"],
                "basis": a["priority_basis"],
                "reasons": list(a["reasons"]),
                "confidence": a["confidence"],
                "readiness": a["readiness"]["analysis"],
                "runner_up": None
                if runner is None
                else {
                    "id": runner["id"],
                    "priority": runner["priority"],
                    "reasons": list(runner["reasons"]),
                    "decided_by": "popularity tie-break (likes, then downloads)"
                    if tie
                    else "priority and reason strength",
                },
            }
        )
    return {
        "selected": [a["id"] for a in selected],
        "picks": picks,
        "qualified": len(qualified),
        "shortfall": max(0, budget - len(selected)),
        "family_skips": skipped,
        "ordering": [
            {"id": a["id"], "priority": a["priority"], "readiness": a["readiness"]["analysis"]} for a in ordered
        ],
    }


def queues(assessments: list[dict], budget: int) -> dict:
    """Ready for detailed analysis (a method's processing selection) and significant models that first need
    architecture research. Ranked independently, each with its own budget."""
    ready = [a for a in assessments if a["readiness"]["analysis"] == "ready for detailed analysis"]
    research = [a for a in assessments if a["readiness"]["analysis"] != "ready for detailed analysis"]
    return {"analysis": rank(ready, budget), "research": rank(research, budget)}
