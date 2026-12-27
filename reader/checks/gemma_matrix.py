"""Evidence matrix by checkpoint for the Gemma qualification set (popular-models wave 3).

  python reader/checks/gemma_matrix.py <output-dir>

Every number comes from the pinned inputs (qualification_inputs: checksummed record, config, header inventory) through
the independent family oracle (gemma_family_oracle). Written here by hand: the card quotations with their lines, the
grouping, and each group's qualification status and open items. Writes gemma-evidence-matrix.json and .md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from gemma_family_oracle import compare, layer_dims, text_config
from qualification_inputs import manifest, raw, rc, record, record_path

CODE = "Transformers c23aa74"
# Card rows, quoted with their lines in each checkpoint's own pinned README.md.
CARD = {
    "google/gemma-4-31B-it": {"total": ("30.7B", "L55, column 31B"), "layers": ("60", "L56"), "window": ("1024 tokens", "L57"), "context": ("256K tokens", "L58")},
    "google/gemma-4-12B-it": {"total": ("11.95B", "L58, column 12B"), "layers": ("48", "L59"), "window": ("1024 tokens", "L60"), "context": ("256K tokens", "L61")},
    "google/gemma-4-26B-A4B-it": {"total": ("25.2B", "L72"), "active": ("3.8B", "L73"), "layers": ("30", "L74"), "window": ("1024 tokens", "L75"), "context": ("256K tokens", "L76")},
    "google/gemma-4-E4B-it": {"total": ("4.5B effective (8B with embeddings)", "L55, column E4B"), "layers": ("42", "L56"), "window": ("512 tokens", "L57"), "context": ("128K tokens", "L58")},
    "google/gemma-4-E2B-it": {"total": ("2.3B effective (5.1B with embeddings)", "L55, column E2B"), "layers": ("35", "L56"), "window": ("512 tokens", "L57"), "context": ("128K tokens", "L58")},
    "google/gemma-3-27b-it": {"context": ("128K tokens for the 4B, 12B, and 27B sizes", "L53")},
    "google/gemma-3-270m": {"context": ("32K tokens for the 1B and 270M sizes", "L58")},
}  # fmt: skip
QUALIFIED = (
    "qualified in qualification mode (oracle, semantic, evidence, cache and browser checks pass); not publishable"
)
GROUPS = {
    "A · Gemma 4 dense, k_eq_v": {
        "models": ["google/gemma-4-31B-it", "google/gemma-4-12B-it"],
        "status": QUALIFIED,
        "shared": "gemma4_attention (sliding, global_k_eq_v), GeGLU, sandwich layer with layer_scalar, tied scaled "
        "embedding, logit soft-cap, windowed KV cache; modeling_gemma4_unified.py repeats the attention, MLP, norms "
        "and embedding statement for statement",
        "open": [
            "publication: gemma4 is held (decision pending; the proposed 31B exception is not applied); gemma4_unified is not held but stays in qualification mode",
            "12B card “11.95B” (L58) is the stored total truncated to two decimals (11,959,730,224), not rounded",
        ],
    },
    "B · Gemma 4 + parallel MoE": {
        "models": ["google/gemma-4-26B-A4B-it"],
        "status": QUALIFIED,
        "shared": "group A attention and layer; new: parallel_moe (a block with a second input, the residual from "
        "before the pre-FFN norm, drawn as an extra wire in the layer row)",
        "open": [
            "router: weightless RMSNorm × router.scale × hidden^-0.5 → logits → softmax → top-8 → renormalize → × "
            "per_expert_scale (modeling_gemma4.py L1298–1318); experts: fused gate_up_proj (L1254–1255, L1276–1278)",
            "publication: gemma4 is held",
        ],
    },
    "C · Gemma 4 E-series (per-layer inputs, KV reuse)": {
        "models": ["google/gemma-4-E4B-it", "google/gemma-4-E2B-it"],
        "status": QUALIFIED,
        "shared": "group A attention body, GeGLU, sandwich norms, layer_scalar; new: global variant without k_eq_v, "
        "kv_reuse / kv_store features (explicit producer layer per reuse section), per_layer_input branch (a third "
        "residual branch), per-layer input embedding, double-wide GeGLU on reuse layers (E2B)",
        "open": [
            "the checkpoints store k_proj, v_proj and k_norm for every reuse layer; the implementation discards them on "
            "load (L1574–1579); they are counted as stored elements, not as runtime-used parameters",
            "the card does not define “effective”: without the per-layer embedding, E2B gives 2,279,759,104 "
            "(card 2.3B) but E4B gives 4,644,441,088 against the card's 4.5B (L55) — not reproduced, not explained",
            "publication: gemma4 is held",
        ],
    },
    "D · Gemma 3": {
        "models": ["google/gemma-3-27b-it", "google/gemma-3-270m"],
        "status": QUALIFIED,
        "shared": "sandwich layer without a scalar (sandwich_residual_plain), q/k RMSNorm, GeGLU, windowed KV cache; "
        "new: scaled_sliding / scaled_global / scaled_global_linear variants (scale query_pre_attn_scalar^-0.5, no "
        "value norm, linear RoPE ×8 on global layers only for the 27B)",
        "open": [
            "the 27B configuration omits layer_types, RoPE bases, vocabulary, activation and context; the record now uses "
            "the Gemma3TextConfig defaults and says so in each fact's evidence (configuration_gemma3.py L73–111)",
            "the 27B's last two layers are sliding; nothing assumes the last layer is global",
            "the approved Reader draws google/gemma-3-1b-pt with its hand-written renderer; gemma3 is not held",
        ],
    },
}


def row(mid):
    config, headers = raw(mid)
    r, t, o = record(mid), text_config(config), compare(config, headers)
    types = o["layer_types"]
    widths = {}
    for kind in ("sliding_attention", "full_attention"):
        if kind in types:
            d, kv, k_eq_v = layer_dims(t, types.index(kind))
            widths[kind] = {"head": d, "kv_heads": kv, "values_from_keys": k_eq_v}
    entry = manifest()[record_path(mid).name]
    group = next(g for g, v in GROUPS.items() if mid in v["models"])
    return {
        "checkpoint": f"{mid}@{rc.QUALIFICATION[mid]}",
        "group": group,
        "model_type": r["published"].get("model_type"),
        "license": json.loads((rc.folder(mid, rc.QUALIFICATION[mid]) / "repo_info.json").read_text()).get("license"),
        "pins": {"record_sha256": entry["sha256"], "fixture_manifest_sha256": entry["fixture_manifest_sha256"]},
        "oracle": {
            "text_tensors_exact": o["matches"],
            "text_tensors": o["predicted_text"],
            "non_text": o["split"]["non_text"],
        },
        "schedule": {
            "layers": len(types),
            "sliding": types.count("sliding_attention"),
            "global": types.count("full_attention"),
            "last_layer_global": types[-1] == "full_attention",
            "from_config": "layer_types" in t,
        },  # fmt: skip
        "attention": {"query_heads": t["num_attention_heads"], **widths, "window": t["sliding_window"]},
        "kv_sharing": {
            "reuse_layers": len(o["reuse_layers"]),
            "first_reuse": o["reuse_layers"][0] if o["reuse_layers"] else None,
            "store_layers": o["store_layers"],
        },  # fmt: skip
        "ffn": {
            "intermediate": t["intermediate_size"],
            "double_wide_on_reuse": bool(t.get("use_double_wide_mlp")) and bool(o["reuse_layers"]),
            **(
                {"experts": t["num_experts"], "top_k": t["top_k_experts"], "expert_width": t["moe_intermediate_size"]}
                if t.get("enable_moe_block")
                else {}
            ),
            "per_layer_input": t.get("hidden_size_per_layer_input") or 0,
        },  # fmt: skip
        "cache_bytes_per_token": o["cache"],
        "parameters": o["split"],
        "configured_context": t.get("max_position_embeddings", 131_072),
        "card": CARD.get(mid, {}),
    }


def markdown(rows):
    out = ["# Gemma qualification — evidence matrix by checkpoint", "",
           f"All numbers from the pinned record, config and header inventory (checksums in "
           f"reader/checks/fixtures/qualification/MANIFEST.json) through reader/checks/gemma_family_oracle.py; code "
           f"rules from {CODE}. Card quotations with their own README lines.", ""]  # fmt: skip
    for g, v in GROUPS.items():
        out += [
            f"## Group {g}",
            "",
            f"**Status:** {v['status']}",
            "",
            f"**Shared verified mechanisms:** {v['shared']}",
            "",
        ]
        if v["open"]:
            out += ["**Open items:**", *[f"- {x}" for x in v["open"]], ""]
        out += ["| | " + " | ".join(m.split("/")[1] for m in v["models"]) + " |", "|---" * (len(v["models"]) + 1) + "|"]
        rs = [rows[m] for m in v["models"]]

        def line(label, f):
            out.append(f"| {label} | " + " | ".join(f(x) for x in rs) + " |")

        line("revision", lambda x: x["checkpoint"].split("@")[1][:12])
        line("model type / licence", lambda x: f"{x['model_type']} / {x['license']}")
        line(
            "text tensors predicted from config",
            lambda x: (
                f"{x['oracle']['text_tensors']:,} — {'exact' if x['oracle']['text_tensors_exact'] else 'MISMATCH'}"
            ),
        )
        line(
            "non-text stored (not drawn)",
            lambda x: ", ".join(f"{k} {v:,}" for k, v in x["oracle"]["non_text"].items()) or "none",
        )
        line(
            "schedule",
            lambda x: (
                f"{x['schedule']['layers']} = {x['schedule']['sliding']} sliding + {x['schedule']['global']} global; last global: {x['schedule']['last_layer_global']}"
                + ("" if x["schedule"]["from_config"] else " (default pattern)")
            ),
        )
        line(
            "sliding: head × KV heads",
            lambda x: (
                f"{x['attention']['sliding_attention']['head']} × {x['attention']['sliding_attention']['kv_heads']}, window {x['attention']['window']:,}"
            ),
        )
        line(
            "global: head × KV heads",
            lambda x: (
                f"{x['attention']['full_attention']['head']} × {x['attention']['full_attention']['kv_heads']}"
                + (", values = keys" if x["attention"]["full_attention"]["values_from_keys"] else "")
            ),
        )
        line(
            "KV reuse",
            lambda x: (
                f"{x['kv_sharing']['reuse_layers']} layers from layer {x['kv_sharing']['first_reuse']}; store {x['kv_sharing']['store_layers']}"
                if x["kv_sharing"]["reuse_layers"]
                else "none"
            ),
        )
        line(
            "FFN",
            lambda x: (
                f"GeGLU {x['ffn']['intermediate']:,}"
                + (" (×2 on reuse layers)" if x["ffn"]["double_wide_on_reuse"] else "")
                + (
                    f" ‖ MoE {x['ffn']['top_k']} of {x['ffn']['experts']} × {x['ffn']['expert_width']}"
                    if "experts" in x["ffn"]
                    else ""
                )
                + (f"; per-layer input {x['ffn']['per_layer_input']}" if x["ffn"]["per_layer_input"] else "")
            ),
        )
        line(
            "cache B/token (grow · windowed ≤ window)",
            lambda x: (
                f"{x['cache_bytes_per_token']['grow']:,} · {x['cache_bytes_per_token']['windowed']:,} ≤ {x['cache_bytes_per_token']['window']:,}"
            ),
        )
        line("stored total", lambda x: f"{x['parameters']['stored_total']:,}")
        line("text decoder stored", lambda x: f"{x['parameters']['text_stored']:,}")
        line("buffers (layer_scalar)", lambda x: f"{x['parameters']['buffers']:,}")
        line("stored but dropped by the code", lambda x: f"{x['parameters']['stored_unused_by_implementation']:,}")
        line("text learned, used", lambda x: f"{x['parameters']['text_learned_used']:,}")
        line(
            "active per token / without per-layer embedding",
            lambda x: (
                f"{x['parameters']['text_active_per_token']:,} active"
                if "text_active_per_token" in x["parameters"]
                else f"{x['parameters']['text_without_per_layer_embedding']:,} w/o PLE"
                if "text_without_per_layer_embedding" in x["parameters"]
                else "—"
            ),
        )
        line("configured context", lambda x: f"{x['configured_context']:,}")
        line("card", lambda x: "; ".join(f"{k} “{v[0]}” ({v[1]})" for k, v in x["card"].items()) or "—")
        out.append("")
    return "\n".join(out) + "\n"


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    rows = {mid: row(mid) for mid in rc.QUALIFICATION}
    (out / "gemma-evidence-matrix.json").write_text(
        json.dumps({"groups": GROUPS, "checkpoints": rows}, indent=1, ensure_ascii=False) + "\n"
    )
    (out / "gemma-evidence-matrix.md").write_text(markdown(rows))
    print(out / "gemma-evidence-matrix.md")
    return rows


if __name__ == "__main__":
    main(Path(sys.argv[1]))
