"""Deliberate mutations of the five MLA/MoE specifications, and which validation layer catches each.

  python reader/checks/mutations.py [--json out.json] [--markdown out.md]

Each mutation edits one input the pipeline consumes, at the level where the error would really be made:

  library   the mechanism library (reader/catalog/mechanisms.yaml), a copy
  entry     the generated specification (architecture values, variant choice, evidence block), a copy
  registry  the evidence registries (reader/evidence/), a temporary copy
  compiled  the compiled graph, for wiring errors a library edit cannot express without also breaking the schema

Then it runs the layers independently, each on the mutated input:

  Schema    reader/graph.py compile_graph (library, variants, tensor shapes against the headers, wiring)
  Semantic  reader/semantics.py validate (operation meaning against configuration and code facts)
  Evidence  reader/graph_evidence.py check_graph_evidence (specification evidence equals the registry selection)

A layer that cannot run because an earlier stage failed is reported as "–". The browser column is filled by the
browser oracle (reader/checks/responsive_browser.py) for the mutations it covers; see MUTATION-MATRIX.md.
"""

from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from admission import compile_record  # noqa: E402,F401  (admission must import cleanly)
from catalog import CATALOG, stack  # noqa: E402
from graph import GraphError, compile_graph, load_library  # noqa: E402
from graph_evidence import ROOT as REGISTRY  # noqa: E402
from graph_evidence import EvidenceError, check_graph_evidence, select  # noqa: E402
from semantics import SemanticError, validate  # noqa: E402
from specgen import generate  # noqa: E402

FIX = ROOT / "checks" / "fixtures"
RECORDS = {
    "zai-org/GLM-4.7-Flash": FIX / "zai-org__GLM-4.7-Flash.json",
    "moonshotai/Kimi-K2-Base": FIX / "phase44" / "moonshotai__Kimi-K2-Base.json",
    "deepseek-ai/DeepSeek-V3-Base": FIX / "phase44" / "deepseek-ai__DeepSeek-V3-Base.json",
    "deepseek-ai/DeepSeek-V2-Lite": FIX / "phase44" / "deepseek-ai__DeepSeek-V2-Lite.json",
    "mistralai/Mistral-Small-4-119B-2603": FIX / "phase44" / "mistralai__Mistral-Small-4-119B-2603.json",
}
GLM, KIMI, V3, V2, MISTRAL = RECORDS


def specs():
    out = {}
    for mid, path in RECORDS.items():
        doc = generate(json.loads(path.read_text()))
        out[mid] = (doc["models"][0], doc.get("concepts") or {})
    return out


def concepts():
    return yaml.safe_load(Path(CATALOG).read_text())["concepts"]


# ---------------------------------------------------------------- helpers to edit inputs
def lnode(lib, mech, nid):
    """A node of a mechanism (base nodes, or one a variant/feature adds)."""
    m = lib["mechanisms"][mech]
    for n in m.get("nodes", []):
        if n["id"] == nid:
            return n
    for group in ("variants", "features"):
        for patch in (m.get(group) or {}).values():
            for n in ((patch or {}).get("nodes") or {}).get("add", []) or []:
                if n["id"] == nid:
                    return n
    raise KeyError(f"{mech}.{nid}")


def cnode(g, sec, nid):
    return next(n for n in g["sections"][sec]["nodes"] if n["id"] == nid)


def variant(lib, mech, name):
    return lib["mechanisms"][mech]["variants"][name]


# ---------------------------------------------------------------- the mutations
# (id, group, description, model, level, edit). edit(target) mutates in place; target is the library, the entry,
# the registry directory, or (graph, p, facts, cache) for compiled-level edits.
def _yarn_borrowed(lib):
    # The multiplier computed with another checkpoint's factor (40, DeepSeek) on Mistral's factor-128 configuration.
    lib["mechanisms"]["mla"]["features"]["yarn"]["derived"]["mult"] = ["yarn_mscale_sq", 40, "yarn_mscale_all"]


def _softmax_with_bias(lib):
    # Phase 4.4's well-formed error: the softmax variant keeps the selection-bias node.
    variant(lib, "moe", "softmax_topk_norm")["nodes"]["remove"] = []


def _softmax_with_bias_wired(lib):
    # The same error kept structurally valid: the bias node stays wired between the scores and top-k, its tensor
    # list unchanged (the header has no bias tensor), every label resolvable.
    v = variant(lib, "moe", "softmax_topk_norm")
    v["nodes"]["remove"] = []
    v["nodes"]["patch"]["topk"]["from"] = [{"node": "bias"}]
    v["derived"] = {"uses_bias": 1}
    bias = lnode(lib, "moe", "bias")
    bias.update(text="Add the selection bias.", sub="selection only", tags=["moe"])
    bias.pop("example", None)


def _bias_on_gates(lib):
    lnode(lib, "moe", "normalize")["from"][1]["node"] = "bias"


def _shared_in_series(lib):
    lnode(lib, "moe", "shared_expert")["from"] = [{"node": "wsum"}]
    lnode(lib, "moe", "add")["from"] = [{"node": "shared_expert"}, {"node": "shared_expert", "route": "down"}]


def _sequential_gate_up(lib):
    lnode(lib, "swiglu", "up")["from"] = [{"node": "gate"}]


def _expanded_from_latent_projection(lib):
    lnode(lib, "mla", "kv_b")["from"] = [{"node": "kv_a"}]


def _unrotated_query(lib):
    attend = lnode(lib, "mla", "attend")
    attend["from"][0] = dict(attend["from"][0], node="q_b")


def _missing_latent_norm(lib):
    lnode(lib, "mla", "cache")["from"][0] = dict(lnode(lib, "mla", "cache")["from"][0], node="kv_a")


def _hidden_from_logits_wired(lib):
    # Structurally valid: hnorm reads the output head (vocabulary logits) along a track, as Phase 4.4's drawing implied.
    lnode(lib, "mtp_decoding", "hnorm")["from"] = [
        {"node": "out_head", "route": {"track": 1.5}, "label": "logits", "optional": True}
    ]


def _scale_before_rope_wired(lib):
    # Structurally valid: the query scale moved between the query heads and RoPE.
    lnode(lib, "mla", "q_scale")["from"] = [{"node": "q_b"}]
    mla = lib["mechanisms"]["mla"]["features"]["llama4_query_scale"]
    mla["nodes"].setdefault("patch", {})["q_rope"] = {"from": [{"node": "q_scale"}]}
    first = {k: v for k, v in mla["nodes"]["patch"]["attend"]["from"][0].items() if k != "route"}
    mla["nodes"]["patch"]["attend"]["from"][0] = dict(first, node="q_rope")


def _missing_residual_wired(lib):
    # Structurally valid: the FFN residual add removed; the down projection is the layer output.
    m = lib["mechanisms"]["pixtral_layer"]
    m["nodes"] = [n for n in m["nodes"] if n["id"] != "add2"]
    lnode(lib, "pixtral_layer", "down")["output"] = "{v_hidden}"


def _hidden_from_logits(lib):
    lnode(lib, "mtp_decoding", "hnorm")["from"][0] = dict(
        lnode(lib, "mtp_decoding", "hnorm")["from"][0], node="out_head"
    )


def _concat_order(lib):
    lnode(lib, "mtp_decoding", "concat")["attrs"]["order"] = ["hnorm", "enorm"]


def _vision_add(lib):
    lnode(lib, "pixtral_vision", "insert").update(op="add", icon="add")


def _vision_icon_swap(lib):
    # Only the glyph changes: the operation stays a replacement, the drawing shows an addition.
    lnode(lib, "pixtral_vision", "insert")["icon"] = "add"


def _vision_causal(lib):
    lnode(lib, "pixtral_layer", "attend")["attrs"]["mask"] = "causal"


def _residual_from_norm(lib):
    lnode(lib, "pixtral_layer", "add1")["from"][1] = {"node": "attn_norm"}


def _missing_residual(lib):
    lnode(lib, "pixtral_layer", "add2")["from"] = [{"node": "down"}, {"node": "down", "route": "down"}]


def _norm_after_attention(lib):
    lnode(lib, "pixtral_layer", "ffn_norm")["from"] = [{"node": "o"}]


def _scale_before_rope(lib):
    q = lnode(lib, "mla", "q_scale")
    q["from"][0] = dict(q["from"][0], node="q_b")


def _registry_line(root):
    p = root / "implementations.yaml"
    p.write_text(p.read_text().replace("mla.kv_b: L837", "mla.kv_b: L838", 1))


def _registry_wrong_revision(root):
    p = root / "checkpoints" / "deepseek-ai__DeepSeek-V3-Base.yaml"
    p.write_text(p.read_text().replace("afb92e1fa402c2be2a9eb085312bb02e0384d6c7", "0" * 40, 1))


def _registry_report_applies_to_other(root):
    p = root / "reports.yaml"
    p.write_text(p.read_text().replace("deepseek-ai/DeepSeek-V3-Base@afb92e1fa402c2be2a9eb085312bb02e0384d6c7",
                                       "deepseek-ai/DeepSeek-V2-Lite@604d5664dddd88a0433dbae533b7fe9472482de0", 1))  # fmt: skip


def _registry_runtime_claim(root):
    p = root / "runtimes.yaml"
    p.write_text(p.read_text().replace("mtp_concat_order: {value: [embedding, hidden], lines: deepseek_mtp.py L119–123}",
                                       "mtp_concat_order: {value: [hidden, embedding], lines: deepseek_mtp.py L119–123}", 1))  # fmt: skip


def _entry_unpinned(e):
    ev = e["graph"]["evidence"]["reference"]
    ev["url"] = ev["url"].replace("afb92e1fa402c2be2a9eb085312bb02e0384d6c7", "main")


def _entry_borrowed(e):
    e["graph"]["evidence"]["reference"]["url"] = e["graph"]["evidence"]["reference"]["url"].replace(
        "deepseek-ai/DeepSeek-V2-Lite/blob/604d5664dddd88a0433dbae533b7fe9472482de0",
        "deepseek-ai/DeepSeek-V3-Base/blob/afb92e1fa402c2be2a9eb085312bb02e0384d6c7",
    )


def _entry_wrong_source(e):
    e["graph"]["evidence"]["reference"]["title"] = "Transformers modeling_deepseek_v3.py (pinned)"


def _entry_missing_evidence(e):
    e["graph"]["evidence"].pop("runtime")


def _entry_anchor(e):
    e["graph"]["evidence"]["reference"]["lines"]["mla.attend"] = "L1"


C = "compiled"
MUTATIONS = [
    # MLA
    ("mla-missing-latent-norm", "MLA", "cache reads the raw latent (no KV norm)", V3, "library", _missing_latent_norm),
    ("mla-query-variant", "MLA", "direct-query checkpoint drawn with a query latent", V2, "entry",
     lambda e: e["graph"]["attention"][0].update(variant="q_lora")),
    ("mla-rotary-width", "MLA", "query RoPE rotates 32 of 64 rotary coordinates", KIMI, C,
     lambda g, p, f, c: cnode(g, "attention:0", "q_rope")["attrs"].update(rotated=32)),
    ("mla-expanded-source", "MLA", "keys/values expanded from the uncached latent projection", V3, "library",
     _expanded_from_latent_projection),
    ("mla-attention-input", "MLA", "attention reads the unrotated query", V3, "library", _unrotated_query),
    ("mla-attention-output", "MLA", "attention output drawn qk-wide (192) instead of v-wide (128)", V3, C,
     lambda g, p, f, c: cnode(g, "attention:0", "attend").update(shape=["seq", 128, 192])),
    # MoE
    ("moe-scoring", "MoE", "sigmoid checkpoint drawn with softmax scores", KIMI, "entry",
     lambda e: e["graph"]["ffn"][1].update(variant="softmax_topk_norm")),
    ("moe-softmax-bias", "MoE", "softmax routing with a selection bias (Phase 4.4 well-formed error)", MISTRAL, "library",
     _softmax_with_bias),
    ("moe-softmax-bias-wired", "MoE", "softmax routing with a wired selection bias, structurally valid", MISTRAL, "library",
     _softmax_with_bias_wired),
    ("moe-bias-on-gates", "MoE", "gates gathered from the biased scores", GLM, "library", _bias_on_gates),
    ("moe-active-count", "MoE", "top-k keeps 6 instead of 8", V3, C,
     lambda g, p, f, c: cnode(g, "ffn:1", "topk").update(shape=["seq", 6])),
    ("moe-group-count", "MoE", "keeps 3 of 8 groups instead of 4", V3, C,
     lambda g, p, f, c: cnode(g, "ffn:1", "groups")["attrs"].update(keep=3)),
    ("moe-group-ranking", "MoE", "groups ranked by their maximum instead of the top-2 sum", V3, C,
     lambda g, p, f, c: cnode(g, "ffn:1", "groups")["attrs"].update(rank="max")),
    ("moe-normalization", "MoE", "non-renormalized checkpoint drawn renormalized", V2, "entry",
     lambda e: e["graph"]["ffn"][1].update(variant="softmax_topk_norm")),
    ("moe-scale", "MoE", "routing scale 2.5 drawn as 2.827", V3, C,
     lambda g, p, f, c: cnode(g, "ffn:1", "scale")["attrs"].update(factor=2.827)),
    ("moe-shared-missing", "MoE", "shared expert removed", GLM, C,
     lambda g, p, f, c: (g["sections"]["ffn:1"]["nodes"].remove(cnode(g, "ffn:1", "shared_expert")),
                         cnode(g, "ffn:1", "add")["from"].pop(1))),
    ("moe-shared-duplicated", "MoE", "shared expert drawn twice", KIMI, C,
     lambda g, p, f, c: g["sections"]["ffn:1"]["nodes"].append(dict(copy.deepcopy(cnode(g, "ffn:1", "shared_expert")), id="shared2", n="Shared expert 2"))),
    ("moe-shared-series", "MoE", "shared expert in series after the routed sum", V3, "library", _shared_in_series),
    ("moe-fused-width", "MoE", "two fused shared experts drawn 1,408 wide instead of 2,816", V2, C,
     lambda g, p, f, c: cnode(g, "ffn:1", "shared_expert")["attrs"].update(width=1408)),
    # Position scaling
    ("pos-yarn-multiplier", "Position", "YaRN multiplier from another checkpoint's factor", MISTRAL, "library", _yarn_borrowed),
    ("pos-yarn-rounded", "Position", "YaRN multiplier rounded to 4 places", V3, C,
     lambda g, p, f, c: cnode(g, "attention:0", "attend")["attrs"].update(softmax_mult=round(cnode(g, "attention:0", "attend")["attrs"]["softmax_mult"], 4))),
    ("pos-original-context", "Position", "original window 4,096 changed to 8,192", V3, "entry",
     lambda e: e["architecture"]["rope"]["scaling"].update(original_max_position_embeddings=8192)),
    ("pos-scaling-params", "Position", "mscale_all_dim 0.707 changed to 1.0 (mscale kept)", V2, "entry",
     lambda e: e["architecture"]["rope"]["scaling"].update(mscale_all_dim=1.0)),
    ("pos-query-scale-beta", "Position", "query position scale β 0.1 drawn as 0.2", MISTRAL, C,
     lambda g, p, f, c: cnode(g, "attention:0", "q_scale")["attrs"].update(beta=0.2)),
    ("pos-query-scale-placement", "Position", "query scale applied before RoPE", MISTRAL, "library", _scale_before_rope),
    ("pos-query-scale-placement-wired", "Position", "query scale moved before RoPE, structurally valid", MISTRAL, "library",
     _scale_before_rope_wired),
    # Residual and FFN
    ("ffn-missing-residual", "Residual/FFN", "encoder layer's second residual removed", MISTRAL, "library", _missing_residual),
    ("ffn-missing-residual-wired", "Residual/FFN", "encoder FFN residual removed, structurally valid", MISTRAL, "library",
     _missing_residual_wired),
    ("ffn-residual-source", "Residual/FFN", "residual taken from the attention norm", MISTRAL, "library", _residual_from_norm),
    ("ffn-norm-placement", "Residual/FFN", "FFN norm reads the attention output, not the residual sum", MISTRAL, "library", _norm_after_attention),
    ("ffn-sequential-gate-up", "Residual/FFN", "up projection fed by the gate projection", V3, "library", _sequential_gate_up),
    ("ffn-activation", "Residual/FFN", "activation applied to the up projection", KIMI, C,
     lambda g, p, f, c: (cnode(g, "ffn:0", "act")["from"][0].update(n="Up proj"),
                         cnode(g, "ffn:0", "mul")["from"][1].update(n="Gate proj"))),
    ("ffn-width", "Residual/FFN", "multiply drawn at the hidden width", GLM, C,
     lambda g, p, f, c: cnode(g, "ffn:0", "mul").update(shape=["seq", 2048])),
    # MTP
    ("mtp-hidden-from-logits", "MTP", "hidden state sourced from the output head", V3, "library", _hidden_from_logits),
    ("mtp-hidden-from-logits-wired", "MTP", "hidden state sourced from the logits, structurally valid", GLM, "library",
     _hidden_from_logits_wired),
    ("mtp-missing-embedding", "MTP", "next-token embedding removed", GLM, C,
     lambda g, p, f, c: (cnode(g, "output", "enorm")["from"][0].update(n="Next token"),
                         g["sections"]["output"]["nodes"].remove(cnode(g, "output", "embed")))),
    ("mtp-concat-width", "MTP", "concatenation drawn hidden-wide", V3, C,
     lambda g, p, f, c: cnode(g, "output", "concat").update(shape=["seq", 7168])),
    ("mtp-concat-order", "MTP", "concatenation order [h, e] (the report's) drawn as the runtime's", V3, "library", _concat_order),
    ("mtp-missing-head", "MTP", "auxiliary head removed", GLM, C,
     lambda g, p, f, c: (cnode(g, "output", "verify")["from"][0].update(n="MTP layer"),
                         g["sections"]["output"]["nodes"].remove(cnode(g, "output", "head")))),
    ("mtp-as-main-layer", "MTP", "MTP layer appended to the main decoder schedule", V3, C,
     lambda g, p, f, c: g["layers"].append(list(g["layers"][-1]))),
    ("mtp-added", "MTP", "MTP decoding drawn for a checkpoint without MTP", KIMI, "entry",
     lambda e: e["graph"].update(output={"mechanism": "mtp_decoding", "variant": "single_layer"})),
    # Vision
    ("vision-add", "Vision", "image features added instead of replacing image tokens", MISTRAL, "library", _vision_add),
    ("vision-icon-swap", "Vision", "replacement drawn with the add glyph (operation unchanged)", MISTRAL, "library", _vision_icon_swap),
    ("vision-patch", "Vision", "patch size 14 changed to 16", MISTRAL, "entry",
     lambda e: e["architecture"].update(vision_patch_size=16)),
    ("vision-merge", "Vision", "merge factor 2 drawn as 3", MISTRAL, C,
     lambda g, p, f, c: cnode(g, "input", "merge")["attrs"].update(factor=3)),
    ("vision-projector", "Vision", "projector output drawn at the vision width", MISTRAL, C,
     lambda g, p, f, c: cnode(g, "input", "projector").update(shape=["image_tokens", 1024])),
    ("vision-layers", "Vision", "24 encoder layers drawn as 32", MISTRAL, C,
     lambda g, p, f, c: cnode(g, "input", "encoder")["attrs"].update(layers=32)),
    ("vision-causal", "Vision", "encoder attention drawn causal", MISTRAL, "library", _vision_causal),
    # Evidence
    ("ev-missing", "Evidence", "runtime evidence removed from the specification", V3, "entry", _entry_missing_evidence),
    ("ev-wrong-revision", "Evidence", "checkpoint registry names another revision", V3, "registry", _registry_wrong_revision),
    ("ev-unpinned", "Evidence", "implementation URL points at a branch", V3, "entry", _entry_unpinned),
    ("ev-report-applicability", "Evidence", "the V3 report listed for V2-Lite", V2, "registry", _registry_report_applies_to_other),
    ("ev-wrong-source", "Evidence", "implementation title names another file", V3, "entry", _entry_wrong_source),
    ("ev-runtime-claim", "Evidence", "runtime registry claims the report's [h, e] order", V3, "registry", _registry_runtime_claim),
    ("ev-anchor", "Evidence", "attention line anchor changed in the specification", V3, "entry", _entry_anchor),
    ("ev-anchor-registry", "Evidence", "registry line anchor shifted by one", V2, "registry", _registry_line),
    ("ev-borrowed", "Evidence", "implementation evidence borrowed from another checkpoint", V2, "entry", _entry_borrowed),
    # Context and memory
    ("mem-cache-width", "Context/memory", "cache drawn 512 wide (rotary key omitted)", V3, C,
     lambda g, p, f, c: [r.update(grow=2 * 512 * 61) for r in c["runtimes"] if r["representation"] == "mla_latent"]),
    ("mem-cache-dtype", "Context/memory", "cache bytes at 32 bits", KIMI, C,
     lambda g, p, f, c: [r.update(grow=r["grow"] * 2) for r in c["runtimes"]]),
    ("mem-layer-multiplier", "Context/memory", "cache counted over 62 layers (MTP included)", V3, C,
     lambda g, p, f, c: [r.update(grow=r["grow"] // 61 * 62) for r in c["runtimes"]]),
]  # fmt: skip


def run_one(mutation, base, all_concepts, library):
    mid_, group, desc, mid, level, edit = mutation
    entry, extra_concepts = copy.deepcopy(base[mid][0]), base[mid][1]
    lib = copy.deepcopy(library)
    registry = REGISTRY
    tmp = None
    if level == "library":
        edit(lib)
    elif level == "entry":
        edit(entry)
    elif level == "registry":
        tmp = Path(tempfile.mkdtemp(prefix="archwatch-mutation-"))
        registry = tmp / "evidence"
        shutil.copytree(REGISTRY, registry)
        edit(registry)
    result = {"id": mid_, "group": group, "mutation": desc, "model": mid, "level": level}
    p = stack(copy.deepcopy(entry["architecture"]))
    p.setdefault("config_file", "config.json")
    compiled = derived = None
    try:
        compiled, derived = compile_graph(
            entry["graph"], p, concepts={**all_concepts, **extra_concepts}, library=lib, model_id=mid
        )
        result["schema"] = "pass"
    except (GraphError, KeyError, TypeError, ValueError) as e:
        result["schema"] = "caught"
        result["schema_reason"] = str(e).splitlines()[0][:220]
    try:
        facts = select(mid, entry["revision"], p, registry)["facts"]
        fact_error = None
    except EvidenceError as e:
        facts, fact_error = {}, str(e)
    if compiled is not None:
        cache = copy.deepcopy(derived["cache"])
        if level == C:
            compiled = copy.deepcopy(compiled)
            edit(compiled, p, facts, cache)
        try:
            validate(mid, compiled, p, facts, cache)
            result["semantic"] = "pass"
        except SemanticError as e:
            result["semantic"] = "caught"
            result["semantic_reason"] = e.problems[0][:220]
    else:
        result["semantic"] = "–"
    try:
        if fact_error:
            raise EvidenceError(fact_error)
        check_graph_evidence(mid, entry["revision"], p, entry["graph"].get("evidence") or {}, registry)
        result["evidence"] = "pass"
    except EvidenceError as e:
        result["evidence"] = "caught"
        result["evidence_reason"] = str(e)[:220]
    if tmp:
        shutil.rmtree(tmp)
    layers = [k for k in ("schema", "semantic", "evidence") if result.get(k) == "caught"]
    result["caught_by"] = layers
    result["result"] = "caught" if layers else "NOT CAUGHT"
    return result


def run_all():
    base, library, all_concepts = specs(), load_library(), concepts()
    return [run_one(m, base, all_concepts, library) for m in MUTATIONS]


def baseline():
    """The unmutated specifications must pass every layer (the positive cases)."""
    base, library, all_concepts = specs(), load_library(), concepts()
    out = {}
    for mid, (entry, extra) in base.items():
        p = stack(copy.deepcopy(entry["architecture"]))
        p.setdefault("config_file", "config.json")
        compiled, derived = compile_graph(
            entry["graph"], p, concepts={**all_concepts, **extra}, library=library, model_id=mid
        )
        validate(mid, compiled, p, select(mid, entry["revision"], p)["facts"], derived["cache"])
        check_graph_evidence(mid, entry["revision"], p, entry["graph"]["evidence"])
        out[mid] = "pass"
    return out


def markdown(rows, browser=None):
    browser = browser or {}
    lines = [
        "| Mutation | Model | Level | Schema | Semantic | Evidence | Browser | Result |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        b = browser.get(r["id"], "not run")
        lines.append(f"| {r['group']}: {r['mutation']} (`{r['id']}`) | {r['model'].split('/')[1]} | {r['level']} | "
                     f"{r['schema']} | {r['semantic']} | {r['evidence']} | {b} | {r['result']} |")  # fmt: skip
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    rows = run_all()
    args = sys.argv[1:]
    if "--json" in args:
        Path(args[args.index("--json") + 1]).write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
    if "--markdown" in args:
        Path(args[args.index("--markdown") + 1]).write_text(markdown(rows))
    for r in rows:
        print(f"{r['result']:10} {'+'.join(r['caught_by']) or '-':24} {r['id']}")
    sys.exit(0 if all(r["caught_by"] for r in rows) else 1)
