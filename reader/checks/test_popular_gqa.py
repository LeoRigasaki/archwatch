"""Popular-models wave 2: grouped-query-attention checkpoints through the gqa, swiglu and moe_topk mechanisms.

Expectations come from the pinned configs, card lines and raw header inventories (tests/fixtures/real), never from
the generated YAML. Negative tests mutate compiled graphs and records.
"""

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path[:0] = [str(ROOT), str(ROOT / "checks"), str(REPO / "tools")]
import reader_candidate as rc  # noqa: E402
from gqa_oracle import LAYOUTS  # noqa: E402
from graph_inputs import FIX, compiled, record  # noqa: E402

from admission import compile_record, publisher_name, resolve_record  # noqa: E402
from catalog import load_catalog  # noqa: E402
from semantics import SemanticError, validate  # noqa: E402
from specgen import dump, generate  # noqa: E402

WAVE2 = list(LAYOUTS)
CONTEXT = {  # configured (config), advertised wording, card line
    "meta-llama/Meta-Llama-3-8B-Instruct": (8192, "8k", "L245"),
    "Qwen/Qwen3-30B-A3B": (40960, "32,768 natively and", "L36"),
    "Qwen/Qwen3-235B-A22B": (40960, "32,768 natively and", "L34"),
    "Qwen/Qwen3-Coder-30B-A3B-Instruct": (262144, "262,144 natively", "L33"),
    "microsoft/phi-4": (16384, "16K tokens", "L36"),
    "mistralai/Mistral-Small-3.1-24B-Instruct-2503": (131072, "128k", "L66"),
}


@pytest.fixture(scope="module")
def specs():
    return {mid: generate(record(mid)) for mid in WAVE2}


@pytest.mark.parametrize("mid", WAVE2)
def test_context_wording_is_on_the_cited_card_line(specs, mid):
    configured, wording, line = CONTEXT[mid]
    try:
        card = rc.read_file(mid, rc.POPULAR[mid], "README.md").decode().splitlines()
        cfg = rc.config(mid, rc.POPULAR[mid])
    except FileNotFoundError as e:
        pytest.skip(f"needs the checksum-pinned evidence: {e}")
    assert cfg.get("text_config", cfg)["max_position_embeddings"] == configured
    assert wording in card[int(line[1:]) - 1], (mid, line)
    assert specs[mid]["models"][0]["architecture"]["context_length"] == configured


def test_review_items_are_resolved_only_from_independent_evidence():
    qwen = resolve_record(record("Qwen/Qwen3-30B-A3B"))
    assert qwen["review_queue"] == [] and qwen["published"]["context_length"] == 40960
    check = next(c for c in qwen["checks"] if c["field"] == "context_length")
    assert check["resolved_by"].startswith("reader admission (compile_gqa): context_length: configured maximum 40,960")
    phi = resolve_record(record("microsoft/phi-4"))
    assert phi["published"]["layer_pattern_per_layer"] == ["attention"] * 40
    assert record("Qwen/Qwen3-30B-A3B")["review_queue"]  # the stored record is unchanged
    # A context conflict without recorded card wording stays in review.
    r = record("Qwen/Qwen3-30B-A3B")
    r["id"] = "Qwen/unrecorded-checkpoint"
    with pytest.raises(ValueError, match="record the card wording first"):
        resolve_record(r)
    # Any other review item stays in review.
    r = record("Qwen/Qwen3-30B-A3B")
    r["review_queue"][0]["field"] = "num_kv_heads"
    with pytest.raises(ValueError, match="Resolve the verifier review queue"):
        resolve_record(r)


def test_conflicting_output_tying_stays_held():
    """Qwen3-0.6B: config says tied, the checkpoint stores both embed_tokens and lm_head. Not resolvable from
    headers alone (which tensor a runtime uses needs the weights), so admission refuses it."""
    r = json.loads((FIX / "Qwen__Qwen3-0.6B.json").read_text())
    assert any(q["field"] == "tied_embeddings" for q in r["review_queue"])
    with pytest.raises(ValueError):
        compile_record(r, load_catalog()[1])


def test_generated_models_use_the_approved_publisher_names(specs):
    names = {mid: specs[mid]["models"][0]["reader"]["publisher"] for mid in WAVE2}
    assert names == {
        "meta-llama/Meta-Llama-3-8B-Instruct": "Meta",
        "Qwen/Qwen3-30B-A3B": "Alibaba Qwen",
        "Qwen/Qwen3-235B-A22B": "Alibaba Qwen",
        "Qwen/Qwen3-Coder-30B-A3B-Instruct": "Alibaba Qwen",
        "microsoft/phi-4": "Microsoft",
        "mistralai/Mistral-Small-3.1-24B-Instruct-2503": "Mistral AI",
    }
    assert publisher_name("unknown-org/x") == "unknown-org"


# --- semantic mutants for the new rules --------------------------------------------------------------------------


def node(g, sec, nid):
    return next(n for n in g["sections"][sec]["nodes"] if n["id"] == nid)


MUTANTS = [
    ("cache from the unrotated key", "meta-llama/Meta-Llama-3-8B-Instruct",
     lambda g: node(g, "attention:0", "cache")["from"][0].update(n="Keys"), "rotated keys"),
    ("attention skips the cache", "meta-llama/Meta-Llama-3-8B-Instruct",
     lambda g: node(g, "attention:0", "attend")["from"][1].update(n="Values"), "KV cache"),
    ("wrong key-value head count", "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
     lambda g: node(g, "attention:0", "attend")["attrs"].update(kv_heads=4), "KV heads"),
    ("cache width counts keys only", "Qwen/Qwen3-30B-A3B",
     lambda g: node(g, "attention:0", "cache").update(shape=["seq", 512]), "cache width"),
    ("QK-norm removed", "Qwen/Qwen3-235B-A22B",
     lambda g: [g["sections"]["attention:0"]["nodes"].remove(node(g, "attention:0", x)) for x in ("q_norm", "k_norm")]
     and None or [node(g, "attention:0", "q_rope")["from"][0].update(n="Queries"), node(g, "attention:0", "k_rope")["from"][0].update(n="Keys")],
     "QK-norm"),
    ("renormalization dropped", "Qwen/Qwen3-Coder-30B-A3B-Instruct",
     lambda g: node(g, "ffn:0", "normalize").update(op="gather"), "norm_topk_prob"),
    ("fused halves swapped", "microsoft/phi-4",
     lambda g: (node(g, "ffn:0", "gate")["attrs"].update(part=1), node(g, "ffn:0", "up")["attrs"].update(part=0)), "first half"),
]  # fmt: skip


@pytest.mark.parametrize("name,mid,edit,why", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_gqa_mutants_fail_semantic_validation(specs, name, mid, edit, why):
    g, p, facts, cache = compiled(specs, mid)
    g = copy.deepcopy(g)
    edit(g)
    with pytest.raises(SemanticError) as e:
        validate(mid, g, p, facts, cache)
    assert any(why in prob for prob in e.value.problems), e.value.problems


def test_the_candidate_adds_the_wave_two_models(tmp_path, specs):
    paths = []
    for mid, doc in specs.items():
        path = tmp_path / (mid.replace("/", "__") + ".yaml")
        path.write_text(dump(doc))
        paths.append(path)
    data, _ = load_catalog(extra=paths)
    ids = [m["id"] for m in data["models"]]
    base = len(load_catalog()[0]["models"])
    assert len(ids) == len(set(ids)) == base + len(WAVE2) and set(WAVE2) <= set(ids)
