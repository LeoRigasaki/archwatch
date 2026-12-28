"""Phase 4.4: four MLA/MoE checkpoints from three publishers through admission, generated YAML and the shared library.

Expected figures come from the primary sources directly (report tables, cards, configs), never from the YAML under
test. Negative tests corrupt the generated specifications, the records and the evidence registries.
"""

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from admission import compile_record  # noqa: E402
from catalog import load_catalog  # noqa: E402
from graph import GraphError  # noqa: E402
from graph_evidence import EvidenceError, select  # noqa: E402
from specgen import dump, generate  # noqa: E402

FIX = ROOT / "checks/fixtures/phase44"
KIMI, V3, V2, MISTRAL = (
    "moonshotai/Kimi-K2-Base",
    "deepseek-ai/DeepSeek-V3-Base",
    "deepseek-ai/DeepSeek-V2-Lite",
    "mistralai/Mistral-Small-4-119B-2603",
)


def record(mid):
    return json.loads((FIX / (mid.replace("/", "__") + ".json")).read_text())


@pytest.fixture(scope="module")
def docs():
    return {mid: generate(record(mid)) for mid in (KIMI, V3, V2, MISTRAL)}


def load(tmp_path, *docs_):
    paths = []
    for i, doc in enumerate(docs_):
        path = tmp_path / f"spec{i}.yaml"
        path.write_text(dump(doc))
        paths.append(path)
    return load_catalog(extra=paths)


def pick(diagrams, mid):
    return next(d for d in diagrams["models"] if d["id"] == mid)


# --- Primary-source figures (report tables, cards), compared with the admitted records ---------------------------


def test_report_and_card_figures():
    k = record(KIMI)["published"]
    # Kimi K2 report §2.3, Table 2 (and card L61–74): 61 layers, 384 experts, 8 active, 1 shared, 64 heads, 1 dense.
    assert (
        k["num_layers"],
        k["moe_num_experts"],
        k["moe_active_experts"],
        k["moe_shared_experts"],
        k["num_attention_heads"],
        k["dense_layers"],
    ) == (61, 384, 8, 1, 64, 1)
    assert k["moe_routing"]["n_group"] == k["moe_routing"]["topk_group"] == 1  # "Expert Grouping: No"
    assert k.get("num_mtp_layers") == 0 and k["released_weights_format"] == "fp8"
    v3 = record(V3)["published"]
    # DeepSeek-V3 report Table / card L96–101: 671B main model, 37B activated, 14B MTP (rounded); 3 dense layers.
    assert round(v3["params_total"] / 1e9) == 671 and v3["dense_layers"] == 3 and v3["num_mtp_layers"] == 1
    assert v3["moe_routing"]["n_group"] == 8 and v3["moe_routing"]["topk_group"] == 4 and v3["moe_num_experts"] == 256
    v2 = record(V2)["published"]
    # DeepSeek-V2 report Appendix B / card L144: no query compression, 2 shared + 64 routed, 6 active, 15.7B / 2.4B.
    assert "mla_q_lora_rank" not in v2 and (
        v2["moe_shared_experts"],
        v2["moe_num_experts"],
        v2["moe_active_experts"],
    ) == (2, 64, 6)
    assert round(v2["params_total"] / 1e8) == 157 and round(v2["params_active"] / 1e8) == 25  # 2.45B, card "2.4B"
    m = record(MISTRAL)["published"]
    # Mistral Small 4 card L47: 119B parameters; config: 36 MLA layers, 128 experts, 4 active, 1 shared, no dense prefix.
    assert round(m["params_total"] / 1e9) == 119 and (
        m["num_layers"],
        m["moe_num_experts"],
        m["moe_active_experts"],
        m["dense_layers"],
    ) == (36, 128, 4, 0)


def test_all_four_are_admitted_with_the_layout_predicted_from_dimensions():
    diagrams = load_catalog()[1]
    for mid in (KIMI, V3, V2, MISTRAL):
        model, drawing = compile_record(record(mid), copy.deepcopy(diagrams))
        assert drawing["p"]["moe_scoring"] == {KIMI: "sigmoid", V3: "sigmoid", V2: "softmax", MISTRAL: "softmax"}[mid]
    # Cache bytes per token (16-bit, main decoder) from the configs: latent, expanded, padded expanded.
    assert compile_record(record(V3), copy.deepcopy(diagrams))[0]["cache_bytes"] == {
        "mla_latent": 2 * (512 + 64) * 61, "expanded_kv": 2 * 128 * (192 + 128) * 61, "expanded_kv_padded": 2 * 128 * (192 + 192) * 61}  # fmt: skip


def test_generated_specifications_choose_the_right_variants(docs):
    sec = lambda mid, slot, i=0: (  # noqa: E731
        docs[mid]["models"][0]["graph"][slot]
        if slot in ("output", "input")
        else docs[mid]["models"][0]["graph"][slot][i]
    )  # noqa: E731
    assert sec(KIMI, "attention")["variant"] == "q_lora" and sec(KIMI, "attention")["features"] == ["yarn"]
    assert sec(KIMI, "ffn", 1)["variant"] == "sigmoid_noaux_tc" and sec(KIMI, "output")["mechanism"] == "decoding"
    assert (
        sec(V3, "ffn", 1)["variant"] == "sigmoid_noaux_tc_grouped" and sec(V3, "output")["mechanism"] == "mtp_decoding"
    )
    assert sec(V2, "attention")["variant"] == "direct_query" and sec(V2, "ffn", 1)["variant"] == "softmax_greedy"
    assert (
        sec(V2, "ffn", 1)["features"] == ["multi_shared"]
        and docs[V2]["models"][0]["replaces"] == record(V2)["source_commit"]
    )
    assert (
        sec(MISTRAL, "attention")["features"] == ["yarn", "llama4_query_scale"]
        and sec(MISTRAL, "ffn", 0)["variant"] == "softmax_topk_norm"
    )
    assert (
        sec(MISTRAL, "input")["mechanism"] == "pixtral_vision" and len(docs[MISTRAL]["models"][0]["graph"]["ffn"]) == 1
    )


def test_combined_candidate_adds_four_models_with_v2_lite_migrated_in_place(tmp_path, docs):
    glm = generate(json.loads((ROOT / "checks/fixtures/zai-org__GLM-4.7-Flash.json").read_text()))
    data, diagrams = load(tmp_path, glm, *docs.values())
    ids = [m["id"] for m in data["models"]]
    approved = [m["id"] for m in load_catalog()[0]["models"]]
    assert len(ids) == len(set(ids)) == len(approved) + 4  # four new models; V2-Lite replaces its entry
    assert ids[: len(approved)] == approved  # V2-Lite keeps its approved position
    v2 = next(m for m in data["models"] if m["id"] == V2)
    assert (
        "graph" in pick(diagrams, V2)
        and v2["menu_rank"] == next(m for m in load_catalog()[0]["models"] if m["id"] == V2)["menu_rank"]
    )
    assert [r["grow"] for r in v2["cache"]["runtimes"]] == [2 * 576 * 27, 2 * 16 * (192 + 128) * 27, 2 * 16 * 384 * 27]
    # YaRN softmax multipliers (0.1 · mscale_all_dim · ln factor + 1)², from the configs.
    attend = lambda mid: next(  # noqa: E731
        n for n in pick(diagrams, mid)["graph"]["sections"]["attention:0"]["nodes"] if n["id"] == "attend"
    )["s"]  # noqa: E731
    assert (
        "1.8133/√192" in attend(KIMI)
        and "1.8739/√192" in attend(V3)
        and "1.5896/√192" in attend(V2)
        and "2.2058/√128" in attend(MISTRAL)
    )


def corrupt(doc, edit):
    doc = copy.deepcopy(doc)
    edit(doc["models"][0])
    return doc


def arch(e):
    return e["architecture"]


@pytest.mark.parametrize(
    ("mid", "name", "edit", "message"),
    [
        (
            V3,
            "grouped routing drawn as ungrouped",
            lambda e: e["graph"]["ffn"][1].__setitem__("variant", "sigmoid_noaux_tc"),
            "n_group",
        ),
        (
            KIMI,
            "ungrouped routing drawn as grouped",
            lambda e: e["graph"]["ffn"][1].__setitem__("variant", "sigmoid_noaux_tc_grouped"),
            "n_group",
        ),
        (
            V3,
            "groups that do not divide the experts",
            lambda e: arch(e)["moe_routing"].__setitem__("n_group", 3),
            "divisible",
        ),
        (V3, "more kept groups than groups", lambda e: arch(e)["moe_routing"].__setitem__("topk_group", 9), "n_group"),
        (
            V2,
            "softmax routing renormalized",
            lambda e: arch(e)["moe_routing"].__setitem__("norm_topk_prob", True),
            "norm",
        ),
        (
            V2,
            "greedy softmax drawn with a bias",
            lambda e: e["graph"]["ffn"][1].__setitem__("variant", "sigmoid_noaux_tc"),
            "scoring",
        ),
        (
            MISTRAL,
            "softmax routing claimed sigmoid",
            lambda e: arch(e).__setitem__("moe_scoring", "sigmoid"),
            "scoring",
        ),
        (
            V2,
            "low-rank query on a direct-query model",
            lambda e: e["graph"]["attention"][0].__setitem__("variant", "q_lora"),
            "mla_q_lora_rank",
        ),
        (
            KIMI,
            "direct query on a low-rank model",
            lambda e: e["graph"]["attention"][0].__setitem__("variant", "direct_query"),
            "missing tensor",
        ),
        (
            V2,
            "two shared experts drawn as one",
            lambda e: e["graph"]["ffn"][1].pop("features"),
            "shared = 2 fails eq 1",
        ),
        (KIMI, "latent cache width", lambda e: arch(e).__setitem__("mla_cached_width_per_token", 512), "latent_out"),
        (
            V3,
            "padded cache bytes",
            lambda e: e["graph"]["cache"]["expect"].__setitem__("expanded_kv_padded", 4997120),
            "incorrect cache calculation",
        ),
        (
            V3,
            "MTP parameter count",
            lambda e: arch(e).__setitem__("params_mtp", arch(e)["params_mtp"] + 1),
            "mtp_params",
        ),
        (
            KIMI,
            "MTP drawn without a stored layer",
            lambda e: e["graph"].__setitem__("output", {"mechanism": "mtp_decoding", "variant": "single_layer"}),
            "params_mtp|num_mtp_layers",
        ),
        (MISTRAL, "YaRN magnitude scaling", lambda e: arch(e)["rope"].__setitem__("mscale", 0.5), "yarn_mscale"),
        (
            MISTRAL,
            "Llama-4 query scale removed from the record",
            lambda e: arch(e)["rope"].pop("llama_4_scaling_beta"),
            "llama_4_scaling_beta",
        ),
        (
            MISTRAL,
            "vision projector width",
            lambda e: arch(e)["block_shapes"]["vision"]["projector"].__setitem__("linear_1.weight", [4096, 2048]),
            "incompatible tensor dimensions",
        ),
        (
            MISTRAL,
            "vision layer count",
            lambda e: arch(e)["block_shapes"]["vision"].__setitem__("layers", 23),
            "vision block",
        ),
        (
            V3,
            "evidence for another node",
            lambda e: e["graph"]["evidence"]["reference"]["lines"].__setitem__("moe.nonexistent", "L1"),
            "unknown node",
        ),
        (
            V2,
            "migration changes an approved value",
            lambda e: arch(e).__setitem__("vocab_size", 102401),
            "migration changes approved architecture",
        ),
    ],
)
def test_corrupted_phase44_specifications_are_rejected(tmp_path, docs, mid, name, edit, message):
    with pytest.raises((GraphError, ValueError), match=message):
        load(tmp_path, corrupt(docs[mid], edit))


# --- Evidence separation ------------------------------------------------------------------------------------------


def test_evidence_is_selected_per_checkpoint_and_never_inherited():
    k = select(KIMI, record(KIMI)["source_commit"], record(KIMI)["published"])
    assert (
        k["entries"]["reference"]["id"] == "kimi-k2-base-shipped@ce72df0"
        and k["entries"]["report"]["id"] == "kimi-k2-report"
    )
    assert "mtp_decoding.verify" not in (k["checkpoint"].get("card") or {}).get(
        "lines", {}
    )  # GLM's card passage stays with GLM
    v3 = select(V3, record(V3)["source_commit"], record(V3)["published"])
    assert (
        v3["entries"]["reference"]["lines"]["moe.groups"] == "L440–457"
        and v3["entries"]["reference"]["lines"]["mla.o"] == "L851"
    )
    assert k["entries"]["reference"]["lines"]["mla.o"] == "L852"  # the same code shape, its own line numbers
    # Shipped code applies to its exact revision only; another revision of the same repository gets no shipped code.
    with pytest.raises(EvidenceError, match="revision"):
        select(KIMI, "0" * 40, record(KIMI)["published"])
    # A report applies only to the checkpoints it lists: an unlisted sibling of DeepSeek-V3-Base gets no report and no
    # shipped code (DeepSeek-V3 itself now has its own pinned evidence, so another revision of it is rejected).
    p = dict(record(V3)["published"])
    s = select("deepseek-ai/DeepSeek-V3-0324", "f" * 40, p)
    assert "report" not in s["entries"] and "reference" not in s["entries"] and s["checkpoint"] == {}
    with pytest.raises(EvidenceError, match="revision"):
        select("deepseek-ai/DeepSeek-V3", "f" * 40, p)
    # Library implementations apply by model type and fields: a dense mistral3 checkpoint gets the Transformers
    # mistral language model, never the MLA mistral4 one; an MLA mistral3 checkpoint gets mistral4.
    dense = select("mistralai/Mistral-Small-3.1-24B-Base-2503", "a" * 40, {"model_type": "mistral3"})["entries"]
    assert dense["reference"]["id"] == "transformers-mistral@c23aa74"
    mla = {"model_type": "mistral3", "mla_kv_lora_rank": 256, "moe_num_experts": 128}
    assert select("mistralai/x", "a" * 40, mla)["entries"]["reference"]["id"] == "transformers-mistral4@c23aa74"


def test_cache_representations_need_applicable_evidence(tmp_path, monkeypatch):
    import graph_evidence as ev

    original = ev.select

    def lying(mid, rev, p, root=ev.ROOT):
        out = original(mid, rev, p, root)
        if mid == MISTRAL:
            out["checkpoint"] = dict(
                out["checkpoint"],
                cache_used_by={
                    **out["checkpoint"]["cache_used_by"],
                    "expanded_kv": {"used_by": "x", "evidence": "reference"},
                },
            )
        return out

    import specgen

    monkeypatch.setattr(specgen, "select", lying, raising=False)
    monkeypatch.setattr(ev, "select", lying)
    with pytest.raises(ValueError, match="no applicable implementation or runtime uses it"):
        generate(record(MISTRAL))


def test_implementation_facts_must_agree_with_the_config():
    r = record(V3)
    r = copy.deepcopy(r)
    r["published"]["moe_routing"]["scoring_func"] = "softmax"
    for c in r["checks"]:
        if c["field"] == "moe_routing":
            c["value"] = r["published"]["moe_routing"]
    with pytest.raises(ValueError, match="moe_scoring"):
        compile_record(r, load_catalog()[1])
