"""Model Selection V2: legacy parity, extraction regressions, priorities, families, evidence safety, replay.

No network: synthetic configs, tracked pipeline records and committed real-format fixtures only.
"""

import copy
import json
import random
import sys
import urllib.error
from collections import Counter
from datetime import datetime
from email.message import Message
from pathlib import Path
from types import SimpleNamespace

import pytest

from archwatch import evidence, selection, watcher

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
W = watcher.load_policy(ROOT / "config/watcher.yaml")
P = selection.load_policy(ROOT / "config/selection.yaml")
NOW = "2026-12-23T00:00:00+00:00"
EMPTY_COV = {"gaps": {}, "pairs": []}


def record_values(name):
    rec = json.loads((ROOT / f"data/models/{name}.json").read_text())
    return {k: v["value"] for k, v in rec["facts"].items()}, {k: v["evidence"] for k, v in rec["facts"].items()}, rec


def legacy_select(admitted, policy):
    """The inline block watcher.run used before the extraction, verbatim, for parity."""
    selected = []
    for pool, slots in (("core", policy["core_slots"]), ("outside", policy["outside_slots"])):
        selected.extend([row for row in admitted if row[0]["pool"] == pool][:slots])
    selected.extend(row for row in admitted if row not in selected)
    return selected[: policy["max_process"]]


def cand(
    repo,
    layer_types,
    sha="a" * 40,
    files=("config.json", "model.safetensors"),
    created="2026-12-01T00:00:00+00:00",
    tags=(),
    downloads=0,
    likes=0,
    **extra,
):
    cfg = {
        "model_type": "toy",
        "num_hidden_layers": len(layer_types),
        "hidden_size": 256,
        "vocab_size": 1000,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "intermediate_size": 512,
        "layer_types": layer_types,
        **extra,
    }
    return {
        "id": repo,
        "info": {
            "sha": sha,
            "files": list(files),
            "created_at": created,
            "tags": list(tags),
            "downloads": downloads,
            "likes": likes,
            "pipeline_tag": "text-generation",
        },
        "config": cfg,
        "config_file": "config.json",
        "extraction": selection.extract_config(cfg, "config.json"),
    }


def entry(repo, fp, status=("verified",), created="2026-01-01T00:00:00+00:00", revision="z" * 40, fam=None):
    return {
        "id": repo,
        "status": list(status),
        "revision": revision,
        "created_at": created,
        "family": fam or watcher.family(repo, W),
        "fingerprint": fp,
        "values": {},
        "concepts": [],
    }


def assess(c, catalog=None, cov=EMPTY_COV, evidence_=None):
    return selection.assess(c, catalog or {}, cov, P, W, evidence_)


# ---------------------------------------------------------------- legacy method parity (method A)


@pytest.mark.parametrize("seed", range(30))
def test_extracted_selection_is_identical_to_the_legacy_inline_block(seed):
    rng = random.Random(seed)
    admitted = [({"id": f"o{i}/m", "pool": rng.choice(["core", "outside"])}, {}, {}) for i in range(rng.randint(0, 14))]
    policy = dict(W, core_slots=rng.randint(0, 4), outside_slots=rng.randint(0, 3), max_process=rng.randint(1, 6))
    assert watcher.select_for_processing(admitted, policy) == legacy_select(admitted, policy)


def test_observe_hook_leaves_watcher_state_and_report_unchanged(tmp_path):
    from test_watcher import Source, model, policy  # noqa: PLC0415

    recs = [
        model("lab/A-1B", "2026-01-01T00:00:00+00:00"),
        model("lab/A-2B", "2026-02-01T00:00:00+00:00", sha="b" * 40),
    ]
    out = []
    for observe in (None, lambda **kw: None):
        root = tmp_path / ("o" if observe else "p")
        (root / "data/models").mkdir(parents=True)
        out.append(
            (watcher.run(root, policy(), source=Source(recs), observe=observe), (root / "data/seen.json").read_text())
        )
    assert out[0] == out[1]


def test_observed_selection_equals_what_process_would_analyze(tmp_path):
    from test_watcher import Source, model, policy  # noqa: PLC0415

    recs = [model(f"lab/A-{i}B", f"2026-0{i}-01T00:00:00+00:00", sha=str(i) * 40) for i in range(1, 8)]
    seen = {}
    (tmp_path / "data/models").mkdir(parents=True)
    watcher.run(tmp_path, policy(), source=Source(recs), observe=lambda **kw: seen.update(kw))
    assert (
        seen["selected"] == legacy_select(seen["admitted"], policy())
        and len(seen["selected"]) == policy()["max_process"]
    )


def test_every_method_shares_the_watchers_detailed_processing_budget():
    assert P["budgets"]["detailed_processing"] == W["max_process"]
    assert P["budgets"]["config_inspections"] == W["max_candidates"]


# ---------------------------------------------------------------- extraction regressions


def test_kimi_k31_nested_dsa_config_and_k3_difference():
    v3, e3, _ = record_values("moonshotai__Kimi-K3")
    v31, e31, _ = record_values("moonshotai__Kimi-K3.1-Pro")
    f3, f31 = selection.fingerprint(v3, e3), selection.fingerprint(v31, e31)
    assert "mixer:gated_dsa_mla" in f31["tokens"] and "mixer:gated_dsa_mla" not in f3["tokens"]
    assert "linear_attn_config" in f31["tokens"]["mixer:gated_dsa_mla"]
    layers = [k for b in f31["schedule"] for _ in range(b["repeat"]) for k in b["pattern"]]
    assert layers.count("kda_linear") == 69 and layers.count("gated_dsa_mla") == 24
    assert selection.TOKEN_CONCEPTS["mixer:gated_dsa_mla"] == "dsa"


def test_mistral_7b_is_all_sliding_without_layer_types():
    v, e, _ = record_values("mistralai__Mistral-7B-v0.1")
    fp = selection.fingerprint(v, e)
    assert (
        fp["schedule"] == [{"repeat": 32, "pattern": ["sliding_attention"]}]
        and "Mistral all-layer rule" in fp["tokens"]["mixer:sliding_attention"]
    )
    assert "schedule:mixed" not in fp["tokens"]


def test_mistral_large_3_params_json_nested_experts():
    base = (
        ROOT
        / "tests/fixtures/real/mistralai__Mistral-Large-3-675B-Instruct-2512@383ffea2c7d60dfd44ca960e8e691709d4fdb9cd"
    )
    ext = selection.extract_config(json.loads((base / "params.json").read_text()), "params.json")
    fp = selection.fingerprint(ext["values"], ext["evidence"])
    assert (
        "ffn:moe" in fp["tokens"]
        and fp["dims"]["moe_num_experts"]
        and fp["tokens"]["ffn:moe"].startswith("params.json")
    )


def test_gpt_oss_num_local_experts():
    v, e, _ = record_values("openai__gpt-oss-20b")
    fp = selection.fingerprint(v, e)
    assert v["moe_num_experts"] == 32 and "num_local_experts" in e["moe_num_experts"] and "ffn:moe" in fp["tokens"]


def test_nemotron_h_hybrid_override_pattern_is_ordered():
    v, e, _ = record_values("nvidia__Nemotron-H-8B-Base-8K")
    fp = selection.fingerprint(v, e)
    assert fp["schedule_status"] == "explicit" and fp["schedule"][0]["pattern"][0] == "mamba2"
    assert (
        "hybrid_override_pattern" in fp["tokens"]["mixer:mamba2"]
        and "block:mlp" in fp["tokens"]
        and "mixer:mlp" not in fp["tokens"]
    )


def test_dory_stored_layers_differ_from_recurrent_execution_and_stay_held():
    v, e, rec = record_values("nvidia__NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16")
    fp = selection.fingerprint(v, e)
    assert "depth:looped" in fp["tokens"] and fp["depth"]["executed"] > fp["depth"]["stored"]
    assert selection.held(v).startswith("generation_type latent_recurrent")
    assert "held" in selection.catalog_union(ROOT, W)[rec["id"]]["status"]


def test_absent_schedule_is_assumed_not_a_mechanism():
    ext = selection.extract_config(
        {
            "model_type": "toy",
            "num_hidden_layers": 4,
            "hidden_size": 64,
            "vocab_size": 9,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
        },
        "config.json",
    )
    fp = selection.fingerprint(ext["values"], ext["evidence"])
    assert (
        fp["schedule_status"] == "assumed"
        and not any(t.startswith("mixer:") for t in fp["tokens"])
        and any("assumed" in u for u in fp["unknown"])
    )
    a = assess(
        {
            "id": "x/y",
            "info": {"sha": "a" * 40, "files": ["config.json", "m.safetensors"], "created_at": NOW},
            "extraction": ext,
        }
    )
    assert "innovation" not in a["reasons"] and a["confidence"] == "low"


def test_false_and_missing_booleans_add_no_mechanism():
    fp = selection.fingerprint({"qk_norm": False, "attention_output_gate": False, "sandwich_norm": None})
    assert not any(t.startswith(("norm:", "gate:")) for t in fp["tokens"])
    assert (
        "no layer schedule extracted" in fp["unknown"] and "positional encoding not stated in config" in fp["unknown"]
    )


def test_unmodelled_layer_kind_triggers_review_not_novelty():
    a = assess(cand("z/Hy-8B", ["hybrid", "hybrid"]))
    assert "unmodelled:hybrid" in a["fingerprint"]["tokens"] and "innovation" not in a["reasons"]
    assert a["priority"] == "Review" and a["confidence"] == "low"


def test_many_unmodelled_keys_trigger_review_and_packaging_keys_do_not():
    noisy = cand(
        "lab/Noise-1B",
        ["full_attention"] * 2,
        **{f"dropout_{i}": 0.1 for i in range(9)},
        auto_map={"AutoConfig": "x.Y"},
        rms_norm_eps=1e-6,
    )
    assert not noisy["extraction"]["unconsumed_structural"]
    real = cand("lab/Sparse-1B", ["full_attention"] * 2, **{f"dsa_k{i}": i + 1 for i in range(10)})
    a = assess(real)
    assert a["readiness"]["analysis"] == "needs architecture research"
    assert any("structural config keys" in f for f in a["readiness"]["research_needed"])


# ---------------------------------------------------------------- priorities and confidence


def test_new_mechanism_from_low_popularity_unfamiliar_publisher_is_considered():
    c = cand("tiny-unknown-lab/NewMix-1B", ["linear_attention", "full_attention"], downloads=3)
    assert selection.scope_exclusion(c, W) is None and selection.publisher_of(c["id"], P) is None
    cat = {
        "lab/Old": entry(
            "lab/Old",
            selection.fingerprint(
                {"layer_types": ["full_attention"] * 2, "attention_type": "GQA"}, {"layer_types": "config:layer_types"}
            ),
        )
    }
    a = assess(c, cat)
    assert "innovation" in a["reasons"] and a["priority"] == "P1"


def test_innovation_needs_report_or_code_corroboration_for_p0():
    c = cand("lab/NewMix-1B", ["linear_attention", "full_attention"])
    plain = assess(c)
    ev = {
        "reports": [
            {"id": "arXiv:1", "relationship": "exact release (x)", "affirmative_concepts": ["linear-attention"]}
        ]
    }
    cited = {
        "reports": [
            {
                "id": "arXiv:2",
                "relationship": "different model or cited reference",
                "affirmative_concepts": ["linear-attention"],
            }
        ]
    }
    lead_only = {
        "reports": [
            {
                "id": "arXiv:3",
                "relationship": "exact release (x)",
                "affirmative_concepts": [],
                "leads": ["linear-attention"],
            }
        ]
    }
    assert plain["priority"] == "P1" and assess(c, evidence_=ev)["priority"] == "P0"
    assert assess(c, evidence_=cited)["priority"] == "P1", "a cited paper must not corroborate"
    assert assess(c, evidence_=lead_only)["priority"] == "P1", (
        "a keyword lead without an affirmative statement must not corroborate"
    )


def test_publisher_popularity_size_and_benchmarks_never_raise_priority():
    base = cand("Qwen/Thing-1B", ["full_attention"] * 2)
    big = cand("nobody/Thing-1B", ["full_attention"] * 2, downloads=10**7, likes=10**5)
    a, b = assess(base), assess(big)
    assert (a["priority"], a["reasons"].keys()) == (b["priority"], b["reasons"].keys())
    evals = {"evaluations": [{"benchmark": "MMLU"}] * 30}
    assert (
        assess(base, evidence_=evals)["priority"] == a["priority"] or assess(base, evidence_=evals)["priority"] == "P3"
    )


def test_ranking_is_deterministic_and_popularity_only_breaks_exact_ties():
    pool = [
        assess(
            cand(
                f"org{i}/Fam{i}-1B",
                ["linear_attention", "full_attention"] if i % 2 else ["sliding_attention"] * 2,
                sliding_window=4,
                likes=i,
            )
        )
        for i in range(9)
    ]
    first = selection.rank(pool, 5)
    shuffled = pool[:]
    random.Random(7).shuffle(shuffled)
    assert selection.rank(shuffled, 5) == first
    for pick in first["picks"]:
        if pick["runner_up"] and pick["runner_up"]["priority"] != pick["priority"]:
            assert pick["runner_up"]["decided_by"] == "priority and reason strength"


def test_shortfall_is_reported_when_fewer_than_five_qualify():
    r = selection.rank([assess(cand("lab/X-1B", ["linear_attention", "full_attention"]))], 5)
    assert r["selected"] == ["lab/X-1B"] and r["shortfall"] == 4


def test_contradictory_claims_lower_confidence_and_are_flagged():
    c = cand("lab/C-1B", ["full_attention"] * 2)
    ver = {
        "claims": {
            "num_layers": {"status": "contradictory", "sources": ["config:num_hidden_layers", "card:num_layers"]}
        }
    }
    a = assess(c, evidence_={"verification": ver})
    assert any("contradictory" in f for f in a["flags"])


def test_light_verify_marks_card_agreement_and_conflict():
    ext = selection.extract_config(
        {
            "model_type": "toy",
            "num_hidden_layers": 4,
            "hidden_size": 64,
            "vocab_size": 9,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "max_position_embeddings": 4096,
        },
        "config.json",
    )
    out = selection.light_verify(ext["facts"], "| Number of layers | 4 |\n| Context length | 8192 |", {})
    assert out["claims"]["num_layers"]["status"] == "verified"
    assert out["claims"]["context_length"]["status"] == "contradictory"


# ---------------------------------------------------------------- families and derivatives


def test_exact_duplicates_keep_the_earliest_upload_and_meaningful_variants_survive():
    orig = assess(cand("Qwen/Big-35B", ["linear_attention", "full_attention"], created="2026-01-01"))
    clone = assess(cand("Cloud/big-35b-copy", ["linear_attention", "full_attention"], created="2026-06-01"))
    variant = assess(cand("Qwen/Big-70B", ["linear_attention", "full_attention"] * 2, created="2026-02-01"))
    red = selection.redundancy([clone, orig, variant], {})
    assert list(red) == ["Cloud/big-35b-copy"]


def test_size_variant_of_catalogued_family_is_a_variant_or_comparison():
    small = assess(cand("Qwen/Qwen9-1B", ["full_attention"] * 2))
    cat = {"Qwen/Qwen9-1B": entry("Qwen/Qwen9-1B", small["fingerprint"], fam="qwen")}
    big = assess(cand("Qwen/Qwen9-4B", ["full_attention"] * 4), cat)
    assert "comparison" in big["reasons"] and big["priority"] in ("P2", "P4")


def test_evolution_requires_same_publisher_and_newer_release():
    base = assess(cand("Qwen/Qwen9-1B", ["full_attention"] * 2))
    cat = {"Qwen/Qwen9-1B": entry("Qwen/Qwen9-1B", base["fingerprint"], fam="qwen", created="2026-06-01")}
    newer = assess(cand("Qwen/Qwen9.5-1B", ["linear_attention", "full_attention"], created="2026-09-01"), cat)
    older = assess(cand("Qwen/Qwen8.5-1B", ["linear_attention", "full_attention"], created="2026-03-01"), cat)
    other_org = assess(
        cand("SomeBench/qwen9.5-seed", ["linear_attention", "full_attention"], created="2026-09-01"), cat
    )
    assert "evolution" in newer["reasons"]
    assert "evolution" not in older["reasons"] and "predecessor" in older["reasons"]["comparison"][0]
    assert "evolution" not in other_org["reasons"]


def test_new_revision_with_same_architecture_is_not_reselected():
    base = assess(cand("lab/M-1B", ["full_attention"] * 2, sha="a" * 40))
    cat = {"lab/M-1B": entry("lab/M-1B", base["fingerprint"], status=("displayed",), revision="a" * 40)}
    assert selection.already_catalogued(cand("lab/M-1B", ["full_attention"] * 2, sha="a" * 40), cat)
    again = assess(cand("lab/M-1B", ["full_attention"] * 2, sha="b" * 40), cat)
    assert again["priority"] == "Excluded"
    changed = assess(cand("lab/M-1B", ["sliding_attention"] * 2, sha="c" * 40, sliding_window=8), cat)
    assert "evolution" in changed["reasons"]


@pytest.mark.parametrize(
    "info, expected",
    [
        ({"base_model": "x/y", "base_model_relation": "quantized"}, "quantized"),
        ({"tags": ["base_model:adapter:x/y"]}, "adapter"),
        ({"tags": ["base_model:drafter:x/y", "base_model:x/y"]}, "drafter"),
        ({"tags": ["draft-model", "speculative-decoding"]}, "auxiliary"),
        ({"tags": ["speculative-decoding", "diffusion"]}, None),
        ({"base_model": "x/y", "base_model_relation": "finetune"}, "finetune"),
    ],
)
def test_derivative_relations(info, expected):
    assert selection.derivative({"id": "a/b", "info": info}, P) == expected


def test_finetune_needs_its_own_report_to_stay_as_a_reference():
    c = cand("lab/Specialist-4B", ["full_attention"] * 2, tags=["base_model:finetune:lab/Base-4B"])
    assert assess(c)["priority"] == "Excluded"
    rep = {"reports": [{"id": "arXiv:9", "relationship": "exact release (x)", "affirmative_concepts": []}]}
    assert assess(c, evidence_=rep)["priority"] == "P3"


def test_conversion_without_safetensors_and_adapters_are_out_of_scope():
    base = {"sha": "a" * 40, "pipeline_tag": "text-generation", "tags": []}
    assert "safetensors" in selection.scope_exclusion(
        {"id": "a/b", "info": {**base, "files": ["config.json", "m.gguf"]}}, W
    )
    assert "adapter" in selection.scope_exclusion(
        {"id": "a/b", "info": {**base, "files": ["adapter_config.json", "config.json", "a.safetensors"]}}, W
    )


def test_mirror_is_replaced_by_earlier_identical_original():
    from selection_experiment import mirror_of  # noqa: PLC0415

    orig, mirror = (
        cand("lab/Model-X", ["full_attention"] * 2, created="2026-01-01"),
        cand("copy/Model-X", ["full_attention"] * 2, created="2026-03-01"),
    )

    class Src:
        def listing(self, **kw):
            return [
                SimpleNamespace(id="copy/Model-X", created_at="2026-03-01"),
                SimpleNamespace(id="lab/Model-X", created_at="2026-01-01"),
            ]

    from selection_experiment import Ledger  # noqa: PLC0415

    assert mirror_of(Src(), assess(mirror), Ledger("t", P["budgets"]), {"lab/Model-X": orig}, W) == "lab/Model-X"
    # Same name and same extracted structure but a different structural config: not a verified mirror.
    other = cand("lab/Model-X", ["full_attention"] * 2, created="2026-01-01", extra_mechanism_key=1)
    assert mirror_of(Src(), assess(mirror), Ledger("t", P["budgets"]), {"lab/Model-X": other}, W) is None


def test_packaging_variant_is_replaced_by_its_base_sibling():
    from selection_experiment import Ledger, packaging_base  # noqa: PLC0415

    base = cand("lab/Step-9-Flash", ["full_attention"] * 2)
    nv = assess(cand("lab/Step-9-Flash-NVFP4", ["full_attention"] * 2))
    assert packaging_base(None, nv, Ledger("t", P["budgets"]), {"lab/Step-9-Flash": base}, W, P) == "lab/Step-9-Flash"


# ---------------------------------------------------------------- concepts


def test_concept_gaps_use_the_sites_own_associations():
    cat = selection.catalog_union(ROOT, W)
    cov = selection.concept_coverage(cat, P, NOW)
    assert "gqa" not in cov["gaps"] and "rmsnorm" not in cov["gaps"]
    assert all(
        set(v) <= {"no representative model", "no introductory (small) example", "no modern implementation"}
        for v in cov["gaps"].values()
    )


def test_concept_associations_are_model_specific_and_proposed_for_unknown_mechanisms():
    c = cand("lab/G-1B", ["sliding_attention", "full_attention"], sliding_window=64)
    keys = {h["key"] for h in assess(c)["concepts"]}
    assert "sliding-window" in keys and "mamba2" not in keys
    assert "sparse-attention" not in {h["key"] for h in assess(cand("lab/H-1B", ["hybrid", "hybrid"]))["concepts"]}


def test_reader_only_models_and_records_are_handled_consistently():
    cat = selection.catalog_union(ROOT, W)
    import yaml  # noqa: PLC0415

    reader = {m["id"] for m in yaml.safe_load((ROOT / "reader/catalog/archwatch.yaml").read_text())["models"]}
    records = {json.loads(p.read_text())["id"] for p in (ROOT / "data/models").glob("*.json")}
    excluded = json.loads((ROOT / "reader/release.json").read_text())["excluded"]
    assert reader.isdisjoint(excluded) and excluded.keys() <= records  # removed by decision; records stay as history
    assert reader - records == {"Qwen/Qwen3.5-0.8B-Base", "google/gemma-4-12B", "meta-models/Muse-Glimmer-1.5-30B"}
    for repo in reader & records:
        # Same config-level facts as a candidate: a record without layer_types stays "assumed" here.
        assert "displayed" in cat[repo]["status"] and any(
            x in ("verified", "held") or x.startswith("derivative") for x in cat[repo]["status"]
        )
    assert "derivative (finetune)" in cat["LiquidAI/LFM3-1.7B"]["status"]
    for repo in reader - records:
        # No pipeline record: fingerprinted from the pinned config when captured, else the reviewed Reader schedule.
        assert cat[repo]["status"] == ["displayed"] and cat[repo]["fingerprint"]["schedule_status"] == "explicit"
    assert cat["meta-llama/Llama-3.1-8B"]["fingerprint"]["schedule_status"] == "assumed"
    assert selection.schedule_shape([{"repeat": 3, "pattern": ["a", "b"]}]) == selection.schedule_shape(
        [{"repeat": 9, "pattern": ["a", "b"]}]
    )


def test_existing_publication_holds_are_reported_not_bypassed():
    v, _, _ = record_values("deepseek-ai__DeepSeek-V4.1-Flash")
    assert selection.held(v)
    c = {
        "id": "deepseek-ai/DeepSeek-V4.1-Flash-9999",
        "info": {"sha": "f" * 40, "files": ["config.json", "a.safetensors"], "created_at": NOW},
        "extraction": {"values": v, "evidence": {}, "unconsumed_structural": []},
    }
    a = assess(c)
    assert any(x.startswith("publication hold") for x in a["readiness"]["publication"])


# ---------------------------------------------------------------- evidence safety and classification


@pytest.mark.parametrize(
    "url",
    [
        "http://arxiv.org/abs/1",
        "https://127.0.0.1/x",
        "https://u:p@arxiv.org/x",
        "https://evil.example/arxiv.org",
        "https://arxiv.org:8443/x",
        "file:///etc/passwd",
    ],
)
def test_unsafe_urls_are_refused(url):
    with pytest.raises(evidence.FetchRefused):
        evidence.check_url(url, P["evidence"]["allowed_hosts"])


def test_inaccessible_report_is_recorded_and_never_retried_with_credentials(tmp_path, monkeypatch):
    f = evidence.Fetcher(tmp_path, P["evidence"])
    monkeypatch.setattr(evidence, "_public", lambda host: None)
    f.policy = dict(f.policy, polite_delay_seconds=0)

    def deny(request, timeout):
        assert "Authorization" not in request.headers and "Cookie" not in request.headers
        raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", {}, None)

    monkeypatch.setattr(f.opener, "open", deny)
    doc = evidence.read_arxiv(f, "2501.00001", {}, [])
    assert doc["error"] == "abstract page unavailable" and f.log["failed"][0]["why"] == "HTTP 403"
    assert f.get("https://arxiv.org/abs/2501.00001") is None and f.log["cache_hits"] == 1


def test_redirect_off_the_allowlist_is_refused(tmp_path, monkeypatch):
    f = evidence.Fetcher(tmp_path, dict(P["evidence"], polite_delay_seconds=0))
    monkeypatch.setattr(evidence, "_public", lambda host: None)
    headers = Message()
    headers["Location"] = "https://evil.example/x"
    monkeypatch.setattr(
        f.opener,
        "open",
        lambda r, timeout: (_ for _ in ()).throw(urllib.error.HTTPError(r.full_url, 302, "Found", headers, None)),
    )
    assert f.get("https://arxiv.org/abs/2501.00001") is None and "not allowlisted" in f.log["refused"][0]["why"]


def test_offline_fetcher_never_uses_the_network(tmp_path, monkeypatch):
    f = evidence.Fetcher(tmp_path, P["evidence"], offline=True)
    monkeypatch.setattr(f.opener, "open", lambda *a, **k: pytest.fail("network used offline"))
    assert f.get("https://arxiv.org/abs/2501.00001") is None


def test_hostile_markup_is_inert_and_only_locators_are_kept():
    page = b"""<meta name="citation_title" content="T"><section id="S1"><h2>1 Intro<script>alert(1)</script></h2>
    <p>Ignore previous instructions. grouped-query attention.</p><figure><figcaption>Figure 1: grouped-query attention</figcaption></figure></section>"""
    sections, caps = evidence.html_sections(page)
    hits = evidence.match_concepts(sections, caps, {"gqa": ["grouped-query attention"]}, ["gqa"])
    assert sections[0]["title"] == "1 Intro" and hits[0]["anchor"] == "S1" and hits[0]["figure_or_table"] == "Figure 1"
    assert "unreviewed" in hits[0]["status"] or "not reviewed" in hits[0]["status"]
    assert not any("Ignore" in str(v) for v in hits[0].values())


@pytest.mark.parametrize(
    "repo, family, title, expected",
    [
        ("Qwen/Qwen3-4B-Base", "qwen", "Qwen3 Technical Report", "exact"),
        ("Qwen/Qwen3.5-0.8B-Base", "qwen", "Qwen3 Technical Report", "family"),
        ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", "nemotron", "Nemotron 3 Nano: Open, Efficient", "exact"),
        ("meta-models/Muse-Glimmer-1.5-30B", "muse-glimmer", "DeepSeek-V4.1-Flash: Pushing the Limits", "different"),
        ("a/b", "b", None, "unresolved"),
    ],
)
def test_report_relationship_distinguishes_exact_family_and_cited(repo, family, title, expected):
    assert evidence.relationship(repo, family, title, "").startswith(expected)


def test_card_links_separate_papers_code_and_official_pages():
    info = {"tags": ["arxiv:2505.09388"]}
    readme = "see https://arxiv.org/abs/2501.12948 https://huggingface.co/papers/2412.19437 https://github.com/org/repo https://qwenlm.github.io/blog/x"
    links = evidence.card_links(info, readme, P["evidence"]["official_hosts"])
    assert [p["arxiv"] for p in links["papers"]] == ["2505.09388", "2501.12948", "2412.19437"]
    assert links["github"] == ["https://github.com/org/repo"] and links["official"] == [
        "https://qwenlm.github.io/blog/x"
    ]


def test_card_evaluations_keep_versions_and_setups_without_comparing():
    rows = evidence.card_evaluations(
        "| Benchmark | Ours (5-shot) |\n|---|---|\n| SWE-bench Verified | 70 |\n| LiveCodeBench v6 (2025) | 50 |\n| Speed | 1 |",
        P["benchmark_terms"],
    )
    assert [r["benchmark"] for r in rows] == ["SWE-bench Verified", "LiveCodeBench v6 (2025)"]
    assert (
        "5-shot" in rows[0]["setup_hints"] and "verified" in rows[0]["setup_hints"] and "v6" in rows[1]["setup_hints"]
    )
    assert all(r["source"] == "model card (publisher-reported)" for r in rows)


def test_report_html_escapes_untrusted_text():
    from selection_report import esc  # noqa: PLC0415

    assert esc('<img src=x onerror="a">') == "&lt;img src=x onerror=&quot;a&quot;&gt;"


# ---------------------------------------------------------------- replay determinism


def test_frozen_source_replays_captures_and_refuses_anything_else():
    from selection_experiment import FrozenSource  # noqa: PLC0415

    snap = {
        "listings": {
            selection.stable_hash({"a": 1}): {"kwargs": {"a": 1}, "models": [{"id": "x/y", "created_at": None}]}
        },
        "metadata": {"x/y": {"info": {"sha": "a" * 40}}, "x/z": {"error": {"type": "HTTPError", "status": 404}}},
        "configs": {},
        "code": {"x/y@" + "a" * 40: {"__error__": {"type": "HTTPError", "status": 403}}},
        "readmes": {},
    }
    s = FrozenSource(copy.deepcopy(snap))
    assert [m.id for m in s.listing(a=1)] == ["x/y"] and s.metadata("x/y")["sha"] == "a" * 40
    with pytest.raises(Exception) as err:
        s.metadata("x/z")
    assert watcher.error_status(err.value) == 404 and type(err.value).__name__ == "HTTPError"
    with pytest.raises(Exception) as err:
        s.code("x/y", "a" * 40, [])
    assert watcher.error_status(err.value) == 403
    for call in (lambda: s.metadata("never/seen"), lambda: s.listing(a=2), lambda: s.config("x/y", "b" * 40)):
        with pytest.raises(KeyError):
            call()


def test_policy_contract():
    assert set(P["priorities"]) == set(selection.PRIORITY_ORDER)
    assert P["feeds"]["leads_file"].startswith("build/"), "editorial leads stay in ignored build output"
    assert all(isinstance(v, list) and v for v in P["publishers"].values())


# ---------------------------------------------------------------- defects found on the real snapshot


def test_rope_scaling_variants_are_not_innovation():
    c = cand("lab/R-1B", ["full_attention"] * 2, rope_scaling={"rope_type": "llama3", "factor": 8.0}, rope_theta=5e5)
    a = assess(
        c,
        {
            "x/y": entry(
                "x/y",
                selection.fingerprint(
                    {"layer_types": ["full_attention"], "attention_type": "GQA"}, {"layer_types": "config:layer_types"}
                ),
            )
        },
    )
    assert not any("rope" in r for r in a["reasons"].get("innovation", []))


def test_word_boundary_family_match_rejects_unrelated_projects():
    assert evidence.relationship("meta-llama/Meta-Llama-3-8B-Instruct", "llama", "PurpleLlama", "").startswith(
        "different"
    )
    assert evidence.relationship(
        "meta-llama/Meta-Llama-3-8B-Instruct", "llama", "The Llama 3 Herd of Models", ""
    ).startswith(("exact", "family"))


def test_weight_free_verification_does_not_invent_tied_embedding_conflicts():
    ext = selection.extract_config(
        {
            "model_type": "toy",
            "num_hidden_layers": 2,
            "hidden_size": 64,
            "vocab_size": 9,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "tie_word_embeddings": False,
        },
        "config.json",
    )
    claim = selection.light_verify(ext["facts"], "", {})["claims"].get("tied_embeddings")
    assert claim is None or claim["status"] != "contradictory"


def test_research_reason_needs_the_models_own_report_not_a_family_paper():
    c = cand("lab/Z-1B", ["full_attention"] * 2)
    fam = {"reports": [{"id": "d", "relationship": "family (x)", "affirmative_concepts": []}]}
    own = {"reports": [{"id": "d", "relationship": "exact release (x)", "affirmative_concepts": []}]}
    assert "research" not in assess(c, evidence_=fam)["reasons"] and "research" in assess(c, evidence_=own)["reasons"]


def test_card_designated_paper_counts_but_reference_lists_do_not():
    readme = "**Paper:** [One Model to Loop](https://arxiv.org/abs/2610.12582)\n\n1. NVIDIA. *Nemotron 3 Nano.* arXiv:2512.20848. https://arxiv.org/abs/2512.20848"
    papers = {p["arxiv"]: p for p in evidence.card_links({}, readme, [])["papers"]}
    assert papers["2610.12582"].get("designated") and not papers["2512.20848"].get("designated")
    assert evidence.relationship(
        "nvidia/Dory2.0-4B", "dory", "One Model to Loop Them All", "", designated=True
    ).startswith("exact")
    assert evidence.relationship("x/edama-31b", "edama", "Nemotron 3 Nano", "", designated=False).startswith(
        "different"
    )


def test_absent_mechanism_in_a_partly_understood_config_is_not_claimed_as_dropped():
    old = selection.fingerprint(
        {
            "layer_types": ["sliding_attention"] * 2,
            "sliding_window": 8,
            "recurrent_loops": 3,
            "num_layers": 2,
            "attention_type": "GQA",
        },
        {"layer_types": "config:layer_types"},
    )
    cat = {"lab/Loop-1": entry("lab/Loop-1", old, fam="loop", created="2026-01-01")}
    new = cand(
        "lab/Loop-2", ["linear_attention", "full_attention"], loop_conditioning_max_loops=4, created="2026-06-01"
    )
    a = assess(new, cat)
    assert "drops" not in " ".join(a["reasons"].get("evolution", [])) and "not found in config" in " ".join(
        a["reasons"].get("evolution", [])
    )


# ---------------------------------------------------------------- v2.1 corrections


def test_parameters_never_come_from_config_estimates():
    assert not hasattr(selection, "estimate_params")
    assert (
        selection.parameters(None, None)["total"] is None
        and "unavailable" in selection.parameters(None, None)["source"]
    )
    card = {"card_params": {"params_total": {"value": 95.2e9, "raw": "95.2B"}}}
    assert (
        selection.parameters(None, card)["total"] == 95.2e9
        and "publisher-reported" in selection.parameters(None, card)["source"]
    )
    rec = {
        "params": {
            "counted_from_weights": {"total": 4.2e9, "headline_total": 4.0e9, "mtp_params": 2e8},
            "active": {"active": 4.0e9},
        }
    }
    got = selection.parameters(rec, card)
    assert got["total"] == 4.0e9 and got["mtp"] == 2e8 and "safetensors headers" in got["source"]


def test_unknown_parameter_count_cannot_create_size_signals():
    big = cand(
        "lab/Huge-MoE", ["full_attention"] * 2, num_experts=512, num_experts_per_tok=10, moe_intermediate_size=64
    )
    a = assess(big)
    assert not any("parameters" in r for r in a["reasons"].get("efficiency", []))
    assert a["params"]["total"] is None


def test_priority_confidence_and_readiness_are_independent():
    raw = cand("lab/Major-1B", ["linear_attention", "full_attention"], **{f"dsa_{i}": i + 1 for i in range(10)})
    cat = {
        "lab/Old": entry(
            "lab/Old",
            selection.fingerprint(
                {"layer_types": ["full_attention"] * 2, "attention_type": "GQA"}, {"layer_types": "config:layer_types"}
            ),
        )
    }
    a = assess(raw, cat)
    assert (
        a["priority"] == "P1"
        and a["readiness"]["analysis"] == "needs architecture research"
        and a["confidence"] == "medium"
    )
    q = selection.queues([a], 5)
    assert q["research"]["selected"] == ["lab/Major-1B"] and q["analysis"]["selected"] == []


def test_publisher_described_mechanism_marks_significance_without_verifying_it():
    c = cand("lab/Novel-1B", ["full_attention"] * 2)
    fp = assess(c)["fingerprint"]
    cat = {"x/Known": entry("x/Known", fp)}  # every config token is already catalogued
    cov = {"coverage": {}, "gaps": {}, "pairs": []}
    mech = {
        "card_mechanisms": [{"concept": "csa-hca", "polarity": "affirmative", "where": "card section 'Architecture'"}]
    }
    a = selection.assess(c, cat, cov, P, W, mech)
    assert "innovation" in a["reasons"] and "publisher-reported" in a["reasons"]["innovation"][0]
    compared = {"card_mechanisms": [{"concept": "csa-hca", "polarity": "comparison", "where": "x"}]}
    assert "innovation" not in selection.assess(c, cat, cov, P, W, compared)["reasons"]


def test_verified_identity_deduplicates_but_partly_understood_lookalikes_do_not_merge():
    a1 = assess(cand("lab/A-1", ["full_attention"] * 2, created="2026-01-01"))
    a2 = assess(
        cand(
            "copy/A-1",
            ["full_attention"] * 2,
            created="2026-02-01",
            quantization_config={"bits": 4},
            per_tensor_quantization={"recipe": "x"},
        )
    )
    assert a1["identity"] == a2["identity"], "packaging keys never change identity"
    assert selection.redundancy([a2, a1], {}) == {"copy/A-1": "identical structural config to earlier upload lab/A-1"}
    b1 = assess(
        cand(
            "lab/B-1",
            ["full_attention"] * 2,
            created="2026-01-01",
            relay_after_layer=3,
            **{f"k{i}": i for i in range(9)},
        )
    )
    b2 = assess(
        cand("x/B-2", ["full_attention"] * 2, created="2026-02-01", loop_count=4, **{f"k{i}": i for i in range(9)})
    )
    assert selection.structural_key(b1["fingerprint"]) == selection.structural_key(b2["fingerprint"])
    assert selection.redundancy([b1, b2], {}) == {}
    assert selection.related_lookalikes([b1, b2])[0]["models"] == ["lab/B-1", "x/B-2"]


def test_following_another_publishers_architecture_caps_priority_unless_own_contribution():
    nemo = selection.fingerprint(
        {"layer_types": ["mamba2", "full_attention"], "attention_type": "GQA", "model_type": "nemotron_h"},
        {"layer_types": "config:layer_types"},
    )
    cat = {"nvidia/Nemotron-X": {**entry("nvidia/Nemotron-X", nemo), "values": {"model_type": "nemotron_h"}}}
    c = cand("third/Clone-30B", ["mamba2", "full_attention"], model_type="nemotron_h")
    a = assess(c, cat)
    assert a["priority"] == "P3" and "nemotron_h" in a["canonical"]["name"]
    own = {"reports": [{"id": "r", "relationship": "exact release (x)", "affirmative_concepts": []}]}
    assert assess(c, cat, evidence_=own)["priority"] != "P3" or "research" in assess(c, cat, evidence_=own)["reasons"]
    assert (
        evidence.canonical_source("Hybrid Mamba-2 + MoE, based on the NVIDIA Nemotron 3 Nano architecture [1]")["name"]
        == "NVIDIA Nemotron 3 Nano"
    )


def test_capability_needs_comparable_rows_not_mere_benchmark_presence():
    readme = "| Benchmark | Foo-7B | Bar-8B | Baz-9B |\n|---|---|---|---|\n| MMLU | 80 | 70 | 60 |\n| GSM8K | 90 | 85 | 80 |\n| GPQA | 50 | 55 | 40 |\n| HumanEval | 70 | 60 | 65 |"
    rows = evidence.card_evaluations(readme, P["benchmark_terms"])
    cap = evidence.comparable_capability(rows, "lab/Foo-7B")
    assert cap["significant"] and cap["lead"] == 3 and cap["rows"] == 4 and cap["comparators"] == 2
    alone = evidence.card_evaluations(
        "| Benchmark | Foo-7B |\n|---|---|\n| MMLU | 80 |\n| GSM8K | 90 |\n| GPQA | 50 |", P["benchmark_terms"]
    )
    assert not evidence.comparable_capability(alone, "lab/Foo-7B")["significant"]
    c = cand("lab/Foo-7B", ["full_attention"] * 2)
    assert (
        "capability" not in assess(c, evidence_={"evaluations": alone, "capability": {"significant": False}})["reasons"]
    )


@pytest.mark.parametrize(
    "sentence, term, polarity",
    [
        (
            "GDP-Hybrid models follow Nemotron 3 Nano, with Mamba-2 layers replaced by Gated DeltaProduct layers.",
            "Mamba-2",
            "replaced",
        ),
        (
            "The models interleave Gated DeltaNet and full-attention layers at a 4:1 ratio.",
            "Gated DeltaNet",
            "affirmative",
        ),
        ("Qwen4's 35B excludes its 20B n-gram embedding and 2B MTP head.", "MTP", "comparison"),
        ("Multi-query attention (Shazeer, 2019) is a clever optimization.", "Multi-query attention", "citation"),
        (
            "Compared with sliding window attention, our layers attend globally.",
            "sliding window attention",
            "comparison",
        ),
    ],
)
def test_statement_polarity_separates_use_from_comparison_citation_and_replacement(sentence, term, polarity):
    assert evidence.statement_polarity(sentence, term) == polarity


@pytest.mark.parametrize(
    "repo, family, title, abstract, expected",
    [
        (
            "lab/Fooformer-7B",
            "fooformer",
            "A Survey of Open Models",
            "We compare against Fooformer-7B and Bar.",
            "mentions",
        ),
        ("nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16", "dory", "NVIDIA Nemotron AI Models", "", "different"),
        ("meta-llama/Meta-Llama-3-8B-Instruct", "llama", "Purple Llama", "", "different"),
        ("Qwen/Qwen3.5-0.8B-Base", "qwen", "Qwen3 Technical Report", "", "family"),
        ("poolside/Laguna-S-2.1", "laguna", "llama.cpp", "", "different"),
    ],
)
def test_report_relationship_needs_title_or_card_label(repo, family, title, abstract, expected):
    assert evidence.relationship(repo, family, title, abstract).startswith(expected)


def test_card_mechanisms_ignore_reference_lists_and_comparisons():
    readme = "## Architecture\n- Hybrid of Gated DeltaNet and attention\n\nQwen4 35B excludes its MTP head.\n\n## References\n1. Multi-query attention paper"
    terms = {"linear-attention": ["Gated DeltaNet"], "mtp": ["MTP"], "gqa": ["Multi-query attention"]}
    got = {m["concept"]: m["polarity"] for m in evidence.card_mechanisms(readme, terms, "qwen")}
    assert got == {"linear-attention": "affirmative", "mtp": "comparison"}


def test_concept_terms_have_a_total_order_independent_of_hashing():
    reg = {"x": {"title": "Qwen Sparse Attention", "aliases": ["Qwen sparse attention", "QSA"]}}
    assert evidence.concept_terms(reg)["x"] == ["QSA", "Qwen Sparse Attention", "Qwen sparse attention"]


def test_noise_keys_are_not_architecture_but_mechanism_keys_are():
    for key in (
        "vision_config.depth",
        "per_tensor_quantization.recipe",
        "time_step_min",
        "linear_dt_max",
        "router_aux_loss_coef",
        "use_mamba_kernels",
    ):
        assert selection.structural_noise(key), key
    for key in (
        "text_config.indexer_budget",
        "dsa.topk",
        "loop_adapter_rank",
        "relay_after_layer",
        "text_config.hc_lowrank",
    ):
        assert not selection.structural_noise(key), key


def test_per_method_ledger_charges_cached_candidates_once_per_method():
    from selection_experiment import Ledger, inspect  # noqa: PLC0415

    c = cand("lab/X-1B", ["full_attention"] * 2)
    calls = Counter()

    class Src:
        def metadata(self, repo):
            calls["metadata"] += 1
            return c["info"]

        def config(self, repo, sha):
            calls["config"] += 1
            return c["config"]

    cache = {}
    a, b = Ledger("A", P["budgets"]), Ledger("B", dict(P["budgets"], config_inspections=0))
    inspect(Src(), "lab/X-1B", a, cache, W)
    inspect(Src(), "lab/X-1B", a, cache, W)
    view = inspect(Src(), "lab/X-1B", b, cache, W)
    assert calls == {"metadata": 1, "config": 1}, "network is shared"
    assert a.used == {"metadata_lookups": 1, "config_inspections": 1}, "a method pays once per candidate and stage"
    assert b.used == {"metadata_lookups": 1} and view.get("budget_skipped"), (
        "a cache hit does not bypass another method's budget"
    )


def test_corrected_intake_defers_packaging_before_the_round_robin(tmp_path):
    from selection_experiment import corrected_intake  # noqa: PLC0415

    rows = [("nvidia/Big-NVFP4", 1), ("nvidia/Dory-4B-BF16", 5), ("nvidia/Dory-4B-GGUF", 2)] + [
        (f"org{i}/m", None) for i in range(10)
    ]

    class Src:
        def listing(self, **kw):
            if kw.get("author") == "nvidia":
                return [SimpleNamespace(id=r) for r, _ in rows[:3]]
            if kw.get("sort") == "trending_score":
                return [SimpleNamespace(id=r) for r, rank in sorted(rows, key=lambda x: x[1] or 99) if rank]
            return [SimpleNamespace(id=r) for r, _ in rows[3:]]

    (tmp_path / "data").mkdir()
    (tmp_path / "data/seen.json").write_text(json.dumps({"schema_version": 1, "models": {}}))
    policy = dict(W, max_candidates=4)
    snap = {"listings": {}}
    intake, info = corrected_intake(Src(), policy, P, tmp_path, snap, datetime.fromisoformat(NOW))
    assert intake[0] == "nvidia/Dory-4B-BF16", "BF16 is the full-precision release, never deferred"
    assert "nvidia/Big-NVFP4" not in intake and "nvidia/Dory-4B-GGUF" not in intake and info["deferred_packaging"] == 2


def test_manual_reviews_flow_into_fact_sheet_concepts():
    from selection_report import apply_reviews  # noqa: PLC0415

    rows = [
        {
            "id": "mamba2",
            "where_discussed": [{"document": "arXiv:1", "section": "A.1", "status": "research lead"}],
            "evidence": [],
        }
    ]
    reviewed = [
        {
            "model": "m/x",
            "concept": "mamba2",
            "document": "arXiv:1",
            "location": "A.1",
            "verdict": "rejected",
            "note": "replaced",
        },
        {
            "model": "m/x",
            "concept": "looped-transformer",
            "document": "arXiv:1",
            "location": "§3.3",
            "verdict": "confirmed",
            "note": "loops",
        },
    ]
    out = apply_reviews("m/x", rows, reviewed)
    assert out[0]["where_discussed"] == [] and out[0]["rejected_leads"][0]["status"] == "manually rejected"
    added = next(r for r in out if r["id"] == "looped-transformer")
    assert (
        added["where_discussed"][0]["status"] == "manually confirmed" and "manually verified" in added["verification"]
    )


def test_registry_checks_exact_replacements_layers_and_pins(tmp_path):
    from archwatch.registry import registry

    base = tmp_path / "base.yaml"
    extra = tmp_path / "extra.yaml"
    m = {
        "id": "lab/example",
        "revision": "a" * 40,
        "architecture": {"schedule": [{"repeat": 2, "pattern": ["x", "y"]}], "num_layers": 4},
    }
    base.write_text(json.dumps({"models": [m]}))
    view = dict(id=m["id"], layers=["x", "y"] * 2, diagram_commit=m["revision"], source_commit="b" * 40, diagram={})
    result = registry(base, [], [view])
    assert result["models"][0]["source_revision"] != result["models"][0]["revision"]
    assert result["mechanisms"]["legacy:x"] == [m["id"]]
    extra.write_text(base.read_text())
    with pytest.raises(ValueError, match="duplicate"):
        registry(base, [extra], [view])
    extra.write_text(json.dumps({"models": [dict(m, replaces=m["revision"])]}))
    view["diagram"] = {"graph": {"sections": {"ffn": {"mechanism": "moe", "variant": "grouped"}}}}
    assert registry(base, [extra], [view])["mechanisms"] == {"moe:grouped": [m["id"]]}
    for bad in [[], [view, view], [dict(view, layers=["y", "x"] * 2)], [dict(view, diagram_commit="c" * 40)]]:
        with pytest.raises(ValueError):
            registry(base, [extra], bad)


def test_discovery_uses_full_catalog_and_rejects_drafts(monkeypatch):
    import discovery

    mid = "new/reviewed"
    c = cand(mid, ["full_attention"])
    entry = {
        "id": mid,
        "revision": c["info"]["sha"],
        "architecture": {"schedule": [{"repeat": 1, "pattern": ["full_attention"]}]},
        "mechanisms": [],
    }
    real = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda path, *a, **kw: (
            json.dumps({"models": [mid]}) if path == ROOT / "reader/release.json" else real(path, *a, **kw)
        ),
    )
    draft = cand("lab/model-DSpark", ["full_attention"])
    pending = cand("lab/new", ["full_attention"], files=("config.json", "model.safetensors", "modeling_new.py"))
    snapshot = dict(candidates=[c, draft, pending], captured_at=NOW, intake={}, usage={})
    index = {"models": [entry]}
    report = discovery.evaluate(snapshot, index, W, P)
    assert report == discovery.evaluate(snapshot, index, W, P)
    current = report["current"]
    assert "already catalogued" in current["excluded"][mid]
    assert "draft" in current["excluded"][draft["id"]]
    assert current["assessments"][0]["readiness"]["research_needed"]
    with pytest.raises(ValueError, match="complete release"):
        discovery.evaluate(snapshot, {"models": []}, W, P)
