"""The AI blind-review comparison: validation, aliases, field and schedule scoring, and permanent mutations."""

import copy
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import benchmark_7a as b  # noqa: E402
import benchmark_ai as ai  # noqa: E402

DATA = b.parse((ROOT / "evals/ai-review-7a2.json").read_bytes())
COHORT = b.parse((b.EVAL / "review-7a.json").read_bytes())


def release(records):
    """A release that agrees with every record, built from the review itself."""
    models = {}
    for r in records:
        e = r["expected"]
        note = next(n for n in r["notes"] if n.startswith(ai.SCHEDULE))
        pub = {k: e[k] for k in ai.SCALARS}
        if "mla" in r["mechanisms"]:
            pub["attention_type"] = "MLA"
        if "moe" in r["mechanisms"]:
            pub["moe_num_experts"] = 8
        models[r["id"]] = dict(pub=pub, layers=[ai.ALIAS[k] for k in ai.expand(note)], source_commit=r["revision"])
    return models


def run(records=None, models=None):
    records = copy.deepcopy(DATA["records"]) if records is None else records
    return ai.score(records, COHORT, release(DATA["records"]) if models is None else models)


def by_id(records, mid):
    return next(r for r in records if r["id"] == mid)


def test_agreement_is_complete_on_an_agreeing_release():
    out = run()
    a = out["results"]["all"]
    assert (a["fields_matched"], a["fields_scored"], a["models_all_fields_matched"]) == (240, 240, 30)
    assert a["schedules"] == {"match": 30} and not out["disagreements"]
    assert out["human_review"] is None and out["kind"] == "ai_blind_review"
    assert {k: v["models"] for k, v in out["results"].items()} == {"all": 30, "calibration": 20, "reserved": 10}


def test_mutation_wrong_parameter_total():
    records = copy.deepcopy(DATA["records"])
    by_id(records, "moonshotai/Kimi-K3")["expected"]["params_total"] += 2208
    out = run(records)
    (d,) = out["disagreements"]
    assert d["id"] == "moonshotai/Kimi-K3" and d["fields"]["params_total"] == "wrong"
    assert out["results"]["all"]["fields_matched"] == 239


def test_mutation_swapped_layer_counts():
    records = copy.deepcopy(DATA["records"])
    h = by_id(records, "google/gemma-4-31B-it")["expected"]["layer_type_counts"]
    h["sliding_window_attention"], h["full_attention"] = h["full_attention"], h["sliding_window_attention"]
    (d,) = run(records)["disagreements"]
    assert d["fields"]["layer_type_counts"] == "wrong" and d["schedule"] == "match"


def test_mutation_reordered_schedule_with_the_same_histogram():
    records = copy.deepcopy(DATA["records"])
    r = by_id(records, "LiquidAI/LFM2.5-24B-A2B-Base")
    r["notes"] = [
        n.replace(
            "[2x short_convolution + 1x full_attention + 1x short_convolution]",
            "[3x short_convolution + 1x full_attention]",
        )
        for n in r["notes"]
    ]
    (d,) = run(records)["disagreements"]
    assert d["schedule"] == "wrong" and d["first_schedule_difference"] == 2
    assert d["fields"]["layer_type_counts"] == "match"  # a histogram alone cannot see order


def test_missing_evidence_is_not_an_incorrect_prediction():
    records = copy.deepcopy(DATA["records"])
    by_id(records, "Qwen/Qwen3-30B-A3B")["expected"]["head_dim"] = None
    by_id(records, "Qwen/Qwen3-235B-A22B")["sources"]["hidden_size"] = []
    r = by_id(records, "microsoft/phi-4")
    r["notes"] = [n for n in r["notes"] if not n.startswith(ai.SCHEDULE)]
    models = release(DATA["records"])
    del models["openai/gpt-oss-20b"]["pub"]["vocab_size"]
    out = run(records, models)
    status = out["results"]["all"]["status"]
    assert status == {"match": 237, "missing_prediction": 1, "missing_evidence": 1, "missing_reference": 1}
    assert out["results"]["all"]["schedules"] == {"match": 29, "missing_evidence": 1}


def test_mechanisms_missed_and_extra():
    records = copy.deepcopy(DATA["records"])
    by_id(records, "deepseek-ai/DeepSeek-V3")["mechanisms"].remove("moe")
    by_id(records, "microsoft/phi-4")["mechanisms"].append("moe")
    out = run(records)
    found = {d["id"]: (d["mechanisms_missed"], d["mechanisms_extra"]) for d in out["disagreements"]}
    assert found == {"deepseek-ai/DeepSeek-V3": (["moe"], []), "microsoft/phi-4": ([], ["moe"])}


@pytest.mark.parametrize(
    "change,message",
    [
        (lambda rs: rs.append(copy.deepcopy(rs[0])), "duplicate models"),
        (lambda rs: rs.pop(), "incomplete coverage"),
        (lambda rs: rs.append(dict(rs[0], id="lab/unplanned")), "outside the cohort"),
        (lambda rs: rs[0].update(revision="f" * 40), "revision differs"),
        (lambda rs: rs[0].update(config_sha256="0" * 64), "config hash differs"),
        (lambda rs: rs[0].update(human_reviewed=True), "human_reviewed false"),
        (lambda rs: rs[0].update(citation_verdicts={"config": True, "card": True}), "citation verdicts"),
        (lambda rs: rs[0].update(reviewer=" "), "reviewer missing"),
        (lambda rs: rs[0]["expected"].update(hidden_size=True), "malformed hidden_size"),
        (lambda rs: rs[0]["expected"].update(vocab_size=0), "malformed vocab_size"),
        (lambda rs: rs[0]["expected"].update(head_dim=64.0), "malformed head_dim"),
        (lambda rs: rs[0]["expected"].update(params_total="23971587712"), "malformed params_total"),
        (lambda rs: rs[0]["expected"].pop("head_dim"), "exactly"),
        (lambda rs: rs[0]["expected"]["layer_type_counts"].update(full_attention=11), "sum to num_layers"),
        (lambda rs: rs[0]["expected"]["layer_type_counts"].update(full_attention=-1), "malformed layer_type_counts"),
        (lambda rs: rs[0]["mechanisms"].append("retention"), "unsupported mechanisms"),
        (lambda rs: rs[0]["mechanisms"].append(rs[0]["mechanisms"][0]), "duplicate mechanisms"),
        (lambda rs: rs[0]["mechanisms"].remove("short_convolution"), "listed under mechanisms"),
    ],
)
def test_malformed_reviews_are_rejected(change, message):
    records = copy.deepcopy(DATA["records"])
    records.sort(key=lambda r: r["id"])  # rs[0] is LiquidAI/LFM2.5-24B-A2B-Base
    change(records)
    with pytest.raises(ai.ReviewError, match=message):
        run(records)


def test_unknown_and_ambiguous_layer_names_are_rejected(monkeypatch):
    records = copy.deepcopy(DATA["records"])
    h = by_id(records, "microsoft/phi-4")["expected"]["layer_type_counts"]
    h["retentive_attention"] = h.pop("full_attention")
    by_id(records, "microsoft/phi-4")["mechanisms"] = ["retentive_attention"]
    with pytest.raises(ai.ReviewError, match="unsupported mechanisms"):
        run(records)
    records = copy.deepcopy(DATA["records"])
    r = by_id(records, "openai/gpt-oss-20b")
    r["notes"] = [n.replace("1x sliding_window_attention", "1x local_attention") for n in r["notes"]]
    with pytest.raises(ai.ReviewError, match="unknown layer type in schedule"):
        run(records)
    with pytest.raises(ai.ReviewError, match="ambiguous"):
        ai.check_alias({**ai.ALIAS, "global_attention": "full_attention"})
    monkeypatch.setattr(ai, "ALIAS", {**ai.ALIAS, "global_attention": "full_attention"})
    with pytest.raises(ai.ReviewError, match="ambiguous"):
        run()


def test_a_release_at_another_revision_is_rejected():
    models = release(DATA["records"])
    models["microsoft/phi-4"]["source_commit"] = "0" * 40
    with pytest.raises(ai.ReviewError, match="reviewed revision"):
        run(models=models)


def test_validation_survives_python_optimisation():
    source = (ROOT / "tools/benchmark_ai.py").read_text()
    assert not re.search(r"^\s*assert\b", source, re.M)


def test_the_tracked_review_is_sanitized_and_unsigned():
    raw = (ROOT / "evals/ai-review-7a2.json").read_text()
    assert not ai.LOCAL.search(raw)
    assert all(r["human_reviewed"] is False and not r["citation_verdicts"] for r in DATA["records"])
    p = DATA["provenance"]
    assert p["human_reviewed"] is False and set(p["outputs"]) >= {"review-ai.json"}
    assert all(
        re.fullmatch(r"[0-9a-f]{64}", v) for group in ("inputs", "outputs", "scripts") for v in p[group].values()
    )
    assert sorted(r["id"] for r in DATA["records"]) == sorted(r["id"] for r in COHORT)


def test_the_saved_report_reproduces_from_the_release():
    site = ROOT / "site"
    try:
        models = b.read_models(site)
    except (FileNotFoundError, ValueError):
        pytest.skip("no reviewed release in site/ (run tools/release.py)")
    out = ai.score(DATA["records"], COHORT, models, DATA["provenance"])
    assert json.loads(json.dumps(out)) == json.loads((ROOT / "results/benchmark-7a-ai.json").read_text())
