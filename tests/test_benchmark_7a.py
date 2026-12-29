import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import benchmark_7a as b  # noqa: E402


def test_strict_missing_and_types():
    result = b.score({"a": 1, "b": True, "c": 4, "d": 0}, {"a": True, "b": 1, "c": None})
    assert b.tally([{"scores": result}]) == dict(total=4, correct=0, wrong=2, missing=2)
    with pytest.raises(ValueError):
        b.parse('{"a":1,"a":2}')


def test_no_cross_revision_score():
    frozen = b.audit_labels({})
    mid = next(iter(frozen))
    assert len(frozen) == 18
    row = b.audit_labels({mid: {"source_commit": "stale"}})[mid]
    assert row["status"] == "stale" and "scores" not in row


@pytest.mark.parametrize(
    "updates",
    [
        {"num_attention_heads": False},
        {"num_key_value_heads": 3},
        {"num_hidden_layers": 0},
        {"num_experts": 2, "num_experts_per_tok": 3},
        {"num_experts_per_tok": 1},
        {"n_heads": 8},
        {"hidden_size": 15},
        {"layer_types": ["conv"]},
    ],
)
def test_invalid_config(updates):
    config = dict(num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2, hidden_size=16)
    with pytest.raises(ValueError):
        b.reference(config | updates)


def test_order_and_partition():
    c = dict(linear_attn_config=dict(kda_layers=[1], full_attn_layers=[2]))
    assert b.schedule(c, 2) == ["kda_linear", "full_attention_mla"]
    with pytest.raises(ValueError):
        b.schedule(c | dict(dsa_config=dict(dsa_layers=[1])), 2)
    c["linear_attn_config"]["kda_layers"] = [2]
    with pytest.raises(ValueError):
        b.schedule(c, 2)
    assert b.schedule({}, 4) is None


def test_embedding_selection():
    weights = {
        "model.embed_tokens.weight": {"shape": [500, 64]},
        "model.layers.2.embed_tokens.weight": {"shape": [500, 64]},
        "cls_net.model.embed_tokens.weight": {"shape": [2, 64]},
    }
    assert b.embedding(weights) == [500, 64]
    with pytest.raises(ValueError):
        b.embedding(weights | {"tok_embeddings.weight": {"shape": [1024, 64]}})


def test_leakage():
    rows = b.parse((b.EVAL / "review-7a.json").read_bytes())
    lock = b.parse((b.ROOT / "docs/evidence-6c.json").read_bytes())
    families = {r["id"]: r["id"] for r in rows}
    b.check_split(rows, lock, b.audit_labels({}), families)
    with pytest.raises(ValueError):
        b.check_split(rows[1:], lock, {}, families)
    with pytest.raises(ValueError):
        b.check_split(rows + [rows[0]], lock, {}, families)
    with pytest.raises(ValueError):
        b.check_split(rows, lock, {rows[0]["id"]}, families)
    with pytest.raises(ValueError, match="leakage"):
        b.check_split(rows, lock, {}, dict.fromkeys(families, "same"))


def test_controls():
    models = {"a": {"source_commit": "v"}}
    r = dict(revision="v", status="held", unsupported="rejected")
    assert b.controls_summary({"a": r}, models)["holds"] == 1
    for bad in [{}, {"a": r | dict(revision="old")}, {"a": r | dict(unsupported="accepted")}]:
        with pytest.raises(ValueError):
            b.controls_summary(bad, models)


def test_unsigned_review_and_wrong_fields():
    cohort = [dict(id="test", split="reserved", revision="a" * 40)]
    forms = b.templates(cohort)
    with pytest.raises(ValueError):
        b.review_scores(forms, cohort, {})
    f = forms[0]
    f.update(
        reviewer="fixture",
        human_reviewed=True,
        mechanisms=["full_attention"],
        citation_verdicts=dict(config=True, card=False),
    )
    with pytest.raises(ValueError):
        b.review_scores(forms, cohort, {})
    f["expected"] = dict.fromkeys(b.REVIEW_FIELDS, 1) | dict(layer_type_counts={"full_attention": 1})
    f["sources"] = {key: ["test source"] for key in b.REVIEW_FIELDS}
    m = dict(pub={}, source_commit="a" * 40, layers=["full_attention"])
    result = b.review_scores(forms, cohort, {"test": m})["reserved"]
    assert result["fields"]["missing"] == 7 and result["citations"]["correct"] == 1
    with pytest.raises(ValueError):
        b.review_scores(forms * 2, cohort, {"test": m})
    for bad in ([], ["full_attention"] * 2, "full_attention", ["other"]):
        with pytest.raises(ValueError):
            b.review_scores([f | dict(mechanisms=bad)], cohort, {"test": m})
    for bad in ([], [" "], "source", [True]):
        with pytest.raises(ValueError):
            b.review_scores([f | dict(sources=dict.fromkeys(b.REVIEW_FIELDS, bad))], cohort, {"test": m})
