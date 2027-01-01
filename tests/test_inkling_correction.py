"""No network. Exercise correction guards on small examples."""

import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import inkling_correction as ic  # noqa: E402
import inkling_review as review  # noqa: E402


def test_fact_types():
    validator = Draft202012Validator(ic.SCHEMA["properties"]["configuration"])
    for value in [0.1, [0, 2, 3], False, 9, "activation"]:
        assert validator.is_valid([dict(key="test", value=value)])
    assert not validator.is_valid([dict(key="test", value=[1.5])])
    with pytest.raises(ValueError, match="duplicate"):
        review.strict('{"a":2,"a":3}')


def test_recurrence_and_missing_edge():
    nodes = [dict(id="x", inputs=["previous:y"]), dict(id="y", inputs=["x"])]
    assert not review.check_graph(nodes)
    nodes[0]["inputs"] = ["y"]
    assert "cycle" in review.check_graph(nodes)[0]
    nodes[0]["inputs"] = ["previous:missing"]
    assert "unknown edge" in review.check_graph(nodes)[0]


def test_sources_and_schedule():
    cite = dict(source="x", start_line=1, end_line=60)
    lines = {"x": list(range(1, 63))}
    assert not review.citations([cite], lines)
    assert len(review.citations([dict(cite, end_line=61), dict(cite, source="other")], lines)) == 2
    trace = dict(
        visits=[dict(layer=0, cache=0), dict(layer=0, cache=1)], cache=dict(layers=[dict(kv=dict(limit=None))])
    )
    schedule = dict(physical_layers=1, visit_order=[0, 0], cache_indices=[0, 0], full_attention_layers=[0])
    assert review.check_schedule(schedule, trace) == ["schedule: cache_indices"]


def test_budget_refusal_and_no_replay(tmp_path, monkeypatch):
    import datetime as dt

    import quota

    monkeypatch.setattr(ic, "build", lambda f: (b"abc", None, None))
    monkeypatch.setattr(ic.trials, "_send", lambda *a, **k: pytest.fail("unexpected send"))
    (tmp_path / "request.json").write_bytes(b"abc")
    policy = quota.load_policy()
    policy["providers"]["gemini"]["confirmed_on"] = dt.date.today().isoformat()
    policy["providers"]["gemini"]["models"][ic.MODEL]["rpd"] = 5
    ledger = quota.SQLiteLedger(tmp_path / "q.sqlite")
    args = dict(declared_free_tier=True, env={"GEMINI_API_KEY": "fake"}, policy=policy, ledger=ledger)
    with pytest.raises(ValueError, match="request changed"):
        ic.send(tmp_path, "wrong", **args)
    for _ in range(2):  # a refusal sends nothing and never blocks the folder
        with pytest.raises(quota.Refused, match="daily_limit"):
            ic.send(tmp_path, ic.sha(b"abc"), **args)
    assert len(list((tmp_path / "attempts").glob("*.json"))) == 2
    with pytest.raises(quota.Refused, match="billing_unverified"):
        ic.send(tmp_path, ic.sha(b"abc"), **dict(args, declared_free_tier=False))
    (tmp_path / "FREEZE.sha256").write_text("")
    with pytest.raises(quota.Refused, match="frozen_exchange"):
        ic.send(tmp_path, ic.sha(b"abc"), **args)


def test_restart_producers():
    trace = dict(
        visits=[dict(visit=2, layer=0, cache=2, hidden=0, message=dict(index=0, blocks=["embedding"], final=1))],
        cache=dict(layers=[dict(kv=dict(limit=None))]),
    )
    schedule = dict(
        physical_layers=1,
        visit_order=[0],
        cache_indices=[2],
        full_attention_layers=[0],
        restarts=[dict(visit=2, hidden=0, previous_final=1, previous_blocks=[-1])],
    )
    assert not review.check_schedule(schedule, trace)
    schedule["restarts"][0]["previous_final"] = 0
    assert review.check_schedule(schedule, trace) == ["schedule: restarts"]
