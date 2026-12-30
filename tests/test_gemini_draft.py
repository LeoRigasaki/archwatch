"""Small offline contract check for untrusted research drafts."""

import json
import sys
from pathlib import Path

import pytest
from jsonschema import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import gemini_draft as lab  # noqa: E402


def test_draft_boundary():
    node = dict(
        id="a",
        component="input",
        operation="lookup",
        inputs=[],
        output_shape="d",
        stages=["unknown"],
        start_line=1,
        end_line=1,
    )
    draft = dict(
        version="research-v1",
        checkpoint="lab/toy@pin",
        configuration=[dict(key="d", value=4)],
        nodes=[node, dict(node, id="b", inputs=["a"])],
        state=[],
        unknowns=[],
    )

    def check(data):
        return lab.normalize(json.dumps(data), "lab/toy@pin", {"d": 4}, "lookup()")

    result = check(draft)
    assert result["status"] == "research_only"
    assert result["draft"]["nodes"][1]["inputs"] == ["n001"]
    with pytest.raises(ValidationError):
        check(dict(draft, approved=True))
    for invalid in (dict(node, inputs=["a"]), dict(node, end_line=2), dict(node, stages=["unknown", "decode"])):
        with pytest.raises(ValueError):
            check(dict(draft, nodes=[invalid]))
    with pytest.raises(ValueError, match="config"):
        check(dict(draft, configuration=[dict(key="d", value=5)]))
    with pytest.raises(ValueError, match="duplicate JSON"):
        lab.normalize('{"a":1,"a":2}', "", {}, "")


def test_evidence_paths_and_repair_scope():
    import gemini_review as review

    a = dict(
        id="q",
        component="A",
        operation="read",
        inputs=[],
        output_shape="d",
        stages=["prefill"],
        start_line=1,
        end_line=1,
    )
    b = dict(a, id="out", start_line=3, end_line=3)
    raw = json.dumps(
        dict(
            version="research-v1",
            checkpoint="toy@pin",
            configuration=[dict(key="d", value=4)],
            nodes=[a, b],
            state=[],
            unknowns=[],
        )
    )
    evidence = ("toy@pin", {"d": 4}, "q\nbody\nresult")
    spans = {"read": review.lines("L1"), "result": review.lines("L3–4, L9")}
    edges = {("read", "result")}

    def gaps(doc):
        assert doc["status"] == "research_only"
        return review.score(doc["draft"], spans, edges)["unresolved_paths"]

    assert gaps(lab.normalize(raw, *evidence)) == [["read", "result"]]
    assert not gaps(review.repair(raw, {"out": dict(b, inputs=["q"])}, {"out"}, *evidence))
    with pytest.raises(ValueError, match="scope"):
        review.repair(raw, {"q": a}, {"out"}, *evidence)
    with pytest.raises(ValueError, match="dependency"):
        review.repair(raw, {"out": dict(b, inputs=["out"])}, {"out"}, *evidence)

    assert review.review(raw, *evidence, spans, edges)["status"] == "structurally_valid"
    wrong = dict(json.loads(raw), version="1.0", checkpoint="toy")
    result = review.review(json.dumps(wrong), *evidence, spans, edges)
    assert result["status"] == "rejected"
    assert "checkpoint mismatch" in result["issues"]
    assert "$.version: const" in result["issues"]
    for malformed in ("", "null", '{"a":1,"a":2}', '{"nodes": []}'):
        assert review.review(malformed, *evidence, spans, edges)["status"] == "rejected"


def test_provider_failure_stops_without_a_draft(monkeypatch):
    from unittest.mock import MagicMock

    import gemini_trials

    transport = MagicMock()
    monkeypatch.setattr(gemini_trials, "HTTPSConnection", transport)
    connection = transport.return_value
    for status, reason in ((429, "quota"), (503, "http"), (None, "timeout")):
        connection.getresponse.return_value.status = status
        if status is None:
            connection.getresponse.side_effect = TimeoutError
        meta, text = gemini_trials.trial(b"{}", "test")
        assert meta["error"] == reason and text is None
    assert connection.close.call_count == 3
