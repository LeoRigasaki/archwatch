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
        meta, text = gemini_trials._send(b"{}", "test")
        assert meta["error"] == reason and text is None
    assert connection.close.call_count == 3


def test_stage_semantics_and_bounded_correction(monkeypatch):
    import hashlib

    import gemini_semantics as checks

    source = 'self.register_buffer("k_cache", value)\n' + "\n" * 900
    monkeypatch.setattr(checks, "SOURCE", hashlib.sha256(source.encode()).hexdigest())

    def node(key, line, op, inputs, stage):
        return dict(
            id=key,
            start_line=line,
            end_line=line,
            operation=op,
            component="attention",
            inputs=inputs,
            stages=[stage],
            output_shape="B S 32 128",
        )

    draft = dict(
        nodes=[
            node("q", 460, "query", [], "prefill"),
            node("k", 483, "top-64", [], "prefill"),
            node("m", 586, "mask", ["k"], "decode"),
        ],
        state=[dict(name="k_cache", dtype="float32", source_line=2)],
    )
    config = dict(index_topk=2048, index_n_heads=64, index_head_dim=128)
    result = checks.probe(draft, source, config)
    assert {"q", "k", "m", "buffer:k_cache"} <= result["flags"].keys()
    assert "selection->prefill_mask" in result["unresolved"]
    fixed, changes = checks.corrections(draft, source, config)
    assert len(changes) == 2 and fixed["state"][0]["source_line"] == 1
    assert draft["nodes"][2]["stages"] == ["decode"]
    assert "selection->prefill_mask" not in checks.probe(fixed, source, config)["unresolved"]
    with pytest.raises(ValueError):
        checks.probe(draft, source + "changed", config)


def test_pinned_scale_dependency_is_repaired_only_for_unique_producer(monkeypatch):
    import hashlib

    import gemini_semantics as checks

    source = "\n" * 558 + "end_pos = start_pos + seqlen\nqr = self.q_norm(self.wq_a(x))"
    monkeypatch.setattr(checks, "SOURCE", hashlib.sha256(source.encode()).hexdigest())

    def node(key, op, first, last):
        return dict(
            id=key,
            component="Indexer",
            operation=op,
            start_line=first,
            end_line=last,
            stages=["decode"],
            inputs=[],
            output_shape="B S D",
        )

    draft = dict(
        state=[],
        nodes=[
            node("norm", "query RMSNorm", 559, 559),
            node("q", "FP8 quantize", 474, 474),
            node("w", "scale weights", 478, 479),
        ],
    )
    fixed, edits = checks.corrections(draft, source, {})
    assert edits == ["citation:norm", "dependency:w"]
    assert fixed["nodes"][0]["start_line"] == 560
    assert fixed["nodes"][-1]["inputs"] == ["q"]
    assert "query_quant->weights" not in checks.probe(fixed, source, {})["unresolved"]
    draft["nodes"].insert(1, node("q2", "FP8 quantize", 474, 474))
    ambiguous, _ = checks.corrections(draft, source, {})
    assert not ambiguous["nodes"][-1]["inputs"]


def test_reservations_persist_and_keep_personal_quota(tmp_path):
    import datetime as dt

    import gemini_trials as t
    import quota

    lite, flash, hydrogen = t.MODELS
    policy = quota.load_policy()
    policy["providers"]["gemini"].update(confirmed_on=dt.date.today().isoformat(), project_rpd=1000)
    ledger = quota.SQLiteLedger(tmp_path / "q.sqlite")
    now = 1800000000
    digest = lambda c: c * 64  # noqa: E731
    for i in range(15):  # 20 per day minus a personal reserve of 5
        ledger.reserve(policy, "gemini", flash, f"{i:064x}", now=now + 61 * i)
    with pytest.raises(quota.Refused, match="daily_limit"):
        quota.SQLiteLedger(tmp_path / "q.sqlite").reserve(policy, "gemini", flash, digest("b"), now=now + 61 * 15)
    first = ledger.reserve(policy, "gemini", hydrogen, digest("a"), now=now)
    ledger.reserve(policy, "gemini", hydrogen, digest("c"), now=now + 1)
    with pytest.raises(quota.Refused, match="token_limit|minute_limit"):
        ledger.reserve(policy, "gemini", hydrogen, digest("d"), now=now + 2)
    with pytest.raises(quota.Refused, match="duplicate_in_flight"):
        ledger.reserve(policy, "gemini", hydrogen, digest("a"), now=now + 61)
    ledger.finish(first, "succeeded", now=now + 62)
    rid = ledger.reserve(policy, "gemini", hydrogen, digest("a"), now=now + 63)
    with pytest.raises(quota.Refused, match="duplicate_in_flight"):
        ledger.reserve(policy, "gemini", hydrogen, digest("a"), now=now + 122)
    ledger.finish(rid, "failed")
    with pytest.raises(quota.Refused, match="duplicate_limit"):
        ledger.reserve(policy, "gemini", hydrogen, digest("a"), now=now + 122)
    ledger.reserve(policy, "gemini", hydrogen, digest("a"), now=now + 86402)
    ledger.reserve(policy, "gemini", lite, digest("a"), now=now)


@pytest.mark.parametrize("status", [429, 503])
def test_manual_runner_cache_and_no_retry(tmp_path, monkeypatch, status):
    from unittest.mock import Mock

    import gemini_trials as t

    monkeypatch.setattr(t, "ROOT", tmp_path)
    monkeypatch.setattr(
        t,
        "packet",
        lambda p, **kwargs: (
            {
                "generationConfig": {"responseJsonSchema": {"properties": {}}},
                "contents": [{"parts": [{"text": "Research checkpoint test@pin independently."}]}],
            },
            ("test@pin", {"d": 1}, "source"),
        ),
    )
    import datetime as dt

    import quota

    send = Mock(return_value=({"status": status}, None))
    monkeypatch.setattr(t, "_send", send)
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    policy = tmp_path / "research.yaml"
    policy.write_text(quota.POLICY.read_text().replace("confirmed_on: null", f"confirmed_on: {dt.date.today()}"))
    monkeypatch.setattr(quota, "POLICY", policy)
    monkeypatch.setenv("ARCHWATCH_QUOTA_PATH", str(tmp_path / "quota.sqlite"))
    monkeypatch.delenv("ARCHWATCH_QUOTA_DSN", raising=False)
    argv = ["lab", "paper", "--runs", "2", "--fresh", "--send", "--confirm-free-tier", "--used-today", "4"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as stopped:
        t.main()
    assert stopped.value.code == 1
    send.assert_called_once()
    folder = next((tmp_path / "build/lab66").glob("gemini-*"))
    import hashlib

    digest = hashlib.sha256(send.call_args.args[0]).hexdigest()
    (folder / "1.meta").write_text(json.dumps(dict(model=t.MODELS[0], request_sha256=digest, finish="STOP")))
    (folder / "1.json").write_text("{}")
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setattr(sys, "argv", argv[:2])
    with pytest.raises(SystemExit) as exit_info:
        t.main()
    assert exit_info.value.code == 2  # malformed cache cannot qualify and sending needs --send
    send.assert_called_once()


def test_fused_key_requires_order_and_matching_stage(monkeypatch):
    import hashlib

    import gemini_semantics as checks

    source = "\n" * 500
    monkeypatch.setattr(checks, "SOURCE", hashlib.sha256(source.encode()).hexdigest())
    node = dict(
        id="fused",
        component="Indexer",
        operation="Project key via wk then LayerNorm",
        start_line=466,
        end_line=467,
        inputs=[],
        stages=["prefill"],
        output_shape="B S D",
    )
    draft = dict(nodes=[node], state=[])
    result = checks.probe(draft, source, {})
    assert result["fused_nodes"] == ["fused"]
    assert "index_key->key_norm:decode" in result["missing_stages"]
    assert "index_key->key_norm:prefill" not in result["missing_stages"]
    for text in ("LayerNorm then wk", "wk without LayerNorm"):
        node["operation"] = text
        assert not checks.probe(draft, source, {})["fused_nodes"]
