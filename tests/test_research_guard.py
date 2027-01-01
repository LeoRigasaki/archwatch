"""Offline fault injection for the research runners and qualification writer."""

import json
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import gemini_trials as trials
import research_guard as guard

PIN = "toy/model@pin"
MODEL = trials.MODELS[-1]


def draft():
    return dict(
        version="research-v1",
        checkpoint=PIN,
        configuration=[dict(key="text.width", value=3)],
        nodes=[
            dict(
                id="input",
                component="tokens",
                operation="read tokens",
                inputs=[],
                output_shape="B",
                stages=["decode"],
                start_line=1,
                end_line=1,
            )
        ],
        state=[],
        unknowns=[],
    )


def validate(raw):
    return guard.validate(raw, PIN, {"text": {"width": 3}}, "source")


def envelope(parts, finish="STOP"):
    return json.dumps(dict(candidates=[dict(finishReason=finish, content=dict(parts=parts))])).encode()


@pytest.fixture
def connection(monkeypatch):
    transport = Mock()
    monkeypatch.setattr(trials, "HTTPSConnection", transport)
    conn = transport.return_value
    conn.getresponse.return_value.status = 200
    return conn


def run(tmp_path, connection, data):
    connection.getresponse.return_value.read.return_value = data
    body = b"request"
    meta, raw = trials.attempt(tmp_path, body, "private", MODEL, validate, used=0)
    connection.request.assert_called_once()
    connection.close.assert_called_once()
    assert "private" not in json.dumps(meta)
    return meta, raw


@pytest.mark.parametrize(
    "data",
    [
        b"not json",
        b"\xff",
        b"null",
        b'{"candidates":[]}',
        b'{"candidates":[], "candidates":[]}',
        b'{"candidates":[{},{}]}',
        b"[" * 2000 + b"]" * 2000,
        b"x" * (guard.MAX_REPLY + 1),
        envelope([{"text": "private", "thought": True}]),
        envelope([{"text": "private"}], "MAX_TOKENS"),
        envelope([{"text": "private"}], "private"),
        envelope([{"text": "private", "functionCall": {}}]),
        envelope([{"text": "{}"}]),
        envelope([{"text": json.dumps(dict(draft(), checkpoint="private"))}]),
        envelope([{"text": '{"x":NaN}'}]),
        envelope([{"text": '{"x":1e400}'}]),
        envelope([{"text": "\ud800"}]),
    ],
)
def test_malformed_never_becomes_a_cache_hit(tmp_path, connection, data):
    meta, raw = run(tmp_path, connection, data)
    assert raw is None and meta["error"] in {"incomplete", "malformed", "invalid_draft"}
    folder = tmp_path / "trial"
    folder.mkdir()
    trials.save(folder, 0, meta, raw)
    assert not list(folder.glob("*.json"))
    assert trials.cached(tmp_path, MODEL, meta["request_sha256"], validate) is None


def test_cache_is_bound_to_request_model_contents_and_evidence(tmp_path, connection):
    text = json.dumps(draft())
    meta, raw = run(
        tmp_path, connection, envelope([{"thought": True, "text": "private"}, {"text": text[:3]}, {"text": text[3:]}])
    )
    assert raw == text.encode() and meta["scope"] == "research_only"
    folder = tmp_path / "trial"
    folder.mkdir()
    trials.save(folder, 0, meta, raw)
    (folder / "1.meta").write_bytes(b"{")
    digest = guard.sha(b"request")
    path = trials.cached(tmp_path, MODEL, digest, validate)
    assert path == folder / "0.json"
    assert not trials.cached(tmp_path, trials.MODELS[0], digest, validate)
    assert not trials.cached(tmp_path, MODEL, "other", validate)
    path.write_bytes(b"{}")
    assert not trials.cached(tmp_path, MODEL, digest, validate)
    trials.save(folder, 2, dict(meta, response_sha256=guard.sha(b"{}")), b"{}")
    assert not trials.cached(tmp_path, MODEL, digest, validate)


def test_429_persists_across_process_boundaries(tmp_path, connection, monkeypatch):
    response = connection.getresponse.return_value
    response.status = 429
    response.getheader.return_value = "180"
    now = trials.time.time()
    monkeypatch.setattr(trials.time, "time", lambda: now)
    meta, raw = run(tmp_path, connection, b"private")
    assert raw is None and meta["error"] == "quota"
    response.read.assert_not_called()
    with pytest.raises(ValueError, match="cooldown"):
        trials.reserve(tmp_path, MODEL, "next", 0, now + 179)
    trials.reserve(tmp_path, trials.MODELS[0], "next", 0, now + 1)
    trials.reserve(tmp_path, MODEL, "next", 0, now + 180)


@pytest.mark.parametrize("error", [TimeoutError, ConnectionResetError, trials.HTTPException])
def test_failed_read_still_charged(tmp_path, connection, error):
    connection.getresponse.return_value.read.side_effect = error("private")
    meta, raw = run(tmp_path, connection, b"")
    assert raw is None and meta["error"] == ("timeout" if error is TimeoutError else "unavailable")
    with sqlite3.connect(tmp_path / "quota.sqlite") as db:
        assert db.execute("select used from attempts").fetchall() == [(1,)]


def test_parallel_workers_cannot_spend_same_quota(tmp_path):
    now = trials.time.time()

    def reserve(i):
        try:
            trials.reserve(tmp_path, MODEL, str(i), 0, now)
        except ValueError as e:
            assert "minute budget" in str(e)
            return False
        return True

    with ThreadPoolExecutor(6) as pool:
        assert sum(pool.map(reserve, range(12))) == 2


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["configuration"][0].update(value=True),
        lambda d: d["configuration"][0].update(value=4),
        lambda d: d["nodes"][0].update(inputs=["input"]),
        lambda d: d["nodes"][0].update(end_line=2),
        lambda d: d["nodes"][0].update(stages=["unknown", "decode"]),
        lambda d: d["nodes"][0].update(icon="x"),
        lambda d: d["nodes"].append(d["nodes"][0]),
        lambda d: d.update(state=[dict(name="s", source_line=2, dtype="x", shape="x")]),
    ],
)
def test_draft_rejected_before_lowering(change):
    d = draft()
    change(d)
    with pytest.raises(ValueError):
        validate(json.dumps(d))


@pytest.mark.parametrize(
    "bad",
    [
        dict(op="novel"),
        dict(ic="novel"),
        dict(example={"id": "novel"}),
        dict(example={"id": "op_step", "args": {"op": "novel"}}),
    ],
)
def test_unknown_drawing_proposals_stay_outside_yaml(tmp_path, bad, monkeypatch):
    import arch_generate

    monkeypatch.setattr(trials, "_send", lambda *a: pytest.fail("provider invoked"))
    node = dict(id="node", op="add", ic="add", example={"id": "op_step", "args": {"op": "add"}})
    graph = {"hybrid": {"sections": {"s": {"nodes": [node]}}}}
    doc = dict(version=2, models=[dict(id="toy", revision="pin", qualification=True, graph=graph)])
    arch_generate.write_candidate(doc, tmp_path / "known.yaml")
    node.update(bad)
    with pytest.raises(ValueError, match="unregistered"):
        arch_generate.write_candidate(doc, tmp_path / "candidate.yaml")
    assert not (tmp_path / "candidate.yaml").exists()
    (proposal,) = (tmp_path / "proposals").glob("*.json")
    report = json.loads(proposal.read_text())
    assert report["status"] == "review_required" and report["proposals"][0]["value"] == "novel"


def test_retry_after_date_and_invalid_headers(monkeypatch):
    monkeypatch.setattr(trials.time, "time", lambda: 0)
    assert trials.retry_delay("Thu, 01 Jan 1970 00:02:00 GMT") >= 120
    assert trials.retry_delay("not a date") == 0


def test_quota_refusal_precedes_transport(tmp_path, connection):
    with pytest.raises(ValueError, match="daily reserve"):
        trials.attempt(tmp_path, b"test", "key", MODEL, validate, used=trials.LIMITS[MODEL][1])
    connection.request.assert_not_called()


def test_no_credentials_needed_for_valid_cache(tmp_path, connection, monkeypatch):
    payload = {"generationConfig": {"responseJsonSchema": {"properties": {}}}}
    monkeypatch.setattr(trials, "packet", lambda *args, **kw: (payload, (PIN, {"text": {"width": 3}}, "source")))
    monkeypatch.setattr(trials, "ROOT", tmp_path)
    connection.getresponse.return_value.read.return_value = envelope([{"text": json.dumps(draft())}])
    monkeypatch.setenv("GEMINI_API_KEY", "private")
    monkeypatch.setattr(sys, "argv", ["runner", "paper", "--send", "--confirm-free-tier", "--used-today", "0"])
    trials.main()
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setattr(sys, "argv", ["runner", "paper"])
    with pytest.raises(SystemExit) as hit:
        trials.main()
    assert hit.value.code is None
    connection.request.assert_called_once()


@pytest.mark.parametrize("error", ["malformed", "timeout", "quota"])
def test_failed_correction_freezes_metadata_only(tmp_path, connection, monkeypatch, error):
    import inkling_correction as correction

    body = b"request"
    monkeypatch.setenv("GEMINI_API_KEY", "private")
    monkeypatch.setattr(correction, "build", lambda folder: (body, {}, draft()))
    (tmp_path / "request.json").write_bytes(body)
    response = connection.getresponse.return_value
    if error == "malformed":
        response.read.return_value = envelope([{"text": "{}"}])
    elif error == "timeout":
        response.read.side_effect = TimeoutError
    else:
        response.status = 429
    with pytest.raises(SystemExit):
        correction.send(tmp_path, 0, guard.sha(body), tmp_path / "ledger")
    assert not (tmp_path / "response.json").exists()
    assert json.loads((tmp_path / "result.json").read_bytes())["error"] == (
        "invalid_draft" if error == "malformed" else error
    )
    for line in (tmp_path / "FREEZE.sha256").read_text().splitlines():
        digest, name = line.split()
        assert guard.sha((tmp_path / name).read_bytes()) == digest
    with pytest.raises(FileExistsError):
        correction.send(tmp_path, 0, guard.sha(body), tmp_path / "ledger")
    connection.request.assert_called_once()


def test_markup_and_duplicate_keys_cannot_enter_drafts():
    for raw in ['{"a":1,"a":2}', json.dumps(dict(draft(), unknowns=["</script>"]))]:
        with pytest.raises(ValueError):
            guard.strict(raw)


def test_preview_rejects_external_renderer(tmp_path):
    import arch_preview

    with pytest.raises(SystemExit) as stopped:
        arch_preview.main(
            ["--name", "scratch", str(tmp_path / "draft.yaml"), "--renderer", str(tmp_path / "external.js")]
        )
    assert stopped.value.code == 2


def test_invalid_cache_claims_do_not_default_to_bf16():
    from types import SimpleNamespace

    import arch_generate

    node = SimpleNamespace(op="cache", file="model", lines=[1], attrs={})
    stack = SimpleNamespace(instances={}, templates={"layer": {"nodes": [node]}}, variants=["layer"])
    claim = dict(name="state", source_line=1, shape="(B, 8)", dtype="unspecified")
    with pytest.raises(ValueError, match="unresolved cache"):
        arch_generate.cache_model(stack, None, {"state": [claim]}, None, None)


def test_lowering_isolated_after_failed_packet(monkeypatch):
    import arch_generate as gen

    def lower(packet, out, *, analysis):
        assert not gen.lo.SCOPE_TITLES and not gen.lo.CLASS_PREFIX
        gen.lo.SCOPE_TITLES["shared"] = packet
        gen.lo.CLASS_PREFIX = packet
        if packet == "broken":
            raise ValueError("bad packet")
        return packet

    monkeypatch.setattr(gen, "_generate", lower)
    with pytest.raises(ValueError, match="bad packet"):
        gen.main("broken", None)
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(lambda name: gen.main(name, None), ["a", "b"])) == ["a", "b"]


def test_preview_supplies_only_missing_numeric_contract_fields(tmp_path):
    import hashlib

    import arch_preview

    config = tmp_path / "config.json"
    config.write_text(json.dumps({"text_config": {"size": 4, "width": 7, "other": 1, "label": "text"}}))
    packet = tmp_path / "packet.yaml"
    packet.write_text(
        json.dumps(
            {
                "checkpoint": PIN,
                "config": {"path": str(config), "sha256": hashlib.sha256(config.read_bytes()).hexdigest()},
            }
        )
    )
    params = {"width": 2}
    entry = {"id": "toy/model", "revision": "pin"}
    arch_preview.complete_parameters(params, ["size", "width", "label"], packet, entry)
    assert params == {"size": 4, "width": 2}
    with pytest.raises(ValueError, match="revision mismatch"):
        arch_preview.complete_parameters(params, [], packet, dict(entry, revision="other"))
    config.write_text("{}")
    with pytest.raises(ValueError, match="changed evidence"):
        arch_preview.complete_parameters(params, ["size"], packet, entry)
