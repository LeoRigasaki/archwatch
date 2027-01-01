"""Offline fault injection for the research runners and qualification writer."""

import datetime as dt
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import gemini_trials as trials
import quota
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


def confirmed_policy():
    policy = quota.load_policy()
    policy["providers"]["gemini"]["confirmed_on"] = dt.date.today().isoformat()
    return policy


@pytest.fixture
def ledger(tmp_path):
    return quota.SQLiteLedger(tmp_path / "quota.sqlite")


@pytest.fixture
def connection(monkeypatch):
    transport = Mock()
    monkeypatch.setattr(trials, "HTTPSConnection", transport)
    conn = transport.return_value
    conn.getresponse.return_value.status = 200
    return conn


def run(tmp_path, connection, data, ledger=None, folder="trial"):
    connection.getresponse.return_value.read.return_value = data
    body = b"request"
    ledger = ledger or quota.SQLiteLedger(tmp_path / "quota.sqlite")
    meta, raw = trials.attempt(tmp_path / folder, body, "private", MODEL, validate, policy=confirmed_policy(),
                               ledger=ledger, declared_free_tier=True, env={})  # fmt: skip
    connection.request.assert_called_once()
    connection.close.assert_called_once()
    assert "private" not in json.dumps(meta)
    for row in ledger.audit_log():
        assert "private" not in json.dumps(row)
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
    assert meta["status"] == "failed"
    assert not list((tmp_path / "trial").glob("response-*.json"))
    assert trials.cached(tmp_path, MODEL, meta["request_sha256"], validate) is None


def test_cache_is_bound_to_request_model_contents_and_evidence(tmp_path, connection):
    text = json.dumps(draft())
    meta, raw = run(
        tmp_path, connection, envelope([{"thought": True, "text": "private"}, {"text": text[:3]}, {"text": text[3:]}])
    )
    assert raw == text.encode() and meta["status"] == "succeeded"
    folder = tmp_path / "trial"
    (folder / "1.meta").write_bytes(b"{")
    digest = guard.sha(b"request")
    path = trials.cached(tmp_path, MODEL, digest, validate)
    assert path == folder / f"response-{meta['attempt']}.json"
    assert not trials.cached(tmp_path, trials.MODELS[0], digest, validate)
    assert not trials.cached(tmp_path, MODEL, "other", validate)
    with pytest.raises(ValueError, match="ARCHWATCH_CACHE_KEY"):
        trials.cached(tmp_path, MODEL, digest, validate, require_seal=True)
    assert not trials.cached(tmp_path, MODEL, digest, validate, key="k", require_seal=True)  # unsealed
    path.chmod(0o644)
    path.write_bytes(b"{}")
    assert not trials.cached(tmp_path, MODEL, digest, validate)
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    trials.save(legacy, 2, dict(request_sha256=digest, model=MODEL, status=200, finish="STOP",
                                response_sha256=guard.sha(b"{}")), b"{}")  # fmt: skip
    assert not trials.cached(tmp_path, MODEL, digest, validate)
    trials.save(legacy, 3, dict(request_sha256=digest, model=MODEL, status=200, finish="STOP",
                                response_sha256=guard.sha(text.encode())), text.encode())  # fmt: skip
    assert trials.cached(tmp_path, MODEL, digest, validate) == legacy / "3.json"


def test_sealed_shared_cache(tmp_path, connection):
    text = json.dumps(draft())
    connection.getresponse.return_value.read.return_value = envelope([{"text": text}])
    ledger = quota.SQLiteLedger(tmp_path / "quota.sqlite")
    meta, raw = trials.attempt(tmp_path / "trial", b"request", "private", MODEL, validate, policy=confirmed_policy(),
                               ledger=ledger, declared_free_tier=True, env={"ARCHWATCH_CACHE_KEY": "k1"})  # fmt: skip
    digest = guard.sha(b"request")
    assert meta["response_hmac"] == guard.seal_exchange(meta, raw, "k1") != guard.seal(raw, "k1")
    assert trials.cached(tmp_path, MODEL, digest, validate, key="k1", require_seal=True)
    assert not trials.cached(tmp_path, MODEL, digest, validate, key="other", require_seal=True)
    # The seal covers the request identity, not only the reply: relabelling the record breaks it.
    record_path = next((tmp_path / "trial/attempts").glob("*.json"))
    record = json.loads(record_path.read_text())
    for field, value in (("model", trials.MODELS[0]), ("request_sha256", "e" * 64), ("provider", "other"),
                         ("attempt", "f" * 16)):  # fmt: skip
        assert not guard.sealed_exchange(dict(record, **{field: value}), raw, record["response_hmac"], "k1")
    assert guard.sealed_exchange(record, raw, record["response_hmac"], "k1")
    assert not guard.sealed_exchange(record, raw + b" ", record["response_hmac"], "k1")
    assert not guard.sealed_exchange(dict(record, model=None), raw, record["response_hmac"], "k1")


def test_429_persists_across_process_boundaries(tmp_path, connection, monkeypatch):
    response = connection.getresponse.return_value
    response.status = 429
    response.getheader.side_effect = lambda name: "180" if name == "Retry-After" else None
    meta, raw = run(tmp_path, connection, b"private")
    assert raw is None and meta["error"] == "quota" and meta["cooldown_seconds"] == 180
    response.read.assert_not_called()
    fresh = quota.SQLiteLedger(tmp_path / "quota.sqlite")  # a new process opening the same ledger
    policy = confirmed_policy()
    now = trials.time.time()
    with pytest.raises(quota.Refused, match="cooldown"):
        fresh.reserve(policy, "gemini", MODEL, "b" * 64, now=now + 170)
    fresh.reserve(policy, "gemini", trials.MODELS[0], "b" * 64, now=now + 1)
    fresh.reserve(policy, "gemini", MODEL, "c" * 64, now=now + 200)


@pytest.mark.parametrize("error", [TimeoutError, ConnectionResetError, trials.HTTPException])
def test_failed_read_still_charged(tmp_path, connection, error):
    connection.getresponse.return_value.read.side_effect = error("private")
    ledger = quota.SQLiteLedger(tmp_path / "quota.sqlite")
    meta, raw = run(tmp_path, connection, b"", ledger=ledger)
    assert raw is None and meta["error"] == ("timeout" if error is TimeoutError else "unavailable")
    assert meta["status"] == "uncertain"
    assert [r[3] for r in ledger.reservations()] == ["uncertain"]


def test_parallel_workers_cannot_spend_same_quota(tmp_path):
    ledger = quota.SQLiteLedger(tmp_path / "quota.sqlite")
    policy = confirmed_policy()
    now = trials.time.time()

    def reserve(i):
        try:
            ledger.reserve(policy, "gemini", MODEL, f"{i:064x}", now=now)
        except quota.Refused as e:
            assert e.reason in ("token_limit", "minute_limit")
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


def test_quota_refusal_precedes_transport(tmp_path, connection):
    ledger = quota.SQLiteLedger(tmp_path / "quota.sqlite")
    policy = confirmed_policy()
    policy["providers"]["gemini"]["models"][MODEL]["rpd"] = 5  # reserve_rpd 5 leaves nothing
    with pytest.raises(quota.Refused, match="daily_limit"):
        trials.attempt(tmp_path / "t", b"test", "key", MODEL, validate, policy=policy, ledger=ledger,
                       declared_free_tier=True, env={})  # fmt: skip
    connection.request.assert_not_called()
    (record,) = [json.loads(p.read_text()) for p in (tmp_path / "t/attempts").glob("*.json")]
    assert record["status"] == "refused" and record["reason"] == "daily_limit"


def test_no_credentials_needed_for_valid_cache(tmp_path, connection, monkeypatch):
    payload = {"generationConfig": {"responseJsonSchema": {"properties": {}}}}
    monkeypatch.setattr(trials, "packet", lambda *args, **kw: (payload, (PIN, {"text": {"width": 3}}, "source")))
    monkeypatch.setattr(trials, "ROOT", tmp_path)
    policy = tmp_path / "research.yaml"
    policy.write_text(quota.POLICY.read_text().replace("confirmed_on: null", f"confirmed_on: {dt.date.today()}"))
    monkeypatch.setattr(quota, "POLICY", policy)
    monkeypatch.setenv("ARCHWATCH_QUOTA_PATH", str(tmp_path / "quota.sqlite"))
    monkeypatch.delenv("ARCHWATCH_QUOTA_DSN", raising=False)
    connection.getresponse.return_value.read.return_value = envelope([{"text": json.dumps(draft())}])
    monkeypatch.setenv("GEMINI_API_KEY", "private")
    monkeypatch.setattr(sys, "argv", ["runner", "paper", "--send", "--confirm-free-tier"])
    trials.main()
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setattr(sys, "argv", ["runner", "paper"])
    with pytest.raises(SystemExit) as hit:
        trials.main()
    assert hit.value.code is None
    connection.request.assert_called_once()


@pytest.mark.parametrize("error", ["malformed", "timeout", "quota", "refused"])
def test_failed_correction_leaves_folder_retryable(tmp_path, connection, monkeypatch, error):
    import inkling_correction as correction

    body = b"request"
    monkeypatch.setattr(correction, "build", lambda folder: (body, {}, draft()))
    folder = tmp_path / "exchange"
    folder.mkdir()
    (folder / "request.json").write_bytes(body)
    response = connection.getresponse.return_value
    if error == "malformed":
        response.read.return_value = envelope([{"text": "{}"}])
    elif error == "timeout":
        response.read.side_effect = TimeoutError
    else:
        response.status = 429
    policy = confirmed_policy()
    ledger = quota.SQLiteLedger(tmp_path / "quota.sqlite")
    if error == "refused":
        ledger.cooldown(f"gemini:default:{correction.MODEL}", 600, "test")
    args = dict(declared_free_tier=True, env={"GEMINI_API_KEY": "private"}, policy=policy, ledger=ledger)
    with pytest.raises(quota.Refused if error == "refused" else SystemExit):
        correction.send(folder, guard.sha(body), **args)
    assert not any((folder / n).exists() for n in ("response.json", "result.json", "FREEZE.sha256"))
    (record,) = [json.loads(p.read_text()) for p in (folder / "attempts").glob("*.json")]
    expected = {"malformed": "failed", "timeout": "uncertain", "quota": "failed", "refused": "refused"}[error]
    assert record["status"] == expected and "private" not in json.dumps(record)
    if error == "refused":
        connection.request.assert_not_called()
    # Retry once the cooldown has passed: a valid reply is accepted and frozen without manual cleanup.
    ledger2 = quota.SQLiteLedger(tmp_path / "quota2.sqlite")
    response.status, response.read.side_effect = 200, None
    response.getheader.return_value = None
    response.read.return_value = envelope([{"text": json.dumps(dict(checkpoint=PIN))}])
    with pytest.raises(SystemExit):  # the patch schema rejects this reply: still no freeze
        correction.send(folder, guard.sha(body), **dict(args, ledger=ledger2))
    assert not (folder / "FREEZE.sha256").exists()
