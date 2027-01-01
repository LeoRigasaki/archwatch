"""Phase 6E.1: Discord /add intake and the preview-only Actions handoff. Offline: signatures come from keys generated
here, IDs are synthetic, Discord is never contacted and GitHub is a recording mock."""

import copy
import hashlib
import io
import json
import logging
import sys
import threading
import time
from pathlib import Path

import pytest
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src"), str(ROOT / "reader")]
import discord_intake as di  # noqa: E402

APP, USER, GUILD, CHANNEL = "111111111111111111", "222222222222222222", "333333333333333333", "444444444444444444"
KEY = Ed25519PrivateKey.generate()
PUBLIC = KEY.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
NOW = 1_800_000_000
TOKEN = "interaction-token-must-not-be-logged"
ACTIONS_TOKEN = "ghs_actions_token_must_not_be_logged"


def sources():
    """Real eligibility inputs plus one synthetic official publisher for new-checkpoint cases."""
    s = di.eligibility_sources()
    s = dict(s, policy=copy.deepcopy(s["policy"]))
    s["policy"]["publishers"]["Synthetic Lab"] = ["synthetic-lab"]
    s["catalog"] = dict(s["catalog"])
    s["catalog"]["synthetic-lab/Toy-Alpha-7B"] = {"a" * 40}
    s["catalog"]["synthetic-lab/Toy-Alpha-7B-Base"] = {"b" * 40}
    s["catalog"]["synthetic-lab/Toy-Twin"] = {"c" * 40, "d" * 40}
    s["exclusions"] = dict(s["exclusions"], **{"synthetic-lab/Toy-Rejected": {"reason": "synthetic exclusion"}})
    return s


SOURCES = sources()


def config(**overrides):
    c = di.load_config()
    c.update(application_id=APP, allowed_users=[USER], allowed_guilds=[GUILD], allowed_channels=[CHANNEL])
    c.update(overrides)
    return c


class Recorder:
    def __init__(self, status=204, error=None):
        self.calls, self.status, self.error = [], status, error
        self.lock = threading.Lock()

    def __call__(self, method, url, headers, body):
        with self.lock:
            self.calls.append(dict(method=method, url=url, headers=headers, body=json.loads(body)))
        if self.error:
            raise self.error
        return self.status


def intake(tmp_path, transport=None, cfg=None, clock=lambda: NOW):
    cfg = cfg or config()
    transport = Recorder() if transport is None else transport
    env = {cfg["dispatch"]["token_env"]: ACTIONS_TOKEN}
    return di.Intake(cfg, public_key=PUBLIC, dispatcher=di.ActionsDispatcher(cfg, transport, env=env),
                     ledger=di.HandoffLedger(tmp_path / "intake.sqlite"), sources=SOURCES, clock=clock), transport  # fmt: skip


def add(value="synthetic-lab/Toy-Alpha-7B", *, iid="555555555555555555", options=None, **fields):
    opts = options if options is not None else [{"name": "model", "type": 3, "value": value}]
    body = dict(id=iid, application_id=APP, type=2, version=1, token=TOKEN, guild_id=GUILD, channel_id=CHANNEL,
                member={"user": {"id": USER}}, data={"id": "9", "name": "add", "type": 1, "options": opts})  # fmt: skip
    body.update(fields)
    return body


def signed(payload, ts=NOW, key=KEY, raw=None):
    body = raw if raw is not None else json.dumps(payload).encode()
    return {"X-Signature-Ed25519": key.sign(str(ts).encode() + body).hex(), "X-Signature-Timestamp": str(ts)}, body


def send(it, payload, **kw):
    headers, body = signed(payload, **kw)
    return it.handle(headers, body)


def text(response):
    return response[1]["data"]["content"]


# ---------------------------------------------------------------------------------------------- authentication
def test_ping_gets_pong(tmp_path):
    it, t = intake(tmp_path)
    assert send(it, dict(id="1", application_id=APP, type=1, version=1, token=TOKEN)) == (200, {"type": 1})
    assert not t.calls


@pytest.mark.parametrize(
    "mutate, status",
    [
        (lambda h, b: (dict(h, **{"X-Signature-Ed25519": "0" * 128}), b), 401),  # invalid signature
        (lambda h, b: ({"X-Signature-Timestamp": h["X-Signature-Timestamp"]}, b), 401),  # missing signature
        (lambda h, b: ({"X-Signature-Ed25519": h["X-Signature-Ed25519"]}, b), 401),  # missing timestamp
        (lambda h, b: (dict(h, **{"X-Signature-Ed25519": "zz" * 64}), b), 401),  # not hex
        (lambda h, b: (dict(h, **{"X-Signature-Timestamp": "12e9"}), b), 401),  # malformed timestamp
        (lambda h, b: (h, b + b" "), 401),  # body changed after signing
        (lambda h, b: (h, b.replace(b"Toy-Alpha", b"Evil-Alpha")), 401),
        (lambda h, b: (dict(h, **{"X-Signature-Timestamp": str(NOW + 1)}), b), 401),  # timestamp not the signed one
    ],
)
def test_tampered_or_incomplete_signatures_are_refused_without_dispatch(tmp_path, mutate, status):
    it, t = intake(tmp_path)
    headers, body = mutate(*signed(add()))
    assert it.handle(headers, body) == (status, None)
    assert not t.calls


def test_a_signature_from_another_key_is_refused(tmp_path):
    it, t = intake(tmp_path)
    assert send(it, add(), key=Ed25519PrivateKey.generate()) == (401, None) and not t.calls


@pytest.mark.parametrize("offset", [-301, 301, -86400, 86400])
def test_stale_or_future_timestamps_are_refused(tmp_path, offset):
    it, t = intake(tmp_path)
    assert send(it, add(), ts=NOW + offset) == (401, None) and not t.calls
    assert send(it, add(iid="555555555555555556"), ts=NOW + (299 if offset > 0 else -299))[0] == 200


@pytest.mark.parametrize(
    "raw, status",
    [
        (b"not json", 400),
        (b'{"type": 2, "type": 1, "version": 1}', 400),  # duplicate keys
        (b'{"type": 2, "version": 2}', 400),
        (b'{"type": "2", "version": 1}', 400),
        (b"[]", 400),
        (json.dumps(dict(id="1", application_id=APP, type=3, version=1)).encode(), 400),  # component: unsupported
        (b"x" * (di.MAX_BODY + 1), 413),
    ],
)
def test_malformed_signed_bodies_are_refused(tmp_path, raw, status):
    it, t = intake(tmp_path)
    assert send(it, None, raw=raw) == (status, None) and not t.calls


def test_missing_public_key_refuses_everything(tmp_path):
    it, t = intake(tmp_path)
    it.public_key = ""
    assert send(it, add()) == (401, None) and not t.calls


# ---------------------------------------------------------------------------------------------- authorization
@pytest.mark.parametrize(
    "change, expected",
    [
        (dict(member={"user": {"id": "999999999999999999"}}), "not authorized"),
        (dict(guild_id="999999999999999999"), "not enabled in this server or channel"),
        (dict(channel_id="999999999999999999"), "not enabled in this server or channel"),
        (dict(application_id="999999999999999999"), "another application"),
        (dict(guild_id=None, member=None, user={"id": USER}), "not in direct messages"),
        (
            dict(member={"user": {"id": USER}, "roles": []}, data={"name": "remove", "type": 1, "options": []}),
            "Only /add",
        ),
    ],
)
def test_unauthorized_users_locations_and_commands_dispatch_nothing(tmp_path, change, expected):
    it, t = intake(tmp_path)
    status, response = send(it, add(**change))
    assert (
        status == 200 and expected in response["data"]["content"] and "Nothing was queued" in text((status, response))
    )
    assert response["data"]["flags"] == di.EPHEMERAL and response["data"]["allowed_mentions"] == {"parse": []}
    assert not t.calls


@pytest.mark.parametrize("missing", ["application_id", "allowed_users", "allowed_guilds", "allowed_channels"])
def test_missing_authorization_configuration_refuses(tmp_path, missing):
    cfg = config(**{missing: None if missing == "application_id" else []})
    it, t = intake(tmp_path, cfg=cfg)
    assert "not configured" in text(send(it, add())) and not t.calls


def test_shipped_configuration_refuses_until_the_owner_fills_it_in():
    cfg = di.load_config()
    assert set(di.missing_authorization(cfg)) == {
        "application_id",
        "allowed_users",
        "allowed_guilds",
        "allowed_channels",
    }
    assert cfg["dispatch"]["live"] is False and cfg["dispatch"]["mode"] == "preview_only"


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d["dispatch"].update(live=True),
        lambda d: d["dispatch"].update(mode="publish"),
        lambda d: d.update(allowed_users=[123]),
        lambda d: d.update(max_clock_skew_seconds="300"),
        lambda d: d.update(extra=1),
        lambda d: d["dispatch"].update(ref="--upload-pack"),
    ],
)
def test_malformed_configuration_is_rejected(tmp_path, edit):
    data = yaml.safe_load(di.CONFIG.read_text())
    edit(data)
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(di.ConfigError):
        di.load_config(path)


@pytest.mark.parametrize(
    "options",
    [
        [
            {"name": "model", "type": 3, "value": "synthetic-lab/Toy-Alpha-7B"},
            {"name": "repository", "type": 3, "value": "evil/repo"},
        ],
        [
            {"name": "model", "type": 3, "value": "synthetic-lab/Toy-Alpha-7B"},
            {"name": "ref", "type": 3, "value": "attacker"},
        ],
        [{"name": "workflow", "type": 3, "value": "publish.yml"}],
        [{"name": "model", "type": 4, "value": 3}],
        [{"name": "model", "type": 3, "value": "x", "focused": True}],
        [],
    ],
)
def test_destination_overrides_and_unexpected_options_are_refused(tmp_path, options):
    it, t = intake(tmp_path)
    assert "Nothing was queued" in text(send(it, add(options=options))) and not t.calls


@pytest.mark.parametrize("value", ["", "   ", "x" * 201, "model\x00name", "name\u202eevil", 5])
def test_invalid_selectors_are_refused(tmp_path, value):
    it, t = intake(tmp_path)
    assert "Cannot queue" in text(send(it, add(value))) and not t.calls


# ---------------------------------------------------------------------------------------------- resolution
def resolution(value):
    return di.resolve_selector(value, SOURCES)


def test_verified_revision_is_carried_forward_from_the_catalog():
    r = resolution("synthetic-lab/Toy-Alpha-7B")
    assert (r.status, r.checkpoint, r.revision, r.revision_status) == ("verified", "synthetic-lab/Toy-Alpha-7B", "a" * 40,
                                                                       "verified_catalog")  # fmt: skip
    assert resolution("SYNTHETIC-LAB/toy-alpha-7b").checkpoint == "synthetic-lab/Toy-Alpha-7B"  # Hub IDs ignore case


def test_verified_revision_is_carried_forward_from_the_trusted_ledger_registry():
    import packet_builder

    checkpoint = sorted(packet_builder.registry())[0]
    repo, rev = checkpoint.split("@")
    s = dict(SOURCES, catalog={k: v for k, v in SOURCES["catalog"].items() if k.casefold() != repo.casefold()})
    r = di.resolve_selector(repo, s)
    assert (r.status, r.revision, r.revision_status) == ("verified", rev, "verified_ledger")


def test_existing_approved_checkpoint_resolves_to_its_released_revision():
    repo, revisions = next((k, v) for k, v in sorted(SOURCES["catalog"].items()) if not k.startswith("synthetic"))
    r = resolution(repo)
    assert r.checkpoint == repo and (r.revision in revisions if len(revisions) == 1 else r.status == "pending")


@pytest.mark.parametrize(
    "value, status, revision_status",
    [
        ("synthetic-lab/Toy-Alpha-7B@" + "a" * 40, "verified", "verified_catalog"),
        ("synthetic-lab/Toy-Alpha-7B@" + "e" * 40, "pending", "owner_supplied_unverified"),
        ("synthetic-lab/Toy-New-1B", "pending", "pending"),
        ("synthetic-lab/Toy-New-1B@" + "f" * 40, "pending", "owner_supplied_unverified"),
        ("synthetic-lab/Toy-Twin", "pending", "pending"),  # several verified revisions: the job must pin one
    ],
)
def test_revisions_are_never_invented(value, status, revision_status):
    r = resolution(value)
    assert (r.status, r.revision_status) == (status, revision_status)
    if "@" in value:
        assert r.revision == value.split("@")[1]  # the owner's revision is never substituted


@pytest.mark.parametrize(
    "value, reason",
    [
        ("synthetic-lab/Toy-Rejected", "excluded by decision"),
        ("someone-else/Toy-Alpha-7B", "not an official publisher"),
        ("synthetic-lab/Toy-Alpha-7B-FP8", "packaging variant"),
        ("synthetic-lab/Toy@main", "not a Hub ID"),
        ("a/b/c", "not a Hub ID"),
    ],
)
def test_ineligible_selectors_are_blocked_with_a_reason(value, reason):
    r = resolution(value)
    assert r.status == "blocked" and reason in r.reason


def test_names_resolve_only_when_exact_and_otherwise_ask():
    assert resolution("Toy Alpha 7B").checkpoint == "synthetic-lab/Toy-Alpha-7B"
    r = resolution("Toy Alpha")  # partial: two known checkpoints contain it
    assert r.status == "ambiguous" and set(r.choices) == {
        "synthetic-lab/Toy-Alpha-7B",
        "synthetic-lab/Toy-Alpha-7B-Base",
    }
    r = resolution("Toy")
    assert r.status == "ambiguous" and r.checkpoint is None
    assert resolution("Completely Unknown Model").status == "pending"


def test_ambiguous_names_ask_for_clarification_and_dispatch_nothing(tmp_path):
    it, t = intake(tmp_path)
    message = text(send(it, add("Toy Alpha")))
    assert "ambiguous" in message and "synthetic-lab/Toy-Alpha-7B-Base" in message and "Nothing was chosen" in message
    assert not t.calls


def test_blocked_selectors_dispatch_nothing(tmp_path):
    it, t = intake(tmp_path)
    assert "Not queued" in text(send(it, add("synthetic-lab/Toy-Rejected"))) and not t.calls


# ---------------------------------------------------------------------------------------------- handoff
def test_authorized_request_reaches_the_mocked_dispatch(tmp_path):
    it, t = intake(tmp_path)
    selector = "  synthetic-lab/Toy-Alpha-7B  "
    message = text(send(it, add(selector)))
    assert "Queued preview pr-" in message and "verified catalog" in message
    (call,) = t.calls
    assert (
        call["url"]
        == "https://api.github.com/repos/LeoRigasaki/archwatch/actions/workflows/preview-intake.yml/dispatches"
    )
    assert call["headers"]["Authorization"] == f"Bearer {ACTIONS_TOKEN}" and call["body"]["ref"] == "main"
    request = json.loads(call["body"]["inputs"]["request"])
    di.validate_request(request, config())
    assert request["selector"] == selector  # preserved byte for byte
    assert request["interaction"] == dict(id="555555555555555555", application_id=APP, guild_id=GUILD,
                                          channel_id=CHANNEL, user_id=USER, signed_at=NOW, command="add")  # fmt: skip
    assert request["resolution"]["revision"] == "a" * 40 and request["mode"] == "preview_only"
    assert request["request_id"] == di.request_id(APP, "555555555555555555")


def test_unresolved_selector_is_dispatched_as_pending(tmp_path):
    it, t = intake(tmp_path)
    assert "resolution pending" in text(send(it, add("Completely Unknown Model")))
    request = json.loads(t.calls[0]["body"]["inputs"]["request"])
    assert request["resolution"] | {"basis": ""} == dict(status="pending", checkpoint=None, revision=None,
                                                          revision_status="pending", publisher=None, basis="")  # fmt: skip


def test_duplicate_delivery_produces_one_handoff(tmp_path):
    it, t = intake(tmp_path)
    first = text(send(it, add()))
    again = text(send(it, add(), ts=NOW + 5))  # Discord redelivery: same interaction, new signature
    assert "Queued" in first and "duplicate" in again and len(t.calls) == 1
    other = text(send(it, add(iid="555555555555555599")))  # a new /add is a new request
    assert "Queued" in other and len(t.calls) == 2


def test_concurrent_duplicate_deliveries_produce_one_handoff(tmp_path):
    t = Recorder()
    results = []

    def deliver():
        it, _ = intake(tmp_path, transport=t)  # separate Intake objects share one ledger file
        results.append(text(send(it, add())))

    threads = [threading.Thread(target=deliver) for _ in range(8)]
    [th.start() for th in threads]
    [th.join() for th in threads]
    assert len(t.calls) == 1 and sum("Queued" in r for r in results) == 1


@pytest.mark.parametrize("transport", [Recorder(status=500), Recorder(status=404), Recorder(error=TimeoutError("x"))])
def test_dispatch_failure_is_reported_and_a_redelivery_retries_once(tmp_path, transport):
    it, _ = intake(tmp_path, transport=transport)
    message = text(send(it, add()))
    assert "was not started" in message and len(transport.calls) == 1
    assert di.HandoffLedger(tmp_path / "intake.sqlite").rows()[0][1] == "failed"
    ok = Recorder()
    it2, _ = intake(tmp_path, transport=ok)
    assert "Queued" in text(send(it2, add())) and len(ok.calls) == 1
    assert "duplicate" in text(send(it2, add())) and len(ok.calls) == 1
    assert di.HandoffLedger(tmp_path / "intake.sqlite").rows()[0][1:] == ("dispatched", 2)


def test_no_live_transport_in_6e1(tmp_path):
    cfg = config()
    it = di.Intake(cfg, public_key=PUBLIC, dispatcher=di.ActionsDispatcher(cfg, None, env={}),
                   ledger=di.HandoffLedger(tmp_path / "l.sqlite"), sources=SOURCES, clock=lambda: NOW)  # fmt: skip
    assert "was not started" in text(send(it, add()))


def test_dispatch_requests_are_bound_and_destination_is_fixed(tmp_path):
    it, t = intake(tmp_path)
    send(it, add())
    request = json.loads(t.calls[0]["body"]["inputs"]["request"])
    for change, error in [
        (lambda r: r["destination"].update(repository="evil/repo"), "destination"),
        (lambda r: r["destination"].update(ref="attacker"), "destination"),
        (lambda r: r["interaction"].update(id="666666666666666666"), "bound"),
        (lambda r: r.update(request_id="pr-" + "0" * 32), "bound"),
        (lambda r: r.update(mode="publish"), "preview"),
        (lambda r: r.update(extra=True), "Additional properties"),
        (lambda r: r["resolution"].update(revision_status="pending"), "verified resolution"),
        (lambda r: r["interaction"].update(application_id="999999999999999999", id=r["interaction"]["id"]), "bound"),
    ]:
        bad = copy.deepcopy(request)
        change(bad)
        with pytest.raises(ValueError, match=error):
            di.validate_request(bad, config())


def test_logs_hold_no_tokens_signatures_or_payloads(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="archwatch.discord_intake")
    it, t = intake(tmp_path, transport=Recorder(status=500))
    headers, body = signed(add("Secret Selector Text"))
    it.handle(headers, body)
    it.handle(dict(headers, **{"X-Signature-Ed25519": "0" * 128}), body)
    send(it, add(member={"user": {"id": "999999999999999999"}}))
    logged = caplog.text
    for secret in (
        TOKEN,
        ACTIONS_TOKEN,
        headers["X-Signature-Ed25519"],
        "Secret Selector Text",
        body.decode()[:40],
        PUBLIC,
    ):
        assert secret not in logged
    assert "selector_sha" in logged and "dispatch_failed" in logged and "invalid request signature" in logged


def test_wsgi_endpoint(tmp_path):
    it, t = intake(tmp_path)
    app = di.wsgi_app(it)
    headers, body = signed(add())

    def call(method="POST", path="/interactions", hdrs=headers, data=body):
        environ = {"REQUEST_METHOD": method, "PATH_INFO": path, "CONTENT_LENGTH": str(len(data)),
                   "wsgi.input": io.BytesIO(data)}  # fmt: skip
        environ.update({"HTTP_" + k.upper().replace("-", "_"): v for k, v in hdrs.items()})
        status = []
        out = b"".join(app(environ, lambda s, h: status.append(s)))
        return status[0], out

    status, out = call()
    assert status.startswith("200") and json.loads(out)["type"] == 4 and len(t.calls) == 1
    assert call(method="GET")[0].startswith("404")
    assert call(hdrs=dict(headers, **{"X-Signature-Ed25519": "0" * 128}))[0].startswith("401")


def test_inactive_workflow_template():
    """The template lives outside .github/workflows, triggers only on workflow_dispatch and validates the request."""
    template = ROOT / "docs/templates/preview-intake.yml"
    data = yaml.safe_load(template.read_text())
    assert set(data[True]) == {"workflow_dispatch"} and set(data[True]["workflow_dispatch"]["inputs"]) == {"request"}
    assert data["permissions"] == {"contents": "read"}
    steps = " ".join(str(s.get("run", "")) for j in data["jobs"].values() for s in j["steps"])
    assert "discord_intake.py validate-request" in steps
    assert not (ROOT / ".github/workflows/preview-intake.yml").exists()


def test_request_ids_are_stable_and_distinct():
    assert di.request_id(APP, "1") == di.request_id(APP, "1") != di.request_id(APP, "2")
    assert di.request_id(APP, "1") == "pr-" + hashlib.sha256(f"archwatch-6e1:{APP}:1".encode()).hexdigest()[:32]


def test_demo_runs_offline(capsys, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: float(NOW))
    di.demo()
    out = capsys.readouterr().out
    assert "PING: HTTP 200" in out and "forged signature: HTTP 401" in out and "mocked dispatches: 2" in out


def test_request_id_reuse_with_different_content_is_refused(tmp_path):
    it, t = intake(tmp_path)
    send(it, add("synthetic-lab/Toy-Alpha-7B"))
    message = text(send(it, add("synthetic-lab/Toy-Alpha-7B-Base")))  # same interaction ID, different selector
    assert "already used for a different request" in message and len(t.calls) == 1
