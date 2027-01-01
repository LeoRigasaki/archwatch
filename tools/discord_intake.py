"""Discord /add intake and preview-only handoff to GitHub Actions (Phase 6E.1).

An HTTP interaction endpoint (Discord "Interactions Endpoint URL") that accepts one slash command,
``/add model:<name or Hub ID>``, from explicitly configured users, guilds and channels, and hands an authorized
request to a preview-only GitHub Actions workflow. The contract follows Discord's interaction documentation:

* Every request carries ``X-Signature-Ed25519`` and ``X-Signature-Timestamp``. The Ed25519 signature covers the
  timestamp followed by the raw request body, verified with the application's public key before anything else is
  parsed; a bad or missing signature, a malformed header or a timestamp outside ``max_clock_skew_seconds`` is
  answered with HTTP 401 and nothing else happens.
* A PING (type 1) is answered with a PONG (type 1). An application command (type 2) is answered inline within the
  3-second window with an ephemeral channel message (callback type 4, flag 64) that never pings anyone.

Authorization fails closed: the configured application ID must match, the command must come from an allowed guild
and channel (direct messages are refused) and from an allowed user. Empty allow-lists refuse everything. The command
accepts exactly one STRING option; any other option (for example a repository, workflow or ref) is refused, because
the dispatch destination comes only from config/discord_intake.yaml.

The owner's selector is preserved byte for byte. Resolution here is offline and fast: it reuses the onboarding
request pattern, name normalisation, official-namespace, packaging-variant and exclusion checks (tools/onboard.py,
config/selection.yaml, reader/release.json), the released catalog and the trusted ledger registry. An exact revision
already verified by the catalog or registry is carried forward; otherwise resolution is recorded as pending for the
job. A name that matches several known checkpoints, or only partially, asks the owner for the exact Hub ID; no
alternative checkpoint is ever chosen. Blockers and clarifications dispatch nothing.

An authorized request becomes a closed ``archwatch.preview-request/1`` document bound to the verified interaction
(application, guild, channel, user, interaction ID, signed timestamp), the selector and its resolution, and a stable
request ID derived from the application and interaction IDs, so a redelivered interaction maps to the same request.
A local SQLite ledger claims each request ID before dispatch, giving one handoff per request ID on one host. 6E.1
ships no live transport: dispatch needs an injected transport (tests and the local demo use mocks).

Logs carry decisions, reasons, request IDs and selector digests only; never signatures, interaction tokens, access
tokens or raw payloads.

Usage:
    python tools/discord_intake.py demo                         # signed PING and /add cases, mocked dispatch
    python tools/discord_intake.py serve --mock-dispatch OUT    # loopback endpoint, dispatches appended to OUT
    python tools/discord_intake.py validate-request FILE        # what the inactive workflow template runs
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sqlite3
import sys
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/discord_intake.yaml"
for p in (ROOT / "reader", ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

LOG = logging.getLogger("archwatch.discord_intake")
SNOWFLAKE = re.compile(r"[0-9]{1,20}")
MAX_BODY = 64 * 1024
PING, APPLICATION_COMMAND = 1, 2  # interaction types
PONG, CHANNEL_MESSAGE = 1, 4  # callback types
EPHEMERAL = 1 << 6
CHAT_INPUT, STRING = 1, 3
SCHEMA_ID = "archwatch.preview-request/1"


class Rejection(Exception):
    """An HTTP-level refusal (bad signature, stale or malformed request): no interaction response is produced."""

    def __init__(self, status, reason):
        super().__init__(reason)
        self.status, self.reason = status, reason


class ConfigError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------- configuration
def _ids(value, where):
    if not isinstance(value, list) or not all(isinstance(v, str) and SNOWFLAKE.fullmatch(v) for v in value):
        raise ConfigError(f"{where} must be a list of Discord IDs written as strings of digits")
    return value


def load_config(path=None):
    """Closed, typed configuration. Unknown keys, wrong types or a non-preview mode are errors."""
    data = yaml.safe_load(Path(path or CONFIG).read_text())
    keys = {"version", "application_id", "public_key_env", "max_clock_skew_seconds", "allowed_users",
            "allowed_guilds", "allowed_channels", "command", "dispatch"}  # fmt: skip
    if not isinstance(data, dict) or set(data) != keys or data["version"] != 1:
        raise ConfigError("discord intake config version 1 with exactly the documented keys required")
    if data["application_id"] is not None and not (
        isinstance(data["application_id"], str) and SNOWFLAKE.fullmatch(data["application_id"])
    ):
        raise ConfigError("application_id must be null or a Discord ID string")
    for key in ("allowed_users", "allowed_guilds", "allowed_channels"):
        _ids(data[key], key)
    skew = data["max_clock_skew_seconds"]
    if type(skew) is not int or not 1 <= skew <= 900:
        raise ConfigError("max_clock_skew_seconds must be an integer from 1 to 900")
    if not isinstance(data["public_key_env"], str) or not data["public_key_env"]:
        raise ConfigError("public_key_env must name an environment variable")
    c = data["command"]
    if not isinstance(c, dict) or set(c) != {"name", "option", "max_length"} or type(c["max_length"]) is not int:
        raise ConfigError("command needs name, option and max_length")
    d = data["dispatch"]
    dkeys = {"mode", "repository", "workflow", "ref", "token_env", "live", "ledger_path", "max_attempts"}
    if not isinstance(d, dict) or set(d) != dkeys or d["mode"] != "preview_only" or d["live"] is not False:
        raise ConfigError("dispatch must be preview_only with live: false in 6E.1")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", str(d["repository"])) or not str(d["workflow"]).endswith((".yml", ".yaml")):
        raise ConfigError("dispatch.repository must be owner/name and dispatch.workflow a workflow file name")
    if not isinstance(d["ref"], str) or not d["ref"] or d["ref"].startswith("-"):
        raise ConfigError("dispatch.ref must be a branch or tag name")
    if type(d["max_attempts"]) is not int or not 1 <= d["max_attempts"] <= 5:
        raise ConfigError("dispatch.max_attempts must be an integer from 1 to 5")
    return data


def missing_authorization(config):
    """Configuration an owner must supply before any command is accepted."""
    return [k for k in ("application_id", "allowed_users", "allowed_guilds", "allowed_channels") if not config[k]]


# ---------------------------------------------------------------------------------------------- verification
def verify_signature(public_key_hex, signature_hex, timestamp, body):
    """Ed25519 over timestamp + raw body (Discord interaction security)."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    try:
        key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key_hex))
        key.verify(bytes.fromhex(signature_hex), timestamp.encode("ascii") + body)
        return True
    except (InvalidSignature, ValueError, TypeError):
        return False


def _unique(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("duplicate key")  # the key itself is never echoed
        out[k] = v
    return out


def authenticate(headers, body, *, public_key, max_skew, now):
    """Return the parsed interaction, or raise Rejection. Signature first; nothing is parsed before it passes."""
    h = {k.lower(): v for k, v in headers.items()}
    signature, timestamp = h.get("x-signature-ed25519"), h.get("x-signature-timestamp")
    if not public_key or not re.fullmatch(r"[0-9a-fA-F]{64}", public_key):
        raise Rejection(401, "public key not configured")
    if not signature or not timestamp:
        raise Rejection(401, "missing signature headers")
    if not re.fullmatch(r"[0-9a-fA-F]{128}", signature) or not re.fullmatch(r"[0-9]{1,12}", timestamp):
        raise Rejection(401, "malformed signature headers")
    if len(body) > MAX_BODY:
        raise Rejection(413, "request body too large")
    if not verify_signature(public_key, signature, timestamp, body):
        raise Rejection(401, "invalid request signature")
    if abs(now - int(timestamp)) > max_skew:
        raise Rejection(401, "stale request timestamp")
    try:
        interaction = json.loads(body, object_pairs_hook=_unique)
    except (ValueError, UnicodeDecodeError):
        raise Rejection(400, "malformed interaction body") from None
    if not isinstance(interaction, dict) or interaction.get("version") != 1 or type(interaction.get("type")) is not int:
        raise Rejection(400, "unsupported interaction shape")
    return interaction, int(timestamp)


# ---------------------------------------------------------------------------------------------- resolution
@dataclass
class Resolution:
    status: str  # verified | pending | ambiguous | blocked
    reason: str  # for the owner's ephemeral reply; may quote project data, never logged
    checkpoint: str | None = None
    revision: str | None = None
    revision_status: str = "pending"  # verified_catalog | verified_ledger | owner_supplied_unverified | pending
    publisher: str | None = None
    choices: tuple = ()
    code: str = "resolved"  # fixed, non-sensitive reason code for logs


def eligibility_sources():
    """The project's own eligibility inputs, read locally (no network)."""
    import onboard
    import packet_builder

    policy, _ = onboard.policies()
    registry = {}
    for checkpoint in packet_builder.registry():
        repo, rev = checkpoint.split("@")
        registry.setdefault(repo, set()).add(rev)
    return dict(policy=policy, catalog=onboard.catalog(), exclusions=onboard.excluded(), registry=registry)


def resolve_selector(selector, sources):
    import onboard

    policy = sources["policy"]
    released = onboard.by_identity(sources["catalog"])
    registered = onboard.by_identity(sources["registry"])
    excluded = onboard.by_identity(sources["exclusions"])
    query = selector.strip()
    m = onboard.REQUEST.fullmatch(query)
    if m:
        return _pin(onboard.canonical_org(m["repo"], policy), m["rev"], policy, released, registered, excluded,
                    "Hub ID as given")  # fmt: skip
    if "/" in query or "@" in query:
        return Resolution("blocked", "not a Hub ID: expected org/name or org/name@<40-hex commit>", code="not_hub_id")
    term = onboard.normalize(query)
    known = {v[0] for v in released.values()} | {v[0] for v in registered.values()}
    exact = sorted(r for r in known if onboard.normalize(r.split("/", 1)[1]) == term or onboard.normalize(r) == term)
    if len(exact) == 1:
        return _pin(exact[0], None, policy, released, registered, excluded, "exact name of a known checkpoint")
    partial = sorted(r for r in known if term and term in onboard.normalize(r.split("/", 1)[1]))
    if len(exact) > 1 or partial:
        choices = tuple(exact or partial)
        return Resolution("ambiguous", "several known checkpoints match this name; reply with the exact Hub ID",
                          code="ambiguous_name", choices=choices[:10])  # fmt: skip
    return Resolution(
        "pending", "no known checkpoint has this name; the preview job resolves it on the Hub", code="unknown_name"
    )


def _pin(repo, rev, policy, released, registered, excluded, basis):
    import onboard

    from archwatch import selection

    key = repo.casefold()
    if key in excluded:
        return Resolution("blocked", f"excluded by decision: {excluded[key][1].get('reason', 'see release.json')}",
                          checkpoint=excluded[key][0], code="excluded")  # fmt: skip
    publisher = selection.publisher_of(repo, policy)
    if publisher is None:
        return Resolution(
            "blocked",
            "namespace is not an official publisher in config/selection.yaml",
            checkpoint=repo,
            code="unofficial_namespace",
        )
    base = onboard.packaging_base(repo, policy)
    if base:
        return Resolution("blocked", f"packaging variant of {base}; send /add for the checkpoint you mean",
                          checkpoint=repo, publisher=publisher, code="packaging_variant")  # fmt: skip
    for table, status in ((released, "verified_catalog"), (registered, "verified_ledger")):
        if key in table:
            repo, revisions = table[key][0], table[key][1]
            revisions = {revisions} if isinstance(revisions, str) else set(revisions)
            if rev:
                known = rev in revisions
                return Resolution("verified" if known else "pending", basis, repo, rev,
                                  status if known else "owner_supplied_unverified", publisher)  # fmt: skip
            if len(revisions) == 1:
                return Resolution("verified", basis, repo, next(iter(revisions)), status, publisher)
            return Resolution("pending", basis + "; several verified revisions, the job must pin one", repo,
                              publisher=publisher)  # fmt: skip
    return Resolution("pending", basis, repo, rev, "owner_supplied_unverified" if rev else "pending", publisher)


# ---------------------------------------------------------------------------------------------- requests
REQUEST_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "additionalProperties": False,
    "required": ["schema", "request_id", "mode", "interaction", "selector", "resolution", "destination"],
    "properties": {
        "schema": {"const": SCHEMA_ID},
        "request_id": {"type": "string", "pattern": "^pr-[0-9a-f]{32}$"},
        "mode": {"const": "preview_only"},
        "interaction": {
            "type": "object",
            "additionalProperties": False,
            "required": ["id", "application_id", "guild_id", "channel_id", "user_id", "signed_at", "command"],
            "properties": {
                **{
                    k: {"type": "string", "pattern": "^[0-9]{1,20}$"}
                    for k in ("id", "application_id", "guild_id", "channel_id", "user_id")
                },  # fmt: skip
                "signed_at": {"type": "integer", "minimum": 0},
                "command": {"type": "string", "minLength": 1, "maxLength": 32},
            },
        },
        "selector": {"type": "string", "minLength": 1, "maxLength": 200},
        "resolution": {
            "type": "object",
            "additionalProperties": False,
            "required": ["status", "checkpoint", "revision", "revision_status", "publisher", "basis"],
            "properties": {
                "status": {"enum": ["verified", "pending"]},
                "checkpoint": {"type": ["string", "null"], "pattern": "^[A-Za-z0-9][\\w.-]*/[A-Za-z0-9][\\w.-]*$"},
                "revision": {"type": ["string", "null"], "pattern": "^[0-9a-f]{40}$"},
                "revision_status": {
                    "enum": ["verified_catalog", "verified_ledger", "owner_supplied_unverified", "pending"]
                },  # fmt: skip
                "publisher": {"type": ["string", "null"]},
                "basis": {"type": "string", "maxLength": 300},
            },
        },
        "destination": {
            "type": "object",
            "additionalProperties": False,
            "required": ["repository", "workflow", "ref"],
            "properties": {k: {"type": "string", "minLength": 1} for k in ("repository", "workflow", "ref")},
        },
    },
}


def request_id(application_id, interaction_id):
    """Stable across redeliveries of one interaction; different for every new /add."""
    return "pr-" + hashlib.sha256(f"archwatch-6e1:{application_id}:{interaction_id}".encode()).hexdigest()[:32]


def validate_request(request, config):
    """Schema, binding and destination checks shared by the endpoint, the dispatcher and the workflow template."""
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import best_match

    error = best_match(Draft202012Validator(REQUEST_SCHEMA).iter_errors(request))
    if error is not None:
        # Path and schema keyword only: jsonschema messages can quote the offending value (for example a selector).
        raise ValueError(f"invalid preview request at {error.json_path}: {error.validator}")
    i = request["interaction"]
    if request["request_id"] != request_id(i["application_id"], i["id"]):
        raise ValueError("request_id is not bound to the interaction")
    if i["application_id"] != config["application_id"]:
        raise ValueError("request is bound to another application")
    d = config["dispatch"]
    if request["destination"] != {"repository": d["repository"], "workflow": d["workflow"], "ref": d["ref"]}:
        raise ValueError("destination differs from trusted configuration")
    r = request["resolution"]
    if r["status"] == "verified" and not (
        r["checkpoint"] and r["revision"] and r["revision_status"].startswith("verified")
    ):
        raise ValueError("a verified resolution needs a checkpoint and a verified revision")
    return request


def selector_problem(value, limit):
    if not isinstance(value, str) or not value.strip():
        return "the model option is empty"
    if len(value) > limit:
        return f"the model option is longer than {limit} characters"
    if any(unicodedata.category(c) in ("Cc", "Cf") for c in value):
        return "the model option contains control or formatting characters"
    return None


# ---------------------------------------------------------------------------------------------- handoff
class HandoffLedger:
    """Local, single-host claim table: one dispatch per request ID. Durable, shared job state is 6E.2."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._tx() as db:
            db.execute("CREATE TABLE IF NOT EXISTS handoffs(request_id TEXT PRIMARY KEY, status TEXT NOT NULL, "
                       "attempts INTEGER NOT NULL, updated REAL NOT NULL, request_sha256 TEXT NOT NULL)")  # fmt: skip

    def _tx(self):
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)

        class Tx:
            def __enter__(self):
                db.execute("BEGIN IMMEDIATE")
                return db

            def __exit__(self, kind, value, tb):
                db.execute("ROLLBACK" if kind else "COMMIT")
                db.close()

        return Tx()

    def claim(self, rid, digest, now, max_attempts):
        """Decide one delivery atomically, in a single BEGIN IMMEDIATE transaction that reads the request ID's row,
        compares its content digest, status and attempt count, and records the claim.

        Returns ``claimed`` (this caller must dispatch; the attempt is counted before sending), ``duplicate`` (claimed
        or dispatched already) or ``exhausted`` (every permitted attempt failed). Raises ValueError when the request
        ID was used for different content. A claim left by a crashed process stays ``claimed`` (6E.2 recovers it)."""
        with self._tx() as db:
            row = db.execute("SELECT status, request_sha256, attempts FROM handoffs WHERE request_id=?",
                             (rid,)).fetchone()  # fmt: skip
            if row is None:
                db.execute("INSERT INTO handoffs VALUES(?,?,?,?,?)", (rid, "claimed", 1, now, digest))
                return "claimed"
            status, stored, attempts = row
            if stored != digest:
                raise ValueError("request ID reused for a different request")
            if status in ("claimed", "dispatched"):
                return "duplicate"
            if attempts >= max_attempts:
                return "exhausted"
            db.execute("UPDATE handoffs SET status='claimed', attempts=attempts+1, updated=? WHERE request_id=?",
                       (now, rid))  # fmt: skip
            return "claimed"

    def finish(self, rid, status, now):
        with self._tx() as db:
            db.execute("UPDATE handoffs SET status=?, updated=? WHERE request_id=?", (status, now, rid))

    def rows(self):
        with self._tx() as db:
            return db.execute("SELECT request_id, status, attempts FROM handoffs ORDER BY request_id").fetchall()


class DispatchError(RuntimeError):
    pass


class ActionsDispatcher:
    """GitHub ``workflow_dispatch`` for the configured repository, workflow and ref only. ``transport(method, url,
    headers, body) -> status`` is injected; 6E.1 provides no live transport, so dispatch without one is refused."""

    def __init__(self, config, transport=None, env=None):
        self.config, self.transport, self.env = config, transport, os.environ if env is None else env

    def __call__(self, request):
        validate_request(request, self.config)
        d = self.config["dispatch"]
        if self.transport is None:
            raise DispatchError("dispatch_disabled")
        url = f"https://api.github.com/repos/{d['repository']}/actions/workflows/{d['workflow']}/dispatches"
        body = json.dumps({"ref": d["ref"], "inputs": {"request": canonical(request)}}, sort_keys=True).encode()
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
                   "Authorization": f"Bearer {self.env.get(d['token_env'], '')}"}  # fmt: skip
        try:
            status = self.transport("POST", url, headers, body)
        except Exception as error:  # noqa: BLE001 - any transport failure is a failed handoff
            raise DispatchError(f"dispatch_transport_{type(error).__name__}") from None
        if status != 204:
            raise DispatchError(f"dispatch_http_{int(status)}" if isinstance(status, int) else "dispatch_http_invalid")


def identity_digest(request):
    """What makes two deliveries the same request: everything except the per-delivery signing time. A redelivered
    interaction is signed again with a new timestamp but must still map to one handoff."""
    same = json.loads(canonical(request))
    same["interaction"].pop("signed_at")
    return hashlib.sha256(canonical(same).encode()).hexdigest()


def canonical(request):
    return json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# ---------------------------------------------------------------------------------------------- interaction handling
def reply(text):
    """Ephemeral, mention-free message (callback type 4, flag EPHEMERAL)."""
    return {"type": CHANNEL_MESSAGE, "data": {"content": text[:1900], "flags": EPHEMERAL,
                                              "allowed_mentions": {"parse": []}}}  # fmt: skip


def quote(text):
    return "`" + text.replace("`", "ˋ")[:200] + "`"


REJECTION_CODES = {
    "public key not configured": "public_key_missing",
    "missing signature headers": "signature_headers_missing",
    "malformed signature headers": "signature_headers_malformed",
    "request body too large": "body_too_large",
    "invalid request signature": "signature_invalid",
    "stale request timestamp": "timestamp_stale",
    "malformed interaction body": "body_malformed",
    "unsupported interaction shape": "body_unsupported",
}


def _log(event, **fields):
    """Structured, bounded log line: event, fixed reason codes, request IDs, selector digests, counts. Never
    option names or values, selectors, request bodies, tokens, signatures or exception text."""
    LOG.info(json.dumps(dict(event=event, **fields), sort_keys=True))


class Intake:
    def __init__(self, config, *, public_key, dispatcher, ledger, sources=None, clock=None):
        self.config, self.public_key, self.dispatcher, self.ledger = config, public_key, dispatcher, ledger
        self.sources, self.clock = sources, clock or (lambda: time.time())

    def handle(self, headers, body):
        """Return (http_status, response_json_or_None)."""
        now = self.clock()
        try:
            interaction, signed_at = authenticate(headers, body, public_key=self.public_key,
                                                  max_skew=self.config["max_clock_skew_seconds"], now=now)  # fmt: skip
        except Rejection as r:
            _log("rejected", status=r.status, reason=REJECTION_CODES.get(r.reason, "rejected"))
            return r.status, None
        kind = interaction["type"]
        if kind == PING:
            _log("ping")
            return 200, {"type": PONG}
        if kind != APPLICATION_COMMAND:
            _log("refused", reason="unsupported_interaction_type", interaction_type=kind if type(kind) is int else None)
            return 400, None
        message = self.command(interaction, signed_at, now)
        return 200, reply(message)

    def command(self, interaction, signed_at, now):
        cfg = self.config
        missing = missing_authorization(cfg)
        if missing:
            _log("refused", reason="not_configured", missing=missing)
            return "ArchWatch intake is not configured yet (" + ", ".join(missing) + "). Nothing was queued."
        app, guild, channel = (
            interaction.get("application_id"),
            interaction.get("guild_id"),
            interaction.get("channel_id"),
        )
        user = ((interaction.get("member") or {}).get("user") or {}).get("id")
        if app != cfg["application_id"]:
            _log("refused", reason="application_mismatch")
            return "This request is for another application. Nothing was queued."
        if not guild or not isinstance(interaction.get("member"), dict):
            _log("refused", reason="not_in_guild")
            return "Use /add in the configured ArchWatch channel, not in direct messages. Nothing was queued."
        if guild not in cfg["allowed_guilds"] or channel not in cfg["allowed_channels"]:
            _log("refused", reason="location_not_allowed")
            return "/add is not enabled in this server or channel. Nothing was queued."
        if user not in cfg["allowed_users"]:
            _log("refused", reason="user_not_allowed")
            return "You are not authorized to request ArchWatch previews. Nothing was queued."
        if not all(
            isinstance(x, str) and SNOWFLAKE.fullmatch(x) for x in (interaction.get("id"), app, guild, channel, user)
        ):
            _log("refused", reason="malformed_identifiers")
            return "The request could not be read. Nothing was queued."
        data = interaction.get("data")
        if not isinstance(data, dict) or data.get("name") != cfg["command"]["name"] or data.get("type") != CHAT_INPUT:
            _log("refused", reason="unknown_command")
            return f"Only /{cfg['command']['name']} is supported. Nothing was queued."
        options = data.get("options")
        if not isinstance(options, list) or len(options) != 1 or not isinstance(options[0], dict):
            _log(
                "refused", reason="unexpected_options", option_count=len(options) if isinstance(options, list) else None
            )
            return (f"/{cfg['command']['name']} takes exactly one option, {cfg['command']['option']}. Repository, "
                    "workflow and branch are fixed by ArchWatch configuration. Nothing was queued.")  # fmt: skip
        opt = options[0]
        if (
            opt.get("name") != cfg["command"]["option"]
            or opt.get("type") != STRING
            or set(opt) - {"name", "type", "value"}
        ):
            _log("refused", reason="unexpected_option")
            return (f"/{cfg['command']['name']} takes exactly one option, {cfg['command']['option']}. Repository, "
                    "workflow and branch are fixed by ArchWatch configuration. Nothing was queued.")  # fmt: skip
        selector = opt.get("value")
        problem = selector_problem(selector, cfg["command"]["max_length"])
        if problem:
            _log("refused", reason="invalid_selector")
            return f"Cannot queue this request: {problem}."
        digest = hashlib.sha256(selector.encode()).hexdigest()[:12]
        rid = request_id(app, interaction["id"])
        res = resolve_selector(selector, self.sources if self.sources is not None else eligibility_sources())
        if res.status == "blocked":
            _log("blocked", request_id=rid, selector_sha=digest, reason=res.code)
            return f"Not queued: {quote(selector)} — {res.reason}."
        if res.status == "ambiguous":
            _log("clarify", request_id=rid, selector_sha=digest, reason=res.code, choices=len(res.choices))
            return (f"Not queued: {quote(selector)} is ambiguous. {res.reason}: "
                    + ", ".join(res.choices) + ". Nothing was chosen for you.")  # fmt: skip
        d = cfg["dispatch"]
        request = dict(
            schema=SCHEMA_ID, request_id=rid, mode="preview_only",
            interaction=dict(id=interaction["id"], application_id=app, guild_id=guild, channel_id=channel,
                             user_id=user, signed_at=signed_at, command=cfg["command"]["name"]),
            selector=selector,
            resolution=dict(status=res.status, checkpoint=res.checkpoint, revision=res.revision,
                            revision_status=res.revision_status, publisher=res.publisher, basis=res.reason),
            destination=dict(repository=d["repository"], workflow=d["workflow"], ref=d["ref"]),
        )  # fmt: skip
        validate_request(request, cfg)
        try:
            claim = self.ledger.claim(rid, identity_digest(request), now, cfg["dispatch"]["max_attempts"])
        except ValueError:
            _log("refused", request_id=rid, reason="request_id_reused")
            return f"Not queued: {rid} was already used for a different request. Nothing was queued."
        if claim == "duplicate":
            _log("duplicate", request_id=rid)
            return f"Already queued as {rid}; this delivery was a duplicate. Nothing new was queued."
        if claim == "exhausted":
            _log("exhausted", request_id=rid, max_attempts=cfg["dispatch"]["max_attempts"])
            return (f"Not queued: {rid} failed {cfg['dispatch']['max_attempts']} dispatch attempts, the limit for one "
                    "request. Nothing was started. Send a new /add to try again.")  # fmt: skip
        try:
            self.dispatcher(request)
        except (DispatchError, ValueError) as error:
            self.ledger.finish(rid, "failed", now)
            code = str(error) if isinstance(error, DispatchError) else "request_invalid"
            _log("dispatch_failed", request_id=rid, selector_sha=digest, reason=code[:64])
            return f"Could not queue {quote(selector)} ({rid}): the preview workflow was not started. Try /add again."
        self.ledger.finish(rid, "dispatched", now)
        _log("dispatched", request_id=rid, selector_sha=digest, resolution=res.status, reason=res.code)
        target = (f"{res.checkpoint}@{res.revision[:12]} ({res.revision_status.replace('_', ' ')})" if res.revision
                  else f"{res.checkpoint} (revision pending)" if res.checkpoint else "resolution pending")  # fmt: skip
        return f"Queued preview {rid} for {quote(selector)}: {target}. Preview only; nothing is published."


# ---------------------------------------------------------------------------------------------- HTTP and CLI
def wsgi_app(intake):
    def app(environ, start_response):
        if environ.get("REQUEST_METHOD") != "POST" or environ.get("PATH_INFO") not in ("/", "/interactions"):
            start_response("404 Not Found", [("Content-Type", "text/plain")])
            return [b"not found"]
        try:
            length = int(environ.get("CONTENT_LENGTH") or 0)
        except ValueError:
            length = -1
        if not 0 <= length <= MAX_BODY:
            start_response("413 Payload Too Large", [("Content-Type", "text/plain")])
            return [b"too large"]
        body = environ["wsgi.input"].read(length)
        headers = {k[5:].replace("_", "-"): v for k, v in environ.items() if k.startswith("HTTP_")}
        status, payload = intake.handle(headers, body)
        reasons = {200: "OK", 400: "Bad Request", 401: "Unauthorized", 413: "Payload Too Large"}
        if payload is None:
            start_response(f"{status} {reasons.get(status, 'Error')}", [("Content-Type", "text/plain")])
            return [reasons.get(status, "error").lower().encode()]
        out = json.dumps(payload).encode()
        start_response(f"{status} OK", [("Content-Type", "application/json"), ("Content-Length", str(len(out)))])
        return [out]

    return app


def mock_transport(path):
    """Append the dispatch body to a local JSONL file and report success (local runs and tests only)."""

    def send(method, url, headers, body):
        with open(path, "a") as out:
            out.write(json.dumps({"method": method, "url": url, "body": json.loads(body)}, sort_keys=True) + "\n")
        return 204

    return send


def sign(private_key, timestamp, body):
    return private_key.sign(str(timestamp).encode() + body).hex()


def demo():
    """Signed interactions through the real handler with a generated key, synthetic IDs and a mocked dispatch."""
    import tempfile

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    tmp = Path(tempfile.mkdtemp(prefix="intake-demo-"))
    config = load_config()
    config.update(application_id="100", allowed_users=["200"], allowed_guilds=["300"], allowed_channels=["400"])
    config["dispatch"] = dict(config["dispatch"], ledger_path=str(tmp / "intake.sqlite"))
    sent = tmp / "dispatches.jsonl"
    intake = Intake(config, public_key=public, dispatcher=ActionsDispatcher(config, mock_transport(sent), env={}),
                    ledger=HandoffLedger(tmp / "intake.sqlite"))  # fmt: skip
    sources = eligibility_sources()
    known = sorted(sources["catalog"])[0]

    def send(interaction, *, signed=True):
        body = json.dumps(interaction).encode()
        ts = int(time.time())
        headers = {
            "X-Signature-Timestamp": str(ts),
            "X-Signature-Ed25519": sign(key, ts, body) if signed else "0" * 128,
        }
        return intake.handle(headers, body)

    def add(iid, value):
        return dict(id=iid, application_id="100", type=2, version=1, token="not-logged", guild_id="300",
                    channel_id="400", member={"user": {"id": "200"}},
                    data={"id": "1", "name": "add", "type": 1, "options": [{"name": "model", "type": 3, "value": value}]})  # fmt: skip

    cases = [("PING", dict(id="1", application_id="100", type=1, version=1, token="x"), True),
             ("/add Hub ID of a catalogued checkpoint", add("500", known), True),
             ("same interaction delivered again", add("500", known), True),
             ("/add unknown name (resolution pending)", add("501", "Synthetic Lab Model Nine"), True),
             ("forged signature", add("502", known), False)]  # fmt: skip
    for label, interaction, signed in cases:
        status, payload = send(interaction, signed=signed)
        text = (payload or {}).get("data", {}).get("content") or json.dumps(payload)
        print(f"{label}: HTTP {status} {text}")
    lines = sent.read_text().splitlines() if sent.exists() else []
    print(f"mocked dispatches: {len(lines)} (written to {sent})")


def serve(port, mock_path):
    from wsgiref.simple_server import make_server

    config = load_config()
    public = os.environ.get(config["public_key_env"], "")
    dispatcher = ActionsDispatcher(config, mock_transport(mock_path) if mock_path else None)
    intake = Intake(
        config, public_key=public, dispatcher=dispatcher, ledger=HandoffLedger(ROOT / config["dispatch"]["ledger_path"])
    )
    with make_server("127.0.0.1", port, wsgi_app(intake)) as server:
        print(f"intake on http://127.0.0.1:{port}/interactions (loopback only; dispatch: "
              f"{'mock ' + str(mock_path) if mock_path else 'disabled'})", flush=True)  # fmt: skip
        server.serve_forever()


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8790)
    s.add_argument("--mock-dispatch", type=Path, help="append dispatches to this JSONL file instead of GitHub")
    v = sub.add_parser("validate-request")
    v.add_argument("file", type=Path)
    args = parser.parse_args(argv)
    if args.command == "demo":
        demo()
    elif args.command == "serve":
        serve(args.port, args.mock_dispatch)
    else:
        raise SystemExit(validate_file(args.file))


def validate_file(path):
    """What the workflow template runs. Prints only the request ID, a selector digest and the resolution status; a
    refusal prints a field path and a schema keyword or a fixed reason, never the selector or the request body."""
    try:
        request = json.loads(Path(path).read_text(), object_pairs_hook=_unique)
    except (OSError, ValueError, UnicodeDecodeError):
        print("invalid preview request: malformed_json", file=sys.stderr)
        return 2
    try:
        validate_request(request, load_config())
    except (ValueError, ConfigError) as error:
        print(f"invalid preview request: {str(error)[:200]}", file=sys.stderr)
        return 2
    print(json.dumps(dict(request_id=request["request_id"],
                          selector_sha=hashlib.sha256(request["selector"].encode()).hexdigest()[:12],
                          resolution=request["resolution"]["status"]), sort_keys=True))  # fmt: skip
    return 0


if __name__ == "__main__":
    main()
