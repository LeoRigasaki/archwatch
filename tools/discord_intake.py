"""Discord /add and /status intake for preview-only jobs (Phase 6E.1, asynchronous since 6E.2).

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
request ID derived from the application and interaction IDs. Since 6E.2 the intake only *persists* it in the shared
job store (tools/preview_jobs.py) within an acknowledgement budget and replies; workers dispatch it later, and
``/status job:<id>`` reports progress to the requester alone.

Logs carry decisions, reasons, request IDs and selector digests only; never signatures, interaction tokens, access
tokens or raw payloads.

Usage:
    python tools/discord_intake.py demo                         # end to end with mocked Discord and GitHub
    python tools/discord_intake.py serve                        # loopback endpoint; workers dispatch separately
    python tools/discord_intake.py validate-request FILE        # validate a stored request document
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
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
            "allowed_guilds", "allowed_channels", "command", "status_command", "dispatch"}  # fmt: skip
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
    sc = data["status_command"]
    if not isinstance(sc, dict) or set(sc) != {"name", "option"} or sc["name"] == c["name"]:
        raise ConfigError("status_command needs a distinct name and an option")
    d = data["dispatch"]
    dkeys = {"mode", "repository", "workflow", "ref", "token_env", "live", "max_attempts"}
    if not isinstance(d, dict) or set(d) != dkeys or d["mode"] != "preview_only" or d["live"] is not False:
        raise ConfigError("dispatch must be preview_only with live: false")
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
    """Verify, authorize, persist, acknowledge. Dispatch happens later in tools/preview_jobs.py workers.

    Persisting runs on a worker thread with a deadline (``ack_budget_seconds``, inside Discord's 3 seconds): if the
    store is slow the reply says the outcome could not be confirmed and names the job ID to check with /status; if it
    fails the reply says nothing was confirmed. A reply never claims success the store did not confirm."""

    def __init__(self, config, *, public_key, jobs, jobs_config, sources=None, clock=None):
        from concurrent.futures import ThreadPoolExecutor

        self.config, self.public_key, self.jobs, self.jobs_config = config, public_key, jobs, jobs_config
        self.sources, self.clock = sources, clock or (lambda: time.time())
        self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="intake-store")

    def handle(self, headers, body):
        """Return (http_status, response_json_or_None)."""
        started = time.monotonic()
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
        deadline = started + self.jobs_config["ack_budget_seconds"]
        return 200, reply(self.command(interaction, signed_at, now, deadline))

    def _store(self, deadline, fn, *args, **kwargs):
        """Run one store call within the acknowledgement budget: (result, None) or (None, 'timeout'|'unavailable')."""
        from concurrent.futures import TimeoutError as Late

        import preview_jobs

        future = self.pool.submit(fn, *args, **kwargs)
        try:
            return future.result(timeout=max(0.0, deadline - time.monotonic())), None
        except Late:
            return None, "timeout"
        except preview_jobs.Conflict:
            return None, "conflict"
        except preview_jobs.StoreUnavailable:
            return None, "unavailable"

    def authorize(self, interaction):
        """Fail-closed checks shared by every command. Returns (user, None) or (None, refusal message)."""
        cfg = self.config
        missing = missing_authorization(cfg)
        if missing:
            _log("refused", reason="not_configured", missing=missing)
            return None, "ArchWatch intake is not configured yet (" + ", ".join(missing) + "). Nothing was queued."
        app, guild, channel = (
            interaction.get("application_id"),
            interaction.get("guild_id"),
            interaction.get("channel_id"),
        )
        user = ((interaction.get("member") or {}).get("user") or {}).get("id")
        if app != cfg["application_id"]:
            _log("refused", reason="application_mismatch")
            return None, "This request is for another application. Nothing was queued."
        if not guild or not isinstance(interaction.get("member"), dict):
            _log("refused", reason="not_in_guild")
            return None, "Use ArchWatch commands in the configured channel, not in direct messages. Nothing was queued."
        if guild not in cfg["allowed_guilds"] or channel not in cfg["allowed_channels"]:
            _log("refused", reason="location_not_allowed")
            return None, "ArchWatch commands are not enabled in this server or channel. Nothing was queued."
        if user not in cfg["allowed_users"]:
            _log("refused", reason="user_not_allowed")
            return None, "You are not authorized to use ArchWatch previews. Nothing was queued."
        if not all(isinstance(x, str) and SNOWFLAKE.fullmatch(x)
                   for x in (interaction.get("id"), app, guild, channel, user)):  # fmt: skip
            _log("refused", reason="malformed_identifiers")
            return None, "The request could not be read. Nothing was queued."
        return user, None

    def _single_option(self, data, spec):
        options = data.get("options")
        if not isinstance(options, list) or len(options) != 1 or not isinstance(options[0], dict):
            _log(
                "refused", reason="unexpected_options", option_count=len(options) if isinstance(options, list) else None
            )
            return None
        opt = options[0]
        if opt.get("name") != spec["option"] or opt.get("type") != STRING or set(opt) - {"name", "type", "value"}:
            _log("refused", reason="unexpected_option")
            return None
        return opt.get("value")

    def command(self, interaction, signed_at, now, deadline):
        cfg = self.config
        user, refusal = self.authorize(interaction)
        if refusal:
            return refusal
        data = interaction.get("data")
        name = data.get("name") if isinstance(data, dict) and data.get("type") == CHAT_INPUT else None
        if name == cfg["status_command"]["name"]:
            return self.status(data, user, deadline)
        if name != cfg["command"]["name"]:
            _log("refused", reason="unknown_command")
            return f"Only /{cfg['command']['name']} and /{cfg['status_command']['name']} are supported. Nothing was queued."
        selector = self._single_option(data, cfg["command"])
        if selector is None:
            return (f"/{cfg['command']['name']} takes exactly one option, {cfg['command']['option']}. Repository, "
                    "workflow and branch are fixed by ArchWatch configuration. Nothing was queued.")  # fmt: skip
        problem = selector_problem(selector, cfg["command"]["max_length"])
        if problem:
            _log("refused", reason="invalid_selector")
            return f"Cannot queue this request: {problem}."
        app = interaction["application_id"]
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
            interaction=dict(id=interaction["id"], application_id=app, guild_id=interaction["guild_id"],
                             channel_id=interaction["channel_id"], user_id=user, signed_at=signed_at,
                             command=cfg["command"]["name"]),
            selector=selector,
            resolution=dict(status=res.status, checkpoint=res.checkpoint, revision=res.revision,
                            revision_status=res.revision_status, publisher=res.publisher, basis=res.reason),
            destination=dict(repository=d["repository"], workflow=d["workflow"], ref=d["ref"]),
        )  # fmt: skip
        validate_request(request, cfg)
        import preview_jobs

        jid = preview_jobs.job_id_for(rid)
        token = interaction.get("token") if isinstance(interaction.get("token"), str) else None
        token = token if token and len(token) <= 500 else None
        result, problem = self._store(deadline, self.jobs.submit, request, identity_digest(request),
                                      max_attempts=d["max_attempts"], notify_app=app, notify_token=token,
                                      token_expires=signed_at + preview_jobs.TOKEN_LIFETIME if token else None)  # fmt: skip
        if problem == "conflict":
            _log("refused", request_id=rid, reason="request_id_reused")
            return f"Not queued: {rid} was already used for a different request. Nothing was queued."
        if problem == "timeout":
            _log("ack_unconfirmed", request_id=rid, job_id=jid, reason="store_deadline")
            return (f"ArchWatch could not confirm in time that your request was stored. It may still be queued as "
                    f"job {jid}; check /{cfg['status_command']['name']} {jid} in a minute before sending /add again.")  # fmt: skip
        if problem == "unavailable":
            _log("ack_unconfirmed", request_id=rid, job_id=jid, reason="store_unavailable")
            return ("Not confirmed: the ArchWatch job store is unavailable, so this request could not be recorded. "
                    "Send /add again later.")  # fmt: skip
        status, job = result
        if status == "duplicate":  # the original job, even if the request was grouped or the job has finished
            _log("duplicate", request_id=rid, job_id=job["job_id"])
            return (f"Already recorded as job {job['job_id']} ({job['state']}); this delivery was a duplicate. "
                    "Nothing new was queued.")  # fmt: skip
        if status == "equivalent":
            _log("equivalent", request_id=rid, job_id=job["job_id"])
            return (f"An equivalent preview is already active as job {job['job_id']} ({job['state']}). "
                    "Nothing new was queued.")  # fmt: skip
        _log("queued", request_id=rid, job_id=jid, selector_sha=digest, resolution=res.status, reason=res.code)
        target = (f"{res.checkpoint}@{res.revision[:12]} ({res.revision_status.replace('_', ' ')})" if res.revision
                  else f"{res.checkpoint} (revision pending)" if res.checkpoint else "resolution pending")  # fmt: skip
        return (f"Queued preview job {jid} for {quote(selector)}: {target}. Preview only; nothing is published. "
                f"Updates follow here; /{cfg['status_command']['name']} {jid} shows progress.")  # fmt: skip

    def status(self, data, user, deadline):
        """Only the requester may read a job. Unknown and foreign jobs get the same answer (no existence leak)."""
        import preview_jobs

        spec = self.config["status_command"]
        job_id = self._single_option(data, spec)
        if not isinstance(job_id, str) or not preview_jobs.JOB_ID.fullmatch(job_id):
            _log("status_refused", reason="invalid_job_id")
            return f"/{spec['name']} takes one option, {spec['option']}: a job ID from an acknowledgement."
        job, problem = self._store(deadline, self.jobs.get, job_id)
        if problem:
            _log("status_unavailable", job_id=job_id, reason=problem)
            return "The ArchWatch job store could not be reached in time. Try again shortly."
        if not job or job["requester"] != user:
            _log("status_refused", job_id=job_id, reason="not_found_or_not_requester")
            return f"No job {job_id} is visible to you."
        approval, _ = self._store(deadline, self.jobs.approval, job_id)
        _log("status", job_id=job_id, state=job["state"], approved=bool(approval))
        return preview_jobs.describe(job, approval)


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


def sign(private_key, timestamp, body):
    return private_key.sign(str(timestamp).encode() + body).hex()


def serve(port):
    """Loopback endpoint persisting to the configured job store; run tools/preview_jobs.py workers separately."""
    from wsgiref.simple_server import make_server

    import preview_jobs

    config, jobs_config = load_config(), preview_jobs.load_config()
    intake = Intake(config, public_key=os.environ.get(config["public_key_env"], ""),
                    jobs=preview_jobs.open_store(jobs_config), jobs_config=jobs_config)  # fmt: skip
    with make_server("127.0.0.1", port, wsgi_app(intake)) as server:
        print(
            f"intake on http://127.0.0.1:{port}/interactions (loopback only; jobs are dispatched by workers)",
            flush=True,
        )
        server.serve_forever()


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8790)
    v = sub.add_parser("validate-request")
    v.add_argument("file", type=Path)
    args = parser.parse_args(argv)
    if args.command == "demo":
        import preview_jobs

        preview_jobs.demo()
    elif args.command == "serve":
        serve(args.port)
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
