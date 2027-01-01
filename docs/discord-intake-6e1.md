# Phase 6E.1 — Discord intake and preview-only handoff

> **Superseded in part by [6E.2](preview-jobs-6e2.md).** Authentication, authorization, selector resolution, the
> request document and logging rules below still apply. The inline dispatch (`ActionsDispatcher`), the single-host
> claim table (`HandoffLedger`) and `serve --mock-dispatch` were replaced. The intake now persists to the shared job
> store and acknowledges; workers dispatch only an opaque job ID, and `/status` reports progress. The acknowledgement
> deadline and durable-state requirements listed at the end are met by 6E.2.

`tools/discord_intake.py` is an HTTP interactions endpoint for one slash command, `/add model:<name or Hub ID>`. It
authenticates each request, resolves the owner's selector offline and hands an authorized request to a preview-only
GitHub Actions workflow. 6E.1 ships nothing live: no command is registered with Discord, no message is sent, no
workflow is active and no live dispatch transport exists. Tests and the local demo use generated keys, synthetic IDs
and a mocked dispatch.

## Discord contract (checked against Discord's developer documentation)

- **Signature.** Requests carry `X-Signature-Ed25519` and `X-Signature-Timestamp`. The Ed25519 signature covers the
  timestamp followed by the raw body and is verified with the application's public key, via `cryptography`, before
  anything is parsed. A missing, malformed or invalid signature gets HTTP 401; Discord deliberately sends invalid
  signatures to test this.
- **Freshness.** The signed timestamp must be within `max_clock_skew_seconds` (300) of the server clock, else 401.
- **PING and commands.** A PING (type 1) gets a PONG (type 1). An application command (type 2) gets an inline
  response within Discord's 3-second window: callback type 4 with flag `EPHEMERAL` (64) and
  `allowed_mentions: {parse: []}`, so replies are private and never ping anyone. Other interaction types get 400.
- **Body.** Strict JSON (duplicate keys refused), `version` 1, at most 64 KiB.

## Authorization (`config/discord_intake.yaml`)

The configuration is closed and typed. `application_id`, `allowed_users`, `allowed_guilds` and `allowed_channels`
ship empty, so every command is refused ("intake is not configured") until the owner fills them in. The command must
come from the configured application, inside an allowed guild and channel (direct messages are refused), from an
allowed user, as `/add` with exactly one STRING option named `model`. Any other option is refused, whether it names a
repository, workflow, ref or anything else. The dispatch destination (`LeoRigasaki/archwatch`,
`preview-intake.yml`, `main`) comes only from configuration, and `dispatch.live` must be `false`.

## Selector resolution (offline, within the response window)

The owner's text is kept byte for byte in the request. Resolution reuses the onboarding rules in `tools/onboard.py`:
the Hub ID pattern, name normalisation, official namespaces and packaging suffixes from `config/selection.yaml`,
exclusions from `reader/release.json` and the released catalog, plus the trusted ledger registry.

| Selector | Result |
|---|---|
| Hub ID of a catalogued or registered checkpoint with one verified revision | `verified`, that revision carried forward (`verified_catalog` or `verified_ledger`) |
| Hub ID with an explicit revision | that revision is kept; `verified` only if the catalog or registry lists it, else `owner_supplied_unverified` |
| New Hub ID, or several verified revisions | `pending`: the job must resolve and pin it |
| Name equal to exactly one known checkpoint | resolved like its Hub ID |
| Name matching several known checkpoints, or only partially | clarification listing them; nothing chosen, nothing dispatched |
| Name with no local match | `pending` with the checkpoint unresolved; Hub resolution (`onboard.resolve`) belongs to the job |
| Excluded, unofficial namespace, packaging variant, malformed ID | blocker with the reason; nothing dispatched |

## Request and handoff

An authorized request becomes a closed `archwatch.preview-request/1` document (`discord_intake.REQUEST_SCHEMA`). It
holds:

- the verified interaction: application, guild, channel, user, interaction ID, signing time and command;
- the exact selector and its resolution;
- the configured destination;
- `mode: preview_only`;
- a request ID, `pr-` followed by 32 hex characters of SHA-256 over the application and interaction IDs.

`validate_request` checks the schema, the request ID binding, the application and the destination. The endpoint, the
dispatcher and the workflow template all run it.

**Deduplication (local, single host).** `HandoffLedger` (SQLite, `BEGIN IMMEDIATE`, `build/discord/intake.sqlite`)
claims each request ID before dispatch. A redelivery is re-signed with a new timestamp, so the claim compares the
request without its signing time. A duplicate gets "already queued"; reusing a request ID for different content is
refused. Retries are bounded: one interaction gets at most `dispatch.max_attempts` (2) dispatch attempts in total,
the first included. `claim` reads the row, compares the content digest, status and attempt count, and records the
claim in one `BEGIN IMMEDIATE` transaction, so concurrent deliveries cannot take the same retry. A delivery after the
last failed attempt is answered "failed 2 dispatch attempts … Send a new /add", which is distinct from the
duplicate acknowledgement, and it makes no transport call. After success, later deliveries are duplicates.

**Dispatch.** `ActionsDispatcher` would POST `{"ref", "inputs": {"request"}}` to GitHub's `workflow_dispatch`
endpoint for the configured repository and workflow and expects HTTP 204. It takes an injected transport. 6E.1
provides only `mock_transport` (appends to a JSONL file); without a transport, dispatch is refused.

**Logs and validator output.** Log lines are JSON with an event, a fixed reason code (for example
`signature_invalid`, `unexpected_option`, `packaging_variant`, `dispatch_http_503`, `request_id_reused`), request IDs,
a 12-character selector digest and bounded counts. Option names and values, selectors, request bodies and exception
text are never logged; resolution reasons that quote project data appear only in the owner's ephemeral reply.
`validate-request` (run by the workflow template) prints the request ID, selector digest and resolution status. On
refusal it prints a JSON path and schema keyword (for example `$.selector: maxLength`) or a fixed reason, and exits 2.
Schema errors never echo values. The exact selector stays in the request document, where the preview needs it. They
also never contain
signatures, interaction or access tokens, or raw payloads.

**Workflow.** `docs/templates/preview-intake.yml` is an inactive template: it is outside `.github/workflows`,
triggers only on `workflow_dispatch`, has read-only permissions, passes the input through the environment and only
runs `validate-request`.

## Running locally

```sh
uv run python tools/discord_intake.py demo            # signed PING, /add, redelivery, unknown name, forged signature
uv run pytest -q tests/test_discord_intake.py         # 89 offline tests

# Loopback endpoint with mocked dispatch. Sign requests with your own test key pair; Discord is never contacted.
ARCHWATCH_DISCORD_PUBLIC_KEY=<hex public key> uv run python tools/discord_intake.py serve --port 8790 \
  --mock-dispatch build/discord/dispatches.jsonl      # fill in config/discord_intake.yaml IDs locally first
```

## Acknowledgement deadline

Discord requires the initial response within 3 seconds. In 6E.1 the handler claims the request and dispatches
inline before replying, so the reply time includes the dispatch transport's latency. Codex measured 3.24 seconds
with a deliberately slow mock, which breaches the deadline. Before live activation, 6E.2 must separate
acknowledgement from dispatch: reply immediately (or defer with callback type 5) after the durable claim, then
dispatch asynchronously and report through a follow-up message. `workflow_dispatch` inputs are also visible to
anyone who can read the repository's Actions runs, so 6E.2 should consider passing only the request ID and reading
the request from job state.

## 6E.1 audit fixes (after `42d1b44`)

Reproduced offline with synthetic interactions, temporary SQLite databases and mock transports:

1. **Unbounded retries.** The same authorized interaction, delivered four times against a transport returning 503,
   made 4 dispatch attempts. Now it makes 2, and the third and fourth deliveries are refused as exhausted with zero
   transport calls.
2. **Logs carried option names.** Refusal paths logged option names from the interaction, and `validate-request`
   printed the raw selector. Both now emit only codes, digests and IDs.

The earlier report of 83 intake tests was wrong: `42d1b44` collected 82. The fixed suite has 89.

## External setup for later phases (owner; not done here)

1. **Discord application.** Create it, register `/add` with one required STRING option `model` (guild-scoped), and
   record the application ID, guild, channel and owner user IDs in `config/discord_intake.yaml` in a reviewed commit.
2. **Hosting.** Serve the endpoint over HTTPS, set it as the Interactions Endpoint URL, and put the application's
   public key in `ARCHWATCH_DISCORD_PUBLIC_KEY`.
3. **GitHub token.** A fine-grained token or GitHub App limited to `actions: write` on this repository, stored as
   `ARCHWATCH_ACTIONS_TOKEN` for the endpoint only.
4. **Workflow.** Copy the template into `.github/workflows/` in a reviewed commit, with branch protection on the
   dispatched ref.

## What 6E.2 must add

- **Durable, shared job state** in place of the single-host SQLite claim table. The 6E.0 PostgreSQL ledger is the
  natural home. It needs:
  - one row per request ID, with a unique constraint;
  - states received → dispatched → running → preview ready or blocked;
  - retries with backoff;
  - reconciliation against the Actions run ID;
  - expiry of stale claims;
  - an audit trail.
- **Deduplication across endpoints** and of repeated `/add` calls for the same checkpoint (a new interaction is
  currently a new request).
- **Follow-up messages** through the interaction webhook within its 15-minute token lifetime, or a bot message
  afterwards.
- **Acknowledgement separated from dispatch** (see the deadline above), and the live dispatch transport with rate
  limiting, plus workflow activation.
- **Recovery** of claims left `claimed` by a crash, and reconciliation of uncertain dispatch outcomes (a timeout
  after GitHub may have accepted the dispatch).
- **Inside the job:** Hub resolution of pending selectors (`onboard.resolve`), evidence collection into a ledger,
  packet building and preview builds. Live research stays behind the 6E.0 authorization gates.
