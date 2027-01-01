# Phase 6E.0 — automation prerequisites

Engineering foundation for the Discord and GitHub Actions work in 6E.1+. Nothing here enables automated research,
sends messages, provisions infrastructure or changes the release. Results and dispositions are in
[PHASES.md](../PHASES.md#6e0--automation-prerequisites).

## Research quota and authorization (`tools/quota.py`, `config/research.yaml`)

**Policy.** `config/research.yaml` is owner-maintained. Every number is a local ceiling ArchWatch enforces on
itself, not a provider quota. Ceilings expire: research is refused unless `providers.<name>.confirmed_on` is within
`max_age_days`, so a dashboard figure read once cannot become permanent. Automated research is `enabled: false` and
billing is `status: unknown`; both are shipped that way. The policy has a closed, typed schema (`quota.validate_policy`): duplicate or unknown keys, quoted booleans such as `"false"`, string numbers, unknown billing states, invalid dates or time zones and a reserve above the daily limit are errors, and `authorize`/`reserve` refuse a malformed policy with `policy_invalid`. Automation requires `enabled` to be the literal `true`.

**Authorization** (`quota.authorize`, before any reservation) fails closed:

| Condition | Result |
|---|---|
| `ARCHWATCH_RESEARCH_OFF` set (emergency off) | refused, every mode |
| no credential | refused |
| ceilings missing or stale (`confirmed_on`) | refused |
| ledger suspended (operator, or a Retry-After beyond the maximum) | refused until `quota.py resume` |
| ledger storage unavailable | refused |
| automated: policy disabled, or `ARCHWATCH_AUTOMATED_RESEARCH=1` absent | refused |
| automated: billing not owner-verified within `max_age_days` | refused (a `--confirm-free-tier` flag does not count) |
| automated: ledger not shared (`ARCHWATCH_QUOTA_DSN` unset) | refused |
| manual: verified billing, or `--confirm-free-tier` | allowed; the flag is recorded as `manual_declaration_unverified` |

No provider substitution, paid fallback or retry loop exists: one request per invocation, and a failure stops.

**Ledger.** One contract, two backends. `SQLiteLedger` (`build/research/quota.sqlite`, `BEGIN IMMEDIATE`) serves
manual local work only. `PostgresLedger` is the shared ledger: every reservation runs in a single transaction
holding `pg_advisory_xact_lock(hashtext('<provider>:<project>'))`, so workers on different machines are serialized
by the database. Reservations are written before the network request and carry a stable ID
(`<digest16>-<uuid16>`), the request digest, a token estimate (`max(configured, body/3)`), the basis and runner.
Limits: model RPM, TPM (reported usage replaces the estimate only when larger), model RPD minus a personal reserve,
project RPD across models, duplicate requests in flight and per rolling day, and persistent cooldowns at project and
model scope. Daily windows follow the configured reset time zone and hour. Reserved, sent, succeeded, failed,
uncertain (timeouts after sending) and expired (crashed or cancelled past `reservation_ttl_seconds`) all count;
only a reservation released before sending is free. Final states are immutable. The audit table records events
with digests, reasons and counts; credentials and request bodies are never stored or logged.

**Retry-After** (`quota.retry_schedule`). Integer seconds and HTTP dates are accepted. An HTTP date is measured
against the provider's `Date` header when present, so local clock skew cannot shorten or stretch the wait. Missing,
malformed, negative or past values use the configured minimum. A delay above `max_seconds` records the bounded
cooldown and suspends research until an operator resumes it.

**Limits of local accounting.** The ledger sees only ArchWatch's own requests. Other applications or people using
the same provider project consume the same provider allowance invisibly, and the provider enforces its own limits
independently. Keep the personal reserve, and re-read the provider console before renewing `confirmed_on`.

**Owner provisioning (not done here).** Create a PostgreSQL 13+ database (any managed free tier is sufficient), a
role with rights on that database only, and store its connection string as the `ARCHWATCH_QUOTA_DSN` secret. The
schema is created on first use under an advisory lock. Verify billing in the provider console, then set
`billing.status`, `verified_on` and `evidence`. Only then can automated research be considered, as a separate
decision. Import the old local ledger with `quota.py import-legacy` (read-only, idempotent; legacy attempts count as
uncertain).

```sh
uv run python tools/quota.py status              # backend, suspension state, reservation counts
uv run python tools/quota.py suspend "reason"    # kill switch for every runner sharing the ledger
uv run python tools/quota.py resume --actor NAME "reason"
uv run python tools/quota.py import-legacy [build/lab66/quota.sqlite]
```

## Attempts (`tools/research_runner.py`)

All three runners (`gemini_trials`, `qwen_correct`, `inkling_correction`) send through `research_runner.run`:
authorize → reserve → mark sent → send → validate → finish. Each attempt writes `attempts/<id>.json` with its state
(`refused`, `reserved`, `sent`, `succeeded`, `failed`, `uncertain`, `interrupted`). A refusal sends nothing and never
blocks the folder; a retry after a cooldown needs no manual cleanup. A succeeded attempt and its
`response-<id>.json` become read-only and the folder refuses further attempts. A folder holding a historical frozen
exchange (`FREEZE.sha256`, `response.json`, `result.json`) is never touched. A folder lock (exclusive create; a lock
left by a dead process is reclaimed) prevents concurrent runs. Attempts left `reserved` or `sent` by a stopped
process are recorded as `interrupted` by the next run; their reservations keep counting.

## Content and citations (`tools/research_content.py`, `tools/research_guard.py`)

Provider envelopes are parsed for structure only (`guard.parse`). The extracted research reply is checked in
separate stages: strict JSON, the closed schema (errors name the JSON path and keyword), content, then semantics
against pinned evidence. Content checking parses markup in every string and key instead of matching one regular
expression: active elements, event-handler and style attributes and executable URL schemes (also after entity
decoding) are refused with the field path and reason; comparisons, shapes and special-token names stay allowed.
`CitationPolicy.new()` (spans of at most 60 lines that cover code) applies to new replies;
`CitationPolicy.historical()` (line bounds only) replays frozen captures, which are never rewritten.

**Cache trust boundary.** A SHA-256 stored beside a reply detects accidental change only: anyone able to write both
files can recompute it. Cached replies are untrusted research input and never authorize publication, approval or
evidence substitution. When the shared ledger is in use, a cache hit also requires an HMAC-SHA256 seal under
`ARCHWATCH_CACHE_KEY` over the exchange identity (provider, model, request digest, attempt) and the reply digest, so a
sealed reply cannot be relabelled; unsealed historical captures are then ignored. No key is embedded anywhere.

## Evidence ledgers and the packet builder

`tools/evidence_ledger.py` records the evidence for one owner-selected checkpoint: for each file a URL pinned to a
full commit, repository, revision, upstream path, SHA-256 and a repository-relative local copy under `build/`,
`cache/` or `tests/fixtures/`. Files derived locally (tensor inventories, safetensors headers) have no upstream URL;
they name the pinned files they were derived from. Model output never enters a ledger.

`tools/packet_builder.py` turns a ledger (plus an optional untrusted draft) into `packet.yaml`, `manifest.json` and
`report.json`. Python is read with `ast` only. Roles are derived from evidence:

- configuration: the checkpoint JSON naming `architectures`/`model_type`; a checkpoint JSON whose keys are the fields
  of a configuration dataclass in the primary source is the configuration that code consumes;
- primary implementation: publisher code in the checkpoint repository reading such a JSON, else the one file
  defining `architectures[0]`;
- sources: the primary and its same-package imports, then a fixed point over what the generator's static IR cannot
  resolve (`from_config` of a configuration class) and nested sub-config model types declared elsewhere;
- cache provider: the file supplying an imported class with an `update` method; mapping: a module keyed by the
  checkpoint `model_type`; quantization: a checkpoint JSON with parameter groups; headers: per-file safetensors
  headers, auxiliary when the weight index does not list the file;
- draft: for an auxiliary weight file, the alternative-runtime class naming it, its import closure in that
  repository and the module that copies a checkpoint section the main-model sources never read; otherwise files
  reading the multi-token-prediction configuration key or the tensors the primary declares it does not construct;
- cards: Markdown from the checkpoint and linked repositories.

Refused: unpinned revisions, rows that disagree with their URL, checkpoint files at another revision, absolute
paths, traversal, files outside the authorized roots, changed bytes, duplicates and derived files without sources.
Missing evidence is reported, never guessed. The manifest binds the canonical packet digest, the ledger digest and
every evidence digest; the draft digest is kept separately as untrusted. `arch_generate` verifies a manifest-bound
packet before generating and writes `<output>.lineage.json`. The manifest names its ledger, whose path, digest and
checkpoint are verified on every use. `verify_lineage` recomputes the whole lineage record and requires exact equality.
`arch_preview` admits a generated file only with a manifest-bound packet and verified lineage; replaying a scored 6D.6
hand packet needs `--legacy-replay`, is limited to pinned digests and is reported in `preview.json`.

**Trust root (6E.0.2).** A packet is trusted only as the deterministic reconstruction of a registered ledger.
`config/trusted_ledgers.yaml` names one ledger per checkpoint by path and SHA-256. It is owner-reviewed repository
content and automation never writes it. `packet_builder.verify` rebuilds the packet and manifest from the ledger (and
the draft named by digest) and requires exact equality, so a self-consistent packet and manifest that the ledger does
not produce are refused. With `require_trusted`, the ledger must also be registered; a replacement ledger with a
matching manifest is only `local`. Lineage records the trust level. Preview qualification requires `registered`;
`--local-research` admits local ledgers for research and is reported. Remaining assumptions: reviewed commits and a
protected ref for the registry and ledgers, pinned digests for local copies, trusted builder and generator code, and
untrusted drafts bound only by digest. Fresh upstream re-verification is a separate check.

```sh
uv run python tools/packet_builder.py tests/fixtures/ledgers/<case>.json OUT --draft <draft.json>
uv run python tools/regeneration_matrix.py          # every case in tests/fixtures/ledgers/cases.yaml
```

## Test organization and commands

| Category | Marker | Runs when |
|---|---|---|
| self-contained unit and synthetic | none | always |
| evidence-dependent | `evidence` | always; absent evidence is a reported skip, or a failure with `ARCHWATCH_REQUIRE_EVIDENCE=1` |
| research replay | `research_replay` | with frozen captures under `build/` |
| shared quota backend | `shared_quota` | with PostgreSQL installed; required with `ARCHWATCH_REQUIRE_SHARED_QUOTA=1` |
| release reproduction, browser | `release`, `browser` | separate commands below |
| live provider | `live_provider` | never in the offline suite |

The test session refuses non-loopback network connections; `ARCHWATCH_FETCH_EVIDENCE=1` allows pinned evidence
downloads only.

```sh
uv run pytest -q -rs                                                  # clean checkout: no credentials, no network
ARCHWATCH_REQUIRE_EVIDENCE=1 uv run pytest -q                         # full local evidence: nothing may be missing
ARCHWATCH_REQUIRE_SHARED_QUOTA=1 uv run pytest -q tests/test_quota.py # shared ledger against a temporary PostgreSQL
uv run python tools/historical_gemini.py                              # frozen DeepSeek Gemini comparison
uv run python tools/regeneration_matrix.py                            # builder packets, regeneration matrix
uv run python tools/release.py && uv run python tools/check_release.py && uv run python tools/check_routes.py
```
