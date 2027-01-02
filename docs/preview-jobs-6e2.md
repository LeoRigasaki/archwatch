# Phase 6E.2 — durable preview jobs and asynchronous dispatch

6E.2 separates Discord acknowledgement from GitHub dispatch, adds a shared job store with leases and an audit trail,
correlates dispatches with workflow runs, and reports progress to the requester. Nothing is live: no Discord command
is registered, no message is sent, no workflow is active and no real Actions run is dispatched. Tests and the demo
use synthetic interactions, temporary SQLite files, a temporary local PostgreSQL cluster and mocked transports.

Code: `tools/preview_jobs.py` (store, workers, reconciliation, job run, follow-ups) and `tools/discord_intake.py`
(intake). Configuration: `config/preview_jobs.yaml`, plus the destination and attempt limit in
`config/discord_intake.yaml`.

## Contracts checked

GitHub REST, create a workflow dispatch event:

- `POST /repos/{owner}/{repo}/actions/workflows/{workflow}/dispatches` with `ref` and at most 25 `inputs`.
- The current documentation lists HTTP 200 with `workflow_run_id`, `run_url` and `html_url`. The adapter correlates
  immediately on that, and still accepts a bare 204 by correlating later.

GitHub runs:

- Runs for a workflow are listed with `event` and `created` filters, and each carries `display_title`, `status` and
  `conclusion`.
- `run-name` may reference `inputs`. The template sets `run-name: preview-job ${{ inputs.job_id }} attempt
  ${{ inputs.attempt }}`.

Discord:

- The initial response is due within 3 seconds.
- Interaction tokens last 15 minutes.
- Follow-ups use `POST /webhooks/{application_id}/{interaction_token}` and may be ephemeral (flag 64).
- The documentation does not state the error for an expired token, so 401 and 404 are both treated as refused.

## Acknowledgement

After signature verification, authorization and selector resolution (unchanged from 6E.1), the intake *persists*
the request on a worker thread and replies within `ack_budget_seconds` (2.0 s, inside Discord's 3 s). It never
dispatches.

| Store outcome | Reply |
|---|---|
| created | "Queued preview job `job-…`", naming the target and `/status job-…` |
| duplicate (same interaction) | "Already queued as job …" |
| equivalent active job | "An equivalent preview is already active as job … (state)" |
| same request ID, different content | refused |
| store slower than the budget | "could not confirm in time … may still be queued as job …; check /status"; never "queued" |
| store unavailable | "Not confirmed … could not be recorded" |

Measured offline:

- **4-second dispatch:** acknowledgements took 0.001–0.016 s. 6E.1 took 3.24 s with a slow mock.
- **10-second store:** the acknowledgement came at 2.01 s with the unconfirmed reply.

## Job store

`JobStore` has one contract and two backends, following the 6E.0 quota ledger's pattern:

- **Local:** `SQLiteJobStore` (`BEGIN IMMEDIATE`, `build/discord/jobs.sqlite`).
- **Shared:** `PostgresJobStore` (`ARCHWATCH_JOBS_DSN`). Each transaction holds
  `pg_advisory_xact_lock(hashtext('archwatch-preview-jobs'))`, so workers on every host are serialized.

The job tables (`preview_jobs`, `preview_job_requests`, `preview_job_events`) are separate from quota accounting.

- **Identity.** `job_id = job-` followed by 32 hex characters of SHA-256 over the request ID, which is itself derived
  from the application and interaction IDs. `preview_job_requests` records every accepted request ID with its
  content digest and its job, in the same transaction as the job or the grouping. That includes requests grouped
  with an existing equivalent job. A redelivered interaction therefore resolves to its original job in any state,
  after a restart too. Reusing a request ID for different content raises `Conflict`.
- **Equivalence.** A partial unique index allows one *guarded* job per key: checkpoint and revision, or the
  normalised unresolved selector. Guarded means active (queued, dispatching, dispatched, uncertain, running) or
  `needs_operator`. An equivalent request returns the existing job and its state, including an operator blocker,
  and records an audit event. Once the job is complete, blocked or failed, a new request creates a new job. Stores
  created at `2902e99` get the wider index when they are reopened.
- **Exact data.** The full request document (exact selector, resolution, bound interaction) is stored. The
  interaction token is stored only for follow-ups, with its expiry, and is purged when it expires, when Discord
  refuses it, or after the terminal report.
- **Audit.** Every transition writes `(ts, job_id, event, detail)` with fixed reason codes.

### States

- **queued:** persisted. Workers claim the oldest one.
- **dispatching:** leased to one worker (expiring lease, lease token, attempt counted). `sent_at` is committed
  *before* the GitHub call.
- **dispatched:** GitHub accepted the dispatch (204) and no run is correlated yet.
- **running:** a run is correlated, either from the 200 body or by the reconciler's run-name match.
- **uncertain:** the request may have reached GitHub but the outcome is unknown (5xx, a timeout or reset after
  sending, or a lease that expired after `sent_at`). It is never re-dispatched automatically.
- **complete / blocked:** the job run recorded its result.
- **failed:**
  - a confirmed failure with no attempts left (4xx from GitHub, or `NotSent` before any byte left);
  - an expired lease before sending with no attempts left;
  - a run that concluded badly or without a result.
- **needs_operator:** uncertain or dispatched with no run found within `uncertain_window_seconds` (900 s), or
  several runs carrying the same job name.

A confirmed failure with attempts left (`dispatch.max_attempts`, 2) returns the job to `queued`. A stale worker
whose lease expired or was replaced gets `StaleLease` and changes nothing.

### Recovery

| Crash point | Effect |
|---|---|
| after claim, before `sent_at` | lease expiry returns the job to `queued`, attempt counted (or `failed` if none are left) |
| after `sent_at`, before recording | lease expiry makes it `uncertain`, and reconciliation looks for the run |
| worker restart | state is in the store; a fresh process continues |

Storage failures raise `StoreUnavailable` and never look like success. The intake replies "not confirmed"; workers
leave the job where it was.

**Unresolved by design.** When GitHub neither returned a run ID nor shows a run named for the job within the
window, ArchWatch cannot tell whether a run exists: run listing can lag, and a run may fail before it is named. The
job stays `needs_operator`. Only `python tools/preview_jobs.py release JOB --actor NAME "reason"`, an audited
operator decision after checking GitHub, queues it again, and it gets exactly one more attempt. Nothing dispatches
twice on its own.

## Actions handoff

`ActionsAdapter` targets only the destination in `config/discord_intake.yaml`, and its inputs are
`{"job_id": …, "attempt": "<n>"}`.
Selectors, interaction tokens and request data never reach Actions inputs or logs. `docs/templates/preview-intake.yml`
remains an inactive template (outside `.github/workflows`). It names the run for correlation and runs
`preview_jobs.py run-job --job-id "$JOB_ID" --attempt "$ATTEMPT"`, which:

1. loads the request from the store;
2. validates it against the trusted configuration;
3. checks that its digest and job ID match the stored identity;
4. in 6E.2, performs a fixture-backed check: a verified catalogued or registered revision completes as
   `preview_request_validated`, while a pending selector is `blocked` (`resolution_pending_requires_hub_resolution`).

**Result and dispatch, in either order.** `record_result(job, attempt, state, result)` binds a result to its
dispatch attempt.

- **The run finishes first.** If the job is still `dispatching` (the workflow finished before the worker recorded
  GitHub's response), the result is stored as pending for that attempt. When the worker records any dispatch outcome
  (accepted, 204, 5xx or timeout), or the lease expires, the pending result is applied and the job becomes complete
  or blocked. The run provably exists, so nothing is discarded or re-dispatched.
- **The dispatch response arrives first.** The result finishes the job at once.
- **Stale or repeated results.** A result for an older attempt is refused (`stale_attempt`), and so is a second
  result for the same attempt (`result_recorded`). Neither overwrites anything.
- **Correlation.** Run names include the attempt, so the stale run of an operator-released job never makes the new
  run look duplicated.
- **Stale lookups.** Reconciliation applies a lookup's answer only if the job is still on the attempt, and for a
  polled run still on the run ID, that the lookup was made for. Both are checked in the transaction that changes
  state. A lookup that outlives a release or re-dispatch changes nothing.

## Requester updates

- **Follow-ups.** `notify` sends one ephemeral, mention-free follow-up per newly reached reported state (running,
  complete, blocked, failed, needs_operator) while the token is valid, minus `notify_margin_seconds`. The message
  holds only the job ID, state and reason code; selectors never appear. An expired token is purged without a call,
  and a refused one (401/404) is purged after one. Job state never changes because of delivery.
- **`/status job:<id>`** goes through the same authorization as `/add` (application, guild, channel, allowed user)
  and shows a job only to its requester. An unknown job and another user's job get the same answer, and the output
  is redacted in the same way.

## Running locally

```sh
uv run python tools/preview_jobs.py demo             # /add, redelivery, equivalent, dispatch, run, follow-ups (mocked)
uv run pytest -q tests/test_discord_intake.py tests/test_preview_jobs.py
ARCHWATCH_REQUIRE_SHARED_QUOTA=1 uv run pytest -q tests/test_preview_jobs.py   # fail if PostgreSQL is missing
uv run python tools/preview_jobs.py status JOB       # redacted state of one job (local store)
uv run python tools/preview_jobs.py release JOB --actor NAME "checked GitHub: no run"   # operator recovery
```

`worker` and `reconcile` run against the configured store with no transport (dispatch is refused as
`dispatch_disabled`). `notify` refuses to run without a Discord transport. 6E.2 ships no live transports.

## Verification (at commit)

- `tests/test_preview_jobs_fixes.py`: 27 audit-fix regressions on SQLite and PostgreSQL. All 25 that existed before
  the fix failed on `2902e99`.
- `tests/test_preview_jobs.py`: 41 tests, including the PostgreSQL races. `tests/test_discord_intake.py`: 81 tests.
- Full offline suite with local evidence and the shared-quota tests required: 1,489 passed.
- Clean clone: 1,376 passed, 113 skipped, 0 failed, 0 errors.
- The release is byte-identical to `origin/main` (98 files, pinned Reader and Compare checksums).

## Prerequisites for live activation (owner; none done here)

1. **Job store.** Provision a PostgreSQL database for jobs, separate from or alongside the quota ledger but in its
   own tables. Store its DSN as `ARCHWATCH_JOBS_DSN` for the intake host, the workers and the Actions secret.
2. **Discord.** The 6E.1 setup: application, guild-scoped `/add` and `/status`, configured IDs, HTTPS endpoint and
   public key.
3. **GitHub.** A token limited to `actions: write` (dispatch) and `actions: read` (run lookups) on this repository,
   for workers only.
4. **Live transports** for GitHub and Discord follow-ups (HTTP clients with timeouts that raise `NotSent` only when
   nothing was sent), plus scheduling for the worker, reconcile and notify loops.
5. **Activation.** A reviewed commit moving the template into `.github/workflows` and protecting the dispatched ref.

## Limitations and next (6E.3)

- The fixture-backed job run only validates the request. Hub resolution of pending selectors, evidence collection
  into a ledger, packet building and preview builds inside the job come next, with research still behind the 6E.0
  gates.
- `needs_operator` requires a human. A GitHub check-run or artifact naming the job could shorten the window later.
- Workers are serialized on one advisory lock. That is ample for owner-driven previews, not for high volume.
- There is no cancellation command yet, and follow-ups after token expiry (a bot message) are not implemented;
  `/status` covers them.
