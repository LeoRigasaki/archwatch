# Phase 6E.3 — verified preview and owner approval

One offline flow: `/add` → durable job → worker → verified isolated preview → `/status` → explicit owner approval
→ revision-bound pull-request proposal. Discord and GitHub Actions are mocked. Opening the pull request, merging and
publication stay inactive, and automated research and live follow-ups stay disabled.

## What runs

| Stage | Code | Gate reused |
|---|---|---|
| Signed `/add`, authorization, selector resolution, persistence | `tools/discord_intake.py` | 6E.1 intake |
| Durable job, lease, dispatch of the opaque job ID and attempt | `tools/preview_jobs.py` | 6E.2 job store |
| Pin the verified revision | `preview_build.pin` | released catalog and trusted ledger registry |
| Evidence | `preview_build.build` | registered ledger (`config/trusted_ledgers.yaml`), `packet_builder.load` digest checks |
| Packet | `packet_builder.build` | ledger reconstruction, manifest; frozen draft from `config/preview_drafts.yaml` |
| Reader YAML | `arch_generate.main` | generator gates |
| Lineage | `arch_generate.verify_lineage(require_trusted=True)` | 6E.0.2 trust root |
| Isolated preview | `arch_preview.build` (replace mode for an approved checkpoint) | approved records and colours unchanged; Reader validation |
| Approval and proposal | `tools/preview_approval.py` | rechecks below |

The worker never substitutes a checkpoint, registers a ledger or bypasses verification. Each failure becomes a
blocker code recorded on the job and shown by `/status`:

- `resolution_pending`: the selector needs Hub resolution, which this offline path does not do;
- `revision_not_verified`;
- `ledger_not_registered`;
- `evidence_missing`;
- `evidence_untrusted`;
- `evidence_incomplete`;
- `generation_unsupported`;
- `preview_refused`.

Results bind to the job and dispatch attempt as in 6E.2.

**Recorded identity** (in the job result, in `/status` and in `build/jobs/<job>/attempt-<n>/result.json`):

- checkpoint and revision;
- registered ledger path and SHA-256;
- evidence digest (SHA-256 of the manifest's file map);
- packet, draft, generated output and lineage digests;
- preview folder digest (SHA-256 over every file's path and digest), file count, model count and mode.

## Approval

`preview_jobs.py approve JOB --approver <owner id> --revision <rev> --output-sha <≥12 hex> --preview-sha <≥12 hex>`.
`/status` prints this command with the values filled in. Approval is refused, and nothing is recorded, unless:

- the approver is in `allowed_users`;
- the job completed with `preview_ready` for its current attempt;
- the supplied revision and digests match the recorded ones;
- the revision is still verified and the registered ledger is unchanged;
- the output file still has its digest and its lineage re-verifies, which rebuilds the packet from the evidence;
- the preview folder's recomputed digest matches.

Reason codes: `unauthorized_approver`, `not_reviewable`, `revision_mismatch`, `identifier_mismatch`,
`stale_revision`, `preview_modified`, `approved_artifact_differs`.

Approvals are stored once per job attempt (`preview_approvals`). A repeated or concurrent approval of the same
artifact returns the same approval and proposal. The proposal files are written only from the committed approval record
(owner, timestamp, base commit, digests), atomically, so a losing concurrent call cannot overwrite the winner's
metadata.

**Execution claims.** `run-job` claims the current dispatch attempt (`claim_execution`) before the builder runs. A
completed, stale or already executing attempt is refused with zero builder calls, leaving its folder intact. The
claim is bound to the result, released if the builder fails, and expires after its lease.

**Proposal.** `build/jobs/<job>/proposal-a<n>/proposal.json` and `PR_BODY.md` contain:

- `status: proposed_inactive`;
- the repository, base branch and base commit;
- head branch `preview/<slug>-<rev12>`;
- one proposed file, `reader/generated/<slug>@<rev12>.yaml`, with its digest;
- the full binding: job, attempt, revision, ledger, evidence, packet, draft, output, lineage and preview digests.

No pull request is opened.

## Reproduce

```sh
uv run python tools/preview_walkthrough.py                      # Inkling 2 Mini; prints /add, worker, /status, approvals
uv run python tools/preview_jobs.py status JOB                  # local store; redacted status with preview identity
uv run python tools/preview_jobs.py approve JOB --approver ID --revision REV --output-sha X --preview-sha Y
uv run pytest -q tests/test_preview_approval.py                 # blockers (synthetic) and approvals (real preview)
```

Walkthrough result at this commit, for `thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`:

- registered ledger `tests/fixtures/ledgers/inkling-2-mini.json` (`d67aba109fd9…`);
- evidence `c1f3045f3959…`, packet `f2930b06a399…`, draft `34fea28a7c45…`;
- output `0dbcafdf8cdc…`, the same bytes as the 6E.0 regeneration matrix;
- trust `registered`;
- preview `build/previews/<job>-a1/site` (`3702007e8d16…`): 98 files, 49 models, replace mode, approved records
  identical;
- approval recorded once, and a repeat returned the same `build/jobs/<job>/proposal-a1/proposal.json`;
- 46 s from dispatch to approval.

## Before activation

- The Actions runner needs access to the registered ledgers' pinned evidence (today under local `build/` and
  `cache/`). Without it the job reports `evidence_missing`.
- Pending selectors need live Hub resolution (`onboard.resolve`) and evidence collection into a new ledger. The
  owner must still register that ledger before a preview can qualify.
- The remaining activation prerequisites are in `docs/preview-jobs-6e2.md`. Opening the PR from the proposal is a
  separate, later adapter.
