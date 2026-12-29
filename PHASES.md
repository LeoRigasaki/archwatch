# ArchWatch phases and research record

**Next — Phase 7A.4, independent human review.** Use the [review protocol](docs/benchmark-7a.md) to collect blind labels and citation verdicts for 30 checkpoints before 6D. Keep AI results hidden from reviewers. The publisher review remains open. Preserve V2.1 and all 25 implementation holds.

**Release state.** [PR #78](https://github.com/LeoRigasaki/archwatch/pull/78) merged at `7599ae8`. [Main verification](https://github.com/LeoRigasaki/archwatch/actions/runs/52574936392) passed the gated fetch and full browser and qualification checks. Core CI reported 698 passes and seven skips. Reader and Compare matched their pins. Production remains at `6589c7e`. The release path still uses the original inputs.

**Housekeeping.** Removed ten merged local branches, four merged remote branches and both benchmark previews. [Vercel configuration](vercel.json) disables automatic Git deployments on every branch. Release manually only with explicit approval. No new models, provider calls or redesign authorized.

**Objective** — make every architecture claim traceable to primary evidence, reproducible offline and comparable across releases. Require review before admitting a checkpoint.

| Priority | Milestone | Deliverable |
|---|---|---|
| 1 | 5D alongside 6A | Map build inputs, retired paths and active consumers before cleanup. |
| 2 | 6A · reviewed | All 46 have reproducible inventory counts. Keep unverified operations on hold. |
| 3–4 | 6B → 6C | Shared specification, candidate admission and pinned evidence collection. |
| 5 | 7A | Independent evaluation before research automation. |
| 6–7 | 6D → 6E | Novel mechanism review and controlled Wave 5 admission. |
| 8–9 | 7B → 7C | Read-only API and MCP, then architecture evolution. |
| 10–12 | 5E → 5C → 5B | Performance, route compatibility, then deferred homepage. |

Phase numbering is stable. Follow priority order above. A roadmap item does not authorize implementation or publication.

Phase 5A established the shared diagram foundation with 52 models at [27154af](https://github.com/LeoRigasaki/archwatch/commit/27154af). Phase 6A retains 46. Deployment is a separate decision.

[Completed work](#completed-work) · [5B–5E](#phase-5b--site-homepage) · [Model admission](#phase-6--model-admission-and-wave-5) · [Evaluation](#phase-7--independent-evaluation-and-mcp) · [Gemini files and results](#gemini-lab) · [Release checklist](#verification-and-handoff)

Use this file as the single roadmap. Before resuming, compare the checkpoint with `git status -sb`, recent commits and relevant local checks. Review GitHub Actions for architecture changes or release verification. Record side experiments under research with their question, results and reason to resume. Keep the active phase unchanged unless the project direction changes explicitly.

## Completed work

| Phase | Result | What remains separate |
|---|---|---|
| 4.5 and Waves 1–4 | Built and qualified the 52-model catalog with pinned evidence and [Reader CI](docs/reader-ci.md). | Discovery cannot admit a model. |
| 4.6 | `6589c7e` established Reader at the root and Compare V4.1 at `/compare.html`. | The older reference archive has separate publication holds. |
| 4.7 | Recovered branch evidence (`f3e32c8`), retired development Gemini calls (`f607073`) and added sparse-indexer recognition (`0e20152`). | Daily discovery is read-only. Keep visitor assistance independent. |
| 4.7.6 · parked | Claude Cloud returned GLM-4.7-Flash research. The private pilot merge displayed Claude as co-author. Local Gemini tests followed. | No provider selected for automatic research, commits or publication. |
| 5A | [#74](https://github.com/LeoRigasaki/archwatch/pull/74) replaced the frozen Compare export. [#75](https://github.com/LeoRigasaki/archwatch/pull/75) shared drawing sources, model facts and layer runs and retired 29 snippet patches. | The [foundation review](docs/shared-diagram-foundation.md) recorded 537 tests, 8,808 DOM comparisons and 12 matching settled screenshots. Keep the approved Architecture tab unchanged. |
| 6A | [#77](https://github.com/LeoRigasaki/archwatch/pull/77) established the [46-model matrix](docs/architecture-coverage-46.csv) and [review decisions](docs/catalog-integrity-6a.md). | The [52-model baseline](docs/architecture-audit.md) is historical. |
| 6B–6C | `7599ae8` consolidated [admission](docs/admission-6b1.md), vocabulary safeguards and [evidence collection](docs/collection-6c.md) for 46 checkpoints. | Keep the [counting rules](config/counting-conventions.yaml) and implementation holds in force. |
| 7A.1–7A.3 | `7599ae8` includes 344 automated matches and 240/240 AI field matches across 30 checkpoints. | Human validation remains open. [Kimi-K3 evidence](reader/evidence/conflicts.yaml) shows stored A_log width 128 versus 96 in code. Kimi-K3.1-Pro routing remains held. |

## Phase 5B — Site homepage

**Deferred.** The proposed homepage would serve as the entry point for ArchWatch. Preserve the existing Reader Architecture tab, diagram interactions and Compare V4.1.

- [ ] Prototype the homepage separately from the release build.
- [ ] Make it easy to find a model, open its existing Reader page or start a comparison.
- [ ] Review desktop and mobile navigation, keyboard access and direct links before integration.
- [ ] Confirm the destination for existing root links with model fragments before changing routing.

**Exit** — visitors can reach Reader and Compare from the approved homepage and existing bookmarks still open the intended model.

## Phase 5C — Links and reference archive

- [ ] Inventory links from Reader, Compare, `reference_pages.py`, guides and `vercel.json`. Record old URL, intended destination, publication status and test case.
- [ ] Define clean model and comparison URLs with shareable state.
- [ ] Preserve existing HTML links and bookmarks. Test direct entry, refresh, back, encoded model IDs and comparison pairs. Handle hash state in the browser.
- [ ] Map guides into Concepts or link reviewed pages. Keep held records out of public redirects, navigation and indexes.

**Exit** — every old route has a working destination or documented hold. No redirect loops, orphaned public pages or lost model selections.

## Phase 5D — Maintenance

- [ ] Trace each remaining watcher, notification helper, workflow and secret name to its consumers. Check manual use before retiring anything.
- [ ] Reconcile setup, catalog counts and release instructions with a clean checkout. Preserve source provenance and reproducibility guides.
- [ ] Remove confirmed obsolete dependencies with their references and tests. Review external secret changes separately.

**Exit** — a clean checkout can reproduce the reviewed site using the documented steps. Each retained integration has a purpose and owner.

## Phase 5E — Mobile performance

- [ ] Record compressed transfer, script parse time, first usable diagram and model-switch latency for both pages. Fix device, network, cache state and test models.
- [ ] Compare embedded data with a versioned manifest and lazy model payloads. Preserve standalone offline exports.
- [ ] Test stale manifests, failed downloads, rapid switching and two-model deep links. Verify hashes before rendering.

**Exit** — publish before/after measurements under identical conditions. Adopt only a measured improvement with correct offline and failure behaviour.

## Phase 6 — Model admission and Wave 5

### 6A — Audit existing models

- [x] Join both reviewed pages to release YAML, graph schedules and approval exceptions. Record source revisions, evidence paths and exact gaps in the [matrix](docs/architecture-coverage.csv).
- [x] Replay configuration extraction and available tensor counts. Separate stored parameters from headline totals.
- [x] Recover the three retained missing inventories, pin 14 cache-dependent inventories, and align Kimi-K3.1-Pro at c51ef07.
- [x] Record explicit [claim holds](docs/catalog-integrity-6a.md#claim-holds) for unsupported semantics and independent validation. Carry them into 6B and 7A without granting automatic admission.

**Exit** — each critical claim has evidence or an explicit hold. A successful render alone cannot qualify a new checkpoint.

### 6B — Unified specification and admission

- [ ] Review the gallery CSV against Model Selection V2.1. Record publisher familiarity and how the reviewer knows each publisher separately from approval. Defer V3 pending that review. Review family aliases and low-popularity exceptions individually. Keep discovery read-only.
- [x] 6B.1 — [Audit all 46 routes](docs/admission-6b1.md), identify duplication and draft the [candidate schema](docs/candidate-v1.schema.yaml). Both reviewed page hashes matched. See the [per-model table](docs/admission-routes-46.csv).
- [x] 6B.2 — [Llama pilot](docs/llama-import-6b2.md). Import one existing checkpoint in isolation, reject invalid dimensions and duplicate replacements, and compare YAML, candidate HTML and both approved pages byte for byte.
- [x] 6B.3 — [Reusable adapter pilots](docs/adapters-6b3.md). Cover all four routes, including DeepSeek-V2-Lite inheritance, Qwen3 MoE, Gemma 4 local/global attention, Qwen3-Next and custom Kimi-K3 replay. Keep both behavioural holds.
- [x] 6B.4 — [Full catalog replay](docs/catalog-replay-6b4.md). Migrated the remaining 40 starting with Qwen3.5-0.8B-Base. All 46 retain the same architecture index, colours, diagrams and page checksums. The 6A claim holds remain in force.
- [x] 6B.5 — [Validation and safety gates](docs/validation-6b5.md). Verified each adapter with unchanged and altered inputs. Allow isolated subsets while enforcing exact full-release membership. Review any release switch separately.

#### Saved idea — Discord requests (deferred, no implementation scheduled)

Keep V2.1 discovery read-only. A request from an authorized user in the designated channel could bypass ranking only. Resolve a model name or Hub ID to an official checkpoint, ask for clarification on ambiguous matches, then check duplicates, exclusions and eligibility. Run evidence collection and architecture validation through GitHub Actions. Hold unsupported mechanisms for research. Return a YAML-backed preview and validation report for review.

| Command | Proposed behaviour |
|---|---|
| `/add Kimi K2.5` or `/add moonshotai/Kimi-K2.5` | Request a candidate by name or repository ID. |
| `/status` | Show progress and blockers. |
| `/queue` | List pending requests. |
| `/preview` | Show the rendered architecture and evidence. |
| `/approve` | Open a PR for the reviewed, validated revision. Never merge or deploy. |
| `/reject` | Close the candidate without changing the catalog. |
| `/discover` | Show V2.1 recommendations. |
| `/retry` | Retry failed research or validation. |

Possible transport is Discord interactions through a serverless endpoint to GitHub Actions. Keep any future personalized recommendation experiment separate from admission rules.

### 6C — Evidence collection

[Collector, commands and limitations](docs/collection-6c.md) · [249 pinned artifacts](docs/evidence-6c.json). All 46 checkpoints reproduced offline with a private evidence bundle. Missing implementation mappings remain held.

- [x] Deduplicate the [selection report](docs/model-selection-v2.md) by revision. Pin config, implementation, model card, index and header checksums. Keep gated data private.
- [x] Validate field-specific evidence, dimensions, active and stored totals, cache math and layer ordering. Fail closed on stale, missing or contradictory evidence. Prove offline replay from a clean checkout.

### 6D — Novel mechanisms, after 7A

- [ ] Require a source-backed operation graph, tensor shapes, state equations, minimal fixture and counterexample. For sparse attention separate index selection from attention computation.
- [ ] Benchmark optional structured research against the deterministic baseline. See [Gemini lab](#gemini-lab). Require independent review before enabling an adapter.

### 6E — Controlled Wave 5

- [ ] Run an isolated candidate build, compare all existing records and test rejection of an unsupported model. Review provenance, release exceptions and publication holds.
- [ ] Require explicit catalog approval before changing membership or release hashes. No automatic merge or deployment.

## Phase 7 — Independent evaluation and MCP

### 7A — Independent benchmark

- [x] Audit 18 historical labels by exact revision. Nine match, two moved and seven are outside the release.
- [x] Run [automated evaluation](results/benchmark-7a.json) and importer controls on 46 checkpoints. Zero unsupported probes accepted. Freeze the [20/10 review split](evals/review-7a.json).
- [x] Independent AI blind review of all 30: 100% agreement across the evaluated checkpoints ([report](results/benchmark-7a-ai.json), [sanitized review](evals/ai-review-7a2.json)). Not human validation and not generalization.
- [x] Record the Kimi-K3 `A_log` stored-versus-implementation conflict without changing the published total, and hold it. Document and test the version-2 counting rules; report the untested padding rule.
- [x] Enforce the vocabulary and embedding check in both 6B builders, `validate()` and the compile paths. No checkpoint gained a hold.
- [ ] **7A.4** Human review of all 30 checkpoints, with citation verdicts. Reserve a genuinely unseen cohort for future generalization testing.
- [ ] Publish per-family errors, field accuracy, citation precision, missed mechanisms, abstention and unsupported acceptance. Require zero unsupported admissions on the evaluation set.

### 7B — Read-only API and MCP

- [ ] Version lookup, comparison, memory and evidence responses. Test missing, held, inaccessible and stale records. Review access boundaries before exposure.

### 7C — Architecture evolution

- [ ] Compare pinned predecessor and successor specifications. Separate structural changes from training, quantization and packaging. Test identical architectures and confirmed transitions against independently reviewed examples.

## Gemini lab

**Question** — can structured extraction improve research without admitting unsupported facts? The recorded runs used local scripts against Google's hosted API. Billing tier was unverified. Each completed condition was sampled once. These are historical observations, not a provider ranking.

### GLM-4.7-Flash

Each pair is correct answers / answers also meeting the evidence rubric, out of 23 including valid abstentions. Simple and Strict shared a closed schema. Strict added evidence and abstention instructions. Missing supplied config only. Focused changed both role definitions and thinking settings. Low changed thinking effort. A dash means no recorded result. Timeouts and 503 responses are availability failures.

|Model|Simple|Strict|Missing|Focused|Low|
|---|---|---|---|---|---|
|3.5-flash-lite|21 / 18|22 / 19|23 / 23|22 / 22|—|
|3.1-flash-lite|21 / 18|21 / 19|21 / 21|22 / 20|—|
|2.5-flash-lite|17 / 16|18 / 16|22 / 19|20 / 18|—|
|3.8-flash|503|TimeoutError|503|—|TimeoutError|
|3.6-flash|21 / 21|23 / 23|503|—|503|
|3-flash-preview|22 / 20|TimeoutError|22 / 22|—|TimeoutError|
|4-hydrogen|TimeoutError|TimeoutError|503|—|TimeoutError|

The strict 3.6 Flash result passed this rubric. The offline gate rejected 13 single-field mutations. The 26-model research build regenerated YAML from trusted records with three reviewed registry changes. Direct YAML editing failed validation. Claude had broader instructions, so its findings serve as a qualitative comparison only.

### Held-out extraction

Correct / supported out of 20 per condition, from each local `results.txt`.

| Model | GLM-4.7 full | GLM config only | MiniMax M2 full | MiniMax config only |
|---|---|---|---|---|
| 3.1 Flash Lite | 18 / 16 | 18 / 18 | 18 / 18 | 19 / 19 |
| 3.5 Flash Lite | 19 / 19 | 20 / 20 | 20 / 20 | 19 / 19 |
| 3.6 Flash | 20 / 20 | 18 / 18 | 20 / 20 | 20 / 20 |

A correct full-packet result could still fail with evidence removed. Trace which scores select experts and which weights are gathered. Separate configured capacity from advertised context. Check normalization scope and expert width against executed operations. MiniMax M2 enabled MTP in config without separately identified checkpoint weights. Both new models lack reviewed adapters and independent binary tensor-shape checks. Neither reached approved YAML.

### File guide and offline replay

The original lab is a sibling directory at `../archwatch-glm-lab/` on the development machine. This repository records results and file locations. A fresh clone does not contain the local snapshots or API responses.

| Local files | Purpose |
|---|---|
| `REPORT.md`, `scores.json`, `sources/`, `sources.sha256` | Experiment design, field errors and pinned public excerpts |
| `claude/findings.md`, `claude/glm.yaml`, `claude/validation.json` | Claude pilot return and validation |
| `api.py`, `run.py`, `focused.py`, `low.py` | Hosted requests and prompt variants |
| `audit.py`, `challenge.py`, `precise.py` | Faulty citations, novel operations, opaque blocks and instructions embedded in comments |
| `output/`, `errors/`, `audit-*.json`, `challenge-*.json`, `precise-*.json` | Saved responses, failures and probes |
| `score.py`, `roles.py`, `review.py` | Offline scoring, role checks and citation review |
| `baseline.py`, `gate.py`, `candidate/`, `browser.py` | Baseline, mutation tests, isolated rebuild and Chrome check |
| `full47/{api47,test47,trace,check}.py` | GLM-4.7 requests, extraction, routing and verification |
| `minimax/{testm,challenge,trace,verify}.py` | MiniMax M2 extraction, challenges, routing and verification |
| `full47/results.txt`, `minimax/results.txt` and adjacent JSON files | Follow-up scores and per-model evidence |

From the repository root with the original lab environment and Chrome available, replay saved Flash results offline in a working copy. Scoring and regeneration may rewrite derived lab files.

```sh
cd ../archwatch-glm-lab
.venv/bin/python score.py
.venv/bin/python roles.py
.venv/bin/python review.py
.venv/bin/python gate.py
.venv/bin/python browser.py
```

**Resume only as a separate experiment.** Compare with deterministic extraction on unseen families. Require typed values, scope, source IDs and explicit unknown, conflict and novel states. Verify cited operations independently. Report unsupported acceptance and request failures separately. Keep keys, raw responses and provider calls out of the release workflow.

## Verification and handoff

Run from the repository root after preparing [pinned inputs](docs/reader-ci.md).

```sh
uv sync --locked --python 3.12
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen pytest -q tests reader/checks/test_graph.py
uv run --frozen python tools/release.py
uv run --frozen python tools/check_release.py
```

PR verification runs public checks. Only trusted main runs fetch gated evidence with HF_TOKEN and run the full suite. Record the tested SHA and distinguish local, PR, main and deployed state. A green PR alone does not establish gated coverage. Deployment is manual.

When a phase closes, update the top checkpoint and completed-work table with the commit, checks, unresolved issues and release state. Mark finished tasks and name the next concrete deliverable. Keep proposals separate from approvals.
