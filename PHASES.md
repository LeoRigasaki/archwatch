# ArchWatch phases and research record

**Phase 5A complete. Phase 5B (homepage) deferred.** Phase 5A merged at [27154af](https://github.com/LeoRigasaki/archwatch/commit/27154af). [Trusted verification passed](https://github.com/LeoRigasaki/archwatch/actions/runs/52286387859), including gated evidence. No deployment was made for that milestone. The reviewed catalog contains 52 models.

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

- [ ] Review the [selection experiment](docs/model-selection-v2.md) and latest discovery output. Deduplicate checkpoints and record why each candidate qualifies or stays held.
- [ ] Pin config, implementation, card, tensor index and headers. Reconcile layer order, tensor dimensions, parameter totals and cache equations independently.
- [ ] Separate existing mechanisms from new ones. For sparse attention, trace index selection and actual attention separately. Require input/output shapes, a minimal fixture and a counterexample for each new mechanism.
- [ ] Build a reusable adapter contract. Generate YAML deterministically from reviewed records. Reject unsupported operations, missing evidence and plausible but wrong citations.
- [ ] Qualify the candidate offline in Reader and Compare. Check publication holds separately and request catalog approval before changing membership or pins.

**Exit** — demonstrate one supported candidate and one rejected candidate with reproducible reasons. GLM, MiniMax and other research examples have no automatic admission.

## Phase 7 — Independent evaluation and MCP

- [ ] Freeze 30 diverse checkpoints. Have reviewers label the architecture and evidence independently of generated results. Resolve disagreements and version the labels.
- [ ] Report field accuracy, citation precision, missed mechanisms, abstention and unsupported acceptance by family. Keep held-out cases separate from prompt tuning.
- [ ] Prototype read-only MCP lookup, comparison and evidence retrieval over the approved catalog. Test missing IDs, held records and stale versions.

**Exit** — publish a reproducible evaluation with failure examples. Review access boundaries before exposing any interface.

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
