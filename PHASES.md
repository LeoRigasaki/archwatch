# ArchWatch phases and research record

**Current checkpoint — 49 reviewed models.** Release `66dd8f3` is on `main` and live with Qwen4-35B-A3B and Inkling 2 Mini alongside DeepSeek-V3.2. Only exact reviewed snapshots and revisions are approved. The general architecture holds remain. The offline build needs no Gemini requests.

**Model selection is the owner's.** The owner chooses which real models ArchWatch investigates and adds, guided by their Sebastian Raschka gallery CSV (`LLM Architecture Gallery models - Popularity.csv`, 146 rows, SHA-256 `bc784b40aaa1c2005b0513ccd8423388664da1276cf3746d2778046c272522f6`, supplied separately) and their publisher preferences. Agents never select real checkpoints on their own, whether for testing, research, previews or admission. Regression tests use synthetic fixtures (`tests/synthetic_models.py`) and existing approved models. A new real-world experiment needs a model the owner named explicitly. Check the exact checkpoint against the CSV before building, and leave ambiguous variants pending. A listed publisher alone gives no approval; if the CSV is unavailable, pause new model builds. Temporary experiments do not leave evidence behind: when an experiment ends, its fixtures, caches and previews are removed, and only a short record stays here. DeepSeek-V3.2 is row 24. V2.1 stays read-only. Preserve the 46-model baseline, 25 holds and approval rules. Human benchmarking remains out of scope.

**Release state.** 49 models passed local browser checks at 1440, 390 and 320 px across 88 routes. All 47 prior Reader and Compare records match. The full offline suite, lint and formatting passed. All 98 public files matched the local release after promotion to [ArchWatch](https://archwatch.vercel.app). Reader and Compare matched [the reviewed checksums](reader/integrated/checksums.sha256) again at merge. Previous production revision `d48acce` remains the rollback target.

**Housekeeping.** Phase 5D (`42449de`) and 6D.6 offline hardening (`4138055`) are on `main`. The audited 6E.0 branch through `6005b30` was fast-forwarded into `main`, including the shared quota ledger, the evidence-to-packet builder and the [evidence provenance trust root](#6e02--evidence-provenance-trust-root). The merge registers the reviewed DeepSeek-V3.2, Qwen4-35B-A3B and Inkling 2 Mini evidence ledgers. Phase [6E.1](#6e1--discord-intake-and-preview-only-handoff) was fast-forwarded into `main` through the audited `3e7cf75`. It adds authenticated Discord `/add` intake and a mocked preview-only handoff. Phase [6E.2](#6e2--durable-preview-jobs-and-asynchronous-dispatch) was fast-forwarded into `main` through the audited `f5e42f0`. It adds durable job state, asynchronous preview dispatch and run reconciliation. Phase [6E.3](#6e3--verified-preview-and-owner-approval) (`/add` through a verified isolated preview to explicit owner approval and an inactive PR proposal, offline) is on `feat/6e-verified-preview-approval` for review. The workflow stays an inactive template, and Git deployment, live follow-ups and automated research remain disabled.

**Objective** — make every architecture claim traceable to primary evidence, reproducible offline and comparable across releases. Require review before admitting a checkpoint.

| Priority | Milestone | Deliverable |
|---|---|---|
| 1 | 5D alongside 6A | Map build inputs, retired paths and active consumers before cleanup. |
| 2 | 6A · reviewed | All 46 have reproducible inventory counts. Keep unverified operations on hold. |
| 3–4 | 6B → 6C | Shared specification, candidate admission and pinned evidence collection. |
| 5 | 7A | Automated checks and independent AI comparison complete. |
| 6–7 | 6D → 6E | Novel mechanism review and controlled Wave 5 admission. |
| 8–9 | 7B → 7C | Read-only API and MCP, then architecture evolution. |
| 10 | 5E | Measure mobile performance after the 5B and 5C migration. |

Phase numbering is stable. Follow priority order above. A roadmap item does not authorize implementation or publication.

Phase 5A established the shared diagram foundation with 52 models at [27154af](https://github.com/LeoRigasaki/archwatch/commit/27154af). Phase 6A retains 46. Deployment is a separate decision.

[Completed work](#completed-work) · [5B–5E](#phase-5b--site-homepage) · [Model admission](#phase-6--model-admission-and-wave-5) · [Evaluation](#phase-7--independent-evaluation-and-mcp) · [Gemini files and results](#gemini-lab) · [Release checklist](#verification-and-handoff)

Use this file as the single roadmap. Before resuming, compare the checkpoint with `git status -sb`, recent commits and relevant local checks. Review GitHub Actions for architecture changes or release verification. Record side experiments under research with their question, results and reason to resume. Keep the active phase unchanged unless the project direction changes explicitly.

## Completed work

| Phase | Result | What remains separate |
|---|---|---|
| 4.5 and Waves 1–4 | Built and qualified the 52-model catalog with pinned evidence and [Reader CI](docs/reader-ci.md). | Discovery cannot admit a model. |
| 6D.6 hardening | Replayed frozen trials, tested provider failures and isolated generated proposals and per-packet vocabulary. | Offline qualification only. New mechanisms still need review. |
| 6E.0–6E.0.2 | Merged audited automation prerequisites and evidence verification through `6005b30`. | Discord workflow activation and automated research remain separate. |
| 6E.1 | Merged authenticated Discord intake, mocked preview dispatch, bounded local retries and redacted logging through `3e7cf75`. | Durable job state is now covered by 6E.2. |
| 6E.2 | Merged durable jobs, asynchronous dispatch, attempt-scoped results and guarded reconciliation through `f5e42f0`. | 6E.3 (verified preview and owner approval) is on `feat/6e-verified-preview-approval` for review. |
| 6D.6E release | Shipped `66dd8f3` after local qualification at `637eb8f`. Reader handles explicit residuals, repeated passes and gated reads and writes. Publisher favicon from thinkingmachines.ai. | Independent qualification of new checkpoints and automation remain separate. |
| 4.6 | `6589c7e` established Reader at the root and Compare V4.1 at `/compare.html`. | The older reference archive has separate publication holds. |
| 4.7 | Recovered branch evidence (`f3e32c8`), retired development Gemini calls (`f607073`) and added sparse-indexer recognition (`0e20152`). | Daily discovery is read-only. Keep visitor assistance independent. |
| 4.7.6 · parked | Claude Cloud returned GLM-4.7-Flash research. The private pilot merge displayed Claude as co-author. Local Gemini tests followed. | No provider selected for automatic research, commits or publication. |
| 5A | [#74](https://github.com/LeoRigasaki/archwatch/pull/74) replaced the frozen Compare export. [#75](https://github.com/LeoRigasaki/archwatch/pull/75) shared drawing sources, model facts and layer runs and retired 29 snippet patches. | The [foundation review](docs/shared-diagram-foundation.md) recorded 537 tests, 8,808 DOM comparisons and 12 matching settled screenshots. Keep the approved Architecture tab unchanged. |
| 5B–5C | Homepage, finder and sitemap deployed at `00414eb`. | Verified 85 routes, 15 legacy model redirects and all 46 models in Reader and Compare. |
| 6A | [#77](https://github.com/LeoRigasaki/archwatch/pull/77) established the [46-model matrix](docs/architecture-coverage-46.csv) and [review decisions](docs/catalog-integrity-6a.md). | The [52-model baseline](docs/architecture-audit.md) is historical. |
| 6B–6C | `7599ae8` consolidated [admission](docs/admission-6b1.md), vocabulary safeguards and [evidence collection](docs/collection-6c.md) for 46 checkpoints. | Keep the [counting rules](config/counting-conventions.yaml) and implementation holds in force. |
| 7A.1–7A.3 | `7599ae8` includes 344 automated matches and 240/240 AI field matches across 30 checkpoints. | No human validation claimed. [Kimi-K3 evidence](reader/evidence/conflicts.yaml) shows stored A_log width 128 versus 96 in code. Kimi-K3.1-Pro routing remains held. |

## Phase 5B — Site homepage

- [x] Move the approved design to `reader/web/`. The homepage features six Reader SVG snapshots. Refresh them when their source diagrams change.
- [x] Build the finder from Reader titles, logos, layer types, parameter counts and registered colours. Search from home, filter by publisher, architecture and size, then select two models across pages.
- [x] Keep the standalone Reader byte-identical. The integrated pins cover the internal Reader and Compare pages before packaging. The public homepage has its own browser checks.

## Phase 5C — Links and reference archive

| Public path | Purpose and compatibility |
|---|---|
| `/`, `/models?q=...` | Homepage and finder. Old root model and rank fragments are translated in the browser. |
| `/models/{publisher}/{model}` | Lowercase Reader path. The 15 legacy model HTML pages now forward to the matching model. |
| `/compare?a=…&b=…` | Ordered IDs, tab, custom facts and differences. Old Compare fragments and single-model mechanism links still work. |
| `/rankings`, `/concepts`, `/concepts/{slug}` | Reader rankings and 32 concept guides with their figures. |
| `/about`, `/sitemap`, `/sitemap.xml`, `/feed.xml` | Method, navigation, 85 canonical URLs and existing RSS feed. Dynamic comparisons and review records stay out of the sitemap. |

- [x] Keep the reference exporter for compatibility tests in `build/reference` only. The public build reuses its lesson and feed sources. Retire the old review page and model archive from public output.
- [x] Run `tools/check_routes.py` and `tools/check_release.py` in Chrome. Test mobile navigation, pair reloads, legacy links and all released diagrams.
- [x] Verified public bookmarks, legacy model redirects, comparison state and sitemap after deployment.

## Phase 5D — Maintenance

- [x] Trace each remaining watcher, notification helper, workflow and secret name to its consumers. Check manual use before retiring anything.
- [x] Reconcile setup, catalog counts and release instructions with a clean checkout. Preserve source provenance and reproducibility guides.
- [x] Remove confirmed obsolete dependencies with their references and tests. Review external secret changes separately.

**Exit** — a clean checkout can reproduce the reviewed site using the documented steps. Each retained integration has a purpose and owner. **Met** on `chore/5d-maintenance` from `main` at `8591caa`.

**Clean-checkout reproduction.** A fresh `git worktree` of `8591caa`, with no ignored build, cache or evidence files, followed the README steps: `uv sync --locked --python 3.12` then `tools/release.py` built 49 models with no credentials. The Reader and Compare hashes matched [the reviewed checksums](reader/integrated/checksums.sha256) and membership matched `reader/release.json`. All 98 files in `site/` were byte-identical to the live [ArchWatch](https://archwatch.vercel.app) deployment. `tools/check_release.py` passed at 1440, 390 and 320 px and `tools/check_routes.py` passed 88 routes. The local static server's `BrokenPipeError` trace is a closed browser connection, not a failed route.

**Retained integrations and owners.**

| Integration | Purpose | Consumers | Secret |
|---|---|---|---|
| `.github/workflows/reader.yml` | PR and main verification: lint, tests, release hashes, browser checks | Every PR and main push | `HF_TOKEN` (read-only, fetch step on trusted main pushes only) |
| `.github/workflows/discovery.yml` | Daily read-only Hub discovery report (04:37 UTC), replay check | `tools/discovery.py`, `archwatch.watcher`, `archwatch.selection` | none |
| `.github/workflows/reference-audit.yml` | Manual deterministic audit against a named reference sheet | `tools/reference_audit.py` | `HF_TOKEN` |
| `watch.py`, `archwatch.notifications`, `tools/notify_discord.py` | Manual watcher run and optional Discord summary ([docs](docs/DISCORD_NOTIFICATIONS.md)); planned input for 6E | Manual use only; no workflow | `DISCORD_WEBHOOK_URL` read from a local `.env` |
| `run.py`, `reference_pages.py`, `data/`, `diagrams/` | Legacy record pipeline and reference archive, written only to `build/reference` | Tests and manual use | none |
| Vercel (`vercel.json`) | Manual deployment of a verified commit; Git deployments disabled | Owner | Vercel project access |

**Removed in 5D.** `tools/visit_flow.py`, `tools/visit_preview.py`, `tools/visit_preview.js`, `tools/visit_review.py`, `tools/visit_score.py` and `tests/test_visit_preview.py`: the 6D.6E.9 visit explorer, superseded by the generated Reader path (`tools/arch_preview.py`, `reader/diagram/stack.js`) and reachable only from itself. `inkling_review.py` stays because `tools/arch_eval.py` uses it. `requirements.txt`: no build, CI or deployment path read it, it omitted ruff, playwright and jsonschema, and `uv.lock` is authoritative. The historical prototype snapshot that cites it is unchanged.

**Kept after review.** Every `src/archwatch` module and all five declared dependencies have consumers. `tools/summarize_prototype.py` has no caller but produces the tracked `docs/progress-snapshot.json` and `results/README.md`, so it stays as their provenance. Low-traffic tools (`count_rule_compare`, `check_benchmark_controls`, `check_catalog_change`, `qualification_reextract`, `selection_main_runner`, `check_arch_preview`) are documented reproduction or audit commands. `docs/history/` and the imported-prototype documents are dated records and were not rewritten.

**Remaining issues.** No workflow passes `DISCORD_WEBHOOK_URL`; whether the GitHub secret of that name still exists and should be deleted is an external change for the owner. 6D.6 removed the obsolete renderer argument and added failure tests.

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

- [x] Retain V2.1 for optional discovery. Owner requests determine the onboarding queue.
- [x] 6B.1 — [Audit all 46 routes](docs/admission-6b1.md), identify duplication and draft the [candidate schema](docs/candidate-v1.schema.yaml). Both reviewed page hashes matched. See the [per-model table](docs/admission-routes-46.csv).
- [x] 6B.2 — [Llama pilot](docs/llama-import-6b2.md). Import one existing checkpoint in isolation, reject invalid dimensions and duplicate replacements, and compare YAML, candidate HTML and both approved pages byte for byte.
- [x] 6B.3 — [Reusable adapter pilots](docs/adapters-6b3.md). Cover all four routes, including DeepSeek-V2-Lite inheritance, Qwen3 MoE, Gemma 4 local/global attention, Qwen3-Next and custom Kimi-K3 replay. Keep both behavioural holds.
- [x] 6B.4 — [Full catalog replay](docs/catalog-replay-6b4.md). Migrated the remaining 40 starting with Qwen3.5-0.8B-Base. All 46 retain the same architecture index, colours, diagrams and page checksums. The 6A claim holds remain in force.
- [x] 6B.5 — [Validation and safety gates](docs/validation-6b5.md). Verified each adapter with unchanged and altered inputs. Allow isolated subsets while enforcing exact full-release membership. Review any release switch separately.

#### Discord commands planned for 6E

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

### 6D — From an owner request to a tested model

The previous audit was exploratory. Start fresh against the current build. Neither of the local 6D.1 CSVs nor the old audit scripts are inputs. Use DeepSeek-V3.2 as the running acceptance case. Keep new candidates outside production and never execute downloaded publisher code.

#### 6D.1 — Claude · Reproduce the onboarding gap · closed after two review rounds

- [x] Accept a model name or Hub ID locally. Resolve the official publisher and pin the revision. Ask for clarification on ambiguity. Deduplicate by ID and revision and respect exclusions.
- [x] Trace the actual analysis, admission and rendering paths. Reproduce the DeepSeek-V3.2 adapter refusal and distinguish unchecked claims from failed checks. Use an existing supported model as a control.
- [x] Add reproducible regression tests and record exact blockers here. No new publisher research or candidate list.

[tools/onboard.py](tools/onboard.py) has three commands. `resolve` turns a name or Hub ID into one official checkpoint at a pinned revision, or asks for a choice. It searches each official namespace separately (the `hf models ls --author` approach), reuses the selection policy (official namespaces, packaging suffixes, derivative and scope rules) and the exclusions, compares repository IDs case-insensitively, and never substitutes a revision. Catalog revisions come from the release inputs that `wave4.py` builds from. `pin` writes candidate evidence in the 6C fixture format to `tests/fixtures/candidates/`, outside production pins, and only for checkpoints the resolver accepts. `trace` runs the unmodified production analysis, publication, admission, specification and candidate-v1 importer code on that evidence, with every network connection refused for the whole trace, and reports each stage as passed, failed check, unchecked claim, unsupported, blocked or not reached. See the review fixes below for the test count.

Reproduce: `.venv/bin/python tools/onboard.py resolve "DeepSeek V3.2"` (online) and `.venv/bin/python tools/onboard.py trace deepseek-ai/DeepSeek-V3.2@a7e62ac04ecb2c0a54d736dc46601c5606cf10a6 --probe-family deepseek_v3` (offline).

**Findings, DeepSeek-V3.2 at `a7e62ac`** ([pinned evidence](tests/fixtures/candidates/deepseek-ai__DeepSeek-V3.2@a7e62ac04ecb2c0a54d736dc46601c5606cf10a6)):

- Analysis passes with an empty review queue, but only 10 of 43 published fields are verified by two sources. 33 are unchecked single-source claims: the indexer heads, head width and top-k, the layer schedule and counts, and every MLA width among them. The indexer key width and the per-layer pattern are verified against tensors.
- No code is scanned. DeepSeek ships its implementation as `inference/model.py`; the scanner reads only root `modeling_*.py` and `configuration_*.py`.
- Exact blockers: (1) memory, `Cache calculation contains an unsupported layer type` for `indexed_mla`; (2) admission, `Needs a reviewed model-family adapter` for `deepseek_v32`; (3) candidate-v1, `replay_adapters.import_candidate` has no route because the importer replays only the 46 released models. These are three separate limitations: an indexer primitive alone does not lift the replay-only importer. With the type relabelled in memory as `deepseek_v3` (diagnostic only), the MLA adapter next refuses the four `dsa_index_*` fields. Diagram composition and implementation evidence are not reached.
- Counts reproduce from headers: 671,877,944,064 main, 13,477,385,728 MTP. The only difference from DeepSeek-V3 is 61 × 13,959,424 indexer parameters, plus one more in the MTP layer.
- Control: DeepSeek-V3 at `e815299` passes every stage, and its trace compiles to the same Reader specification as the reviewed production record.
- Resolver: the shared derivative rule classifies a publisher's own fine-tune of its own base as a derivative (DeepSeek-V3.2 from V3.2-Exp-Base, as already catalogued gemma-4-12B-it from gemma-4-12B), so discovery would skip V3.2 even if it were listed; the latest discovery report does not list it at all. Owner requests now treat first-party fine-tunes and merges as releases; discovery is unchanged.

**Review fixes (Codex).** Exclusions, catalog matches and duplicates compared exact strings, so `microsoft/aion-1.0-instruct-2.3b` passed; identity is now case-insensitive in the resolver, `release_policy.refuse_excluded` and discovery's exclusion check. An analysis exception crashed the trace; it is now a blocked stage with the exact error. Contradictory derivative metadata (a fine-tune also tagged quantized) is now held as `conflicting` instead of accepted. The network guard covers every trace stage, the candidate-v1 stage calls the real importer, `pin` goes through the resolver, and catalog revisions no longer come from the coverage matrix. A folder outside the repository also blocked the evidence stage; fixed. Second round: the candidate-v1 stage now receives the requested revision and refuses any manifest or compiled specification whose identity or revision differs, so stale evidence can no longer borrow the approved replay. One routing table, `replay_adapters.importer`, covers the 45 replay routes and the Llama 3 pilot and is shared with `check_candidate_import.py`; all 46 released models import and compile at their exact revision. Released hybrids are traced through their pinned-input route. The DeepSeek-V3.2 tests no longer depend on the control's fetched sources. [tests/test_onboarding_6d1.py](tests/test_onboarding_6d1.py) now holds 49 tests.

**Limitations.** Name search depends on the Hub search API and the selection policy's namespace list. The trace covers checkpoints with a root `config.json` and safetensors; Mistral-native `params.json` checkpoints are not exercised yet. The trace is a diagnosis: it changes no production output, and the 46-model release, colours, holds and checksums are unchanged.

**Next step.** 6D.2, recorded below.

#### 6D.2 — Claude · Shared mechanism registry · complete, awaiting review

- [x] Map aliases, evidence requirements, supported operations, memory rules and diagram capabilities in one registry. Preserve explicit holds through aliases. Distinguish harmless defaults from unknown structural fields.
- [x] Exercise YaRN, vision towers, dimensions, self-matches and Qwen4 aliases. Replay all 46 with unchanged outputs, colours and holds.

**Registry.** [config/mechanisms.yaml](config/mechanisms.yaml), loaded and validated by [src/archwatch/mechanisms.py](src/archwatch/mechanisms.py), records 15 layer kinds. Each kind has a role (mixer or block), aliases, the verifier's weight kind, the discovery concept, the config fields that evidence it, a memory rule, a diagram capability, a candidate-v1 mechanism and its drawing operations. It also holds model-type aliases (`qwen4_moe` to `qwen4_exp`), feature tokens, YaRN and vision evidence, serialized generation defaults, and 17 operations, each marked supported or unsupported with a reason. The loader refuses unknown fields, missing fields, duplicate or chained aliases, unregistered operations and non-boolean support flags. Exploratory CSVs and audit documents are not read.

**Wired consumers.** Discovery's mixer, block and token vocabularies, the verifier's weight kinds, publication holds and the extractor's model type now come from the registry. The derived vocabularies equal the previous constants, which a test checks. Admission allowlists, the memory calculator and diagram code are unchanged; tests compare the registry with them instead (memory rule against `calc.cache_model`, diagram capability against the graph library and hybrid blocks, candidate-v1 against `candidate_import.MECHANISMS` and `replay_adapters.mixer`).

**Discovery defects fixed.** RoPE scaling read only `rope_type`, so YaRN under the legacy `type` key or nested in `rope_parameters` became default; both forms are now read. Vision towers are detected from their size fields as well as `vision_config`. `nearest()` ranks by the mean of mechanism overlap and dimension agreement, so Kimi-K2.5 now matches Kimi-K2 instead of Mistral-Large-3. A model no longer matches itself; `assess` passes its own ID as an exclusion, compared case-insensitively. Qwen4 hold and layer rules apply through the model-type alias. Serialized defaults such as `do_sample` or `num_beams` no longer change config identity and are reported apart from unknown structural keys.

**Trace.** `onboard.py trace` has a new registry stage between analysis and publication. It names unregistered layer kinds and missing operations, keeps the verified and unchecked facts, and sorts unconsumed config keys into structural keys, serialized defaults and others.

**Findings.** DeepSeek-V3.2 at `a7e62ac`: evidence and analysis pass; the registry stage reports `indexed_mla` registered but missing `lightning_indexer`, `topk_select` and `sparse_attend`; 10 verified and 33 unchecked facts are retained; `ep_size` and `moe_layer_freq` are unconsumed structural keys. Memory, admission and candidate-v1 still refuse, because no implementation for these operations exists yet (6D.4 and 6D.5). Replaying the stored discovery snapshot twice gives identical reports; compared with the 6D.1 report, 13 YaRN and 7 vision tokens appear, 22 nearest matches change (two former self-matches among them), four priorities change, and the research queue swaps Kimi-K2.5 (now near Kimi-K2) for NemoChonk-Nano. Discovery is read-only and is not a release input.

**Review fixes (Codex).** Config identity dropped serialized default keys at any depth and with any value, so `router.top_k` 2 versus 8, or cross-attention switched on with width 2048, looked identical. Each default now has its serialized value and a kind (generation, training, architecture) in the registry, read from a pinned config. A key is dropped only directly inside a config object (the root or a nested `*_config`) and only at exactly that value; `False` is not `0`. Tests cover identity and the downstream decisions: an unchanged-architecture flag, an evolution reason, and de-duplication. The registry loader now rejects duplicate keys at every depth, missing and unexpected fields at every level, malformed types, self- and chained aliases, unregistered references, unsupported operations without a reason, operations used by no kind, and kinds whose operations are all supported but lack a capability. The `qwen4_moe_text` alias pointed at `qwen4_exp_text`, which had no hold. A validated `text_variants` list now gives a text-only config its family's hold. No released model type is affected; `qwen3_5_moe_text` and `gemma3_text` stay unheld. The registry stage now reports implementation capability and model evidence separately, and has no bare pass. Its status is `unsupported`, `conflicting`, `evidence_incomplete`, `unchecked` or `verified`; MLA with no config facts is `evidence_incomplete` with the missing facts named. The DeepSeek-V3 control is `unchecked`, because its MLA widths come from config.json alone. That is not a blocker, and every production stage still passes. The seven exploratory 6D.1 files were moved to a local backup outside the repository; nothing referenced them.

**Verification.** [tests/test_mechanisms_6d2.py](tests/test_mechanisms_6d2.py) holds 100 tests and [tests/test_onboarding_6d1.py](tests/test_onboarding_6d1.py) 49. Release pages match the pinned checksums. Controls are identical (46 models, 25 held), and the 7A and AI benchmark reports are unchanged. Ruff is clean.

**Limitations.** Registry stage "unsupported" on released kinds such as `short_conv` means no composer exists for a new checkpoint; released models still use their reviewed routes. Candidate-v1 records `gated_dsa_mla` as plain MLA, so its indexer is not specified there. The delta-rule operations exist only inside the reviewed hybrid route. Admission allowlists remain separate until 6D.4.

**Next step.** 6D.3: collect DeepSeek-V3.2's implementation file `inference/model.py`, the report links in its README and per-claim provenance, so the 33 unchecked facts can be checked.

#### 6D.3 — Claude · Evidence collection · complete, awaiting review

- [x] Extend 6C to follow official README report links and identify implementation files including inference/model.py. Collect pinned config, card, code, paper locations and tensor headers with hashes. Record provenance for every claim.
- [x] Test missing, gated, conflicting and stale evidence. Reproduce offline without downloading weights. An empty review queue alone cannot establish verified behaviour.

`tools/onboard.py collect <org/name@sha>` runs [tools/claim_sources.py](tools/claim_sources.py) online with bounded reads. It pins the checkpoint's config, card, implementation files at any depth (`inference/model.py`, `inference/kernel.py`), small JSON configs, and in-repository reports. From the README it follows report links (arXiv, PDFs) and official GitHub repositories; links into the same Hub repository are re-pinned from `main` to the requested revision. It also pins the Transformers implementation of the model type. GitHub branches resolve to a commit. Every source records its URL, revision, sha256 and licence. A source that cannot be pinned is recorded as gated, missing, too large, rate limited or unavailable. Links to GitHub organisations that are not official namespaces are listed as not followed. Storage follows 6C: permissive configs and cards are stored. Code and PDFs are listed by checksum and cached outside the repository. Code is read only with `ast`: never imported, compiled or run. The scan result (classes, configuration fields, kernels, config reads, line numbers) is stored, so the ledger reproduces offline. Approved `tests/fixtures/real` folders are never modified; a released checkpoint is collected into a candidate copy.

`tools/onboard.py evidence <org/name@sha> [--claims]` and a new `claims` trace stage build the per-claim ledger offline, from [src/archwatch/claims.py](src/archwatch/claims.py). Each claim lists its sources by group: config.json, an implementation config, tensor headers, card, or a production derivation. Each source carries file, key, line and checksum, and the code lines that read the key. The status is `verified` (a tensor measurement agrees with another group), `corroborated` (two statements agree; nothing measures it), `single_source`, `conflicting`, `missing` or `unavailable`. Tensor measurements come from 18 registry rules keyed by mechanism and tensor naming convention; none holds a model's values. A rule either reads a dimension, or relates one to an expression of facts and either solves for the one unmeasured fact or checks consistency. An implementation config counts for a checkpoint only if it agrees with every tensor measurement it overlaps. DeepSeek-V3's own repository ships 16B, 236B, 671B and V3.1 configs; the 16B and 236B ones are set aside with the exact disagreement.

**Findings, DeepSeek-V3.2 at `a7e62ac`.** 20 sources pinned, none unavailable:
- the Hub repository with `inference/model.py`, `kernel.py` and `config_671B_v3.2.json`;
- the linked `deepseek-ai/DeepSeek-V3.2-Exp` at `87e509a` with the same inference code and the technical report PDF;
- `assets/paper.pdf`;
- Transformers `deepseek_v32` at `312d00a`.

The ledger has 46 claims: 16 verified, 9 corroborated, 21 single source and none conflicting. Indexer heads (64), indexer head width (128), KV latent rank (512), query latent rank (1536) and RoPE width (64) are measured from tensors in all 61 layers. Top-k (2048) is stated in config.json line 15 and in both inference configs, read by `ModelArgs.index_topk` (`inference/model.py` line 90) and by Transformers; no tensor can measure it. All seven tensor relations hold, including indexer query width = 64 × 128 and indexer query input = the query latent rank. `inference/kernel.py` defines `fp8_index_kernel`, the indexer scoring kernel 6D.5 must account for. Reuse:
- DeepSeek-V3: 13 verified, no conflicts, other-size configs set aside.
- Qwen3-0.6B-Base, a GQA model from another publisher: 9 verified and no conflicts; head width is measured from the query norm. Its `QwenLM` GitHub link is listed as not followed.

**Verification.** [tests/test_evidence_6d3.py](tests/test_evidence_6d3.py) holds 55 tests. They cover:
- link classification and re-pinning;
- a hostile file that is parsed and never run;
- collection against a fake network: gated, missing and too-large sources, commit pinning, and no code stored;
- refusal to collect twice without `--replace`;
- stale, tampered and cache-tampered evidence;
- conflicting statements, and configs for other models;
- every claim status;
- tensor rules by layer kind, disagreeing layers and broken relations;
- malformed tensor rules;
- the DeepSeek-V3.2 acceptance values and its offline reproduction with an empty cache;
- the storage policy;
- reuse on DeepSeek-V3 and Qwen3.

**Review fixes (Codex).**
1. **Tensor consistency.** Every tensor rule now reports an explicit outcome: `holds`, `measured`, `solved`, `fails`, `layers_differ`, `incomplete`, `missing` or `unchecked`. The indexer rules are `required`, so a missing indexer tensor contradicts the layer kind. Each failure adds a conflict to every fact the rule involves (and to `layer_types` for a required tensor) and makes the claims stage `conflicting`, which blocks the trace. Measurements from other rules are kept and still reported. Mutation tests reproduce Codex's cases on the real DeepSeek-V3.2 inventory: one layer with an 8,191-row `wq_b`, every layer at 8,191, `wk` missing in one layer, `wk` missing everywhere, and `wq_b` missing in two layers. The ledger also checks the fixture manifest, so a hand-edited `tensors.json.gz` is refused instead of read.
2. **Transactional refresh.** `collect` now copies the pinned base evidence into a staging folder, collects there and validates everything: manifest, index, stored and cached checksums, scans, and that config.json is a JSON object. Only then does it swap folders; a failed swap restores the original. Network errors and rate limits abort the whole collection rather than being recorded. GitHub's 403 rate-limit reply was wrongly recorded as `gated`; it is now treated as transient. Tests cover a network failure, a rate limit, an interruption, an unexpected error, invalid content, a checksum failure, a failed swap and tampered base evidence. In each case the previous collection is byte-identical afterwards and no staging folder remains. An offline `rescan` re-parses cached code after verifying every checksum and swaps the index in the same way.
3. **Exact citations.** A position-tracking JSON reader resolves the full dotted path the extractor cites, including nested objects and array indices. `text_config.hidden_size` and `vision_config.hidden_size` now get different lines, and the root `hidden_size` is no longer confused with the first nested one. A path that does not exist, or a text that is not valid JSON, gets no line.

[tests/test_evidence_6d3.py](tests/test_evidence_6d3.py) now holds 90 tests.

**Limitations.** Reports are located and pinned but not read: no claim is taken from paper text, which is left to 6D.6. GitHub organisations are followed only when they match an official Hub namespace, so `QwenLM` is listed, not followed. Collection pins whatever Transformers `main` is at the time; the commit is recorded, and the offline ledger is deterministic. Code is scanned for structure and config reads, not for semantics: a measured width says nothing about how the indexer scores. Ledger statuses do not change production verifier statuses or any release output.

**Next step.** 6D.4: compose a versioned specification for a known architecture from verified operations, reusing the importer, diagrams and cache rules. Return the precise missing operation, with the retained ledger, for anything unknown.

#### 6D.4 — Claude · Compose known architectures · complete, hardened after Codex review

- [x] Generate a versioned specification and deterministic YAML from verified operations. Reuse the existing importer, diagrams and cache accounting. Produce an isolated Reader and Compare preview with a stable unused colour.
- [x] Prove a known architecture works beyond the replay list. For unknown components return a precise missing operation and retain verified facts. Test duplicate IDs, unsafe fields and changes to existing model outputs.

[tools/compose.py](tools/compose.py) admits a previously unseen checkpoint by structure. `tools/onboard.py compose <id@sha>` and the `composition` trace stage run it offline. The gates run in order and stop at the first refusal, keeping the verified and corroborated facts:
1. **Identity:** not excluded, and not already in the catalog.
2. **Holds:** no publication hold applies.
3. **Registry:** every operation is supported.
4. **Evidence:** collected and free of conflicts.
5. **Composition:** exactly one registry composition matches the exact tensor layout, the published values and the configuration policy.
6. **Evidence strength:** every fact the composition uses is verified or corroborated.
7. **Implementation:** the pinned Transformers source is validated along its execution path.
8. **Properties:** every structural property the composition draws or counts is established by the evidence it requires.
9. **Compiler:** the reviewed family compiler runs every check it always runs.

The result is a version-2 specification as deterministic YAML, plus a candidate-v1 manifest that the existing importer accepts only when it equals the one re-derived from pinned evidence. Two compositions exist: dense GQA with and without per-head QK-norm.

**Review fixes (Codex).**
1. **Preview output safety.** [tools/preview_dirs.py](tools/preview_dirs.py) owns every preview directory.
   - A preview is a validated name under `build/previews/`, never an arbitrary path.
   - An existing preview is replaced only if it is a real directory, not a symlink, holding the tool's marker for that name.
   - Builds are staged and swapped in only after they succeed; a failed, interrupted or refused build leaves the previous preview intact and removes its own staging directory.
   - Repository files, production output, unrelated directories, parent directories and symlinks can never be deleted.
2. **Evidence coverage.** Each composition lists the structural properties it needs. `property_gate` establishes each one from the evidence groups its rule requires, or refuses with the missing group or the contradiction:
   - dimensions: verified or corroborated in the ledger;
   - activation: config and implementation;
   - normalization type, placement and residual structure: tensors and implementation;
   - RoPE: config and implementation, no scaling;
   - attention layout: tensors, ledger and implementation;
   - cache representation: the implementation's cache write plus a stated byte derivation;
   - embedding tying: tensors and implementation;
   - biases: tensors plus an explicit `false` in the config or a literal `bias=False` in the implementation;
   - QK-norm, where present.

   Serialized generation defaults are accepted only at their default values, through the 6D.2 rule.
3. **Implementation validation.** The AST scan now records each class's `__init__` builds (with literal keywords) and each method's calls in evaluation order. `implementation_gate` resolves the execution path through what each class builds: causal LM, then model, then decoder layer, then attention and MLP. Every class must build exactly its role's modules and call them in its role's order; unexpected modules are refused. Line anchors come only from those forward calls: a matching call in a helper method, an unused function or another class is never cited. Every implementation claim is labelled "static parse of the forward path; not executed".

**Experiment record.** Six owner-unapproved real checkpoints served as temporary controls; they never entered the catalog:
- composed: Qwen3-8B-Base (QK-norm), Mistral-7B-Instruct-v0.3 (a model type without an adapter) and Falcon3-7B-Base;
- refused: Qwen2.5-7B (attention biases), OLMo-2-1124-7B (conflicting evidence: full-width QK norms and a different norm placement) and Granite-3.3-8B (tied embeddings and multiplier settings).

After the review fixes, all six gave the same verdicts with full property and implementation validation. A 49-model preview of the first three was inspected in Chrome: Reader, layer expansion, attention internals, the Overview text and Compare all rendered with the existing design language and no console errors, and cache and parameter figures were recomputed independently. Limitations of that check: Chrome could not be narrowed below 1,195 px, and the preview held only the Reader and Compare pages, not the finder. Following the owner's selection policy, all six were then removed: their candidate folders, cache entries, hub-cache entries, the 49-model preview and the scratch scripts, 19.6 MB in total. Three older discovery cache entries with similar names predate the experiment and were kept. No code or test refers to the six; this paragraph is the only record.

**Synthetic coverage.** [tests/synthetic_models.py](tests/synthetic_models.py) builds small pinned checkpoints under the reserved `synthetic-lab` namespace and collects their evidence with the real collector through a fake network. That network serves a synthetic Transformers-shaped modeling file, which is only parsed. [tests/test_compose_6d4.py](tests/test_compose_6d4.py) (68 tests) runs the real trace, ledger, gates, compiler, importer and preview:
- **Positive:** an unseen ID and model type, harmless defaults, dense GQA, QK-norm, the importer round trip.
- **Structure and configuration negatives:** attention biases, norm dimensions and placement, tied embeddings, scaling settings, sliding window, unknown keys, YaRN, `mlp_bias`, wrong FFN widths.
- **Tensor-evidence negatives:** a missing tensor, contradictory heads, a missing layer, an inconsistent schedule.
- **Implementation negatives:** no cache write, the cache written before RoPE, the output projection before the cache write, a projection only in a helper, post-norm, no residual, extra modules, decoy call sites, two causal-LM classes.
- **Gates and manifests:** missing and contradicted properties, weak evidence, unsupported operations, ambiguous templates, ten edited manifests, unsafe YAML, a tampered checksum.

[tests/test_preview_dirs.py](tests/test_preview_dirs.py) (28 tests) covers the preview safety rules. Approved DeepSeek-V3 and Qwen3-0.6B-Base remain the integration checks (duplicate ID); DeepSeek-V3.2 stays held.

**Verification.** The full suite, ruff, the complete `check_candidate_import` comparison (29 generated entries and 17 base replays, all 46 identical), release checksums, controls (46 models, 25 held), the 7A and AI reports, and `check_release.py` and `check_routes.py` in Chrome (all models at 1440, 390 and 320 px; 85 routes) all pass.

**Limitations.** Only dense GQA composes. Implementation evidence is static. Line anchors are found by parsing, not reviewed. Collection uses GitHub's unauthenticated quota of 60 requests an hour; a rate limit aborts a collection and keeps the previous one.

#### 6D.5 — Claude · Lightning Indexer and independent validation · approved

- [x] Implement indexed MLA for DeepSeek-V3.2. Draw query and key projections, normalization, scoring, causal selection up to 2,048 tokens and the path back into attention. Account for key and scale caches, prefill, decode and residuals.
- [x] Independently check all 61 layers, separate MTP, and reconcile 13,959,424 indexer parameters per layer. Test missing scales, wrong edges, short contexts and shared versus independent indexers. Do not assume other families have identical semantics.
- [x] Hand Codex the schema, pinned fixture references, reproduction commands, isolated preview and failing examples. Verify Reader, Compare, colours, release pins and holds before promotion.

**Architecture findings** (sources: the pinned `inference/model.py` and `kernel.py`, Transformers `deepseek_v32` at `312d00a`, the technical report `assets/paper.pdf`, config and tensor headers):
- **Checkpoint facts:**
  - 64 indexer heads of 128; top-k 2,048.
  - Indexer `wq_b` [8192, 1536] reads the shared, normalized MLA query latent; there is no separate query latent.
  - `wk` [128, 7168] gives one key per token.
  - `k_norm` is a LayerNorm with weight and bias.
  - `weights_proj` [64, 7168] is 16-bit; `wq_b` and `wk` are FP8 with block scales.
  - Every one of the 61 layers, and the MTP layer, has its own indexer.
- **Reference behaviour:**
  - The indexer rotates the first 64 values of queries and keys, with the same frequencies as MLA but in half-split order.
  - Score = Σ over heads of weight × ReLU(q·k), × 1/√128 (report Eq. 1, `kernel.py` `fp8_index`).
  - Weights are scaled by 1/√64. Future positions are masked, and top-k keeps min(2,048, visible positions).
  - The reference rotates with a Hadamard transform and scores in FP8; the rotation is orthogonal, so dot products are unchanged. Transformers skips both and computes in bf16.
  - Reference attention computes every score and masks the unselected ones to −∞, in both the prefill (MHA form) and decode (MQA form) paths; a sparse kernel gives the same result.
  - The reference caches the indexer key as FP8 E4M3 plus one FP32 scale per 128 values; Transformers caches it at 16 bits.
- **Unresolved:**
  - No pinned source builds the MTP layer (`Transformer.forward` L890–906, Transformers, and the report). Its 13,477,385,728 parameters are counted and its wiring is not drawn, under a cited implementation fact.
  - The reference comments that deployment uses an FP8 latent cache, but the pinned code stores 16 bits; only the code is counted.

**Implementation.**
- **Registry:** `lightning_indexer`, `topk_select` and `sparse_attend` are supported, and `indexed_mla` has a memory rule and graph diagram. GLM's `gated_dsa_mla` stays unsupported through a new `output_gate` operation; shared-index and compressed variants stay unsupported.
- **Memory** ([src/archwatch/calc.py](src/archwatch/calc.py)): a separate `indexed_mla` rule. Never plain MLA, and the scale block is an input fact rather than a constant.
- **Graph** ([reader/catalog/mechanisms.yaml](reader/catalog/mechanisms.yaml)): a `lightning_indexer` feature of `mla` with two lanes and nine nodes, and two cache representations, one of them mixed precision via a new `bytes_per_layer`.
- **Validator** ([reader/semantics.py](reader/semantics.py)): operations `layernorm`, `index_score` and `token_topk`, a `causal_topk` mask, and `indexer()` checks of the whole path against the config. The DSA cache representations are recomputed independently.
- **Admission** ([reader/admission.py](reader/admission.py)): family `deepseek_v32` = DeepSeek-V3 rules plus `indexer`, with indexer fields, checks, layout, FP8 scale counts, cache bytes, profile and tags.
- **Evidence:** reviewed entries in `reader/evidence/implementations.yaml` (DeepSeek-V3.2's shipped code, line-anchored, with the facts `moe_scoring`, `group_score`, `dsa_index_key_scale_block` = 128 and `mtp_wiring`), `runtimes.yaml` (Transformers' 16-bit cache) and `checkpoints/deepseek-ai__DeepSeek-V3.2.yaml`.
- **Reader:**
  - A version-2 spec may add a new layer kind (`kinds`), and the label comes from the library.
  - Renderer code for mechanisms no approved model uses is selected only in builds containing such a model (`/*@candidate*/`): the `name()` fallback and four worked examples (LayerNorm, index key cache, index scores, top-k).
  - Approved builds stay byte-identical; release checksums were verified after every change.

**Reconciliation** (recomputed in tests from tensor headers, never hard-coded):

| Quantity | Value |
|---|---|
| Main model | 671,877,944,064 |
| MTP | 13,477,385,728 |
| Stored total | 685,355,329,792 |
| Active | 37,477,143,296 |
| Indexer per layer | 13,959,424 (also in the MTP layer) |
| Indexer, 61 main layers | 851,524,864 |
| Cache per token, reference (16-bit latent and RoPE key, FP8 index key, FP32 scales) | 78,324 bytes |
| Cache per token, 16-bit indexer key (Transformers) | 85,888 bytes |
| Plain MLA latent, for comparison only | 70,272 bytes |

Index scores (one FP32 per visible position per query) and top-k indices are temporary per-layer workspace, never persistent cache.

**Pre-release review.** The isolated preview was checked before promotion. Rebuild the release now that DeepSeek-V3.2 is a catalog member. The checks covered the following.
- layer labels "DSA";
- layer expansion and both indexer lanes;
- worked examples and pinned source citations;
- the Overview text;
- Compare ("61 MLA layers" vs "61 DSA"; 671B vs 671.9B; 36.6B vs 37.5B active);
- Memory (128K tokens: 8.6 GiB vs 9.6 GiB);
- finder search;
- no console errors.

`check_release.py` passes on the preview for all 47 models at three widths.

**Tests.** [tests/test_dsa_6d5.py](tests/test_dsa_6d5.py) (45) covers:
- reconciliation from headers, and the indexer as the only difference from V3;
- both memory representations, an unknown scale block (never guessed) and invalid scale blocks;
- context lengths and short contexts;
- no plain-MLA cache;
- spec and Reader citations, approved record and offline regeneration;
- edited specs that would draw DSA as MLA;
- invalid top-k, dimensions and key width, missing indexer tensors, indexer fields on plain MLA;
- missing implementation facts and a missing runtime;
- unsupported variants, and five wrong edges.

The 6D.1/6D.2 tests now assert the implemented state.

**Approval.** The owner cleared the temporary hold. The [approved record](reader/approved/deepseek-ai__DeepSeek-V3.2.json) is compiled through specgen with qualification off. Membership and colour slot 52 are pinned. Original 6B, 6C and 7A controls stay at 46. The 47th record is independently regenerated and compared against the pinned specification in the DSA tests.

**Limitations.**
- The FP8 latent cache of real deployments and the speed of sparse kernels are not modelled.
- MTP wiring is not drawn.
- The finder card shows the published attention type "MLA".
- The indexer mechanism is exercised only on DeepSeek-V3.2; compatibility with other designs is not claimed.

**6D.5 review follow-up.** The preview now covers current-token eligibility, the short-context cap, continued indexer work, latent rounding and both indexer cache formats. Corrected the MoE source anchors and group label for the candidate. Verified the 45 DSA checks, Overview at 1440/390/320 px, identical approved preview records and both release checksums. The older grouped MoE wording on released models remains a separate release decision. Chunked prefill and MTP wiring remain unverified.

**Next step.** Continue 6D.6 blind research and keep experimental drafts isolated.

**Reproduce.**
```sh
.venv/bin/python -m pytest -q tests/test_dsa_6d5.py tests/test_compose_6d4.py tests/test_preview_dirs.py
.venv/bin/python tools/onboard.py trace deepseek-ai/DeepSeek-V3.2@a7e62ac04ecb2c0a54d736dc46601c5606cf10a6
.venv/bin/python tools/release.py   # release pins must still match reader/integrated/checksums.sha256
```

#### 6D.6 — Codex · Gemini research and repeatability

- [x] Run the [Gemini lab](#gemini-lab) protocol blind to the 6D.5 answers. Compare repeated structured drafts with the independently tested graph. Measure missing operations, unsupported claims and repair success.
- [x] Permit only validated data and known drawing operations. Isolate proposals for genuinely new components. Test malformed responses, timeouts and quota failures. Known mechanisms must work without Gemini.

**Offline qualification.** Replayed the prior blind DeepSeek trials without sending new requests. Lite left 8–12 of 14 operations unconfirmed. Flash reached 14/14 and improved from 16/20 to 20/20 stage checks after three local repairs. Hydrogen reached 14/14 and 20/20 with the documented fusion allowance. See the Gemini lab record below for claim review and limitations. These are historical samples, not fresh provider measurements.

Run `.venv/bin/python -m pytest -q tests/test_research_guard.py tests/test_gemini_draft.py tests/test_compose_6d4.py tests/test_arch_generate.py`. Offline fixtures exercise malformed envelopes and drafts, transport failures, concurrent quota reservations, persisted cooldowns and invalid cache entries. A cached reply requires a matching digest and revalidation. Older unsealed captures remain available for offline analysis. A free-tier acknowledgement cannot verify provider billing.

Generation isolates each packet's vocabulary. Unknown drawing operations go to review proposals. Preview uses the bundled renderer and verifies supplied packets. Replaying the three saved packets separately reproduced the YAML byte for byte. Qwen matched 75/75 and DeepSeek 36/36 anchors. Inkling retained 54/70 strict operations and 9/15 strict paths, with the existing adjudications and 30 negative cases. Structural validation alone does not establish factual correctness. Keep the checkpoint review and publication holds in place.

**Combined preview.** Use `tools/arch_preview.py --replace` with a `--packet` per YAML in file order. The preview fills missing numeric fields required by the approved Reader schema from the matching pinned configuration. It never copies released values or disables cache validation. DeepSeek, Qwen and Inkling reconstructed together in the 49-model preview with the other 46 records and colours unchanged. Local Chrome checks covered all three at 1440, 390 and 320 px, including expanded diagrams and Compare. Generated profiles and diagrams remain preview data.

### 6E.0 — Automation prerequisites

Branch `feat/6e0-automation-prerequisites` from `main` at `4138055`, where Codex merged 5D (`42449de`) and 6D.6 (`4138055`). Engineering foundation for 6E.1. It changes no release, catalog, hold, colour, frozen evidence, reference pack, evaluation criterion or checksum. It sends nothing to any provider or Discord. Automated research stays disabled. Design, trust boundaries, commands and owner provisioning are in [docs/automation-6e0.md](docs/automation-6e0.md).

**Objectives and acceptance.**

- Shared quota accounting with atomic reservations, in which no combination of runners can exceed the budget.
- Authorization that fails closed.
- A deterministic evidence-to-packet builder bound to its evidence.
- Safe research content and bounded `Retry-After`.
- Research attempts that recover without manual cleanup.
- Generic preview parameters.
- The audit's informational findings resolved.
- A clean checkout that passes with no credentials.
- The historical Gemini figures reproduced from frozen responses.
- The three proving models regenerated deterministically.
- The 49-model release unchanged.

**Dispositions of the pre-merge audit.**

| Finding | Resolution | Evidence |
|---|---|---|
| M1 local-only quota | `tools/quota.py`, `config/research.yaml`: SQLite (manual) and PostgreSQL (shared, per-project advisory lock) ledgers; RPM, TPM, RPD, personal reserve, project budget, duplicates, persistent cooldowns, configurable reset, expiring ceilings, emergency off, suspension, legacy import, audit without credentials. Automated mode requires policy, environment opt-in, current owner-verified billing and the shared ledger. | `tests/test_quota.py` 49 tests, including 8 fresh processes × 40 attempts reserving exactly 7 on SQLite and on a temporary PostgreSQL cluster |
| M2 no packet builder | `tools/evidence_ledger.py`, `tools/packet_builder.py`, manifest binding and lineage in `arch_generate`, `tools/regeneration_matrix.py` | builder roles match the hand packets for all three models; Qwen4 `6e6621955546` and DeepSeek `962d73c1a885` byte-identical to the saved YAML; Inkling `0dbcafdf8cdc`, identical architecture, with repository-relative paths replacing the hand packet's absolute paths; 8/8 identical runs per model; `tests/test_packet_builder.py` 22 tests |
| L1/L4 markup checks | `tools/research_content.py`: markup parsed in every string and key; field and reason reported; envelopes parsed for structure only; schema errors name their JSON path; a leading byte-order mark is refused | `tests/test_research_content.py` 33 tests; the audit's four accepted cases (BOM, whole-file citation, div handler, `javascript:` URL) are now refused for new research |
| L2 unbounded Retry-After | `quota.retry_schedule`: seconds and HTTP dates; provider `Date` header against clock skew; range 60 s–1 day; beyond it, suspension until `quota.py resume` | 17 header values plus status and suspension cases in `tests/test_quota.py` |
| L3 refused reservation blocked the folder | `tools/research_runner.py` attempt state machine for all three runners; refusals recorded and never blocking; completed and frozen exchanges immutable; interrupted attempts recovered and counted | `tests/test_quota.py`, `tests/test_inkling_correction.py`, `tests/test_research_guard.py` |
| L5 name-matched preview parameters | `tools/preview_params.py` with `config/preview_params.yaml` (meaning, type, ordered sources) for add and replace; computed values kept; conflicts, aliases, types and unresolved mapped fields refused; unmapped approved fields reported, not guessed | `tests/test_automation_6e0.py`; Qwen4 fills the same five fields with provenance, DeepSeek additionally `indexer_head_dim` from `index_head_dim` |
| 9A unkeyed cache digest | trust boundary documented; shared runs require an HMAC-SHA256 seal under `ARCHWATCH_CACHE_KEY` | cache tests in `tests/test_research_guard.py`, `tests/test_research_content.py` |
| 9B citation policy | `CitationPolicy.new()` (≤60 lines, must cover code) for new replies; `historical()` for replay; frozen captures untouched | `tests/test_research_content.py` |
| 9C vision RoPE not evaluated | `arch_eval` supplementary-v1 `SUPP-VIS-ROPE`, derived from the static trace of the pinned vision code and reported beside the frozen results | passes on the generated Inkling entry (`modeling_inkling2.py:1128-1137`, drawn) and fails with vision RoPE removed; frozen results unchanged |
| 9D order-dependent onboarding test | root cause: `onboard.trace` dropped the identity stage when evidence was blocked, and the test accepted a directory that `test_real_formats` had partly downloaded; both fixed | new regression test; the test now requires complete evidence |
| 9E DeepSeek runtime annotation | generated provenance names the pinned implementation the cache figures describe (`inference/model.py · a7e62ac`, registered buffers); other runtimes are reported unknown; production text not copied | `tests/test_automation_6e0.py` |

**Test organization.** Markers: `evidence`, `release`, `research_replay`, `browser`, `live_provider`, `shared_quota`. `evidence_status.MissingEvidence` separates absent from changed evidence. Marked tests report absent evidence as a named skip plus a summary, or fail under `ARCHWATCH_REQUIRE_EVIDENCE=1`. The test session refuses non-loopback network access unless `ARCHWATCH_FETCH_EVIDENCE=1`.

**Historical Gemini comparison** (`tools/historical_gemini.py`, frozen drafts pinned by digest in `tests/fixtures/historical/`). The figures above reproduce exactly:

| Draft | Structure | Operations | Stage checks | After repair | Fused |
|---|---|---|---|---|---|
| Gemini 3.6 schema trial | rejected | — | — | — | — |
| Gemini 3.8 Flash | rejected | 14/14 | 16/20 | 14/14, 20/20 after 3 repairs | — |
| Gemini 4 Hydrogen | valid | 14/14 | 20/20 | — | `idx_k_proj_norm` |
| Gemini 3.5 Flash Lite ×3 | valid | 2, 4 and 6/14 | 2, 2 and 4/20 | — | — |

**Architecture regressions.**

- Inkling frozen evaluation is unchanged: 54/70 operations, 24/26 invariants, 9/15 strict paths (15/15 adjudicated), 30/30 negatives for the intended reason, no qualification gaps.
- Its determinism still matches the saved YAML (`d068214fa791`, hand packet).
- Qwen4 and DeepSeek regenerate byte-identically from builder packets.

**Preview and release.**

- **49-model preview.** `tools/arch_preview.py --replace` with the three builder entries and packets. Lineage and evidence were verified against the scored packets. The other 46 records and all colours are identical. `check_release.py` passes on the preview for all 49 models at 1440/390/320.
- **Generated entries.** `tools/check_preview_models.py` passes for the three at 1440/390/320:
  - Overview, Limitations and Architecture show no overflow and no page errors.
  - Diagrams expand and enlarge.
  - Example panels open with details and sliders.
  - 81/174/536 source links are all pinned.
  - Memory estimate, Compare with its Memory view, and Finder all work.
- **Production release.** The build is byte-identical to `origin/main`'s: 98 files, Reader `3677565414dd…` and Compare `568159b10ecc…` as pinned. `check_release.py` and 88 routes pass. No catalog, hold or checksum change.

**Verification.**

- **Clean clone, no credentials, remote network refused:** 1,218 passed, 107 skipped, 0 failed, 0 errors of 1,325 collected; nothing downloaded. 27 skips are named missing-evidence reports; the rest are existing local-only skips. The audit baseline was 13 failed and 21 errors.
- **Full local evidence with `ARCHWATCH_REQUIRE_EVIDENCE=1` and `ARCHWATCH_REQUIRE_SHARED_QUOTA=1`:** 1,323 passed, 0 skipped, 0 failed before the two byte-order-mark tests were added. The commit hook's full run passed 1,325.
- Lint, format and `git diff --check` pass. The six frozen manifests verify (`1cdc5891a248`, `2acbdc713811`, `bb6d75e8693f`, `b53cc372bd20`, `97eec048534d`, `00e11b0766eb`).

**Limitations.**

- The ledger counts only ArchWatch's own requests; other clients of the same provider project remain invisible.
- The preview parameter mapping covers the fields seen so far and must grow explicitly.
- Builder role rules are generic but proven on three real checkpoints and synthetic cases only; ambiguous evidence is refused or reported.
- The DeepSeek memory view still shows one runtime: reviewed multi-runtime labels are not derived.
- Evaluation packs remain per-model.

**External prerequisites (owner).** None of these are done here:

1. Provision a PostgreSQL database and store `ARCHWATCH_QUOTA_DSN`.
2. Choose `ARCHWATCH_CACHE_KEY` if caches are shared.
3. Confirm the provider ceilings and billing in the console and record the dates.
4. Decide separately whether to enable automated research.

**Next — 6E.1.** On a fresh branch from `main`, implement authenticated Discord command intake and a preview-only handoff to GitHub Actions. Test intake, duplicate delivery and dispatch with local fixtures and mocked services. Validate the owner-selected checkpoint and carry its identity through the handoff. Keep real Discord registration and workflow activation pending. Automated research requires the shared database, cache key, current billing verification and separate owner approval.

### 6E.0.1 — Evidence and authorization hardening

Codex's independent review of `aebc2bf` reproduced four gaps. Each one was reproduced again, fixed and covered by regression tests.

| Finding | Fix |
|---|---|
| High: preview accepted a generated YAML whose manifest and lineage were deleted (compatibility path) | `arch_preview.checked_input` now requires a manifest-bound builder packet and a verified lineage record for every file. Replaying a hand packet is possible only with an explicit `--legacy-replay`, only for packets whose digest is pinned as scored evidence, and it is named in `preview.json` |
| High: `enabled: "false"` (a quoted string) passed authorization as truthy | `quota.validate_policy` enforces a closed, typed schema: exact key sets, literal booleans, integers, date fields, known billing states, a valid time zone, and a reserve no larger than the daily limit. `authorize` and `reserve` refuse a malformed policy (`policy_invalid`), and automation requires `enabled is True` |
| Medium: changed lineage fields (`ledger_sha256`, `builder`, `untrusted`) were accepted | `verify_lineage` recomputes the whole record from the verified manifest and output and requires exact equality (no extra or missing field). The manifest now names its ledger; `packet_builder.verify` checks the ledger's path, digest and checkpoint, the builder version, the exact manifest fields and the untrusted digest |
| Medium: the shared-cache seal covered only the reply bytes | `seal_exchange` covers provider, model, request digest, attempt and reply digest under a versioned scope; relabelling a record breaks the seal |

**Verification.** Codex's reproductions are all refused now: quoted false gives `policy_invalid`, the three altered lineage fields give `lineage does not match`, and the bare YAML gives `no manifest.json`. Regenerated outputs are unchanged (Qwen4 `6e6621955546`, DeepSeek `962d73c1a885`, Inkling `0dbcafdf8cdc`). The rebuilt 49-model preview loads through verified builder manifests, and the browser checks pass at all three widths. Results:

- **Clean clone, no credentials, remote network refused:** 1,237 passed, 108 skipped (28 named missing-evidence reports), 0 failed, 0 errors; nothing downloaded.
- **Full local evidence with both requirement flags:** 1,345 passed, 0 skipped, 0 failed.
- **Production release:** byte-identical to `origin/main`, 98 files, Reader `3677565414dd…` and Compare `568159b10ecc…`.
- Lint, format and `git diff --check` pass.

### 6E.0.2 — Evidence provenance trust root

**Defect (Codex, reproduced).** `packet_builder.verify` checked a packet against its manifest and the manifest's ledger digest, but never established that the packet's entries were what that ledger authorizes. Two experiments were run on copies of the Inkling builder packet, with the packet and manifest kept self-consistent:

- **A:** every source URL was replaced with `https://example.invalid/wrong-source.py`. Generation and `arch_preview.checked_input` accepted it, and the YAML contained 507 occurrences of the domain.
- **B:** the configuration was swapped for a copy carrying an extra field. `verify` accepted it.

**Root cause.** Verification trusted internal consistency (packet ↔ manifest ↔ ledger digest), not derivation, and nothing anchored which ledger is trustworthy.

**Trust model and fix.** The chain is: registered ledger → deterministic packet and manifest → generated YAML → lineage → preview.

- **Trust root.** `config/trusted_ledgers.yaml` names, per checkpoint, the single accepted ledger by repository path and SHA-256. It is reviewed repository content; automation never writes it.
- **Reconstruction.** `packet_builder.verify` re-reads the ledger and rebuilds the canonical packet and manifest from it and the draft the packet names by digest. It requires byte equality with the supplied packet and exact equality with the manifest. Provenance, URL, repository, revision, local path, digest, role, source order, derived origins and configuration identity therefore all follow from the ledger. The publisher label now comes only from the ledger's owner selection, so the packet is a pure function of ledger and draft.
- **Trust levels.** With `require_trusted`, the ledger must also be the registered one. Lineage records `trust` (`registered` or `local`) and is recomputed exactly.
- **Qualification versus local research.** `arch_preview` requires `registered`. A consistent packet built from any other ledger is `local` research and enters a preview only with an explicit `--local-research`, which `preview.json` reports. Legacy hand packets still need `--legacy-replay` and a pinned digest.
- **Generation.** `arch_generate` refuses any packet its ledger does not produce.

**Reproduction after the fix.** A is refused (`packet is not the one its ledger produces: sources`), already at generation. B is refused (`…: config`).

**Regression tests.** `tests/test_packet_trust.py` covers, on synthetic ledgers and at both trust levels:

- altered URL, repository and revision;
- substituted configuration;
- changed local path;
- unlisted evidence with a valid digest;
- swapped, dropped and reordered roles;
- missing and duplicate entries;
- a relabelled title;
- a draft promoted to evidence;
- conflicting ledger rows;
- a substituted ledger with a changed derived origin and a recomputed manifest;
- an in-place ledger edit;
- registry validation.

On the registered Inkling ledger it runs the full generation-to-preview path: a legitimate packet qualifies; changed packets are refused at generation and at preview, including with `--local-research`; an unregistered ledger copy yields `local` lineage and is refused without the flag; and a forged `trust` label is refused.

**Verification.**

- **Clean clone, no credentials, remote network refused:** 1,254 passed, 113 skipped (named missing-evidence reports plus existing local-only skips), 0 failed, 0 errors; nothing downloaded.
- **Full local evidence with both requirement flags:** 1,367 passed, 0 skipped, 0 failed.
- **Regeneration matrix:** 8/8 identical runs per model. Qwen4 `6e6621955546` and DeepSeek `962d73c1a885` match the saved YAML; Inkling is `0dbcafdf8cdc`. All three lineages are `registered`.
- **49-model preview:** `registered ledgers, packets reconstructed`, with the other 46 records and colours identical. `check_release.py` passes, and `check_preview_models.py` reports no failures at 1440/390/320.
- **Production release:** byte-identical to `origin/main`, 98 files, Reader `3677565414dd…` and Compare `568159b10ecc…`.
- The six frozen manifests verify. Lint, format and `git diff --check` pass.

**Remaining trust assumptions.**

- The registry and ledgers are trusted because they come from reviewed commits. Require review on them, and run automation only from a protected ref.
- Ledger URLs and digests describe upstream files as collected. Re-fetching and comparing upstream is a separate check.
- Local copies under `build/` and `cache/` are trusted only through their pinned digests.
- The builder's role rules and the generator are trusted code.
- Research drafts remain untrusted input, bound only by digest.

**Independent requalification and merge.** Codex reproduced the URL and configuration substitutions against `6005b30`. Verification, generation and preview admission all refused them. Each registry digest matched its committed ledger. The clean checkout passed 1,255 tests with 112 skips. With local evidence and PostgreSQL required, 1,364 tests passed in the suite and three mocked transport tests passed on rerun after removing the audit's research-off environment override. All three YAMLs matched across eight regeneration runs each. The registered 49-model preview passed at 1440, 390 and 320 px, all eight checked freeze and evaluation manifests verified, and all 98 release files matched the prior `main` build with 88 routes checked. The branch was merged as a fast-forward.

### 6E.1 — Discord intake and preview-only handoff

Branch `feat/6e1-discord-intake` from `main` at `c3f53e1`. Design, commands and owner setup are in [docs/discord-intake-6e1.md](docs/discord-intake-6e1.md).

**What was built.** `tools/discord_intake.py` implements `/add model:<name or Hub ID>` as an HTTP interactions endpoint, following Discord's documented contract:

- Ed25519 over timestamp plus raw body (`cryptography`); 401 for bad signatures; 300-second freshness; PING → PONG.
- Ephemeral, mention-free replies within the response window.

**Authorization** fails closed against the closed, typed `config/discord_intake.yaml`: application, guild, channel and user must all match. The allow-lists ship empty, so every command is refused until the owner fills them in. Direct messages are refused. Exactly one STRING option is accepted, so repository, workflow and ref can never be overridden.

**Selector resolution** is offline and reuses the onboarding request rules, official namespaces, packaging and exclusion checks, the catalog and the trusted ledger registry:

- The exact selector is preserved.
- A verified revision is carried forward; otherwise resolution is recorded as pending.
- Ambiguous or partial names ask for the exact Hub ID and nothing is chosen.
- Blockers and clarifications dispatch nothing.

**Request and handoff.**

- Authorized requests become closed `archwatch.preview-request/1` documents, bound to the verified interaction and the configured destination, with a request ID derived from the application and interaction IDs.
- A local SQLite claim table makes duplicate and concurrent redeliveries produce one handoff and refuses reuse of a request ID for different content. Since the audit fix, it allows at most two dispatch attempts per interaction, claimed atomically.
- `ActionsDispatcher` targets only the configured `workflow_dispatch` and needs an injected transport; 6E.1 ships only a mock.
- `docs/templates/preview-intake.yml` is an inactive template outside `.github/workflows` that only validates the request.
- Logs carry fixed reason codes, request IDs and selector digests only (after the audit fix, below).

**Verification.**

- `tests/test_discord_intake.py`: 82 offline tests at `42d1b44` (reported earlier as 83 in error) using generated keys, synthetic IDs and existing catalogued checkpoints. They cover tampered, missing, malformed, foreign-key, stale and future signatures; malformed bodies; unauthorized users, guilds, channels, applications and direct messages; missing configuration; destination overrides; invalid selectors; verified, pending, ambiguous and blocked resolution; the mocked dispatch; duplicate, concurrent and failed-then-retried deliveries; request binding; logs; the WSGI endpoint; the inactive template; and the demo. Every refusal asserts no dispatch.
- `discord_intake.py demo` and a loopback `serve` smoke test behave as documented.
- Full offline suite with local evidence: 1,449 passed. Clean clone (no credentials, remote network refused): 1,336 passed, 113 skipped, 0 failed, 0 errors.
- Lint, format and `git diff --check` pass.
- The release build is byte-identical to `origin/main`'s (98 files, Reader `3677565414dd…`, Compare `568159b10ecc…`). No catalog, hold, ledger registry or checksum change.

**6E.1 audit fixes.** Codex's audit of `42d1b44` found two defects, both reproduced offline and fixed:

- **Unbounded retries.** Four deliveries of one authorized interaction against a 503 transport made 4 dispatch attempts. `HandoffLedger.claim` now enforces `dispatch.max_attempts` (2) in the same `BEGIN IMMEDIATE` transaction that checks the request ID, content digest and status. The same four deliveries make 2 attempts. Later deliveries make zero transport calls and get an "exhausted" reply, distinct from a queued duplicate.
- **Sensitive log output.** Refusal logs carried option names from interactions, and `validate-request` printed the raw selector. Both now emit only fixed reason codes, request IDs, selector digests and bounded counts. Resolution reasons and schema messages that could quote values are kept out of logs. Validator refusals show a JSON path and schema keyword.

The Discord acknowledgement deadline stays a 6E.2 requirement before activation: dispatch currently runs inside the 3-second window, and Codex measured 3.24 s with a slow mock.

**Audit-fix verification.**

- `tests/test_discord_intake.py`: 89 passed. New tests cover exhaustion after two failures with zero further transport calls; concurrent deliveries taking at most one retry; a successful second attempt suppressing later deliveries; reopened databases and pre-existing ledger rows; `max_attempts` validation; and refusal and validator output with synthetic markers checked absent from logs, stdout and stderr.
- The signed demo is unchanged.
- Full offline evidence and shared-quota suite: 1,456 passed. Clean clone: 1,343 passed, 113 skipped, 0 failed, 0 errors.
- Lint, format and `git diff --check` pass.
- The release build from this branch and from `origin/main` (`c3f53e1`) is byte-identical: 98 files, Reader `3677565414dd…`, Compare `568159b10ecc…`.

**External setup (later, owner).** Discord application and guild-scoped `/add`; configured IDs; HTTPS hosting and public key; a token limited to `actions: write`; reviewed activation of the workflow.

**Independent requalification and merge.** Codex verified `3e7cf75` before the fast-forward. The four-delivery test produced two transport calls. The validator emitted a selector digest on acceptance and schema detail on refusal. The intake suite passed all 89 tests. The full offline suite passed all 1,456 tests with local evidence and shared PostgreSQL required. A clean checkout passed 1,344 tests with 112 skips. All 98 release files matched `main` at `c3f53e1`, and browser checks passed at 1440, 390 and 320 px.

**Next — 6E.2.** Add shared job state and a preview-only Actions handoff on a fresh branch.

- Persist verified requests before acknowledging Discord. Dispatch from a worker outside the acknowledgement path.
- Use shared job state for claims, retry limits, crash recovery and reconciliation. Deduplicate redeliveries and equivalent active requests across workers.
- Correlate requests with workflow runs and report status to the authorized requester. Keep selectors and private interaction data out of Actions inputs and logs.
- Verify the transport, worker and workflow contract locally with mocks and temporary PostgreSQL. Live registration and workflow activation remain separate.
- Hub resolution, evidence collection and full preview generation follow in later 6E work. Automated research stays disabled.

### 6E.2 — Durable preview jobs and asynchronous dispatch

Branch `feat/6e2-durable-preview-jobs` from `main` at `c2bff11`. Design, states, recovery, commands and activation prerequisites are in [docs/preview-jobs-6e2.md](docs/preview-jobs-6e2.md).

- **Acknowledgement separated from dispatch.** The intake keeps 6E.1's verification, authorization and selector handling. It persists the request within a 2.0-second budget and replies; workers dispatch later. A 4-second dispatch left acknowledgements at 0.001–0.016 s (6E.1 took 3.24 s). A 10-second store produced a truthful "could not confirm" reply at 2.01 s. An unavailable store gets "not confirmed".
- **Shared job state.** `tools/preview_jobs.py` has a SQLite backend locally and a PostgreSQL backend shared across hosts (per-transaction advisory lock). Its tables are separate from the quota ledger's. Job IDs derive from the interaction, so a redelivery is the same job. Conflicting reuse of a request ID is refused. A partial unique index allows one active job per checkpoint and revision, or per normalised selector. The exact request is stored, and every transition is audited with reason codes.
- **Leases and bounded attempts.** Each claim has a lease, a lease token and a counted attempt, and `sent_at` is committed before the GitHub call.
  - A lease that expires before sending requeues the job; one that expires after sending makes it uncertain.
  - Stale workers change nothing.
  - Confirmed failures (4xx, `NotSent`) retry up to `dispatch.max_attempts`. Uncertain outcomes (5xx, or a timeout after sending) are never re-dispatched automatically.
- **Actions adapter and reconciliation.**
  - Inputs carry only the opaque job ID. The inactive template names its run `preview-job <job_id>` and runs `run-job`, which loads the verified request from the store (fixture-backed check in 6E.2).
  - A 200 response with `workflow_run_id` correlates at once. Otherwise the reconciler matches run names.
  - No run within 900 s, or several matching runs, gives `needs_operator`, and only an audited `release` dispatches again.
- **Requester updates.** Follow-ups are ephemeral and mention-free, one per new state, with job ID, state and reason code only. Expired or refused tokens are purged without touching job state. `/status job:<id>` passes the same authorization and answers the requester alone; unknown and foreign jobs look alike.

**Verification.**

- `tests/test_preview_jobs.py`: 41 tests, including two on a temporary PostgreSQL cluster, run under `ARCHWATCH_REQUIRE_SHARED_QUOTA=1`. They cover:
  - slow dispatch versus acknowledgement, a slow store within the budget, and storage failure;
  - idempotent, equivalent and conflicting submission;
  - every dispatch outcome, transport failures before and after sending, and bounded retries;
  - lease expiry before and after sending, stale workers and restarts;
  - run correlation, uncertainty that goes to an operator, several matching runs, and concluded runs without a result;
  - a crash after sending recovered by reconciliation without redispatch;
  - the fixture-backed job run with a tampered stored request and redacted CLI output;
  - follow-ups, expired and refused tokens, `/status` access and configuration validation;
  - 6 spawned workers plus 8 concurrent submitters on SQLite and on PostgreSQL (12 jobs dispatched exactly once, one job per interaction).
- `tests/test_discord_intake.py`: 81 tests, adapted to the job store.
- The `preview_jobs.py demo` runs end to end.
- Full offline suite with local evidence and the shared-quota tests required: 1,489 passed. Clean clone (no credentials, remote network refused): 1,376 passed, 113 skipped, 0 failed, 0 errors.
- Lint, format and `git diff --check` pass.
- The release build from this branch and from `origin/main` (`c2bff11`) is byte-identical: 98 files, Reader `3677565414dd…`, Compare `568159b10ecc…`. No workflow, catalog, hold, ledger registry or checksum change.

**6E.2 audit fixes (after `2902e99`).** Codex reproduced three job-state defects. Each is fixed and covered by regressions that failed on `2902e99`.

1. **Grouped request identity.**
   - *Before:* interaction B, grouped with A's active job, created a second job when redelivered after A finished.
   - *After:* `preview_job_requests` records every accepted request ID, digest and job atomically, grouped requests included. Redelivery resolves to the original job in any state, after a restart too. Conflicting content is still refused, and `/status` stays requester-only.
2. **Guard through `needs_operator`.**
   - *Before:* a fresh equivalent `/add` after a job reached `needs_operator` created and dispatched a second job.
   - *After:* the equivalence index and lookup cover `needs_operator`, so an equivalent request returns the existing blocker and nothing becomes dispatchable. The audited `release` path is unchanged. Stores created at `2902e99` get the wider index on reopening.
3. **Result before the dispatch response.**
   - *Before:* a workflow that finished inside the mocked dispatch call had its result discarded (`dispatching` at the time), and reconciliation later failed the job as `run_succeeded_without_result`.
   - *After:* results are bound to job and dispatch attempt (Actions inputs `job_id` and `attempt`; run names include the attempt). A result recorded while the dispatch is still leased is applied when the worker records any outcome or the lease expires, so a late acknowledgement preserves complete or blocked. Stale-attempt and repeated results are refused.

**Audit-fix verification.**

- `tests/test_preview_jobs_fixes.py`: 27 passed on SQLite and on the temporary PostgreSQL cluster under `ARCHWATCH_REQUIRE_SHARED_QUOTA=1`. They cover both event orders (200, 204, timeout and 503 acknowledgements after a finished run), blocked results, stale attempts, lease expiry with a pending result, concurrent equivalent submitters in 6 spawned processes, reopened stores and the migration from the old index. All 25 that existed before the fix failed on `2902e99`.
- `tests/test_preview_jobs.py`: 41 passed. `tests/test_discord_intake.py`: 81 passed.
- Lint, format and `git diff --check` pass.
- The commit hook ran the broad offline suite once. No architecture, release or browser path changed.

**Stale reconciliation race (after `01756c3`).**

- *The race, reproduced with a local store and mocked GitHub:* attempt 1 became uncertain and a reconciliation lookup started. While it was outstanding, the operator released the job and attempt 2 was dispatched. The old lookup then returned attempt 1's run, and reconciliation, which re-checked only the state, attached run 111 to attempt 2 and failed it as `run_succeeded_without_result`.
- *Fix:* `JobStore.transition` now takes the expected dispatch attempt and, for an already-correlated run, the expected run ID, and checks both in the same transaction that changes state. Every reconciliation transition passes the attempt and run ID of the snapshot it looked up. If either changed during the lookup, the job is left untouched and no transition is reported. Reconciling the current attempt is unchanged.
- *Verification:* the three new cases in `tests/test_preview_jobs_fixes.py` pass on SQLite and the temporary PostgreSQL cluster under `ARCHWATCH_REQUIRE_SHARED_QUOTA=1`:
  - Codex's ordering: attempt 2 stays `dispatched`, and run 111 and `run_succeeded_without_result` are never written to it;
  - a stale poll of a known run that returns after the job moved to attempt 2 and run 20: nothing changes;
  - current-attempt correlation and failure still work.
  Both stale-lookup tests failed on `01756c3`. Focused suites: 155 passed (33 regression, 41 job, 81 intake). Lint, format and `git diff --check` pass. The commit hook ran the broad suite once. No architecture replays or browser audits, since those paths are unchanged.

Notification deduplication and expired-token cleanup stay deferred, live follow-ups stay inactive, and `/status` is the progress interface.

**Independent requalification and merge.** Codex verified the remote tip at `f5e42f0` and reran the three reconciliation cases on SQLite and temporary PostgreSQL. All six passed. Stale responses leave the newer attempt untouched, and current-attempt correlation and failure handling still work. The branch was merged as a fast-forward from `c2bff11`. The approved release inputs, checksums and active workflows were unchanged.

**Limitations.** The job still runs a fixture-backed validation. Operator review is required when GitHub cannot confirm a run. Workers are serialized on one advisory lock. There is no cancellation or live transport. Use `/status` for progress.

**Next — verified preview and manual approval.** Implement one offline slice of 6E.3–6E.6 on a fresh branch. Use an owner-selected checkpoint with pinned evidence for the first end-to-end run. Resolve and pin the revision, select or build the evidence ledger and packet, generate and validate the YAML, and produce a local preview or report the exact blocker. Attach the evidence and output identities to the job result. Bind manual owner approval to the verified revision and preview digest, with a local or mocked PR handoff. Model publication, live activation and Gemini research are separate decisions.

### 6E.3 — Verified preview and owner approval

Branch `feat/6e-verified-preview-approval` from `main` at `7e88b3e`. Design, blockers, approval checks and commands are in [docs/verified-preview-6e3.md](docs/verified-preview-6e3.md).

- **Real preview from a durable job.** `tools/preview_build.py` replaces the 6E.2 fixture-only check in `run-job`:
  - it pins the verified revision against the catalog or registry;
  - it requires the owner-registered ledger (never registering one) and verifies its pinned evidence;
  - it builds the packet, with the frozen draft from `config/preview_drafts.yaml` bound by digest;
  - it generates the Reader YAML, verifies lineage with `require_trusted`, and builds an isolated preview with `arch_preview`.

  Results stay bound to job and attempt. Each failure is an exact blocker shown by `/status`: `resolution_pending`, `revision_not_verified`, `ledger_not_registered`, `evidence_missing`, `evidence_untrusted`, `evidence_incomplete`, `generation_unsupported` or `preview_refused`.
- **Reviewable identity.** `/status` shows the preview location, revision and short output, preview, packet and evidence digests, plus the exact approve command. The result also records the ledger, draft and lineage digests.
- **Owner approval.** `preview_jobs.py approve` rechecks, at approval time, the approver, the job and attempt, the revision and digests, the verified revision, the registered ledger, the output and its lineage, and the recomputed preview digest. Stale or modified previews, mismatched identifiers and unauthorized approvers are refused, and nothing is recorded. Repeated or concurrent approval of the same artifact is idempotent. Approval writes a revision-bound `proposal.json` and `PR_BODY.md` with `status: proposed_inactive`; no pull request is opened.
- **End to end** (`tools/preview_walkthrough.py`, Discord and Actions mocked), for `thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`:
  - a signed `/add` queued job `job-79ddb2009d6c0b9533ee9c98aa5a8af2`;
  - the worker dispatched the opaque job ID and attempt, and the mocked run built the preview at `build/previews/job-79ddb2009d6c0b9533ee9c98aa5a8af2-a1/site`: 98 files, 49 models, replace mode, approved records identical, trust `registered`;
  - the output `0dbcafdf8cdc…` is the same bytes as the 6E.0 regeneration;
  - `/status` showed the identity;
  - the owner approved once (a repeat returned the same proposal), giving `build/jobs/job-79ddb2009d6c0b9533ee9c98aa5a8af2/proposal-a1/proposal.json`;
  - 46 s from dispatch to approval.

**Verification.**

- `tests/test_preview_approval.py`: 16 passed.
  - Blockers, on synthetic ledgers: unregistered ledger, missing evidence, a changed registered digest, changed evidence bytes, pending and unverified revisions, and a blocker surfacing through the job and `/status`.
  - Approvals, against one real Inkling preview: a changed preview page and a changed output are refused; so are mismatched revision and digests, a stale revision or changed trust root, and unauthorized or empty-owner approval. Concurrent approval is idempotent with one bound proposal. Blocked and unknown jobs cannot be approved.
- Focused job, intake and packet suites with evidence and PostgreSQL required: 216 passed, including the 6E.2 job-state regressions (pinned to the quick validation builder) and the packet builder and trust suites.
- Lint, format and `git diff --check` pass.
- The commit hook ran the broad suite once. No renderer or release input changed, so catalog-wide replays and the browser matrix were not rerun.

**6E.3 audit fixes (after `c9f7434`).** Codex reproduced two defects. Both are fixed, with regressions that failed on `c9f7434`.

1. **Concurrent approvals and the exported proposal.**
   - *Before:* two owners approved the same preview at overlapping times. The database kept the first owner and timestamp, but the losing call (correctly `created=False`) had already overwritten `proposal.json` with its own metadata.
   - *After:* `proposal.json` and `PR_BODY.md` are written only from the committed approval record, after the insert (or from the existing row on a repeat). The base commit is now stored in that record too. Writes are atomic, and every caller writes identical bytes.
   - *Regression:* owner B passes the pre-insert check, then continues only after owner A at `1000.0` has finished; B uses `2000.0`. Exactly one approval is created, and the proposal and PR body show owner A at `1000.0` with the committed digests. At `c9f7434` the file showed owner B at `2000.0`.
2. **Duplicate execution before touching preview files.**
   - *Before:* `execute_job` ran the builder, which clears and rewrites the attempt folder, before `record_result` refused a completed attempt.
   - *After:* `claim_execution` atomically checks the current attempt, the absence of a result, the dispatch state and any unexpired claim, all before the builder runs. A completed (`attempt_completed`), stale (`stale_attempt`) or already running (`already_executing`) attempt makes zero builder calls. The claim is bound to the result (`execution_claim_lost` if it lapsed), released if the builder fails, and expires after its lease. A workflow that finishes before the dispatch response is still recorded.
   - *Regressions:* redelivering the real Inkling job's completed attempt with a destructive builder makes zero builder calls and leaves output `0dbcafdf8cdc…` and preview `3702007e8d16…` unchanged (at `c9f7434` the builder ran). Four concurrent executions of one attempt make one builder call and three `already_executing` refusals, on SQLite and PostgreSQL. An abandoned claim expires, and results before the acknowledgement still complete.

**Audit-fix verification.**

- The new regressions pass: 2 in `tests/test_preview_approval.py`, and 3 in `tests/test_preview_jobs_fixes.py` on both SQLite and PostgreSQL.
- Focused approval, job and intake suites with evidence and PostgreSQL required: 179 passed. One expectation changed: a repeat run of a completed attempt is now refused as `attempt_completed` before the builder, and a direct second `record_result` is still refused as `result_recorded`.
- The walkthrough still runs end to end, with a proposal built from the committed record.
- Lint, format and `git diff --check` pass. The commit hook ran the broad suite once. Catalog replays and browser audits were not run.

**Remaining blockers before live use.** The Actions runner has no access yet to the ledgers' pinned evidence, so a live job would report `evidence_missing`. Pending selectors need live Hub resolution and owner registration of a new ledger. The PR adapter, workflow activation and live follow-ups stay inactive.

### 6E — Codex · Discord to GitHub Actions

- [x] 6E.1: authenticated `/add` intake, acknowledgements and blockers, bound preview-only dispatch requests and local deduplication (mocked handoff; nothing live).
- [x] 6E.2: durable shared job state, asynchronous dispatch with leases and bounded attempts, run reconciliation, `/status` and follow-ups (mocked; nothing live).
- [ ] Activate live transports and the workflow after owner setup. Keep scheduled discovery optional.
- [ ] Resolve and pin the requested checkpoint, collect evidence, compose known components and invoke research only for gaps. Validate YAML, assign colour, build both views and run regression checks in isolation.
- [ ] Return a preview or actionable blocker to Discord. On approval open a revision-bound PR and send its link. Revalidate changes before merge. No automatic merge or deployment.

## Phase 7 — Independent evaluation and MCP

### 7A — Independent benchmark

- [x] Audit 18 historical labels by exact revision. Nine match, two moved and seven are outside the release.
- [x] Run [automated evaluation](results/benchmark-7a.json) and importer controls on 46 checkpoints. Zero unsupported probes accepted. Freeze the [20/10 review split](evals/review-7a.json).
- [x] Independent AI blind review of all 30: 100% agreement across the evaluated checkpoints ([report](results/benchmark-7a-ai.json), [sanitized review](evals/ai-review-7a2.json)). Not human validation and not generalization.
- [x] Record the Kimi-K3 `A_log` stored-versus-implementation conflict without changing the published total, and hold it. Document and test the version-2 counting rules; report the untested padding rule.
- [x] Enforce the vocabulary and embedding check in both 6B builders, `validate()` and the compile paths. No checkpoint gained a hold.
**7A.4 — Skipped by project decision.** The [human review protocol](docs/benchmark-7a.md) is optional background. No dashboard or annotation work is planned. Report automated checks and AI agreement only. Human accuracy and citation precision remain unmeasured. Generalization requires a genuinely unseen cohort.

Keep the automated rejection tests in force. Require zero unsupported admissions on the evaluation set.

### 7B — Read-only API and MCP

- [ ] Version lookup, comparison, memory and evidence responses. Test missing, held, inaccessible and stale records. Review access boundaries before exposure.

### 7C — Architecture evolution

- [ ] Compare pinned predecessor and successor specifications. Separate structural changes from training, quantization and packaging. Test identical architectures and confirmed transitions against independently reviewed examples.

## Gemini lab

### DeepSeek-V3.2 — blind extraction trials

The 47-model release explains that the current position is eligible alongside earlier positions. The example uses the same rule. Test cleanup merged the duplicate contradictory-head setup and preview isolation check, and retained the original duplicate-alias regression plus nested YAML cases.

`tools/gemini_draft.py` defines the closed research-v1 schema. It checks checkpoint identity, integer config claims, ordered dependencies, citation bounds and state names against pinned local sources. Results are research-only. IDs follow supplied topological order. Schema acceptance does not verify execution, edges, dimensions or completeness.

Offline replay of the previous draft preserved 38 nodes and 17 integer claims. Execution stages were explicitly marked unknown. This is a migration check, not a new blind trial. With the local migrated JSON and code cache present, run:

```sh
.venv/bin/python tools/gemini_draft.py tests/fixtures/candidates/*DeepSeek-V3.2@* build/gemini6d2/legacy-v1.json
```

**6D.6 progress.** Gemini 3.6 Flash received only public pinned code, the model card, config and technical report. The API rejected the original schema as too complex. We streamlined the request and kept strict offline validation. Three attempts used the same request SHA-256 `1214268482835e813ec61232c601e9bc8967b9d9fb06a05b58516b84f28a7f9d`. Recreate its digest with `python tools/gemini_packet.py <pinned-paper.pdf>`. Score completed responses with `python tools/gemini_review.py tests/fixtures/candidates/*DeepSeek-V3.2@* build/lab66/[123].json` after building the release and caching the pinned code. Both tools run offline.

1. 119.5 s. Rejected. Found the indexer, 53 nodes and 24 matching configuration integers. Wrong schema version, omitted revision and incorrect freqs_cis declaration. Correcting those metadata fields on a scratch copy passed the structural checks. All 20 attention citation regions overlapped and all 22 reference paths were reachable. That still missed a wrong shared-expert citation (802 instead of 801) and the missing query-scale input to the weight calculation at line 479.
2. Timed out after 240 s. No draft.
3. Read timeout after 240.7 s. No draft.

**Flash Lite repeatability.** After one HTTP 503, Gemini 3.5 Flash Lite returned three structurally valid drafts with the same request digest `f7f23f267aec419f272b4d0135e285f05f3d440e37dcd4322fa356bb6dcf8b11`. The schema constrained the version and checkpoint. This differs from the 3.6 trial. The lab sent public evidence only, without the approved graph. The live trials used requests. The committed runner uses the standard library for the same payload.

| Seconds | Nodes | Matching config integers | Attention citation overlaps / 20 | Dependency paths found / 22 |
|---|---|---|---|---|
| 29.0 | 45 | 20 | 3 | 1 |
| 29.4 | 45 | 19 | 8 | 4 |
| 30.1 | 41 | 21 | 10 | 6 |

All three remain research-only. Short source ranges overlapping reviewed lines and graph reachability are diagnostics. They cannot prove correct operations. Some citations point to construction rather than execution. No draft qualified for publication.

The original three-run batch is historical. Use the offline replay and safeguards below.

**6D.6 blind DeepSeek-V3.2 follow-up.** Both models received the same pinned public documents and closed JSON request per setting. High thinking with 24K output tokens used the Flash Lite digest above. Medium with 40K used `28ebf5e59040306f5437ae9e677d4e4245e152b86c5689471b6396657c32d885`. The owner identified the key as free tier. No billing changes or paid fallback.

| Model | High | Medium | Completed draft | Config matches | Stage-aware paths before → after |
|---|---|---|---|---|---|
| Gemini 3.8 Flash | 1 HTTP 503, 1 truncated | 4 HTTP 503, 1 completed | 56 nodes, 202.1 s | 23 | 10 → 12 of 12 |
| Gemini 4 Hydrogen | 3 HTTP 503 | 3 HTTP 503, 1 timeout, 1 completed | 56 nodes, 103.8 s | 24 | 11 → 11 of 12 |

The new offline checks in `tools/gemini_semantics.py` are scoped to the pinned inference source digest. They combine short line ranges, operation descriptions, stage-specific ancestry and selected dimensions, cache and selection constraints. These 14 operation probes and 12 paths are separate from the older 20 citation overlaps and 22 reachability checks. Both completed drafts hit all 14 probes. This is partial coverage, not execution equivalence.

Flash failed raw validation. A local copy corrected the freqs_cis declaration, query normalization citation and missing quantized query scale input to the head weights. The latter two rules were added after inspecting this draft. Hydrogen passed raw structure and combined key projection and normalization in one node. Its internal edge remains unconfirmed. Repairs are limited to four changes and checked again. Original drafts stay untouched and all outputs are research only.

**Offline replay and safeguards.** No new provider requests were made in this pass. Reproduce from the project root with the pinned local source cache and reviewed release build:

```sh
.venv/bin/python tools/gemini_semantics.py tests/fixtures/candidates/*DeepSeek-V3.2@* build/lab66/1.json build/lab66/gemini-*/*.json build/lab66/lite-*/*.json > build/lab66/replay.json
.venv/bin/python -m pytest -q tests/test_gemini_draft.py
```

- Per-stage ancestry checks now evaluate 20 path/stage pairs. Hydrogen covers 20/20 when the projection and LayerNorm are recognized inside the same node. This exception requires the ordered operations and exact pinned lines 466–467. The original separate-node score above remains historical.
- Flash covers 16/20 before correction and 20/20 after the three local edits. Repairs are discarded if a new finding appears, a stage loses coverage or full structural validation fails. Flash Lite covers 2/20, 2/20 and 4/20. The earlier 3.6 response fails the schema and checkpoint gate. These are diagnostics on previously inspected drafts. Neither completeness nor unseen model accuracy is established.
- The runner defaults to offline lookup by model and request digest. It never reads the key on a cache hit. Flash Lite is the default. A hosted run requires explicit --send, --confirm-free-tier and --used-today N with the current model's AI Studio RPD count. --fresh is required to bypass a cached completion or run two replicates. Confirm the project is still free before opting in. The runner cannot inspect billing or other clients.
- Local SQLite reservations under ignored build/lab66 count attempts before sending, including failures. Preserve this directory. At most two attempts per model and request digest per rolling 24 hours, with a daily ceiling of 15/20 for Flash and Hydrogen and 500/500 for Lite. The higher of the dashboard input and local daily count applies. The minute guard reserves 125K of 250K tokens per fixed packet as a conservative estimate, allowing at most two starts per minute per model. The batch stops on any failure, including 429, 503 and timeout. No paid fallback.
- Next, keep research offline until fresh trials are requested. Test the frozen rules on new samples before generalizing. The release and discovery paths never invoke this runner.

**Qwen4 blind pilot.** Owner-selected CSV rank 4, Qwen/Qwen4-35B-A3B at c93e56b88723044caa5fb44d752795e41f7a0cc8. Both models saw the same pinned card, configuration and numbered Transformers source at ecff27cf19b4fbbd7a75167eb40c8a35e12bfff6. Request digest 245dc0b20709da07ba8eb75d249e561c9db46fbc8ea6ef77182e4c7d5d82a39f. One request each, medium thinking. Hydrogen returned 43 nodes, 67 dependencies and 24 matching integer claims in 298.9 seconds. Eight logical state names cite update calls without literal name matches. Keep the original draft rejected pending independent comparison. Flash timed out at 300.3 seconds. No retry. No reference answers were consulted. Run tools/qwen_review.py on the saved lab response for offline diagnostics. Next, distinguish logical state aliases from actual storage and check the cited layer context before accepting any mapping.

**Qwen4 independent reference and 6D.6B.** Claude froze an independent reference under ignored build/6d6/reference/Qwen4-35B-A3B (FREEZE.sha256 65cc1006…a051) before reading any draft. Compared with it, all eight state rejections were false: each cites the correct cache write with the correct shape and dtype. Real gaps: router renormalisation, indexer head sum and √128 scale, group budget wording, layer order and the link between repeated layers. tools/qwen_state.py now checks the cache call, slot, owning layer, config-derived dimensions and dtype together, bound to the pinned source digest; tools/qwen_review.py uses it. The original Hydrogen draft is now structurally valid. Codex then found three accepted errors: a dropped value cache, a rank-2 key shape and a float32 rope_deltas. Shapes are now checked for rank, axis order, batch-like and symbolic axes. Each cache write must have all its tensors covered. rope_deltas is checked as (B, 1) int64. Unknown states are rejected. tests/test_qwen_lab.py (30 with the existing draft tests) covers these and related cases. The reference is never sent to Gemini.

**6D.6C guided correction.** tools/qwen_correct.py builds one correction request from the original evidence, the draft and 21 reference-free findings (undescribed cited lines, uncited callee bodies, layer order, layer-to-layer link, layer-number base). Request digest 9a900bb782535c0e344dd6d111649744771910985ee6ca02696b17b48bef3edd, Hydrogen, medium thinking, 600 s read timeout. One free-tier send using the one-day peak of 9/20, no retries. HTTP 200 STOP in 344.1 s. Saved build/lab66/qwen-correct-gemini-4-hydrogen-1798661808317033000/0.json (b60a9a9c…). Structural pass with 52 nodes, 80 edges, 24 matching fields and 9 states. The draft describes the layer schedule, handoff, group budget, score scaling and conditional router normalization. The heuristic scan returns 16 flags including false positives for explicit layer numbering. Next review state roles, K versus V rotation and remaining flags offline before YAML. This is guided repair, not a second blind result.

**6D.6C offline review.** The full review is in ignored build/6d6/review-6d6c.md. Both responses are now read-only. Of the 21 findings: 18 resolved, 1 partial (decode delta formula summarised), 0 unresolved, 2 originally unnecessary (padding helpers). Of the 16 later flags, 15 were false positives.
- **Correct:** schedule, layer-to-layer link, stream mix, PLE gate, indexer pooling, scoring and selection, DeltaNet prefill and decode, vision.
- **Remaining defects:** V reaches the cache node only through the RoPE node (edge n35→n37 missing; "rotated K and V" wording); the combine formula is implicit; attention scale, PLE projection widths, gate/up order, untied head and (1+w) norms are unstated.
- **Regression:** the Q/K/V split citation was lost.
- **Unavailable:** MTP (its code was not in the evidence) and the router default.

**Tooling changes.**
- **Validator:** tensors sharing a cache write and shape now need distinct roles from name aliases; a duplicate key such as `qsa_kv_cache_keys_copy` is rejected.
- **Detector, general rules:** a stated layer base or a 0-based range satisfies the numbering rule; named or prose-cited callees count as covered; line-level coverage applies only to citations of ≤12 lines; the layer link can be stated.
- **New dataflow rule:** a node reading a variable last assigned in another node's narrow citation must list it as input. On the corrected draft it flags the V edge, n08's citation, the reverse-embedding input and one borderline loop output.
- **Tests:** 44 pass with tests/test_gemini_draft.py.

**Verdict:** accurate enough as the structural source for 6D.6E. It is not granular enough on its own: 3–6 operations sit in single nodes. YAML needs a splitter that requires a line per operation, the V-edge and combine items as errors, and MTP excluded until its code is in the evidence.

**6D.6E evaluation specification.** In ignored build/6d6/evaluation/Qwen4-35B-A3B (MANIFEST.sha256 a153f191…b69); it is never sent to a generator.
- **Contents:** a canonical graph of 69 ops (8 more for MTP when its code is supplied) with evidence windows, dims, order chains, conditions and 8 cache states; canonical kinds mapped to ArchWatch operations, where `null` marks a new type needing review; 31 invariants (blocking, major, minor); 56 negative mutations and 10 accepted variants.
- **Matching:** by kind, scope, dims, citation window and facts, never by name or node count. Declared fusions are expanded; dependencies are checked by path, so V through RoPE fails. Unverifiable on a blocking invariant blocks admission. Evidence that was not supplied is excluded from recall, and claims about it count as unsupported.
- **Anchor coverage:** the corrected Hydrogen draft cites code for 67 of 69 ops (blind: 66).
- **Recommendation:** decompose the text and vision paths deterministically from those citations, the pinned code, config and headers, verifying Gemini's prose facts with the invariants. Send one targeted Gemini request only for MTP, after adding its code to the packet. New kinds need human review.
- **6D.6E initial offline milestone.** (Historical record: the `tools/lab_*.py` tools, `tools/check_lab_preview.py` and `tests/test_lab_eval.py` named here were local-only, never committed and have been retired; the commands cannot be replayed from a clean checkout.) Run .venv/bin/python tools/lab_decompose.py build/lab66/qwen-correct-gemini-4-hydrogen-1798661808317033000/0.json then .venv/bin/python tools/lab_eval.py. Requires the local evaluation pack and two digest-pinned raw inputs copied from sources (tensors.json and tf/modeling_layers.py) into build/lab66/qwen. The later manual illustration was developed with reference knowledge. build/6d6/dataflow.yaml is research-only. The corrected draft supplies anchors and claims, the pinned Python supplies function-local expression graphs. All 69 evidence windows intersect source operations. Selected path checks cover RoPE bypass, both residual joins, conditional router division, schedule and MTP fusion. Header recount 56,823,261,808 stored floating parameters, BF16 cache growth 21,120 bytes/token amortized excluding fixed state.
- **Verification boundary.** tests/test_lab_eval.py exercises 56 canonical mutations and accepted variants represented as normalized declarations, plus renamed operation matching. These are local controls, not an end-to-end score. Source parsing is static and does not fully model side effects or control flow. The initial plan was to lower local expression graphs into typed operations with explicit ports, evidence and layer scopes. Verify all invariants and cross-function paths independently, including MTP selection and sharing, before Reader YAML or a preview. Flash comparison still deferred. No API calls or catalog edits.

**6D.6E manual Qwen4 comparison only.** Qwen/Qwen4-35B-A3B at c93e56b88723044caa5fb44d752795e41f7a0cc8 is preview-only. The publication hold and 47 approved records remain unchanged.

- Run `tools/lab_preview.py` with the project Python and the frozen draft, evidence and approved build present. The additional pinned Transformers files are configuration_qwen4_moe.py, candidate_generator.py and conversion_mapping.py. The tool writes `build/previews/qwen4-lab/Qwen4-35B-A3B.yaml` and a packaged site. Serve with `tools/preview_release.py --serve qwen4-lab --port 8784` and run `tools/check_lab_preview.py`.
- The corrected Hydrogen response supplies claims, anchors and cache states. Static source graphs and hand-authored Qwen4 recipes supply the detailed operations, edges, ports and examples. The qualification compiler uses the catalog model compiler and attaches the hybrid diagram locally. The YAML requires this compiler. This pilot does not demonstrate autonomous YAML generation or authorize release.
- Correction after audit. The original preview imported the evaluator and checked known answers. Its positional mapping did not establish 69 + 8 semantic matches. The manual renderer now runs separately. Run `tools/lab_verify.py` afterwards. It checks headers, display IDs and selected wiring, then compares the serialized illustration against canonical requirements. It exits nonzero with `build/6d6/strict-report.json` because semantic types, shapes, conditions and other fields are missing or incompatible. Differences are not an accuracy score.
- Offline `tools/lab_replay.py` uses neither illustration nor rubric. It slices local expression dependencies from both pinned Hydrogen drafts into build/6d6/replay. Qwen4 had 52 claims and DeepSeek-V3.2 had 56. Two claims in each lacked a fully contained expression. The 55 focused tests passed. Next derive typed operations and cross-function edges from the slices, resolve missing evidence including MTP and run independent semantic matching before changing the illustration into an automated preview. Diagram routing, Finder, Compare, profile and example issues remain open.
- All 1,466 tensor entries across 33 headers match the inventory. The 31 MTP tensors map to one QSA block, separate token and hidden projections and a dedicated mixer. The draft uses the four streams before the final mix and shares the embedding and output head. The additional meaning of `mtp.hybrid` remains unknown. Verification was static, with no inference, publisher code execution or further Gemini calls.
- Stored floating parameters total 56,823,261,808 including 858,624,768 MTP. The main count includes 63,744 padded lookup parameters. Active text parameters total 3,323,425,920 excluding input embedding, lookup, vision and MTP. BF16 cache growth averages 21,120 bytes/token plus 65,048,592 bytes of fixed state per sequence, excluding speculative decoding and workspace.
- Two builds matched byte for byte for YAML, Reader and Compare. Desktop and mobile checks cover Finder, Reader, Compare and Memory. Review novel operations before any promotion. Generalization and Flash evaluation remain separate research questions.

### Release comparison with the three owner-supplied Gallery diagrams

- DeepSeek-V3.2 retains three dense layers then 58 routed layers with indexed latent attention, eight selected experts and one shared. Its 671.878B main and 37.477B active counts use exact shapes.
- Qwen4 combines 30 DeltaNet layers with 10 sparse layers, four gated streams and a layer-two n-gram table. The 35B name excludes the 20.48B table. The 56.823B stored count includes MTP. The cache contract accounts for dilated history, compression tails and index growth.
- Inkling uses 6 + 12 × 3 + 6 visits. The middle layers restart from the saved boundary with messages from the previous pass. Output width is 200,058 despite 201,024 stored rows. The Gallery's 3.4B and 5.4B figures differ from our 3.456B unique and 5.696B repeated counts including vision and padded tables. Drafter tap timing and accelerated paths remain uncertain.
- Rebuild with the release checklist. Snapshot fingerprints cover the graph and kind labels. Frozen research scores below describe the historical experiments.

### 6D.6E automated generator

**6D.6E.4 freeze.** Read-only working-tree snapshot in `build/6d6e4/generator`, including untracked generator modules. FREEZE.sha256 digest `1cdc5891a2483fc47838bc0199894c9fd05278a7d12a3194f41164d128540198`. Verify before replay. Owner selected CSV rank 15, `thinkingmachines/Inkling-2-Mini`. Use cached revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` for both sides (see selection.json). Prior discovery, tensor collection and family naming support mean this tests a new generator target with some prior exposure. First Hydrogen request returned HTTP 503. The byte-identical retry completed (STOP). Request SHA-256 7ba7e3ca15bfae6464951c36092f09e16473dc02e47a3c08bc38fbffe7bb271a. Both were reserved in the quota ledger. Verified read-only manifests in build/6d6e4/first (2acbdc713811148e6d16bcfac73e16babb21b9acc0efdf3e4d3eabfae81b9113) and retry (bb6d75e8693fead73182690e8d36acb30fed5a061e803773a473933c5fa4eaa2). The first valid response is retry/response.json (53 nodes, 7 states, 6 unknowns). The unmodified generator exited at arch_generate.py:103 with no matching layer stack, before YAML. Compare the draft and failure separately against the frozen independent packs. Retain these artifacts intact for comparison. No reference files used in generation.

**6D.6E.5–7 — offline analysis after the blind trial.** The .4 failure remains the blind result. This is a development replay after seeing the independent review. The local packet adds copies of pinned raw vision modeling and config sources, cache code, conversion mappings and separate main and MTP headers from the source archive. It retains the frozen response. The generator has no access requirement for a scoring pack. The integration test loads the evaluation YAML separately after generation. All five original manifests verify with full file coverage. The loose retry script equals retry/runner.txt. The loose blind.py was outside the freeze and its later SHA-256 is f6e84eda6bfeeec31416480d73f8f0a8fb9e666c90166f093930695639533d31. This cannot establish its original contents.

Run `.venv/bin/python tools/arch_generate.py build/6d6e4/analysis/packet.yaml build/6d6e4/analysis/trace.json --analysis` in this checkout. Local evidence and results are ignored. Two runs produced identical JSON.

- **.5 Constructors.** arch_ir interprets a subset of configuration assignments, nested lookups, aliases, tuple-key class dispatch, starred tensor dimensions, inherited embeddings and casts without importing publisher code. All 24 physical decoder layers resolve. The separate vision model resolves from its supplied source.
- **.6 Visits.** arch_visits expands the prefix, three visits to the middle slice and suffix into 48 visits. Zero-based visits 18 and 30 restart at output 5. Their message inputs come from block outputs 11 and 23 respectively and previous pass outputs 17 and 29. Each repeat uses four gates and a separate cache slot per layer. The trace records attention, MLP and final block histories. Changing the slice and pass count changes the trace. Mutations to restart messages and cache ownership fail. Reader generation explicitly refuses this schedule until cross-pass rendering exists.
- **.7 Accounting.** arch_account reconciles packed expert banks against constructors, excludes quantization metadata and mapped buffers, and separates vocabulary padding. Main 26,388,638,208 including vision 318,256,128. Separate MTP 317,897,872. Stored 26,706,536,080. Unique active 3,456,281,088 including vision and padded embeddings/head under the frozen convention. Each extra pass adds 1,119,951,360 active uses, giving 5,696,183,808 including repeats. These counts do not measure runtime. BF16 K/V grows at 196,608 bytes/token through 1,023 retained positions then 32,768 bytes/token. Four FP32 convolution slots per visit add 5,111,808 fixed bytes. All seven reference context totals match. Draft state coverage remains incomplete. The static state merges widths, the decode write updates existing storage and router bias belongs to the module. The state report never allocates from Gemini labels.
- **Limits.** The interpreter supports the observed source idioms and field conventions. It does not resolve arbitrary Python, architectures, quantizers or cache implementations. Only MTP storage is verified here. The Qwen4 and DeepSeek qualification YAML files regenerated byte-identically. Production checksums match. No Gemini requests or production edits.

**6D.6E.5–7 follow-up audit.** Reproduced three incorrect cache ownership acceptances on copied packets. The lab now checks offset forwarding, reaching assignments at K/V writes, and the actual static and dynamic helper arguments for convolution reads and writes. Visit failures surface directly. Dtype follows the tensor at the write. Retention follows the non-recording cache update suffix. Static-only cast removal leaves 2,686,976 convolution bytes, removing both casts gives 2,555,904, and retaining kernel minus one gives 3,833,856. These are static estimates of retained state, excluding allocator overhead. Alternate prelude histories are recorded for scoring. Renaming the block history preserves the trace.

The local analysis packet now includes hashed hf_quant_config.json and upstream URLs for both headers, the conversion mapping and the cache implementation. These are local pinned copies, with no new upstream retrieval. Per-bank checks bind serialized weights to constructor dimensions and validate group format, scales and auxiliary metadata. Vocabulary padding is config-derived. Loop defaults are labelled separately. Extra-pass figures count repeated decoder layer weights only and exclude the model-level message queries (110,592 parameters). Original counts still match. Tests cover malformed layouts, format relabelling, metadata, lost offsets, misplaced casts, retention and specific visit failure messages. The two earlier YAML files remain byte-identical.

Scope remains limited to supported AST and cache API patterns. Some attribute, keyword and helper names still matter. The tracer does not certify arbitrary Python, runtime allocation or semantic correctness of every possible message history. No live requests, publication or release changes.

**6D.6E.8 correction.** Two earlier requests returned HTTP 503. A revised request added processor and conversion evidence, full quantized group membership and typed restart producers. Hydrogen returned STOP after 194.6 seconds. Frozen exchange under build/6d6e8/typed, request 697db2e61a9ed357d7c2c2cc162cdfae3d338c08dc7dad3c3dab7952792f627c. Local quota ledger reached 15. The one-day dashboard showed 0/20. Preserve the five-call reserve. No further requests needed to review this result.

**6D.6E.11 — Local qualification after evidence review.** The generated Reader adds the pinned image processor to the pixel and grid inputs, derives tiling from the processor and vision configuration, and recognizes class-token insertion by indexed writes into a repeated learned prefix. These rules support the observed static code patterns. The processor uses its declared defaults. No publisher code is executed.

Replay from the project root with the existing ignored evidence and project Python.

```sh
b=build/6d6e9
.venv/bin/python tools/arch_image.py "$b/packet/packet.yaml" build/6d6e8/typed/inputs.json "$b/packet/extended.yaml"
.venv/bin/python tools/arch_generate.py "$b/packet/extended.yaml" "$b/generated/inkling-2-mini.yaml"
.venv/bin/python tools/arch_evidence.py "$b/packet/extended.yaml" "$b/generated/inkling-2-mini.yaml" "$b/evidence.json"
.venv/bin/python tools/arch_eval.py "$b/eval.json"
.venv/bin/python tools/arch_preview.py --name inkling-reader --replace --packet "$b/packet/extended.yaml" "$b/generated/inkling-2-mini.yaml"
.venv/bin/python tools/preview_release.py --serve inkling-reader --port 8795
```

The unmodified frozen criteria give 54/70 operations, 24/26 invariants and 9/15 required paths. Three blocking operations and six paths remain unmatched under those literal criteria. Separate review of call sites, definitions and the adjacent normalization line accounts for ten more operations. The remaining six are the token-ID root and five optional drafter roles without distinct matches. All 15 continuous paths and all 26 invariants pass after review. No forbidden path was detected. All four port checks, nine numbers and sixteen cache figures agree. The CLI fails on outstanding adjudicated gaps. N25 now removes the two supported rotary operations from the vision verdict. N29 compares the serialized causality claim and its citation against a separate static check of the pinned configuration and both attention dispatch branches. All 30 mutations change a passing baseline to failure for the intended reason after review, 28 under frozen criteria alone.

Two hash seeds reproduced the saved YAML (d068214f…). Six manifests verified. Qwen4 and DeepSeek regenerated byte-identically. Chrome checks covered Finder, Reader, Compare and Memory at 1440, 390 and 320 px. All 47 existing records and colours stayed identical. Production checksums matched. No new Gemini calls. Owner review remains necessary before publication, including the preview-only renderer and placeholder publisher icon. Target tap input versus output remains unknown, and accelerated drafter branches remain outside the portable trace. This result does not establish blind generalization.

**6D.6E.9–10 — Reader YAML, 48-model local Reader and serialized evaluation · implemented, not qualified (local, unpublished).** Supersedes the visit explorer (`tools/visit_preview.py`, `build/previews/arch-visits`) and the diagnostic `visit_score.py` result, which remain as history. Nothing here is published, the catalog, holds and release checksums are unchanged, and no Gemini requests were made.

*Generation.* `tools/arch_generate.py build/6d6e9/packet/packet.yaml build/6d6e9/generated/inkling-2-mini.yaml` (ignored build files). The packet is the 6D.6E.4 analysis packet plus six SGLang sources at 2723d52 with URLs and SHA-256 (`build/6d6e9/packet/sglang`). Lowering lives in `arch_stack.py` (repeated stacks, explicit block residuals, block-history appends, loop save/restart/cache-offset nodes, cross-pass messages and gated inputs, vision, output with head and softcap, an execution block and 144 per-owner cache states), `arch_draft.py` (drafter instantiated statically from SGLang code, entry methods walked def-use, masking evaluated from the SGLang config builder) and `arch_semantics.py` (name-agnostic kinds and contracts from structure and callee code). The Qwen4 and DeepSeek recipes were removed (`arch_contract.py`, the DeepSeek label override); Qwen4 still scores 75/75 operations and 31/31 checks, DeepSeek 36/36 anchors, all numbers equal. Generic instantiator and tracer additions: explicit `Base.__init__(self)`, C3 method order, class attributes, module-building helper methods, imported names, tensor-parallel layers, `ACT2CLS`, inherited weighted forwards, Transformers' `get_input_embeddings` default, learned operands through views, attention keyword roles, tensor-index gathers and widening reshapes, first-definition file mapping. Two processes with different hash seeds write identical bytes (`4315d96d…`).

*Evidence.* Every node cites pinned code; 535 citations, the widest 17 lines. `tools/arch_evidence.py` derives source ranges from instantiation and tracing and compares them with the hand-picked 6D.6E.8 ranges (`build/6d6e9/evidence.json`). `inkling_review.py` validates previous-pass edges against traced message builders and restart sources instead of a name substring. It now flags Hydrogen's three such edges with the traced reason.

*Drafter.* 3 layers, all non-causal within a block (SGLang `configs/inkling2.py` sets `is_causal=False`; `dflash.py` 159–165 maps it to encoder attention), windows of 1024 on draft layers 1 and 3, block 8 with 7 drafted tokens, mask token 0, taps at visits 6, 24, 42 and the final normalized state, Markov RNN head folded into the shared LM head. 317,897,872 parameters reconcile with the MTP header. Uncertain: whether a tap reads a visit's input or output (target capture code is not pinned). 29 accelerated or unresolved branches follow the portable path and are listed.

*Preview.* `tools/arch_preview.py --name inkling-reader --packet build/6d6e9/packet/packet.yaml build/6d6e9/generated/inkling-2-mini.yaml` (the preview renderer module then at `tools/arch_stack.js` moved into `reader/diagram/stack.js` at release `66dd8f3`; the `--renderer` flag is no longer needed), then `tools/preview_release.py --serve inkling-reader --port 8795`. The approved inputs compile as released; the 47 approved Reader records and colours are identical. `tools/arch_stack.js` is preview-only: explicit-residual branches draw no extra Add or arc, looped groups say "3 passes", generated single-layer captions keep their first word. A neutral placeholder glyph stands in for the publisher icon the catalog lacks. Checked in Chrome at 1440, 390 and 320 px: Finder search, Overview, Reader (input with vision, layers, loop state, output, draft model), worked examples, source links, Compare and Memory, without console errors or horizontal overflow.

*Evaluation.* `tools/arch_eval.py build/6d6e9/eval.json` reads the frozen pack after its manifest check. Types and scope come from the serialized op and kind or from the static trace at the cited lines, never from labels. Generated YAML: 52/70 operations under the frozen criteria (blocking 25/28, major 13/16, minor 14/21 with 5 optional absent); 10 more are adjudicated with code evidence (call site versus definition, call-path frame, a one-line-off ln2 window). 23/26 invariants pass; VIS-01 (CLS insertion drawn as a scatter into a CLS-filled buffer), VIS-02 (image preprocessing not generated) and EVID-02 fail as frozen. EVID-02 is adjudicated as passing from the pinned SGLang code. Required paths 9/15 frozen, 14/15 adjudicated; no forbidden path; all four port checks; 9 numbers and 16 cache figures exact. All 30 negatives fail; 28 for the frozen reason, and N25 and N29 mutate invariants already failing in the baseline. Hydrogen, scored by the same procedure: original 17/70 (1 invariant passes), corrected 5/70 with raw citations and 26/70 repaired (4 pass), 1/15 paths each.

*Historical follow-up, superseded by 6D.6E.11.* Generate image preprocessing and type the CLS insertion, then re-score. Review the preview renderer addition and the placeholder icon before any release decision. Qualification and publication need owner approval.

**Prior pilots.** The two local pilots cover Qwen4-35B-A3B and DeepSeek-V3.2. No new Gemini requests. The original 6D.6E.4 protocol required a new model chosen by the owner. Freeze the generator before seeing its reference. Keep the publication hold and existing release rules. Cleanup of the older lab tools belongs to 6D.6E.5.

**6D.6E.1 — verification.** `arch_score.py` and `arch_checks.py` read the saved YAML and its provenance separately from generation. A failed numerical comparison, missing type, failed or unresolved invariant, incorrect source pin, invalid dependency or bad draft path causes a nonzero exit. The preview builder also regenerates from the trusted packet and requires byte-identical YAML and equivalent provenance. This catches drift independently of the selected semantic checks. Reproducibility alone cannot establish correctness.

- Qwen4 has 75 main operation targets including separate stream roles for attention and experts. All 31 implemented static checks passed for this packet. Type and source overlap are coverage indicators. Semantic checks include Q/K versus V routing, stream projections, grouped selection and tail behavior, stage paths, conditional routing, state shape and dtype, and cited expressions. The checks are specific to the pinned inputs. Several use source signatures or expected wording and need review on revision changes.
- DeepSeek covers the 36 approved implementation anchors and agrees on the released numeric controls. This is a different benchmark from the Qwen4 invariants. MTP is checked separately for each.
- Negative tests include zero cache growth, contradictory sparse selection, wrong dimensions, wrong state bytes, missing draft edges and tensors, wrong sharing and bad source links. The two known false acceptances now block.

**6D.6E.2 — optional MTP.** `arch_mtp.py` selects one of two supported single-layer contracts, verifies tensor layouts and the full parameter difference, parses the supplied source as data and emits the optional branch inside Output. The templates supply display text and the supported wiring patterns. No publisher code runs. The Qwen4 packet adds Transformers modeling_layers, candidate_generator and conversion_mapping at ecff27c. It checks 31 draft entries, 858,624,768 parameters, four pre-mix streams, separate projections and shared embedding/head. The DeepSeek packet uses the locally cached vLLM deepseek_mtp implementation at 2a092f0. It checks 1,571 entries including scales, 13,477,385,728 parameters excluding scales, concatenation followed by projection, and the stored draft embedding and head. The decoder block is one summarized step. Speculative cache and actual inference are outside this static check. The separate meaning of mtp.hybrid remains unknown.

**6D.6E.3 — local rendering.** `arch_examples.js` supplies preview-only examples, GR Read and GR Write labels, and narrower responsive layouts. The generated profiles distinguish capabilities from memory. (The DeepSeek "MLA + DSA" label override was removed in 6D.6E.9 as a model-specific recipe.) Chrome regression covers Reader, node examples, Finder and Compare at 1440, 390 and 320 pixels. The Qwen preview adds a 48th entry. The DeepSeek comparison replaces its approved counterpart locally and preserves the other 46. The generated DeepSeek cache covers the reference runtime only. Qwen4 uses 21,120 B/token and 65,048,592 fixed bytes. The production linear-attention validator still lacks its reviewed cache contract.

**Reproduction.** Use project Python. The ignored packets under build/6d6/packets and their pinned sources, existing Hydrogen drafts, evaluation pack, reference and release build are needed locally. The drafts supply descriptions and, for Qwen4, state declarations checked against the pinned implementation. `arch_ir.py`, `arch_trace.py`, `arch_lower.py` and `arch_semantics.py` handle static generation; `arch_stack.py` and `arch_draft.py` add repeated stacks and drafters (6D.6E.9). The earlier lab illustration is superseded.

1. Run `tools/arch_generate.py build/6d6/packets/<key>.yaml build/6d6/generated/<key>.yaml` for qwen4-35b-a3b and deepseek-v3.2.
2. Run `tools/arch_score.py qwen <yaml>` or `tools/arch_score.py deepseek <yaml>`.
3. Run `tools/arch_preview.py --name arch-qwen4 --replace <yaml>` or `tools/arch_preview.py --name arch-deepseek --replace <yaml>`.
4. Serve each with `tools/preview_release.py --serve <name> --port <port>` using 8791 and 8792 respectively. Run `tools/check_arch_preview.py` and the focused tests under tests/test_arch_generate.py, test_lab_eval.py, test_lab_preview.py, test_qwen_lab.py and test_gemini_draft.py.

**Historical pilot.**

Gemini 3.6 Flash with high thinking, a report PDF and pinned code found the Lightning Indexer without a name hint. Its structured draft matched 17 configuration integers and described 38 nodes and 51 edges. Missing query scaling, residual connections and decode behaviour prevent admission. Repair attempts timed out or returned 503. Local evidence is under ignored `build/gemini6d2/` (draft.yaml and REVIEW.md). No automatic calls.

Test repeatability before integrating a provider.

1. Version a closed JSON schema for nodes, edges, dimensions, execution stages, evidence spans and explicit unknowns. Derive stable IDs and canonical YAML locally.
2. Validate source locations, shapes, dependencies, prefill/decode and residual paths against pinned code and headers. Schema compliance alone cannot prove these claims.
3. Run the same blind task at least three times. Compare normalized graphs and evidence, recording missing edges, contradictions, latency and quota failures.
4. Retry only the failed fields with a bounded patch. Recheck the entire graph. Preserve unresolved drafts separately from approved models. Keep approval for new components and publishing.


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
uv run --frozen python tools/check_routes.py
```

Phase 6E.0 commands ([docs/automation-6e0.md](docs/automation-6e0.md)): `ARCHWATCH_REQUIRE_EVIDENCE=1 uv run pytest -q` requires every local evidence file, `ARCHWATCH_REQUIRE_SHARED_QUOTA=1 uv run pytest -q tests/test_quota.py` exercises the shared ledger on a temporary PostgreSQL, `tools/historical_gemini.py` replays the frozen DeepSeek comparison, `tools/regeneration_matrix.py` regenerates the builder cases and `tools/check_preview_models.py build/previews/<name>/site <ids>` checks generated entries in a preview.

PR verification runs public checks. Only trusted main runs fetch gated evidence with HF_TOKEN and run the full suite. Record the tested SHA and distinguish local, PR, main and deployed state. A green PR alone does not establish gated coverage. Deployment is manual.

When a phase closes, update the top checkpoint and completed-work table with the commit, checks, unresolved issues and release state. Mark finished tasks and name the next concrete deliverable. Keep proposals separate from approvals.
