# ArchWatch phases and research record

**Current checkpoint — 47 approved models.** The owner approved DeepSeek-V3.2 at `a7e62ac04ecb2c0a54d736dc46601c5606cf10a6` as model 47. Phase 6D.5 is complete. Phase 6D.6 is testing blind drafts in an isolated lab. No Gemini output participates in the release.

**Model selection is the owner's.** The owner chooses which real models ArchWatch investigates and adds, guided by their Sebastian Raschka gallery CSV (`LLM Architecture Gallery models - Popularity.csv`, 146 rows, SHA-256 `bc784b40aaa1c2005b0513ccd8423388664da1276cf3746d2778046c272522f6`, supplied separately) and their publisher preferences. Agents never select real checkpoints on their own, whether for testing, research, previews or admission. Regression tests use synthetic fixtures (`tests/synthetic_models.py`) and existing approved models. A new real-world experiment needs a model the owner named explicitly. Check the exact checkpoint against the CSV before building, and leave ambiguous variants pending. A listed publisher alone gives no approval; if the CSV is unavailable, pause new model builds. Temporary experiments do not leave evidence behind: when an experiment ends, its fixtures, caches and previews are removed, and only a short record stays here. DeepSeek-V3.2 is row 24. V2.1 stays read-only. Preserve the 46-model baseline, 25 holds and approval rules. Human benchmarking remains out of scope.

**Release state.** The 47-model build passed Reader and Compare checks at 1440, 390 and 320 px and all 86 local routes. Released `d48acce` to https://archwatch.vercel.app. All 98 live files matched the local build byte for byte. Chrome opened the homepage, finder, DeepSeek-V3.2 and Compare without page errors.

**Housekeeping.** Removed ten merged local branches, four merged remote branches and both benchmark previews. [Vercel configuration](vercel.json) disables automatic Git deployments on every branch. Release manually only with explicit approval. Homepage and finder approved. No new models or provider calls in this change.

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

- [ ] Run the [Gemini lab](#gemini-lab) protocol blind to the 6D.5 answers. Compare repeated structured drafts with the independently tested graph. Measure missing operations, unsupported claims and repair success.
- [ ] Permit only validated data and known drawing operations. Isolate proposals for genuinely new components. Test malformed responses, timeouts and quota failures. Known mechanisms must work without Gemini.

### 6E — Codex · Discord to GitHub Actions

- [ ] Implement the Discord commands above. Authenticate requests, dispatch immediately, deduplicate retries and report progress. Keep scheduled discovery optional.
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

To repeat manually with GEMINI_API_KEY in the environment, run `python tools/gemini_trials.py <pinned-paper.pdf> --send` (up to three hosted requests). Score the saved drafts offline with `python tools/gemini_review.py tests/fixtures/candidates/*DeepSeek-V3.2@* build/lab66/lite-<run>/*.json`. Quota, timeout and HTTP failures stop the batch.

Next, check operation-specific inputs and call sites, test bounded corrections on real failures and compare repaired results across runs. The offline patch helper limits edits to four flagged nodes and revalidates structure. Never publish a draft based on citation overlap alone.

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

PR verification runs public checks. Only trusted main runs fetch gated evidence with HF_TOKEN and run the full suite. Record the tested SHA and distinguish local, PR, main and deployed state. A green PR alone does not establish gated coverage. Deployment is manual.

When a phase closes, update the top checkpoint and completed-work table with the commit, checks, unresolved issues and release state. Mark finished tasks and name the next concrete deliverable. Keep proposals separate from approvals.
