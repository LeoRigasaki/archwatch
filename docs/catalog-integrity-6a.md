# Phase 6A · Catalog integrity, removal and evidence recovery

**Reviewed release inputs.** [Current 46-model matrix](architecture-coverage-46.csv) · [Roadmap](../PHASES.md). The six removals and Kimi source alignment are intentional. Publication requires a separate decision.

The [audit](architecture-audit.md) and its CSV stay as the record of the 52-model release at `82ba165`. This page records what changed after it. Regenerate the current matrix with the commands under [Reproduce](#reproduce); it is written to `build/coverage.csv` and is not committed.

## Decisions

1. **Six models removed by product decision on 2026-12-28.** No replacements. Each is excluded by exact ID; other checkpoints from the same publishers are unaffected.

   | Removed ID | Former palette index |
   |---|---|
   | `Aleph-Alpha/Bienenelfe-Mini` | 0 |
   | `PaddlePaddle/PaddleOCR-VL-1.8` | 4 |
   | `RecursiveSI/flint-v1.1` | 16 |
   | `baidu/Unlimited-SVG` | 17 |
   | `microsoft/Aion-1.0-Instruct-2.3B` | 34 |
   | `openbmb/MiniCPM5-15B-A2.5B` | 49 |

2. **46 models retained**, listed exactly in [`reader/release.json`](../reader/release.json) `models`. That list is the release gate: 52 historical IDs minus exactly these six, nothing added. The test suite derives the historical 52 from the committed audit CSV and proves the difference.
3. **Exclusion is policy, not deletion of history.** `reader/release.json` `excluded` holds each removed ID with date, phase and reason. Historical records in `data/models`, `data/seen.json`, retired generated diagrams and recovered branch reviews are kept unchanged.
4. The [reviewed page hashes](../reader/integrated/checksums.sha256) cover the retained catalog and canonical Kimi revision.
5. Both Kimi-K3.1-Pro views use c51ef07. Keep the previous pin only for the equivalence test.

## Where exclusion is enforced

| Path | Behaviour |
|---|---|
| `reader/catalog.py` `load_catalog` | Refuses any catalog entry, base or generated, whose ID is excluded. Applies to every build mode. |
| `reader/release_policy.py` `check_membership` | Refuses excluded IDs, duplicates and any set other than `models`. Used by `tools/release.py` for both Reader and Compare, and by `tools/coverage_audit.py`. |
| `tools/discovery.py` | Reports an excluded ID as "excluded from the catalog by decision (2026-12-28)" before any other rule. Discovery remains read-only. |
| `reference_pages.py` `inventory` | An excluded ID is neither published in the reference archive nor listed as held. Policy is read with the code, not from the data root. |

Re-admission requires a new reviewed decision that removes the ID from `excluded` and adds it to `models`.

## Counts are derived, membership is exact

- Candidate size comes from the data: `tools/check_release.py` compares the Compare page's IDs with the built records and cycles over however many there are. `tools/check_diagram_parity.py` takes `--removed` and requires `baseline − candidate` to equal exactly that set before comparing retained models by ID.
- Release membership is still exact. `check_membership` compares the sorted ID list with `reader/release.json`; adding a 47th ID to discovery or a generated catalog cannot qualify it.
- Wave history tests no longer assume 25 base entries. They assert relative growth over the current base catalog. One fingerprint test now expects 788 Reader layers, which is 973 minus the 185 layers of the six removed base entries; the arithmetic was checked against the catalog at `82ba165`.

## Colours

`reader/integrated/palette.json` is a stable registry keyed by model ID. Each model has a permanent `index` and the four shades it renders with. Shades come from a golden-angle hue step with fixed saturation and four lightness levels, so the generator reproduces every registered colour exactly. DeepSeek-R1 and Kimi-K2-Base keep their reviewed overrides (`override: true`).

- Removed models move to `retired`. Their indices are never reused.
- A model that is not registered receives the next free index from `next_index` (now 52), in sorted ID order, without editing the registry. Adding or removing models cannot recolour an existing one.
- `model_colours` refuses duplicate IDs, an index reused across registered and retired models, and any duplicate colour (full tuple or darkest shade).
- `tests/fixtures/palette-52.json` preserves the 52-model palette. Tests require every retained colour to equal it, and the additions and removals to leave the others unchanged.

## UI impact

No redesign. In the candidate the only visible differences are: the six models are absent from search, rankings, pickers and the reference archive; counts follow the data; and links to a removed or unknown model say so.

- Reader `#model=<unknown>` opens the default model under a status line: "This link names `<id>`, which is not in the ArchWatch catalog. Showing `<default>` instead." The page never shows a removed model's identity on another model's diagram.
- Compare names unknown IDs in a notice, keeps any valid side, and clears the notice on the next selection.
- Both notices are in the site branch only. The portable standalone export (`reader/build.py`, classic branch) is unchanged in code. Its default output now embeds 19 base models instead of 25, because the six were base entries in `reader/catalog/archwatch.yaml`.
- Offline verification pins the standalone build separately at `ff0ca36ea5fd710ede0c8eafe1644eb99ceed8d1bb7c553a1a0348bdbc82d826`. The core tests rebuild it before merge. The MLA/MoE and popular suites check the union of base and additional IDs (23 and 32 models respectively).

## Evidence recovery

Method: exact 40-character revisions only. `hub.repo_info(…, revision=…)` refuses any other resolved commit. Tensor metadata comes from safetensors header range requests (8-byte length, then the JSON header); `_get` refuses a response that is not 206 or is not exactly the requested length. No weights, no remote code, no `trust_remote_code`, no licence acceptance. The Hub token is sent to huggingface.co only. Fixtures follow the existing policy: permissive files stored, others pinned by URL and SHA-256 in `sources.json`, modelling code never stored or executed.

| Checkpoint | Revision | Licence | Tensors | Result |
|---|---|---|---|---|
| LiquidAI/LFM3-1.7B-Base | `52affabf8b04f9e77dda82287582feff984472a0` | lfm1.0 | 286 | Recovered. Inventory identical to the one cached at `7bca503`. |
| moonshotai/Kimi-K3 | `0352df43ab9ad7b90c37b473adbcdda2d4a7a66b` | kimi-k3 | 497,220 | Recovered. Identical to the inventory cached at `f831ab6`. |
| moonshotai/Kimi-K3.1-Pro | `c51ef0766d2cef8b78c972f97710245f9866c939` (diagram) | kimi-k3.1-pro | 497,340 | Recovered. |
| moonshotai/Kimi-K3.1-Pro | `80aff651e9b2d2f5b9f70f92a0a7a77054418e16` (former profile) | kimi-k3.1-pro | 497,340 | Recovered. Same blob as `c51ef07`, stored once under `tests/fixtures/blobs`. |

`reader/hybrid_oracle.py` `inventory` checks each whole checkpoint independently of `src/archwatch/weights.py`. It checks every expected tensor's shape and dtype, and that per-layer tensor counts cover the schedule. It also checks quantization format and scale shapes, and requires the components to sum to the total. MTP weights are refused, never folded into the main model. No Kimi-K2 or Kimi-Linear assumption is reused: the K3 KDA layout differs (for example `A_log` is `[128]`, `g_proj` is full rank) and is checked as found. *Correction (7A.3, 2026-12-29): checking the stored `[128]` as found missed that the pinned `modeling_kimi_linear.py` allocates `A_log` with `num_heads` = 96. The conflict is now recorded in [conflicts.yaml](../reader/evidence/conflicts.yaml) and held; the stored count and published total are unchanged.*

### Parameter reconciliation

Oracle, `weights.count` and the catalog agree exactly. Counting convention 2 is unchanged.

| | LFM3-1.7B-Base | Kimi-K3 | Kimi-K3.1-Pro |
|---|---|---|---|
| Stored = headline total | 1,728,801,536 | 2,779,931,837,184 | 2,780,110,363,392 |
| MTP | 0 | 0 | 0 |
| Text model | — | 2,779,484,478,208 | 2,779,663,004,416 |
| Vision tower | — | 447,358,976 | 447,358,976 |
| Active | dense, not published | 104,189,614,848 | 104,368,141,056 |
| Active non-embedding | — | 103,015,209,728 | 103,193,735,936 |
| Schedule | 13 conv, 6 full, 5 sliding | 24 MLA, 69 KDA | 24 gated DSA MLA, 69 KDA |
| Head | tied | untied | untied |

- LFM3: embedding 262,144,000; ShortConv 218,290,176; FFN 1,132,462,080; attention 115,706,624; norms 196,608 plus final norm 2,048. Full and sliding layers have identical tensors; the window comes from config only.
- Kimi-K3: routed experts 2,722,740,830,208 (896 experts, 16 active, MXFP4). 247,296 uint8 scale tensors are excluded from parameter counts. Two shared experts are stored fused at width 6,144, consistent with the catalog's shared-expert fields.
- Kimi-K3.1-Pro adds 120 DSA indexer tensors that match `dsa_config` (32 heads × 128, top-k 2048).

### Counting policy and evidence limits

- Convention 2 counts active parameters during text decoding. Vision encoding and projection are separate. Quantization scales count toward storage only.
- Kimi-K3 routing is confirmed from pinned `modeling_kimi_linear.py` text: sigmoid scores, bias used for selection only, no group step, top-16 of 896, renormalised weights, latent down and up projections around the experts, shared experts added unweighted.
- **Kimi-K3.1-Pro has no modelling file at either revision.** Its routing and DSA semantics are unverified against pinned code. Shapes match the config; behaviour is not proven.
- Attention-residual mixing tensors (`self_attention_res_proj`, `mlp_res_proj`, block size 12) are shape-checked only.

### Kimi-K3.1-Pro revisions

`80aff65` (2026-11-25, former profile) is the parent of `c51ef07` (2026-12-17, diagram and current head). The only change, "Merge consecutive text content parts in encoding_k3.py (#25)", edits the tokenisation helper. Config, README, index, configuration code, file list, licence and all 96 shard headers are byte-identical, and a test asserts it.

**Classification — equivalent architecture.** Both profile and diagram now use `c51ef07`. Compared with the reviewed 46-model candidate, only the full revision string changed in the HTML (86 occurrences in Reader and one in Compare). For parity tests use a temporary baseline copy with only that full SHA substituted.

## Portable evidence

The existing fixture and manifest system now also covers the 14 base models whose config and inventory were read only from a local cache. The new pins are the `RECOVERY` list in `tools/reader_candidate.py`. Every staged file and inventory was compared with the cache before acceptance and matched; the fixtures add about 315 KiB. The two gated checkpoints (gemma-3-1b-pt, Llama-3.1-8B) follow the existing gated fixture layout and stay out of the public source fetch.

`tools/coverage_audit.py` falls back to checksum-verified downloads in `cache/test-fixtures` for licensed configs. With the pipeline cache hidden and only those downloads present, it reproduced the same 46 rows with no differences.

| Coverage | Original (52) | After removal (46) | After recovery (46) |
|---|---|---|---|
| Config: cache only | 23 | 17 | 0 |
| Config: fixture · manifest · hybrid | 13 · 8 · 8 | 13 · 8 · 8 | 22 · 16 · 8 |
| Headers: missing | 9 | 3 | 0 |
| Headers: cache only | 14 | 14 | 0 |
| Headers: fixture · hybrid | 21 · 8 | 21 · 8 | 38 · 8 |
| Total, embedding and MTP recount match | 43 | 43 | 46 |
| Split revisions | 3 | 1 | 0 |
| Compiled · specialised diagrams | 29 · 23 | 29 · 17 | 29 · 17 |
| Implementation · link · unmapped code | 21 · 7 · 24 | 21 · 4 · 21 | 21 · 4 · 21 |
| Exact gold labels: draft · other revision · none | 8 · 2 · 42 | 8 · 2 · 36 | 8 · 2 · 36 |

"After removal" is the historical CSV restricted to the 46. Apart from the Kimi profile revision alignment and evidence columns of the 17 models above, every retained row of `build/coverage.csv` equals its historical row, including all config hashes. Header hashes for the 14 differ only by serialisation; the parsed inventories are equal.

This is coverage of inputs, not verification. Schedule and dimension agreement reuse the repository extractor, and agreement between two paths can share a bug. No label is human-reviewed. Twenty-one entries still lack a mapped implementation.

## Tests

- `tests/test_catalog_integrity.py`: exact removal and retention; no unrelated removals or additions; exclusions refused in catalog loading (every mode), membership, discovery and the archive; historical records kept; colours stable under additions and removals, retired indices never reused, duplicates refused; no fixed 52 in the build checks.
- `tests/test_recovered_evidence.py`: exact revisions and manifests; the independent oracle against the catalog and shard indices; revision equivalence. It also proves every base-catalog checkpoint has portable evidence. Negative cases fail closed: wrong revision, short SHA, corrupt checksum, missing layer or expert, truncated metadata, wrong dimension, unsupported quantization (format, packed dtype, scale shape), gated access errors, a whole-file response to a range request, MTP tensors, and conflicting schedule or expert counts.

## Reproduce

With authorized gated access, run from the root.

```sh
uv run --frozen python tools/reader_candidate.py fetch-sources
uv run --frozen pytest -q tests reader/checks
uv run --frozen python tools/release.py
uv run --frozen python tools/check_release.py
uv run --frozen python tools/coverage_audit.py
diff -u docs/architecture-coverage-46.csv build/coverage.csv
```

For proposed hashes, pass `--candidate PATH` to the audit. This derives the registry from the candidate YAML and verifies membership and both pages without requiring an old published index. The normal audit also compares the published registry. Use a separate checkout of 82ba165 for historical browser comparisons. Pass its site and the new site to check_diagram_parity.py and check_catalog_change.py with the six excluded IDs after `--removed`. Apply only the revision substitution described above to the historical copy.

## Claim holds

These limits apply to automation and claims of independent verification. They do not remove reviewed entries.

- Treat Kimi-K3.1-Pro routing, DSA and residual mixing as configuration or shape evidence until checkpoint-specific implementation establishes execution semantics.
- The matrix marks 21 entries without mapped code and four with links only. Require operation-level evidence before promoting them to implementation-verified status.
- Seven Qwen hybrid records annotate GQA with an output gate. The doubled projection validates dimensions only. Keep execution semantics on hold. Distinguish dense and expert widths for the five hybrid FFN fallbacks.
- The three recovered inventories have independent total checks. Cross-page agreement alone cannot certify all other active counts, runtime cache equations or specialized drawing dimensions. Require independent benchmarks before relying on those claims for new admissions. Preserve the 17 specialized diagrams until equivalent compiled representations pass review.
- All evaluation labels remain development material pending independent human review in 7A.
