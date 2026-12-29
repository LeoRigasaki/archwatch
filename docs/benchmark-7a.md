# Phase 7A evaluation

| Status | Result |
|---|---|
| Automated benchmark | Complete: 46 checkpoints, 344/344 field comparisons, importer controls held. |
| Independent AI review | Complete: 100% agreement across the evaluated 30 checkpoints (240/240 fields, 30/30 ordered schedules). |
| Evidence conflicts | One recorded: Kimi-K3 `A_log`, stored `[128]`, pinned code allocates `[96]`. Held. |
| Vocabulary safeguard | Enforced in 6B admission: all 46 pass, none newly held. Extra rows hold, missing rows block. |
| Human review | Pending. No label is signed. `human_review` stays null. |
| Next proposed phase | Human review of the frozen 30, then 6D. |

**46 checkpoints tested. Independent human accuracy remains unmeasured.** The evaluator reads the approved Reader and Compare exports and verifies membership, page hashes and agreement on published facts, parameters, layers and cache data. It computes expectations directly from [locked evidence](evidence-6c.json) without importing the production extractor. The inputs are shared with development. A consistent upstream error can pass both paths.

## Automated results

- 344/344 field comparisons matched with zero missing. Six dimensions per checkpoint cover depth, width, vocabulary, query heads, KV heads and head dimension. Input embedding shapes corroborate width and vocabulary, supplying vocabulary where absent. Another 44 values cover expert counts and active experts for 22 models.
- 24 of the 344 comparisons check the entire ordered layer sequence. For the other 22, the evaluator lacks an explicit supported sequence. These are unscored, so there is no blanket claim about every diagram or operation.
- 84 distinct checkpoint and mechanism pairs matched, with zero missed or extra within scope. This covers MLA, MoE and distinct layer kinds from explicit schedules. Runtime routing and residual behavior require separate evidence.
- 92/92 config and card links target the expected files at the pinned revision. Link correctness alone cannot establish that the text supports a claim.
- The [importer controls](../results/benchmark-7a-controls.json) replayed each checkpoint and tested a changed dimension and an unsupported operation separately. All 46 rejected both changes. 25 unchanged candidates remain held and 21 are eligible for review. These probes measure the shadow importer only. Publication stays closed.

The [machine-readable report](../results/benchmark-7a.json) contains per-model results and the label audit. Family groups use config model type. Each schedule counts once regardless of depth.

| Family | Models | Matches / checked | Wrong | Missing | Schedules |
|---|---:|---:|---:|---:|---:|
| deepseek_v2 | 1 | 8/8 | 0 | 0 | 0 |
| deepseek_v3 | 3 | 24/24 | 0 | 0 | 0 |
| gemma3_text | 3 | 19/19 | 0 | 0 | 1 |
| gemma4_text | 4 | 30/30 | 0 | 0 | 4 |
| gemma4_unified_text | 2 | 14/14 | 0 | 0 | 2 |
| glm4 | 1 | 6/6 | 0 | 0 | 0 |
| glm4_moe_lite | 1 | 8/8 | 0 | 0 | 0 |
| gpt_oss | 1 | 9/9 | 0 | 0 | 1 |
| kimi_k2 | 2 | 16/16 | 0 | 0 | 0 |
| kimi_linear | 3 | 27/27 | 0 | 0 | 3 |
| lfm2_moe | 1 | 9/9 | 0 | 0 | 1 |
| lfm3 | 2 | 14/14 | 0 | 0 | 2 |
| llama | 2 | 12/12 | 0 | 0 | 0 |
| mistral | 2 | 12/12 | 0 | 0 | 0 |
| mistral4 | 1 | 8/8 | 0 | 0 | 0 |
| muse_glimmer_text | 1 | 7/7 | 0 | 0 | 1 |
| native-mistral | 1 | 8/8 | 0 | 0 | 0 |
| nemotron_h | 1 | 7/7 | 0 | 0 | 1 |
| phi | 1 | 6/6 | 0 | 0 | 0 |
| phi3 | 1 | 6/6 | 0 | 0 | 0 |
| qwen3 | 2 | 13/13 | 0 | 0 | 1 |
| qwen3_5_moe_text | 3 | 27/27 | 0 | 0 | 3 |
| qwen3_5_text | 3 | 21/21 | 0 | 0 | 3 |
| qwen3_moe | 3 | 24/24 | 0 | 0 | 0 |
| qwen3_next | 1 | 9/9 | 0 | 0 | 1 |

## Independent AI review (7A.3)

A separate Claude session, started in its own folder with only the 30 blank forms and pinned primary sources, reconstructed every field. Its transcript shows no access to this repository, the site, caches or memory; it sent the existing Hugging Face token only to huggingface.co. The sanitized record is [evals/ai-review-7a2.json](../evals/ai-review-7a2.json), with SHA-256 provenance for the prompt, forms, outputs and the reviewer's scripts. Raw downloaded evidence, the scripts, the transcript and credentials are not stored. Every record has `human_reviewed: false` and no citation verdicts.

[tools/benchmark_ai.py](../tools/benchmark_ai.py) scores it against the reviewed release. The result is in [results/benchmark-7a-ai.json](../results/benchmark-7a-ai.json), kept separate from the human-review result, which `tools/benchmark_7a.py` still refuses to fill from unsigned forms.

| | All 30 | Calibration 20 | Reserved 10 |
|---|---:|---:|---:|
| Fields matched | 240/240 | 160/160 | 80/80 |
| Models with every field matched | 30/30 | 20/20 | 10/10 |
| Ordered schedules matched | 30/30 | 20/20 | 10/10 |
| Layer positions matched | 1,570/1,570 | 1,144/1,144 | 426/426 |
| Mechanisms missed / extra | 0 / 0 | 0 / 0 | 0 / 0 |

**Read this as 100% agreement across the evaluated 30 checkpoints.** It is not independently proven architecture accuracy, human validation or evidence of generalization to unseen architectures. Both sides read the same pinned configs and headers, so a publisher error would count as agreement, and every checkpoint appeared in development. The report includes one-sided exact binomial lower bounds (95%: 90.5% per model, 98.8% per field). Those assume independent, identically distributed trials. This cohort is curated rather than sampled and fields within a model are correlated, so treat the bounds as indicative only.

How the comparison scores:

- **Coverage and identity.** Exactly the 30 cohort IDs, each at the cohort revision and config SHA-256, and present in the release at that revision. Duplicates, omissions, extra models, signed records and citation verdicts are rejected.
- **Values.** The seven numeric fields compare exactly; booleans, floats, strings and non-positive values are rejected. The layer histogram must sum to `num_layers`.
- **Layer names.** The reviewer used its own names. A one-to-one alias table maps them to ArchWatch kinds (`sliding_window_attention`, `gated_delta_net`, `kimi_delta_attention`, `short_convolution`, `mla`); an ambiguous table or an unknown name is an error. Only 4/30 histograms match under the reviewer's own names.
- **Order.** Histograms ignore order, so the reviewer's written repeat rule is expanded and compared at every layer position.
- **Mechanisms.** Every listed layer type must appear under mechanisms. `mla` and `moe` are the only cross-cutting mechanisms; anything else must be a layer kind.
- **Missing versus wrong.** A null value is `missing_prediction`, a value without sources is `missing_evidence`, a value the release does not publish is `missing_reference`, and an unreadable schedule is `missing_evidence`. Only a disagreement is `wrong`.
- **Mutations.** Permanent tests change a parameter total, swap layer counts and reorder a schedule with the same histogram; each is detected. Validation uses explicit errors, so `python -O` cannot disable it.

## Evidence conflicts

The reviewer reported that Kimi-K3 at `0352df4` stores KDA `A_log` as `[128]` in all 69 KDA layers, while the pinned `modeling_kimi_linear.py` allocates `self.num_heads` = 96 elements (L486, L520–521). This is confirmed against the checksum-pinned source and recorded in [reader/evidence/conflicts.yaml](../reader/evidence/conflicts.yaml).

- **Stored tensor correctness.** The shape agrees with `linear_attn_config.head_dim` in every layer and is counted as stored. The published total, 2,779,931,837,184, is unchanged. Counting the implementation shape would lower it by 2,208.
- **Implementation compatibility.** Unverified. The pinned code cannot load these tensors with strict shape checking, so the per-head decay's execution semantics are not established for this checkpoint. The replayed record carries this as a hold in addition to its existing ones.
- **No general exception.** [reader/implementation_conflicts.py](../reader/implementation_conflicts.py) re-derives the conflict from the pinned bytes. It fails on an unrecorded conflict, a recorded one that no longer reproduces, any change to the source file, or another checkpoint or revision. The stored-shape oracle stays strict: `[96]`, `[64]` or a Kimi-Linear-style shape all fail.

The reviewer's other notes agree with the release: Kimi-Linear's config `head_dim` 72 is unused by its MLA tensors (192 published), Muse Glimmer's card estimate is shown separately from the header count, publisher index totals are not used, and Gemma 4 full-attention widths are published as `global_head_dim`.

## Counting conventions

[config/counting-conventions.yaml](../config/counting-conventions.yaml) now states the existing version-2 rules for router biases, learned layer scales, stored but unused shared-KV weights, vision and audio towers, MTP, quantization metadata, buffers, padding, tied embeddings, total versus active and MLA KV heads. [tests/test_counting_conventions.py](../tests/test_counting_conventions.py) checks each against all 46 checkpoints; no published number changed. The convention says padding is excluded, but no code removes it and no released checkpoint stores any. Rather than subtract suspected padding, admission now enforces a [vocabulary check](admission-6b1.md#proposed-candidate-contract): the configured vocabulary must match the stored input embedding and any separate head, extra rows hold for investigation, and fewer rows block. [tests/test_vocabulary_check.py](../tests/test_vocabulary_check.py) covers the edge cases and the bypass attempts on edited manifests.

## Historical labels

All 18 label hashes matched the frozen inventory. None has human sign-off. Eight of ten development labels match the current revision and score 109/109. LiquidAI/LFM3-1.7B-Base and moonshotai/Kimi-K3.1-Pro moved revisions, so their 35 old expectations remain excluded. One of eight historical held-out labels matches (15/15), with seven outside the release. The combined 124/124 measures regression on nine checkpoints. The legacy total includes MTP and layer counts come from the exported sequence. Preserve the historical files and collect fresh labels separately.

## Reproduce locally

Restore the [6C evidence bundle](collection-6c.md) first. Keep private blobs and reviewer drafts outside Git. Run from the repository root.

```sh
mkdir -p build/7a
.venv/bin/python tools/release.py
.venv/bin/python tools/check_benchmark_controls.py > build/7a/controls.json
.venv/bin/python tools/benchmark_7a.py --controls build/7a/controls.json > build/7a/report.json
cmp results/benchmark-7a.json build/7a/report.json
.venv/bin/python tools/benchmark_ai.py score > build/7a/ai.json
cmp results/benchmark-7a-ai.json build/7a/ai.json
.venv/bin/python -m pytest -q tests/test_benchmark_7a.py tests/test_benchmark_ai.py tests/test_implementation_conflicts.py tests/test_counting_conventions.py tests/test_vocabulary_check.py
```

`tools/benchmark_ai.py sanitize <blind folder>` regenerates the tracked review from the reviewer's original output; it refuses unexpected keys, local paths and credentials.

Check both process status and scores. Evidence failures abort. Incorrect and missing predictions appear in the report so that analysis can continue.

## Human review protocol

The [30-checkpoint plan](../evals/review-7a.json) excludes historically labelled IDs and separates 20 calibration and 10 reserved cases by family and config hash. All appeared in development. Use a future untouched cohort for generalization. Freeze labels before exposing predictions. Keep reserved results sealed during calibration.

Generate blank forms without loading any predictions.

```sh
PYTHONPATH=tools .venv/bin/python - <<'PY' > build/7a/forms.json
import json, benchmark_7a as b
print(json.dumps(b.templates(b.parse((b.EVAL/'review-7a.json').read_bytes())), indent=2))
PY
```

1. Give reviewers only the forms and pinned primary sources. Do not show them `evals/ai-review-7a2.json`, `results/benchmark-7a-ai.json` or the release. For every field record a precise file and key, line or tensor locator in its sources list. Check dimensions and count parameters from headers using the current Reader convention excluding MTP. Record a histogram of layer types and list each distinct type once under mechanisms, adding mla and moe when supported. Leave unresolved cases unsigned.
2. Lock expectations before inspecting the exported links. Judge each config and card independently for support of its associated claims. Enter boolean verdicts, reviewer identity and human_reviewed only after review. A second person should resolve disagreements against pinned evidence. The software checks completeness and revision consistency. It cannot authenticate a reviewer or verify free-text locators.
3. Score the completed set with `.venv/bin/python tools/benchmark_7a.py --controls build/7a/controls.json --reviews build/7a/forms.json`. Review field errors, missing values, missed and extra mechanisms and supported links by split. The baseline human_review value stays null until actual review. Keep the independent accuracy target and zero unsupported admissions requirement open.

## Remaining limitations

- No human has reviewed any label or judged whether a cited source supports its claim.
- The AI review and the release share inputs. Agreement cannot detect a publisher error, and the 30 checkpoints were used in development.
- Active parameters, cache equations, routing behaviour, residual mixing and drawing semantics are outside the eight compared fields.
- Kimi-K3's KDA decay semantics and Kimi-K3.1-Pro's routing and DSA remain on hold for implementation evidence.
