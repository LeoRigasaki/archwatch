# Phase 7A evaluation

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
.venv/bin/python -m pytest -q tests/test_benchmark_7a.py
```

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

1. Give reviewers only the forms and pinned primary sources. For every field record a precise file and key, line or tensor locator in its sources list. Check dimensions and count parameters from headers using the current Reader convention excluding MTP. Record a histogram of layer types and list each distinct type once under mechanisms, adding mla and moe when supported. Leave unresolved cases unsigned.
2. Lock expectations before inspecting the exported links. Judge each config and card independently for support of its associated claims. Enter boolean verdicts, reviewer identity and human_reviewed only after review. A second person should resolve disagreements against pinned evidence. The software checks completeness and revision consistency. It cannot authenticate a reviewer or verify free-text locators.
3. Score the completed set with `.venv/bin/python tools/benchmark_7a.py --controls build/7a/controls.json --reviews build/7a/forms.json`. Review field errors, missing values, missed and extra mechanisms and supported links by split. The baseline human_review value stays null until actual review. Keep the independent accuracy target and zero unsupported admissions requirement open.
