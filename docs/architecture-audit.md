# Phase 6A · Release evidence audit

**Decision — keep admission manual.** Snapshot of the 52-model release at `82ba165`. [Roadmap](../PHASES.md) · [Detailed CSV](architecture-coverage.csv) · [Offline audit](../tools/coverage_audit.py).

## What passed

- Both HTML SHA-256 pins, the approved ID set, all 15 exact exception fingerprints and the release registry agree. Reader and Compare agree on public architecture fields, schedules, parameter and cache records and graph layer references.
- All 2,353 layer positions matched the config extractor's expanded sequence. All 312 checks of layer count, hidden width, vocabulary, query heads, KV heads and head width agreed. This reuses repository extraction logic. Derived defaults and shared bugs can agree across both paths.
- Of 43 available tensor inventories, all reproduced embedding shape, headline total and separately reported MTP count. Eleven stored totals exceed headline totals by exactly the MTP amount. No fresh binary weights were downloaded. All eight hybrid decoders passed the additional shape oracle.
- The 21 generated graphs include implementation references. Eight hybrid graphs use a dedicated adapter. The other 23 baseline entries have specialized drawings. All 52 use YAML. The two in-place replacements are DeepSeek-V2-Lite and Qwen3.5-0.8B-Base.

## What blocks automation

1. **Recover nine inventories** marked missing below. Reacquire exact-revision tensor metadata, record the file hashes and reproduce both counts and dimensions. Of the 43 present, 14 depend on local cache alone. Package portable checksums or authorized retrieval instructions before claiming clean-room reproducibility. The same applies to 23 cached configs.
2. **Resolve three split revisions** for PaddleOCR-VL-1.8, Unlimited-SVG and Kimi-K3.1-Pro. Compare the two commits' config, code, index and relevant headers. Record equivalence with evidence or hold the differing claims. Never silently substitute the newer revision. All three also lack diagram-revision headers in this replay.
3. **Review mechanism evidence.** Seven baseline records expose Python links. Sixteen baseline and eight hybrid records lack a mapped implementation entry in the scanned fields. This classification measures linkage, not whether code exists elsewhere. Trace each critical operation to pinned code and a negative fixture. Mistral Large 3 uses native params and lacks a model_type field. Route it explicitly.
4. **Normalize hybrid semantics.** Of 176 additional comparisons, 169 matched. Seven Qwen hybrids report GQA in generic extraction and Gated GQA in the adapter. The shape oracle checks a doubled query projection. Verify gate application in implementation before generalizing. Five MoE hybrids lack a generic FFN width in extraction. The adapter uses intermediate_size or moe_intermediate_size. Preserve separate dense, routed and shared widths. See [hybrid adapter](../reader/hybrid.py) and [oracle](../reader/hybrid_oracle.py).
5. **Establish independent labels.** Eight exact draft labels, two different revisions (LFM3-1.7B-Base and Kimi-K3.1-Pro), 42 without a label, zero exact human-reviewed labels. Cache and active parameter parity between pages does not establish formula correctness. Independently recalculate those values, check per-layer routing, residuals and drawing labels before promotion.
6. **Separate candidate discovery from release.** [Wave 4](../tools/wave4.py) enumerates selected suites, Google fixtures and hybrid pins. [Palette](../reader/integrated/render.py), [Chrome checks](../tools/check_release.py) and [parity](../tools/check_diagram_parity.py) assume 52. Derive candidate size from a manifest, preserve existing model colours and keep exact approved IDs and page hashes as release gates. Adding a 53rd ID to discovery cannot qualify it.

## Model matrix

Config and headers use fixture for hash-checked files, manifest for cached configs matching the source manifest, hybrid for adapter-pinned inputs and cache for revision-local files without a separate checksum check. Code indicates an implementation record, a link or an unmapped source. A dash under replay means no header recount. Split means separate profile and diagram revisions.

| Model | Layers | YAML | Config | Headers | Code | Replay | Revision | Gold |
|---|---:|---|---|---|---|---|---|---|
| Aleph-Alpha/Bienenelfe-Mini | 50 | base | cache | missing | unmapped | — | same | none |
| LiquidAI/LFM2.5-24B-A2B-Base | 40 | base | cache | cache | unmapped | match | same | none |
| LiquidAI/LFM3-1.7B | 24 | base | cache | cache | unmapped | match | same | none |
| LiquidAI/LFM3-1.7B-Base | 24 | base | cache | missing | link | — | same | other revision |
| PaddlePaddle/PaddleOCR-VL-1.8 | 18 | base | cache | missing | link | — | split | none |
| Qwen/Qwen3-0.6B-Base | 28 | base | cache | cache | unmapped | match | same | draft |
| Qwen/Qwen3-235B-A22B | 94 | generated | fixture | fixture | implementation | match | same | none |
| Qwen/Qwen3-30B-A3B | 48 | generated | fixture | fixture | implementation | match | same | none |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | 48 | generated | fixture | fixture | implementation | match | same | none |
| Qwen/Qwen3-Next-80B-A3B-Instruct | 48 | hybrid | hybrid | hybrid | unmapped | match | same | none |
| Qwen/Qwen3.5-0.8B-Base | 24 | hybrid | hybrid | hybrid | unmapped | match | same | none |
| Qwen/Qwen3.5-397B-A17B | 60 | hybrid | hybrid | hybrid | unmapped | match | same | none |
| Qwen/Qwen3.6-27B | 64 | hybrid | hybrid | hybrid | unmapped | match | same | none |
| Qwen/Qwen3.6-35B-A3B | 40 | hybrid | hybrid | hybrid | unmapped | match | same | none |
| Qwen/Qwen3.8-2.4T-A95B | 92 | hybrid | hybrid | hybrid | unmapped | match | same | none |
| Qwen/Qwen3.8-27B | 64 | hybrid | hybrid | hybrid | unmapped | match | same | none |
| RecursiveSI/flint-v1.1 | 49 | base | cache | missing | unmapped | — | same | none |
| baidu/Unlimited-SVG | 12 | base | cache | missing | link | — | split | none |
| deepseek-ai/DeepSeek-R1 | 61 | generated | fixture | fixture | implementation | match | same | none |
| deepseek-ai/DeepSeek-V2-Lite | 27 | generated | manifest | fixture | implementation | match | same | draft |
| deepseek-ai/DeepSeek-V3 | 61 | generated | manifest | fixture | implementation | match | same | none |
| deepseek-ai/DeepSeek-V3-Base | 61 | generated | manifest | fixture | implementation | match | same | none |
| google/gemma-3-1b-pt | 26 | base | cache | cache | unmapped | match | same | draft |
| google/gemma-3-270m | 18 | generated | manifest | fixture | implementation | match | same | none |
| google/gemma-3-27b-it | 62 | generated | manifest | fixture | implementation | match | same | none |
| google/gemma-4-12B | 48 | base | cache | cache | unmapped | match | same | none |
| google/gemma-4-12B-it | 48 | generated | fixture | fixture | implementation | match | same | none |
| google/gemma-4-26B-A4B-it | 30 | generated | fixture | fixture | implementation | match | same | none |
| google/gemma-4-31B-it | 60 | generated | fixture | fixture | implementation | match | same | none |
| google/gemma-4-E2B-it | 35 | generated | fixture | fixture | implementation | match | same | none |
| google/gemma-4-E4B-it | 42 | generated | fixture | fixture | implementation | match | same | none |
| meta-llama/Llama-3.1-8B | 32 | base | cache | cache | unmapped | match | same | draft |
| meta-llama/Meta-Llama-3-8B-Instruct | 32 | generated | manifest | fixture | implementation | match | same | none |
| meta-models/Muse-Glimmer-1.5-30B | 52 | base | cache | cache | link | match | same | none |
| microsoft/Aion-1.0-Instruct-2.3B | 28 | base | cache | missing | link | — | same | none |
| microsoft/Mage-VL | 36 | base | cache | cache | unmapped | match | same | none |
| microsoft/phi-2 | 32 | base | cache | cache | unmapped | match | same | draft |
| microsoft/phi-4 | 40 | generated | fixture | fixture | implementation | match | same | none |
| mistralai/Mistral-7B-v0.1 | 32 | base | cache | cache | unmapped | match | same | draft |
| mistralai/Mistral-Large-3-675B-Base-2512 | 61 | base | cache | cache | unmapped | match | same | none |
| mistralai/Mistral-Small-3.1-24B-Instruct-2503 | 40 | generated | fixture | fixture | implementation | match | same | none |
| mistralai/Mistral-Small-4-119B-2603 | 36 | generated | fixture | fixture | implementation | match | same | none |
| moonshotai/Kimi-K2-Base | 61 | generated | manifest | fixture | implementation | match | same | none |
| moonshotai/Kimi-K2-Instruct | 61 | generated | manifest | fixture | implementation | match | same | none |
| moonshotai/Kimi-K3 | 93 | base | cache | missing | link | — | same | none |
| moonshotai/Kimi-K3.1-Pro | 93 | base | cache | missing | link | — | split | other revision |
| moonshotai/Kimi-Linear-48B-A3B-Base | 27 | hybrid | hybrid | hybrid | unmapped | match | same | none |
| nvidia/Nemotron-H-8B-Base-8K | 52 | base | cache | cache | unmapped | match | same | draft |
| openai/gpt-oss-20b | 24 | base | cache | cache | unmapped | match | same | none |
| openbmb/MiniCPM5-15B-A2.5B | 28 | base | cache | missing | unmapped | — | same | none |
| zai-org/GLM-4-9B-0414 | 40 | base | cache | cache | unmapped | match | same | draft |
| zai-org/GLM-4.7-Flash | 47 | generated | fixture | fixture | implementation | match | same | none |

## Reproduce locally

With locked dependencies and approved inputs available, run from the repository root. Use an isolated checkout for the release command if preserving an existing generated site. Skip that command when using an existing verified build.

```sh
uv run --frozen python tools/release.py
uv run --frozen python tools/coverage_audit.py
diff -u docs/architecture-coverage.csv build/coverage.csv
```

The script reads local files only. Missing local inputs change coverage. The CSV stores hashes of the decoded input bytes, full revision pairs, schedule patterns, totals, selected architecture fields and available implementation URLs. Header references and locally available header bytes are separate columns. A successful audit can contain missing or conflicting evidence. Review each difference before updating the snapshot and table.
