# Phase 4.7.1 branch recovery

Historical research only. The entries here do not grant publication approval, update the discovery queue or change Reader membership. Dates, file paths, field names, provider versions and labels such as “published” describe each original experiment. The current release list lives in [reader/release.json](../../../reader/release.json).

## Concept evidence

Source branch `feat/site-redesign-concepts` at `9645361b30cba6cb380223bffba28b2f8eec85a8`. Both lesson registries already cover the same 32 keys on main. The historical work below preserves the distinction between an educational lesson and evidence that a checkpoint actually implements it.

- [Coverage audit](CONCEPT_COVERAGE.md) and [field-level evidence](concept-coverage.json) for the 28 requested labels.
- [Additional concepts and negative cases](ADDITIONAL_CONCEPT_DISCOVERY.md) and [30 original candidates](additional-concept-discovery.json).
- [Evidence review](CONCEPT_EVIDENCE_REVIEW.md) and [32 candidates with source details](concept-evidence-review.json). A configuration flag alone cannot establish execution order.
- [Implementation snapshot](concept-implementation.json) records the old 13-model publication sample and the fields added during enrichment.

The GQA lesson also had a useful numerical check. Two layers with 4,096 positions, two KV heads, 64 values per head and two bytes per value require 4 MiB for separate K and V, before allocation overhead.

## Code-reader evaluation

Source branch `feat/llm-code-reader` at `4e922f526cfcb8fd9747f74e6421300c935ce630`, previously merged through [PR #46](https://github.com/LeoRigasaki/archwatch/pull/46). Keep the [frozen prompt](code_reader_v1.md), [evaluation](code-reader-eval.md) and [102 claim scores](code-reader-scores.json) together. The prompt is historical test input. No provider, dependency or execution path is enabled here.

The ten evaluated runs had zero known wrong values that passed every check. Unscored values and version mismatches still require review. Useful cases for future evaluations include [Motif-3](Motif-Technologies__Motif-3-Base.md), [xLSTM](NX-AI__xLSTM-7b.md) and [LongCat](meituan-longcat__LongCat-Flash-Lite.md).

Preserve these review rules when comparing future readers.

- Match quoted code to pinned lines and trace it to the actual module. An attribute lookup alone cannot establish tensor ownership.
- Check head counts against projection dimensions, even if configuration values agree.
- Require the exact configured layer sequence. Equal lengths do not establish equal schedules.
- Flag development versions and mismatched revisions. Treat a truncated response as an incomplete evaluation.

## Retired automation

- [PR #72](https://github.com/LeoRigasaki/archwatch/pull/72), `daily-update` at `79e7dd6d0a8bde3358d3a5e8929e673f68340a9f`. [Discovery leads](discovery-leads.json) records eight changed checkpoints, their review fields and four other unresolved observations. Recheck sources before considering any inclusion. Conversion and derivative rejections were omitted.
- [PR #73](https://github.com/LeoRigasaki/archwatch/pull/73), `diagram-review` at `f7f87e4705e38f3229445984d46edcd19047865f`. [Layout cases](diagram-reviews.json) preserves ten attempts across five models, with one example per failed rule. The artifact directory identifies the original review folder. Passing the old SVG checks says nothing about current YAML admission.

Source reports and JSON snapshots are copied verbatim from their former docs, prompts and results directories. The two retired automation summaries are projections. Superseded pages, provider clients, generated pictures, raw responses, request ledgers and workflow state are omitted.
