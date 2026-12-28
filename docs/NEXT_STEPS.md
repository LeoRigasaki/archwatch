# ArchWatch phase plan

Start here. [Progress](../PROGRESS.md) records completed work. The [November plan](history/november-implementation-plan.md) is historical. The sequence below is proposed work, not authorization to deploy, add models or connect a research provider.

## Next task — Phase 5A.2b, explicit model context

Keep the 52 models, existing UI, URLs and publication holds unchanged. Step 1 removed the frozen Compare export. Compare now uses shared sources, but Reader adoption is incomplete.

**5A.2a completed locally.** Both pages read the same four glyph files. The Reader expands declared slots and Compare reads the files directly. See the [implementation handoff](shared-diagram-foundation.md#step-2a--shared-glyph-sources).

1. **5A.2b.** Trace `glyph()` in `reader/diagram/drawings.js` through `reader_glyphs()` in `reader/integrated/render.py`. Compare currently sets a mutable model and supplies stand-ins for `mgText`, `mgVision`, `unified`, `globalKV` and `kvCount`. Pass a model-specific context explicitly. Test alternating two different models and returning to the first, including global and sliding attention. Check for state leakage and document any visual discrepancy separately before changing appearance.
2. **5A.2c.** Follow the [29-patch inventory](shared-diagram-foundation.md). Move one group at a time into Reader source. Derive DeepSeek and Kimi captions from the verified facts and test a different width and expert count. Preserve the existing approved appearance.
3. Check all 52 models, including dense, MoE, alternating and hybrid layers. Exercise direct links, a cold single-model Compare load, mechanism expansion and reload, differences, customization and memory at desktop and phone widths. Keep repeatable parity checks in the repository. Review each output difference before changing a checksum.
4. Finish when both pages consume shared facts and drawings, and page assembly no longer searches implementation snippets. Explicit template slots are fine. Record any unresolved exceptions.

## Proposed sequence after 5A

| Phase | Work | Acceptance |
|---|---|---|
| 5B | Prototype an annotated Reader overview separately. Preserve deep navigation. | Review a dense, MoE and hybrid example on desktop and phone before adopting any UI changes. |
| 5C | Inventory archive links, guides and clean routes. Map each old URL to a destination or a documented hold. | Test redirects and direct loads. Keep held content protected and preserve existing public URLs. |
| 5D | Refresh remaining stale docs and audit obsolete integrations. | Check references and ownership before removing secrets or files. |
| 5E | Measure mobile transfer, parse time and interaction latency. Evaluate loading model data on demand. | Demonstrate a measured improvement while preserving offline exports and integrity checks. |
| 6 / Wave 5 | Design a reusable discovery-to-admission path. Treat sparse attention as a separate mechanism review. | Pin sources, reconcile config, implementation and tensor shapes, then verify cache math, YAML, diagram and negative cases. Unknowns stay held. |
| 7 | Build a human-reviewed 30-model evaluation set and assess a read-only MCP interface. | Report errors and coverage against independent labels before exposing verified facts. |

## Research boundary from Phase 4.7.6

Local pilots used GLM-4.7-Flash, GLM-4.7 and MiniMax M2. Preserve the lessons as test cases. Trace router selection separately from gathered weights. Distinguish configured context from publisher claims. Require checkpoint support before drawing MTP. Check normalization scope and expert width against executed operations. Schema validity alone cannot establish a claim. The samples are too small to approve automation. Keep discovery read-only and visitor assistance separate.

### When to resume research

The local lab is outside the repository. GLM-4.7-Flash reproduced an existing diagram. GLM-4.7 and MiniMax M2 reached extraction only and lack reviewed family adapters. Their individual binary tensor shapes remain unverified. MiniMax M2 also has a configured MTP block without separately identified checkpoint weights. None of these results grants admission.

If research resumes, repeat the held-out tests, measure failed requests separately, and test whether evidence checks reject correct citations with incorrect interpretations. Keep provider selection open. No API key is needed for Phase 5A.

## Verification and handoff

Run from the repository root after preparing [pinned inputs](reader-ci.md).

```sh
uv sync --locked --python 3.12
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen pytest -q tests
uv run --frozen python tools/release.py
uv run --frozen python tools/check_release.py
```

PR verification runs public checks. Only trusted main runs fetch gated evidence with HF_TOKEN and run the full suite. Record the tested SHA and distinguish local, PR, main and deployed state. A green PR alone does not establish gated coverage. Deployment is manual.
