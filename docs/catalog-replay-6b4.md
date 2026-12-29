# Phase 6B.4 — Full catalog replay

The candidate importer now covers all [46 released checkpoints](admission-routes-46.csv). The first six pilots and the remaining 40 run together in an isolated build. Production continues to use the reviewed inputs and renderer.

## How each route works

| Final entries | Input | Comparison |
| ---: | --- | --- |
| 17 | Base catalog, including the Llama importer | Canonical data for each entry, preserving its position |
| 14 | Popular records | Exact generated YAML |
| 7 | Google qualification records | Exact generated YAML and approved exception |
| 8 | Hybrid records | Exact generated YAML and approved exception |

The base has 19 slots. DeepSeek-V2-Lite and Qwen3.5-0.8B-Base replace two of them at their original revisions. The verifier starts with Qwen3.5, checks six repetitions of three linear layers and one full-attention layer in the regression test, and rejects a stale replacement. Its total is 852,985,920 with 20,452,864 MTP parameters recorded separately.

[Replay adapters](../tools/replay_adapters.py) reconstruct operations from pinned configurations and tensor inventories. They handle separate Mamba and MLP layers, short convolutions, varying local and global dimensions, wider FFNs and native Mistral expert names. LiquidAI's short convolution uses the same operation name across sources. The LFM2.5 dense prefix comes from the checkpoint's explicit layer count.

The compiler projects verified fields and layer order into existing records. It retains the original annotations, specialized diagrams, schedule grouping and renderer. A successful replay establishes compatibility with those records. The [6A claim holds](catalog-integrity-6a.md#claim-holds) still apply, including Qwen output gating, Kimi execution semantics and independent evaluation.

## Reproduce locally

Use the development environment with the approved evidence already available, including gated inputs. From the repository root run

```sh
.venv/bin/python tools/check_candidate_import.py --browser
.venv/bin/python -m pytest -q tests reader/checks
.venv/bin/python tools/check_release.py
```

The [verifier](../tools/check_candidate_import.py) builds a fresh baseline and a separate candidate in a temporary directory. It checks membership, the architecture index, all retained palettes against the historical 52-model fixture, and the full candidate and site files. Chrome compares Reader and Compare markup including SVG paths at 1440 and 390 pixels. The separate release check exercises the existing local site down to 320 pixels.

## Verification results

The combined candidate (`c45bcb72d0de`), Reader (`82034d114ee0`) and Compare (`33a4fee902a4`) matched byte for byte. Both [approved digests](../reader/integrated/checksums.sha256) stayed unchanged. All 46 colour palettes and the architecture index matched. Chrome found zero differences across 460 Reader and 3,438 Compare checks per width, 7,796 comparisons in total.

Next in [6B.5](../PHASES.md) add rejection tests for every adapter family and isolate future candidate membership from approval. Switching the release pipeline requires a separate review.
