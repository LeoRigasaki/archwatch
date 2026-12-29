# Phase 6B.3 — Reusable architecture adapters

The [offline importer](../tools/replay_adapters.py) exercises the four [existing input routes](admission-6b1.md) in a temporary build. Five new replay cases join the [Llama pilot](llama-import-6b2.md). All six checkpoints were already in the 46-model catalog. The remaining 40 use their original inputs.

| Existing checkpoint | What the replay covers | Comparison with original |
|---|---|---|
| DeepSeek-V2-Lite | 27 MLA layers, one dense FFN followed by 26 MoE layers, six of 64 routed experts, two shared, same-revision inheritance | YAML byte match, SHA-256 prefix `8d0379b35284` |
| Qwen3-30B-A3B | 48 GQA layers, 32 query and four KV heads, eight of 128 experts | YAML byte match, `380ed0eb6011` |
| Gemma 4 26B-A4B-IT | Five groups of five sliding layers and one global layer, head dimensions 256 and 512, parallel dense and expert blocks | YAML byte match, `f914760a0536` |
| Qwen3-Next-80B-A3B-Instruct | 36 recurrent and 12 full-attention layers, ten of 512 experts, MTP counted separately | YAML byte match, `4e535ee27ac8` |
| Kimi-K3 | 69 KDA and 24 MLA layers, 16 of 896 experts, independent inventory reconciliation | Canonical base entry match, `9cf018773e36`. No standalone generated YAML |
| Meta-Llama-3-8B-Instruct | Prior dense GQA adapter | YAML byte match, `6bbda339d1c9` |

## Input and review boundaries

1. The pilot list chooses trusted source paths. The observed layer kinds choose the architecture layout. Only reviewed checkpoints are in scope. Config and tensor hashes must match the [coverage snapshot](architecture-coverage-46.csv). Weights stay offline.
2. Shared operations model the attention type, head dimensions, recurrent state, dense prefix, expert routing dimensions and ordered schedule. Tensor groups come from the weight inventory. Vision and MTP are counted separately where present. The existing compiler retains presentation, mechanism details and source annotations.
3. The importer checks the manifest against a fresh reconstruction. It projects verified dimensions, counts and layer order into the existing inputs, preserving original schedule grouping and release exceptions. Pre-existing inheritance is allowed only at the same revision. Duplicate replacements fail.
4. A held manifest can only be compared through the isolated replay path. Qwen3-Next output gating and Kimi-K3 residual mixing remain under review. Shape agreement does not prove execution semantics. The Kimi adapter preserves its custom drawing. Neither a replay nor a matching page digest grants publication approval.

## Local verification

Use the existing development environment with checksum-pinned evidence prefetched, including authorized Llama inputs. Run from the repository root.

```sh
.venv/bin/python tools/check_candidate_import.py
.venv/bin/python -m pytest -q tests reader/checks
.venv/bin/python tools/check_release.py
```

The [comparison](../tools/check_candidate_import.py) builds the baseline from scratch, substitutes all six inputs together and checks the approved membership and page hashes. The combined candidate (`c45bcb72d0de`), Reader (`82034d114ee0`) and Compare (`33a4fee902a4`) matched byte for byte. Chrome exercised the matching local site at 1440, 390 and 320 pixels.

All 966 local tests passed. Ruff lint, formatting and the lockfile check passed. The [adapter tests](../reader/checks/test_replay_adapters.py) cover a changed MLA rank, expert count, local/global ordering, recurrent dimension and removed review hold. They also exercise duplicate replacement, stale exception, unreviewed model and stale inventory rejection.

The release entry point is unchanged. Before expanding coverage, separate the pilot source map from architecture capabilities and preserve a hold for every unsupported feature. Track remaining work in [PHASES.md](../PHASES.md).
