# Phase 6B.5 — Candidate validation

The [local verifier](../tools/check_candidate_import.py) tests the existing [46 checkpoints](admission-routes-46.csv). A successful replay means the candidate reproduces the reviewed build. Human review, release approval and deployment remain separate decisions.

## Run the checks

Use the existing development environment and prefetched pinned evidence, including authorized gated inputs. From the repository root, test a subset with one or more exact IDs.

```sh
.venv/bin/python tools/check_candidate_import.py --model Qwen/Qwen3.5-0.8B-Base --model deepseek-ai/DeepSeek-V2-Lite
```

This checks compilation and rejection for each requested checkpoint. It accepts distinct supported IDs independently of the release size. Unknown, excluded or repeated IDs fail. The subset command cannot build a release or run the full browser comparison.

For a complete comparison run

```sh
.venv/bin/python tools/check_candidate_import.py --browser
.venv/bin/python -m pytest -q tests reader/checks
.venv/bin/python tools/check_release.py
```

The last command exercises the existing local site. The first command builds both versions in a temporary directory. Require a zero exit code from the full run. A per-model PASS covers only that input and its negative test.

## Checks and failure handling

| Boundary | Required behaviour |
| --- | --- |
| YAML and schema | Reject duplicate keys, merges, recursive or excessive structures, non-string keys, non-finite numbers and unrecognized fields. Shared tensor aliases are allowed within the limits. |
| Identity | Resolve inputs through the local route map. Refuse duplicate routes and replacements. A replacement must name its base revision and match it exactly. |
| Evidence | Bind inventory and configuration to the checkpoint. Require inventory support for counts and both inventory and config for operations. Reconstruct expected values from trusted inputs, including review holds. |
| Operations | Allow only supported mechanisms. Require unambiguous IDs, a drawn decoder, embedding and head, bounded layer count, exact schedule coverage, known inputs, acyclic dependencies and correct within-layer order. Counted-only components cannot execute operations. |
| Parameters | Reject impossible embedding or active counts and mismatched MTP presence. Reconcile exact counts, tensor shapes and dimensions against the pinned reconstruction. |
| Negative control | Compile each unchanged manifest first. Then increase the first decoder operation's hidden width by one. Require a schema-valid mutation and an explicit evidence mismatch. Accepting the mutation fails the run. Missing sources and unrelated errors also fail it. |
| Release | Enforce exact membership, inherited positions, qualification fingerprints, architecture index, historical colours, generated YAML, page bytes and approved hashes. See [6B.4](catalog-replay-6b4.md) for the comparison method. |

The parser limits are 2,000,000 input characters, depth 32 and 200,000 expanded data nodes. The decoder limit of 10,000 layers matches the existing catalog compiler. These bounds apply to the isolated importer.

## Coverage at this checkpoint

All 46 IDs matched the independent [route list](admission-routes-46.csv). The 29 generated YAML documents and 17 canonical base entries matched the old pipeline. The combined candidate, Reader and Compare files were byte-identical. The approved checksums stayed unchanged. Chrome matched 7,796 diagram and interface comparisons at 1440 and 390 pixels. The local release check also passed at 320 pixels. All 1,003 tests passed, including 31 new edge cases. Ruff lint, formatting and the lockfile check passed.

| Adapter | Replayed | Altered inputs rejected |
| --- | ---: | ---: |
| `delta-gqa-dense-v1` | 3 | 3 |
| `delta-gqa-moe-v1` | 4 | 4 |
| `gqa-dense-v1` | 6 | 6 |
| `gqa-moe-v1` | 3 | 3 |
| `kda-dsa-v1` | 1 | 1 |
| `kda-mla-moe-v1` | 2 | 2 |
| `llama-dense-gqa-v1` | 1 | 1 |
| `local-global-dense-v1` | 9 | 9 |
| `local-global-moe-v1` | 2 | 2 |
| `mamba-hybrid-v1` | 1 | 1 |
| `mha-dense-v1` | 1 | 1 |
| `mla-moe-v1` | 9 | 9 |
| `shortconv-moe-v1` | 1 | 1 |
| `shortconv-window-v1` | 2 | 2 |
| `window-v1` | 1 | 1 |
| **Total** | **46** | **46** |

Of the 46 manifests, 21 are ready for review and 25 retain holds. The [coverage matrix](architecture-coverage-46.csv) identifies 21 without mapped implementation code and four with links only. These holds limit new claims and automatic admission. The existing site still contains all 46.

## What still requires review

The [6A claim holds](catalog-integrity-6a.md#claim-holds) remain in effect. Held manifests can reproduce existing approved outputs only through exact replay. A new operation or checkpoint needs evidence and explicit adapter support. The mutation test checks sensitivity to a changed field. It cannot establish that the original evidence captures runtime behaviour. The [roadmap](../PHASES.md) tracks independent evaluation and the separate decision about switching the release pipeline.
