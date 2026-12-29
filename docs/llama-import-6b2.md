# Phase 6B.2 — Llama 3 8B Instruct pilot

The [common importer](../reader/candidate_import.py) runs outside the release path. Only [one adapter](../reader/llama_import.py) is registered. It accepts the existing `meta-llama/Meta-Llama-3-8B-Instruct` checkpoint at `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2`. It cannot add models or grant release approval.

## Replay locally

Use the development environment (`uv sync --locked --python 3.12`) with the existing checksum-pinned Llama config in the authorized local cache. If missing, the existing `tools/reader_candidate.py fetch-sources` command requires gated access. The following checks run offline.

```sh
.venv/bin/python -m pytest -q reader/checks/test_candidate_import.py
.venv/bin/python tools/check_candidate_import.py
```

The comparison builds the original release in a temporary directory and substitutes only the Llama YAML in the second build. It compares raw bytes before checking the reviewed page digests and exact membership. It never writes to the live site, replaces release pins or calls a provider.

| Output | Matching SHA-256 prefix |
|---|---|
| Llama YAML | `6bbda339d1c9` |
| Combined candidate HTML | `c45bcb72d0de` |
| Reader | `82034d114ee0` |
| Compare | `33a4fee902a4` |

## Coverage and limits

- The adapter reconstructs the decoder from the configuration and checks the exact names, BF16 types and dimensions of all 291 tensors. This covers 32 layers, 32 query heads, eight KV heads, head dimension 128 and FFN width 14,336. The inventory totals 8,030,261,248 parameters. Under convention 2 the input embedding accounts for 525,336,576 and the derived active count is 7,504,924,672. The existing dense model display stays unchanged. BF16 KV growth is 131,072 bytes per token across all layers.
- The common layer checks the [schema](candidate-v1.schema.yaml), exclusions, duplicate keys and IDs, replacement revisions, review state, evidence references, schedule lengths and operation dependencies. The batch check rejects competing replacements before indexing. This applies only to callers of the new importer. The existing catalog loader has not been switched over.
- The Llama adapter re-derives the expected manifest and rejects differences, including plausible but unsupported dimensions. It projects the validated schedule, tensor shapes and dimensions into the existing record format. Sorted JSON keys preserve the reviewed nested tensor ordering. The original record still supplies presentation, verifier decisions and supporting metadata. Both routes share the established admission and graph compiler.
- The implementation reference hashes the local mapping file. Upstream implementation bytes were not re-fetched. No new behavioural claims are established. The other 45 models use their original inputs.

Next, exercise same-revision inheritance with DeepSeek-V2-Lite. Require a duplicate replacement rejection and unchanged YAML, inherited content, ordering and page checksums before expanding further.
