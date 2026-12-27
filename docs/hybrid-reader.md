# Hybrid decoder qualification

Run `.venv/bin/python tools/wave4.py --hybrids-only` for the approved Reader with eight hybrid diagrams (32 unique models). Omit the flag to include the popular and Gemma suites (52 unique models), after the checksum-pinned evidence fetch described in reader-ci.md. The default output is build/wave4/candidate.html.

The hybrid admission record identifies a pinned checkpoint and its source digests. The adapter extracts architecture facts and checks each decoder layer against the compressed config and tensor header fixtures. The version 2 specification contains a hybrid graph. Catalog compilation regenerates its expected contents, rejects edits and requires qualification mode. This adapter covers the main text path. Vision and auxiliary heads are outside the diagram. Cache figures assume FP32 recurrent state, padded 16-bit convolution histories and expanded 16-bit KV. Examples use illustrative scalar values. No inference or remote model code execution is needed.

The Kimi implementation digest identifies the source used for review. Only config and header files are embedded and rehashed during offline builds. Test changes with pytest reader/checks/test_hybrid.py and reader/checks/parts_browser.py against the candidate.
