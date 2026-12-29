# Phase 6C — Evidence collection for the reviewed catalog

The [collector](../tools/collect_evidence.py) accepts exact repository and commit pairs from the [46-model matrix](architecture-coverage-46.csv). The [evidence lock](evidence-6c.json) contains paths or pinned URLs and SHA-256 digests. It holds no credentials, model weights, gated file bodies or executable source.

## Local workflow

From the repository root with the project environment installed, choose the appropriate command.

```sh
# Populate missing metadata from checked fixtures and local caches.
.venv/bin/python tools/collect_evidence.py collect

# Also allow retrieval of missing pinned metadata from approved sources.
.venv/bin/python tools/collect_evidence.py collect --fetch

# Check the entire reviewed catalog offline.
.venv/bin/python tools/collect_evidence.py verify

# Limit evidence checks to exact revisions from an existing discovery report.
.venv/bin/python tools/collect_evidence.py verify --report build/discovery/report.json
```

Collection and verification emit JSON to standard output. Use the exit status and inspect both `checkpoints` and `held`. A report with only unknown revisions can return a successful planning result with zero checked checkpoints. Only the unfiltered command checks the complete catalog. The report cannot supply source paths, URLs or permissions. Duplicate repository and revision pairs collapse. A different revision of a known repository stays on hold.

The default commands use no network. For online collection, authorized gated access may require an existing local Hugging Face login. The collector uses exact commit URLs, reads Python as data and requests only metadata or header ranges. It uses the reviewed header inventories already in the repository. It does not redownload every shard header on each run. It cannot automatically approve new source hashes.

## Evidence and verification

1. Read the existing release list and coverage matrix, then require the lock to cover exactly those checkpoints. A filtered run still builds the reviewed site in a temporary directory and verifies both page checksums whenever any checkpoint is selected.
2. Read committed evidence where available. Store other validated bytes by digest under the ignored `cache/evidence-6c/blobs` directory. Keep this directory private. The collector uses owner-only files and atomic replacement. Offline replay requires this private bundle in addition to a clean source tree and installed dependencies.
3. Validate exact configuration and inventory hashes, model cards, shard lists, available indexes and cited source snapshots. Compare the index tensor names and shard membership with the pinned inventories. For unindexed releases the shard list and merged headers establish coverage without assigning individual tensors to shards.
4. Compare the Reader source commit, layer sequence, dimensions, embedding shape, stored and headline totals, active expert counts and MTP totals. Check cache growth, bounded windows, recurrent storage and alternate runtime representations. Hybrid profiles omit the separate non-embedding active display. Their published active total is still checked.
5. On missing or contradictory input, stop and identify the checkpoint. Inspect the source and revision before replacing a bad cache file. A changed source requires separate review. Never update a lock merely to make a failure pass.

## Reviewed exceptions

- Mage-VL has 696 indexed tensors plus 64 in a separate gate shard. The additional header must match names, shapes and dtypes without overlap. Only the header was fetched.
- Mistral Small 4 provides both configuration formats. Use the reviewed `config.json`. Indexed Hugging Face exports exclude redundant native consolidated shards. Mistral Large 3 uses the native configuration and 272 unindexed shards.
- Kimi-K3 profiles use the previous convolution samples. Kimi-Linear uses a full padded kernel. Gemma's shortened window comes from the pinned implementation rule. These are checks of the published reference calculations, not measurements of physical runtime allocation.

## Verification record

The local run covered 46 checkpoints, 2,168 decoder layers, 1,793,037 tensor records and 1,797 shard references. There are 249 artifact entries, including 36 weight indexes and 21 distinct cited code or configuration URLs. Ten checkpoints use shard lists without a weight index. Nine of those are single-shard checkpoints.

A clean export of the tracked baseline plus the new collector and lock reproduced the collection JSON byte for byte with socket connections and DNS blocked. The only private inputs copied into that export were the digest-addressed blobs. Separate empty-cache collection exercised Qwen3-30B-A3B, Qwen3.5-0.8B-Base and Mage-VL. The saved discovery report returned 47 unreviewed revisions and no selected checkpoints.

The [6A limits](catalog-integrity-6a.md#claim-holds) remain. Of the 46 models, 21 have mapped implementation evidence, four have links only and 21 lack mappings. A pinned link alone does not verify behaviour. No release switch, selection change, unattended schedule or admission is part of this phase. See [PHASES.md](../PHASES.md) for the next review.
