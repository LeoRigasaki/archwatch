# ArchWatch Reader · local review

Open [index.html](index.html) in Chrome. It embeds all 25 models, diagrams, fonts and examples. The first view is Muse Glimmer 1.5 30B. The optional source links need an internet connection. Leave external provider settings empty for offline use.

## Five things to try

1. Follow the two input paths. Select **Image / video** for the 50-layer vision tower. Select the token replacement line for the visual adapter and insertion step.
2. Select **Dimensions** to see the projections and per-head width. In the repeated group the three local layers run first, followed by one global layer. Both residual additions are shown for each decoder layer.
3. Move the context slider. The two bars show the fraction of the prefix visible at its final position. The local window stops growing at 2,048 positions. The BF16 estimate counts logical cache payload for one sequence, excluding weights, temporary buffers and allocator overhead.
4. Select a colored layer or choose **Concepts → NoPE**. It opens the original explorer at layer 4. **Next** moves through global layers. The examples illustrate operations. The Muse trace does not run a model or predict tokens.
5. Return to **Architecture map** or switch models from the title. Other architectures show a component inventory and an ordered layer strip. Only Muse has the connected vision overview so far.

## Run it again

Run from the repository root with the project environment installed. The basic build only needs Python. The review commands use the existing ArchWatch package and dev dependencies. Browser tests use installed Chrome.

```sh
python3 reader/build.py
.venv/bin/python reader/review.py
.venv/bin/python reader/review.py --full
```

The first command validates and assembles the portable HTML. The second scans local pipeline records in `data/models` and writes [the report](build/report.json). It only renders [a candidate](build/candidate.html) when a compatible new record exists. A candidate never edits the catalog. The full command also rebuilds the 25-model baseline, runs Python and offline browser checks, replays the real Qwen3 record and produces a versioned private archive. Build outputs are ignored by Git.

To review a separate directory of ArchWatch analysis records, run `.venv/bin/python reader/discover.py PATH`. This takes analyzed JSON from the existing watcher, not raw Hub configurations. The watcher already discovers releases and checks checkpoint headers. Running the local Reader requires no Hub access, model download, AI service, or deployment.

## Source and integrity

- [Profiles](catalog/profiles.json) and [diagram records](catalog/diagrams.json) are the editable baseline. Joins use repository ID and pinned diagram revision. Three historical profiles have a separate source revision. The original Reader retains the notices.
- [Recovered Cloud source](private/Cloud-source.zip) contains the development files and the 26-file Muse evidence set, including the 12 headers, index, pinned configuration, original analysis and reference implementation text. This is a compact reconstruction. Historical screenshots and redundant exports were omitted. Extract it separately and run `python3 src/build.py` inside the extracted folder to reproduce the prior export. Its SHA-256 is `1370d3f56a4c6b2c12f45f3845e6f248397610af941eabbd7c2295c2461666af`. The updated map intentionally changes the HTML.
- [Muse checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) and [reference implementation](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py) are pinned independently. The [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/models/muse-glimmer-1-5-30b/) is a secondary visual reference. Its artwork is not included.
- A private snapshot contains the Reader source, offline export, checksums and the Cloud source archive when present. Extract into a separate folder, enter its `reader` directory, then run `shasum -a 256 -c SHA256SUMS` and `python3 build.py`. Full ingestion and tests require the surrounding ArchWatch checkout. Never overlay unreviewed files onto the baseline.

## Roadmap and cost controls

| Work | Local status | Next decision |
|---|---|---|
| Recovery | Complete rebuild of the prior 25-model HTML matched the original checksum | Keep the compact archive private |
| Design | Connected overview, dimensions, concepts, context experiment and native explorer | Review Muse on desktop and mobile |
| Components | Shared projection, attention, FFN, residual and cache helpers reuse existing drawing and example code | Migrate remaining family-specific logic incrementally |
| Persistence | Local catalog and versioned ZIP with manifest | Choose private storage and verify restoring a new approved snapshot in a fresh Cloud task |
| Familiar model | Dense Qwen3 replay through the existing publication gate and exact shape checks | Qualify more families individually |
| Unfamiliar model | Real Dory recurrent layout and simulated unknown options held for review | Require source, order, shapes and regression examples before enabling |
| Scheduling | Local scan ready, hosted schedules unchanged | Test a read-only nightly job against private snapshots after review |
| Production | Separate preview only | Explicit approval before integration |

The proposed nightly sequence is to reuse the existing daily watcher output at 23:00 Asia/Karachi, run `reader/review.py` in a read-only job and retain the report and candidate privately. Skip new builds on unchanged revisions. Give Codex only new unresolved mechanisms and their evidence. Run full tests for renderer changes. Keep release approval separate. No automation is installed by this folder. This design avoids model calls in routine scripts. It does not establish a weekly usage percentage or free hosted compute.

### Adding support

Start in [admission.py](admission.py). A new family must satisfy the existing publication rules and a family-specific inventory check. Include a known passing record and negative tests for swapped projection axes, missing tensors, alternate layer order and unknown operations. The adapter must supply independent provenance, layer order, cache semantics and concept keys. Do not transfer another checkpoint's scores, capabilities or predictions. Put reusable visual logic in [components.js](diagram/components.js) and connect it to the native explorer. Review the output before changing either catalog file.
