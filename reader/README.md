# ArchWatch Reader

The release serves **52 models**. From the repository root run `uv run --frozen python tools/release.py` and open `site/index.html` or `site/compare.html`. See the [phase plan](../docs/NEXT_STEPS.md) before changing the build.

## Original 25-model local review

The instructions below describe the original portable catalog. Its export and private recovery assets may be absent from a fresh checkout.

Open `index.html` in Chrome. It embeds all 25 models, diagrams, fonts and examples. The first view is Muse Glimmer 1.5 30B. The optional source links need an internet connection. Leave external provider settings empty for offline use.

## Five things to try

The Architecture section is one bottom-up isometric diagram (Reader V4). Everything below happens on that canvas.

1. Select **+** next to the **13×** block. The repeat opens in place, then a repeat, then a layer, each inside its parent, with the connecting arrows and both residual additions.
2. Use **Go to layer** and pick Layer 4. The diagram expands 13× › Repeat 1 › Layer 4: three local layers run first, then one global layer.
3. Select **Concepts**, then **NoPE**. The diagram jumps to the first global layer and highlights it. Worked examples open next to the operation they illustrate; they use sample values and do not run a model.
4. Select **Trace** to step a token through the structure (no inference), and **Vision · 50** to explore the 50-layer vision tower and its merge into the decoder.
5. Zoom with **−** and **+**, use **Fit all** and **Full screen**, or switch models from the title. The same diagram serves all 25 models.

## One source for the Reader

[archwatch.yaml](catalog/archwatch.yaml) contains all 25 models. Each entry includes the pinned diagram revision, architecture, Reader profile, evidence links and diagram annotations. Shared concepts, artwork and comparison data follow the models. [catalog.py](catalog.py) expands the schedules and [build.py](build.py) validates the result and embeds each diagram with its model in one offline HTML file. There are no model files to fetch at runtime.

For example, the Muse Glimmer decoder uses this fragment inside its architecture entry.

```yaml
schedule:
  - repeat: 13
    pattern: [sliding_attention, sliding_attention, sliding_attention, full_attention]
num_layers: 52
layer_type_counts: {sliding_attention: 39, full_attention: 13}
```

Model order in the file does not matter: `shared.startModel` names the first page, and model-specific controls are tied to model IDs. The Technical specifications rows are derived from each entry's verified fields; `reader.spec` lists which rows a model shows (for example `[local-global, per-head, cache]`) and `reader.spec_note` may use `{params_total}`. `build.py` refuses rows whose inputs are missing or inconsistent. Validation rules, implementation contracts, the counting convention and remaining specialized renderers are documented in [docs/architecture-integrity.md](docs/architecture-integrity.md).

Groups execute in file order. Each group repeats its entire pattern. Vision has its own schedule under the same model. The layer inventory and checkpoint tensor shapes provide checks on the expanded sequence. The diagram revision and profile source revision may differ. Keep both pins.

The catalog is a reviewed build input. Modify a copy for experiments. The existing JavaScript renderer supplies the supported operations and examples. Adding a new mechanism requires implementation and evidence checks. The separate `data/models/` records are the raw publication pipeline inputs and include held models. Review compares matching diagram revisions against their published fields. The three Reader-only entries currently have no matching local pipeline record.

## Run it again

Run from the repository root with the project environment installed. The build needs Python 3.12 and PyYAML, both available in the project environment after `uv sync --frozen`. The review commands use the existing ArchWatch package and dev dependencies. Browser tests use installed Chrome.

```sh
.venv/bin/python reader/build.py
.venv/bin/python reader/review.py
.venv/bin/python reader/review.py --full
```

To open directly on another diagram while keeping the full library, use a model ID and a separate output file.

```sh
.venv/bin/python reader/build.py --catalog reader/catalog/archwatch.yaml \
  --model Qwen/Qwen3-0.6B-Base --output reader/build/preview.html
```

The default build command validates and assembles the portable HTML. The review command scans local pipeline records in `data/models` and writes [the report](build/report.json). It only renders [a candidate](build/candidate.html) when a compatible new record exists. A candidate never edits the catalog. The full command also rebuilds the 25-model baseline, runs Python and offline browser checks, replays the real Qwen3 record and produces a versioned private archive. Build outputs are ignored by Git.

To review a separate directory of ArchWatch analysis records, run `.venv/bin/python reader/discover.py PATH`. This takes analyzed JSON from the existing watcher, not raw Hub configurations. The watcher already discovers releases and checks checkpoint headers. Running the local Reader requires no Hub access, model download, AI service, or deployment.

## Source and integrity

- [Recovered Cloud source](private/Cloud-source.zip) contains the development files and the 26-file Muse evidence set, including the 12 headers, index, pinned configuration, original analysis and reference implementation text. This is a compact reconstruction. Historical screenshots and redundant exports were omitted. Extract it separately and run `python3 src/build.py` inside the extracted folder to reproduce the prior export. Its SHA-256 is `1370d3f56a4c6b2c12f45f3845e6f248397610af941eabbd7c2295c2461666af`. The restored single diagram matches that export screen for screen; the HTML bytes differ because the catalog is now compiled from YAML.
- [Muse checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) and [reference implementation](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py) are pinned independently. They are the only Muse sources.
- A private snapshot contains the Reader source, offline export, checksums and the Cloud source archive when present. Extract into a separate folder, enter its `reader` directory, then run `shasum -a 256 -c SHA256SUMS` and `python3 build.py`. The standalone build requires PyYAML. Full ingestion and tests require the surrounding ArchWatch checkout. Never overlay unreviewed files onto the baseline.

## Roadmap and cost controls

| Work | Local status | Next decision |
|---|---|---|
| Recovery | Complete rebuild of the prior 25-model HTML matched the original checksum | Keep the compact archive private |
| Design | Reader V4 restored: one interactive isometric diagram; the split map/explorer experiment was removed | Review Muse on desktop and mobile, then improve Muse on the same canvas |
| Components | Shared projection, attention, FFN, residual and cache helpers (cacheBytes, tested against the YAML cache terms) | Bring them onto the canvas in place, family by family |
| Persistence | Local catalog and versioned ZIP with manifest | Choose private storage and verify restoring a new approved snapshot in a fresh Cloud task |
| Familiar model | Dense Qwen3 replay through the existing publication gate and exact shape checks | Qualify more families individually |
| Unfamiliar model | Real Dory recurrent layout and simulated unknown options held for review | Require source, order, shapes and regression examples before enabling |
| Scheduling | Local scan ready, hosted schedules unchanged | Test a read-only nightly job against private snapshots after review |
| Production | Separate preview only | Explicit approval before integration |

The proposed nightly sequence is to reuse the existing daily watcher output at 23:00 Asia/Karachi, run `reader/review.py` in a read-only job and retain the report and candidate privately. Skip new builds on unchanged revisions. Give Codex only new unresolved mechanisms and their evidence. Run full tests for renderer changes. Keep release approval separate. No automation is installed by this folder. This design avoids model calls in routine scripts. It does not establish a weekly usage percentage or free hosted compute.

### Adding support

Start in [admission.py](admission.py). A new family must satisfy the existing publication rules and a family-specific inventory check. Include a known passing record and negative tests for swapped projection axes, missing tensors, alternate layer order and unknown operations. The adapter must supply independent provenance, layer order, cache semantics and concept keys. Do not transfer another checkpoint's scores, capabilities or predictions. Put reusable visual logic in [components.js](diagram/components.js) and connect it to the native explorer. Review the output before changing the YAML catalog.

### Integrated Reader V2 and Compare V4.1

From the repository root, use Python 3.12 with the locked dependencies.

```sh
uv sync --locked --python 3.12
.venv/bin/python tools/wave4.py
(cd build/wave4/site && shasum -a 256 -c ../../../reader/integrated/checksums.sha256)
.venv/bin/python -m http.server 8080 --bind 127.0.0.1 --directory build/wave4/site
```

Open http://127.0.0.1:8080/ or /compare.html. The complete qualification run builds
the YAML catalog, compiles candidate.html and derives both pages from that one
catalog. The presentation adapter in integrated/render.py still depends on Reader
template anchors for the Reader page. Review changes to those anchors and the rendered
pages before updating checksums. The hashes freeze the reviewed data as well as the UI.

Compare has no copy of Reader code. render.py assembles it from
[compare/page.html](compare/page.html) and [compare/compare.js](compare/compare.js),
the shared [diagram/architecture.js](diagram/architecture.js) (layer groups, block
facts, fact catalogue) and [diagram/drawings.js](diagram/drawings.js) (scale drawings),
plus the Reader's own theme.css, draw.js, kind constants and icon() read at build time.
The shared modules take a model record and read no Compare state, so the Reader
overview can use them unchanged. See
[the shared foundation plan](../docs/shared-diagram-foundation.md).

This is a local review build with held models. Keep it outside the production
publish directory. The approved Reader build and publication rules remain separate.
