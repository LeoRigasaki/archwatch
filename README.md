# ArchWatch

[Reader](https://archwatch.vercel.app/) · [Compare](https://archwatch.vercel.app/compare) · [Concept guides](https://archwatch.vercel.app/concepts/)

ArchWatch explains model architectures through interactive diagrams, tensor dimensions, layer schedules and worked examples. The public catalog is now 49 models including DeepSeek-V3.2, Qwen4-35B-A3B and Inkling 2 Mini. Six were removed by decision in [Phase 6A](docs/catalog-integrity-6a.md). Daily discovery produces a review report only. The release builds offline from reviewed inputs. The separate research tools support model-assisted drafts. The visitor assistant remains separate.

[Current phase, roadmap and verification](PHASES.md) · [Gemini pilot results and files](PHASES.md#gemini-lab)

## Build

Use Python 3.12 and uv. The production build uses committed inputs and needs no Hub credentials.

```sh
uv sync --locked --python 3.12
uv run --frozen python tools/release.py
uv run --frozen python tools/check_release.py
uv run --frozen python tools/check_routes.py
uv run --frozen python tools/preview.py 8000
```

The browser check needs Chrome. The build replaces the generated site directory. `tools/release.py` refuses any output whose Reader or Compare page differs from [the reviewed checksums](reader/integrated/checksums.sha256) or whose membership differs from the approved list, so a successful build from a clean checkout is the reviewed release. It writes 98 public files to `site/`. Open http://127.0.0.1:8000/ for the homepage or /sitemap for the full route list. Use the preview server for clean URLs. The release packages Reader at /models/{publisher}/{model}, Compare at /compare, the searchable finder at /models, rankings, concept guides and the feed. Legacy archive tests write only to build/reference.

## Release policy

The baseline catalog had 25 entries; 19 remain after the Phase 6A removals, which reader/release.json records as six exact-ID exclusions. The first 14 graph specifications replace one entry and add 13. Seven Gemma and eight hybrid specifications replace one more entry and add 14. The Qwen3.5-0.8B-Base migration replaces the existing diagram in place. DeepSeek-V3.2 is an individually approved record in reader/approved. Qwen4-35B-A3B and Inkling 2 Mini are generated entries whose reviewed YAML snapshots are pinned by hash. The release lists all 49 IDs.

The production compiler checks the 17 reviewed exceptions against exact revisions and canonical specification hashes in reader/release.json. Family holds remain active for other inputs. The preview compiler alone cannot publish. The release must also match the complete ID list and both reviewed HTML hashes in reader/integrated/checksums.sha256. Investigate differences before changing any pins.

## Verification and deployment

ArchWatch verification runs public checks on pull requests. Trusted main pushes require the HF_TOKEN Actions secret to prefetch checksum-pinned gated sources. Core tests, lint, Reader suites, release hashes and browser checks run in the consolidated workflow. Reference audit remains manual.

Vercel uses vercel.json and tools/release.py. Automatic Git deployments remain disabled. Release a clean verified commit using the linked Vercel project after CI passes. Keep generated outputs, credentials and caches out of Git.

See [Reader reproducibility](docs/reader-reproducibility.md) and [graph specification](docs/reader-graph-spec.md) for the underlying evidence and qualification checks.

## Architecture discovery

The daily [Architecture discovery workflow](.github/workflows/discovery.yml) runs at 04:37 UTC on main and supports manual runs. It reads public Hub metadata and root configurations. The job has read-only repository permissions and receives no Hub or model-provider secret. It creates no branches, PRs, model records or deployments. Download the run artifact within 14 days.

Run locally from a synced checkout with the same commit as the artifact. Local Hub clients may use locally configured credentials. Treat downloaded snapshots as untrusted data.

```sh
.venv/bin/python tools/release.py
.venv/bin/python tools/discovery.py
.venv/bin/python tools/discovery.py --replay build/discovery/snapshot.json --out build/replay
cmp build/discovery/report.json build/replay/report.json
```

- `production/architecture-index.json` under build lists every reviewed diagram revision, source revision, layer schedule and mechanism variant from this build. Legacy entries expose layer types only. A diagram and its profile can reference different revisions.
- `discovery/snapshot.json` records the inspection pool, errors, budgets and extracted facts. Replay repeats selection without contacting the Hub. Use the same checkout and registry to reproduce the result.
- `discovery/report.json` compares a config-only v2.1 baseline with v3 on the same intake. Both omit research, canonical substitutions and weight inspection. Each method ranks analysis and research separately, up to five picks each. Check discovery_errors and excluded before interpreting empty queues.
- V3 includes the complete Reader catalog. Exact revisions are skipped. Structural matches suggest reuse and do not establish common provenance. Unknown mechanisms, unconsumed structural fields and custom implementations need research. Neither queue grants admission. Measure yield and false positives across multiple days before changing the thresholds.

Historical illustration metadata and validation rules remain available for reference pages. Visitor-side assistance is independent of the build.
