# ArchWatch

[Reader](https://archwatch.vercel.app/) · [Compare](https://archwatch.vercel.app/compare.html) · [Concept guides](https://archwatch.vercel.app/concepts/)

ArchWatch explains model architectures through interactive diagrams, tensor dimensions, layer schedules and worked examples. The public catalog is frozen at 52 distinct models. Discovery, automatic model additions and Gemini diagram generation are paused.

## Build

Use Python 3.12 and uv. The production build uses committed inputs and needs no Hub credentials.

```sh
uv sync --locked --python 3.12
uv run --frozen python tools/release.py
uv run --frozen python tools/check_release.py
python3 -m http.server 8000 --directory site
```

The browser check needs Chrome. The build replaces the generated site directory. Reader is the homepage and Compare V4.1 is served at /compare.html. The supporting exporter in reference_pages.py preserves the separate model reference archive, review queue, downloads, concept lessons and feed. Archive membership is independent of the Reader catalog.

## Release policy

The baseline catalog has 25 entries. The first 14 graph specifications replace one entry and add 13. Seven Gemma and eight hybrid specifications replace one more entry and add 14. The Qwen3.5-0.8B-Base migration replaces the existing diagram in place.

The production compiler checks the 15 reviewed exceptions against exact revisions and canonical specification hashes in reader/release.json. Family holds remain active for other inputs. The preview compiler alone cannot publish. The release must also match the complete ID list and both reviewed HTML hashes in reader/integrated/checksums.sha256. Investigate differences before changing any pins.

## Verification and deployment

ArchWatch verification runs public checks on pull requests. Trusted main and feat/reader pushes require the HF_TOKEN Actions secret to prefetch checksum-pinned gated sources. Core tests, lint, Reader suites, release hashes and browser checks run in the consolidated workflow. Reference audit remains manual.

Vercel uses vercel.json and tools/release.py. Automatic Git deployments remain disabled. Release a clean verified commit using the linked Vercel project after CI passes. Keep generated outputs, credentials and caches out of Git.

See [Reader reproducibility](docs/reader-reproducibility.md) and [graph specification](docs/reader-graph-spec.md) for the underlying evidence and qualification checks.
