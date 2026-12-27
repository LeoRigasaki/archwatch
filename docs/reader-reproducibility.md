# Reproducing the Reader MLA/MoE candidate

The Reader candidate adds five YAML-rendered MLA/MoE checkpoints to the approved 25-model Reader (29 models; the
approved DeepSeek-V2-Lite entry is replaced in place). Everything below runs from a clean checkout of this
repository; nothing depends on files in `build/` or on a local model cache.

| Checkpoint | Revision |
|---|---|
| zai-org/GLM-4.7-Flash | 7dd20894a642a0aa287e9827cb1a1f7f91386b67 |
| moonshotai/Kimi-K2-Base | ce72df012259dcc55d945e890f815fe7ef69159c |
| deepseek-ai/DeepSeek-V3-Base | afb92e1fa402c2be2a9eb085312bb02e0384d6c7 |
| deepseek-ai/DeepSeek-V2-Lite | 604d5664dddd88a0433dbae533b7fe9472482de0 |
| mistralai/Mistral-Small-4-119B-2603 | a11f36bebf709121056b1dbcc943d1c6afbe494d |

## Requirements

* Python 3.12 or later with the project dependencies (`PyYAML`, `pytest`, `playwright`); `uv sync` or
  `python -m venv .venv && .venv/bin/pip install -e . pytest playwright`.
* Google Chrome for the browser checks (Playwright `channel="chrome"`; no browser download is needed). Without
  Chrome, run with `--skip-browser` and say so: the browser layer is then not verified.
* Network access only for the two explicit online commands below.

## Commands

One entry point, `tools/reader_candidate.py`, orchestrates the existing Reader code (`specgen.py`, `catalog.py`,
`graph.py`, `semantics.py`, `build.py`, `review.py`, the checks); it is not a separate build system.

```sh
# Online, once per checkout: download the checksum-pinned files that are not stored in Git (see Evidence below).
.venv/bin/python tools/reader_candidate.py fetch-sources

# Offline: build and verify everything (see "Network isolation" for what is blocked).
.venv/bin/python tools/reader_candidate.py verify --suite mla-moe --offline --output build/research/phase-4.4.1 \
    [--baseline <reference>/results/verify.json]

# Two isolated copies of the source tree (different directories, PYTHONHASHSEED, TZ, LC_ALL and input order). Each
# gets its own virtual environment from the committed uv.lock (`uv sync --locked`, hash-checked packages), fetches
# its checksum-pinned sources (the setup's only other network step), then runs the full `verify --offline` with
# browser checks; the two runs are compared with each other and, with --baseline, with a reference run.
.venv/bin/python tools/reader_candidate.py fresh-env --output build/research/phase-4.4.1-closeout/fresh-env \
    --baseline build/research/phase-4.4.1-audit/results/verify.json

# Online, explicit: rebuild the pinned evidence fixtures from the Hub and report differences. Never replaces the
# reviewed fixtures unless --accept is given; rejects any revision other than the pinned one.
.venv/bin/python tools/reader_candidate.py refresh [--only <repo>] [--accept]
```

`verify` performs, in order: prerequisite and import-path checks (every Reader and `archwatch` module must resolve
inside this checkout); fixture manifests; the five YAML specifications (built `--repeat` times and compared); the
candidate and five previews (built repeatedly and compared); schema, semantic and evidence validation; the
independent tensor oracle; the mutation matrix; the Reader test suites; the browser checks; fact sheets; the
approved Reader rebuilt and compared with `74fca79017d12182bd94a86c45f630f6fae311a74980690df210c27015f492f3`;
the frozen selection manifest when present; with `--baseline`, a comparison of the YAML, candidate, previews,
fact sheets, oracle outcomes, approved checksum and model set with a reference `verify.json`; `results/verify.json`
and `checksums.sha256`.

Verdicts: **pass** (every check ran and passed, exit 0); **partial** (every check that ran passed and the omitted
ones were requested with `--skip-browser` or `--partial`; they are listed under `omitted`, exit 0); **fail**
(anything else, exit 1, reasons under `failures`). A failed or missing build output, missing pinned evidence
without `--partial`, a failed browser suite, a baseline mismatch, a mutation that escapes or a differing approved
Reader is a failure. Every build removes its target first and checks its exit code, so a stale file from an
earlier run in a reused output directory can never be hashed. `fresh-env` fails when `uv sync` or `fetch-sources`
fails in a copy, when a copy imports project code or third-party packages from outside itself, or when the runs
differ.

## Network isolation (what is and is not covered)

* Python: `--offline` installs a guard in the verifying process and, through a `sitecustomize` on `PYTHONPATH`, in
  every Python child process: `socket.socket.connect` to non-local addresses and `socket.getaddrinfo` for non-local
  names raise. It does not cover non-Python processes, raw system calls from native extensions, or a child started
  with a different `PYTHONPATH`.
* Browser: every browser context is put in Playwright offline emulation and every `http(s)` request is routed to an
  abort that the check records as a failure (`reader/checks/offline_browser.py`); `file://` pages load normally.
* Not claimed: OS-level isolation (no sandbox or firewall rule is applied). The setup steps (`uv sync`,
  `fetch-sources`) use the network by design and run before the offline verification.

Individual pieces can also be run directly:

```sh
(cd reader && ../.venv/bin/python -m pytest -q checks/)                    # Reader suites, incl. test_reader_semantics.py
.venv/bin/python reader/checks/mutations.py --markdown /tmp/matrix.md       # mutation matrix
.venv/bin/python reader/factsheets.py build/research/phase-4.4.1/catalog/*.yaml --output <dir>
.venv/bin/python tools/count_rule_compare.py --output <dir>                 # counting-rule before/after report
```

## Evidence

`tests/fixtures/real/<repo>@<revision>/` holds the pinned evidence each test needs, with a `MANIFEST.json` of
sha256 checksums that `verify` checks:

| Stored for every checkpoint | `repo_info.json` (revision, licence, file list), `tensors.json.gz` (the complete safetensors header inventory: every tensor name, shape and dtype, from bounded range requests; no weights) |
|---|---|
| Stored for Apache-2.0/MIT checkpoints (GLM-4.7-Flash, Mistral-Small-4) | `config.json` (and Mistral's native `params.json`), `README.md`, `model.safetensors.index.json(.gz)` |
| Listed in `sources.json` for other licences (Kimi-K2-Base, DeepSeek-V3-Base, DeepSeek-V2-Lite) | pinned URL and sha256 of `config.json`, `README.md`, the shard index and the shipped `configuration_/modeling_deepseek.py`; `fetch-sources` downloads them into `cache/test-fixtures/` and refuses any file whose checksum differs |

Modeling code is read as text for line references only; it is never imported or executed, `trust_remote_code` is
never used, and no weights are downloaded. The admitted pipeline records the specifications are generated from are
in `reader/checks/fixtures/`.

**Offline coverage.** Without `fetch-sources`, everything that needs only stored files runs: YAML and HTML builds,
schema/semantic/evidence validation, the mutation matrix, fixture manifests, the approved Reader, and the oracle,
context and line checks for GLM-4.7-Flash and Mistral-Small-4. The oracle, context-line and code-line checks for
Kimi-K2-Base, DeepSeek-V3-Base and DeepSeek-V2-Lite and the browser checks for their dimensions need the fetched
files; the tests that need them skip with that reason and `verify` lists them under `sources_not_fetched`. After
one `fetch-sources`, the whole verification runs with the network blocked. This is not "fully offline" from a bare
checkout, and the documentation does not claim it is.

## Outputs (`build/research/phase-4.4.1/`, ignored, regenerable)

`candidate.html`, `preview/<model>.html` (each opens on its own model's Architecture tab), `catalog/*.yaml`,
`factsheets/*.json|md`, `screenshots/`, `results/` (verify.json, oracle.json, mutations.json, test and browser
logs, approved-rebuild.html), `evidence-audit/`, the Phase 4.4.1 review documents and `checksums.sha256`.

## Determinism and platform notes

* YAML, candidate HTML, previews, validation, oracle and mutation results are byte-identical across repeated
  builds, directories, `PYTHONHASHSEED`, `TZ`, `LC_ALL` and input order (`fresh-env` checks this). Version-2 files
  are read in file-name order, so `--add` order does not matter.
* Screenshots are not expected to be byte-identical across browser versions or operating systems; visual checks
  are geometric (overlaps, clipping, wiring, dashing) rather than pixel comparisons.
* A live window resize keeps the current camera zoom (shared Reader behaviour, also in the approved Reader): after
  shrinking from 1440 to 320 px some captions sit outside the canvas until "Fit all" (or reset) refits the camera.
  Changing that needs an approved-Reader change; the browser checks verify that Fit all recovers every caption and
  that all controls stay reachable at 320 px and back at 1440 px.

## What belongs in Git

Source (`reader/`, `tools/`, `src/`), the mechanism library and evidence registries, `reader/checks/` (tests,
browser checks, records), `tests/fixtures/real/` (with manifests) and this documentation. Not in Git: `build/`
(all generated output), `cache/` (including `cache/test-fixtures/`), `.venv/`.

## Troubleshooting

* `needs the checksum-pinned evidence`: run `fetch-sources` once (online).
* `does not match its pinned sha256`: the Hub file changed, the download was altered, or a cached copy in
  `cache/test-fixtures/` is corrupt (`fetch-sources` re-checks cached bytes before reporting success); nothing is
  replaced automatically. Run `refresh` (without `--accept`) to see the difference report.
* `imports_inside_checkout: false`: a module resolved outside this checkout (an editable install or `PYTHONPATH`);
  `verify` stops rather than test the wrong code.
* Browser checks fail to launch: install Google Chrome or pass `--skip-browser` (and report the browser layer as
  not verified).

## A future cloud environment

Clone the repository, create the environment, install Chrome if browser checks are wanted, run `fetch-sources`
once (the only network step), then `verify --offline`. The approved Reader checksum and the candidate checksum in
`build/research/phase-4.4.1/results/verify.json` of the reviewed run are the reference values.
