# Reader checks

The approved site and qualification experiments have separate release gates. Neither job deploys or edits the catalog.

* For public pull requests run `uv run --frozen python tools/reader_candidate.py fetch-sources --public-only` then `uv run --frozen python tools/reader_ci.py --public`. This is a partial test run. It omits gated input checks for Gemma 3 and Meta Llama. It does not authorize publishing.
* For a full local run, fetch sources without `--public-only` using a Hugging Face account with checkpoint access, then run `uv run --frozen python tools/reader_ci.py`. This requires Chrome. The two offline verifiers build the popular and qualification candidates. Use the individual commands in reader-reproducibility.md to retain previews.
* On trusted branch pushes, full verification requires a read-only HF_TOKEN repository secret with access to the pinned gated repositories. The workflow exposes it only to the fetch step. With no secret the workflow reports the missing check. Review the full run separately before release.
* CI output uses a unique temporary folder inside build/reader-ci. Success removes only that folder. Failures keep local diagnostics. Existing previews, evidence, browser caches, stored experiments and other runs are outside its cleanup scope.

Shared graph setup lives in reader/checks/graph_inputs.py. Keep tensor predictions independent from the compiler. A new model using known operations should extend the checkpoint inputs and parametrized tests. New operations need targeted semantic, negative and browser tests.

Identical tensor inventories use relative symlinks into tests/fixtures/blobs/<sha256>.gz.
Each revision retains its own manifest, source hashes and independent oracle run. A refresh
detaches a changed inventory before writing so it cannot mutate another checkpoint.
Use a checkout with Git symlinks enabled. Shared positive tests are in test_checkpoints.py.
Browser suites share diagram_controls, while model-specific expected edges remain independent.
