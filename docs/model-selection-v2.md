# Model Selection V2 (experimental)

An opt-in, architecture-first selection experiment that runs alongside the existing watcher. It does not change
`watch.py`, `config/watcher.yaml`, tracked records, `data/seen.json`, diagrams, publication holds or the Reader
catalog. All outputs go to the ignored `build/selection/<run>/` directory.

## Method ladder

All methods share one captured snapshot, one starting state and one frozen clock. Each V2 method has its own
ledger: the network cache is shared, but every candidate a method assesses is charged to that method.

| Method | What changes | Candidates |
| --- | --- | --- |
| A | nothing: this branch's watcher (`watcher.run` + `observe` hook; normal discovery and gates; never `--process` or `--repo`) | the watcher's intake |
| A_main | production main's unmodified watcher (`followed_publishers`), run from a read-only `git archive` of `origin/main` | main's intake |
| R | ranking only | A's admitted pool |
| E_eq | + V2 eligibility, config inspections capped at A's count | A's intake |
| E | + the full inspection budget | A's intake |
| D | + corrected intake allocation | the watcher's listings, packaging variants deferred before its round-robin, tracked publishers up to 3 slots, bounded revisit reserve |
| C1 | + expanded feeds (publisher namespaces in any tag, HF daily papers, Transformers releases), ordered by recency | D's intake + feeds |
| C2 | + an optional editorial leads file | C1 + leads |

Every V2 method reports two queues, each limited to the watcher's five-model budget:

- **analysis queue**: models the existing pipeline can analyse now (its processing picks);
- **research queue**: significant models that first need extractor, verifier or Reader work.

Priority (significance), evidence confidence and readiness are separate fields. A bounded shortlist then gets
the existing detailed analysis (`pipeline.analyze`: config, code, card, safetensors headers) and the existing
gates (verifier review queue, publication `render_values`/`render_cache` and holds, Reader `compile_record`).

## Commands

```sh
# Live, bounded capture (also runs production main's watcher and the detailed-analysis shortlist)
.venv/bin/python tools/selection_experiment.py capture --run <run-id>

# Offline replays (network disabled, frozen clock); repeat and compare decision hashes
.venv/bin/python tools/selection_experiment.py replay --run <run-id> --label 1
.venv/bin/python tools/selection_experiment.py replay --run <run-id> --label 2

# Replay a changed policy against an earlier frozen snapshot without touching its original outputs
.venv/bin/python tools/selection_experiment.py replay --run <old-run-id> --variant <name> --label 1

# Comparison report, fact sheets (JSON + Markdown) and offline preview
.venv/bin/python tools/selection_experiment.py report --run <run-id> [--variant <name>]
```

Legacy selections: `A.selected` and `A_main.selected` in any `decisions-*.json`.

Hand-reviewed report mappings live in `build/selection/inputs/reviewed_mappings.yaml` and are applied to every
fact sheet (JSON, Markdown and HTML) where the same model and concept occur. The optional editorial leads file is
`build/selection/inputs/editorial_leads.json`; it is a discovery list only and stays in ignored build output.

## Evidence rules

- Architecture facts come only from `extract.extract_with_usage` / `extract_mistral_params`, cross-checked by the
  existing verifier against card and code (weight-derived candidates are dropped before weights are read).
- Parameter counts: safetensors headers counted by `weights.count` (via `pipeline.analyze`), else the publisher's
  card with its wording, else unavailable. Config-dimension estimates are never used.
- De-duplication requires verified identity: identical structural config (packaging and quantization keys removed),
  or identical extracted structure when both configs are fully understood. Partly understood look-alikes are
  listed for investigation, never merged.
- A model that states it is based on another architecture, or reuses another publisher's `model_type`, is a
  follower: its canonical source is looked up and assessed, and the follower is capped at P3 unless it has its own
  report or comparable capability evidence.
- Documents are the release's own only when the title names it or the official card labels it as its paper; a
  versioned family name in the title makes a family report; an abstract mention alone is only a mention.
- Mechanism statements carry a polarity (affirmative, comparison, citation, replaced, unclear). Only affirmative
  statements in own or family documents corroborate. Automated locations are research leads until reviewed.
- Capability significance needs one publisher table comparing the model with named comparators on the same rows.
- Documents: credential-free HTTPS on allowlisted hosts only, redirects re-validated, size/type/time caps, no Hub
  token forwarded, no excerpts stored.
