# Reader architecture integrity

How the Reader turns verified architecture data into its pages, what it checks, and what is still specialized.
Read this before adding a model, a mechanism or a renderer.

## Catalog and compilation

- **One source:** `catalog/archwatch.yaml` holds all 25 models, the shared concepts and shared settings. There are
  no per-model files and no JSON catalogs.
- **Per model:** `id`, `revision` (pinned diagram commit), `architecture` (schedule, dimensions, `block_shapes`
  tensor shapes), optional `vision` (its own `architecture`), `reader` (profile text, evidence links, `params`,
  `cache`, `spec`, notes) and `diagram` (concept tags).
- **Shared:** `startModel` (first page; entry order never matters) and `counting_convention`.
- **Configuration file:** `architecture.config_file` names the file the checkpoint ships (`config.json` by default,
  `params.json` for Mistral-native releases). Canvas links use it at the diagram revision; the profile `config` link
  must name the same file at the profile revision (`source_commit`).
- **Flow:** `catalog.py` expands each `schedule` (groups of `repeat` × `pattern`) into `layer_types`, derives values
  that must not be declared (vision `adapter_widths` from `block_shapes.adapter`), and splits each entry into the
  Reader profile and the canvas record. `build.py` validates everything below, then embeds both into one offline
  `index.html`. A failed check writes no output.

## Supported mechanisms

Layer kinds: `full_attention`, `sliding_attention`, `full_attention_mla`, `gated_dsa_mla`, `kda_linear`, `mamba2`,
`mlp`, `short_conv`, `linear_attention` (Qwen3.5 Gated DeltaNet only), vision `window_attention`. Mixture of experts,
attention output gates, QK norm, sandwich norm, sliding windows, partial RoPE and tied embeddings are read from
fields. Anything else is refused by the build.

## Validation and evidence

Every number shown must come from a YAML field that is itself backed by a config value, a tensor shape or a pinned
source, and is named in a comment next to the field when the pipeline does not supply it.

Two different kinds of checking happen, and only the first runs on every build:

- **Structural validation (every build, offline):** the YAML must be internally consistent. Schedules expand to the
  declared counts, declared dimensions agree with the declared tensor shapes, implementation contracts hold, counts
  follow the counting convention, links name the shipped file at the pinned revision. This catches a wrong or
  mistyped YAML value whose shapes and fields disagree, but it cannot detect a YAML entry that is consistently wrong
  everywhere, because it never reads the checkpoint.
- **Evidence reconciliation (when a record or private evidence exists):** the YAML is compared with independent
  sources. For the 22 models with an ArchWatch pipeline record, `review.py` compares the matching diagram revision
  with the record's published fields, and `test_reader.py` replays a real record. For the three Reader-only models
  the YAML was reconciled once, by hand, against the pinned config, safetensors headers and reference code kept in
  the private evidence archive; there is no automated re-check for them.

- **Schedules:** the expanded layers must match `num_layers` and `layer_type_counts`.
- **Tensor shapes:** `block_shapes` must agree with heads × head width, FFN width and hidden size.
- **Implementation contracts** (`validation.py`): a contract derives the tensors a mechanism must have from config
  fields, following one named reference implementation, and checks shapes, orientation, presence, extras and, where
  it matters, order. A mechanism without a contract is refused rather than assumed to behave like another model's.
  - Muse vision adapter: `pixel_shuffle` (hidden × merge²) → `fc1` → `fc2` → `vision_projection` → decoder width.
    `linear_chain` derives the widths from `[out, in]` shapes and checks adjacent widths.
  - Qwen3.5 Gated DeltaNet: `in_proj_qkv`/`conv1d` use 2·key + value channels; `in_proj_z`/`out_proj` the value
    width; `A_log`, `dt_bias`, `in_proj_a`, `in_proj_b` one per value head; `norm` the value-head width. The cache
    is a float32 recurrent state [value heads, key width, value width] plus the conv state padded to the full kernel
    in 16 bits, and the declared cache must equal it.
- **Specification rows:** `reader.spec` lists row keys; each row reads named fields, and the build refuses a row
  whose inputs are missing or inconsistent (for example an attention gate not confirmed by its projection shape).
- **Renderer contracts:** `RENDERER_FIELDS` lists the fields the specialized `gemma4_unified` and `qwen3_5` renderers
  read; a missing one fails the build instead of the page.
- **Notes:** `spec_note` may only use `{params_total}`, `{weight_files}`, `{card_params}`. `card_params` must be
  within 2% of the counted total.
- **Tests:** `checks/test_reader.py` mutates the real YAML for each failure (wrong widths, missing or extra tensors,
  reversed axes, wrong order, wrong kernels and cache values, wrong counts) and checks that the build refuses it.
  `checks/browser.py` runs all 25 models and a build with the model entries reversed.

## Counting convention

The Reader implements ArchWatch counting convention 2 (`config/counting-conventions.yaml`): the main parameter total
excludes multi-token-prediction modules, which are reported separately. In the YAML, `params.total` and
`params_total` are the main model; `params.mtp` and `params_mtp` the MTP module; `params_stored` the complete
checkpoint, which must equal main + MTP so no module is counted twice. Qwen3.5-0.8B-Base: language model
752,393,024; vision encoder 100,592,896; main model 852,985,920; MTP 20,452,864; stored checkpoint 873,438,784. The
other 24 catalog entries report no MTP module. For the 22 entries with pipeline records, the main totals
match those records.

## Reader-only models

The Reader has 25 models; 22 have an ArchWatch pipeline record in `data/models`. The three Reader-only models are
Muse Glimmer 1.5 30B, Gemma 4 12B and Qwen3.5 0.8B Base. Their facts come from the pinned checkpoint, config and code
(see evidence reconciliation above).

- **Muse-Glimmer-1.5-30B:** the pipeline's deterministic analysis passes its publication gate. `qk_norm` is a
  weightless RMSNorm, so it is confirmed from code rather than tensors; `softcap` and `output_multiplier` from config
  and code; the adapter from three tensor headers.
- **gemma-4-12B (Unified):** config and weights agree on 48 layers and 11,959,730,224 parameters. The pipeline
  withholds both because its model-card parser reads the 26B A4B table (30 layers, 25.2B) instead of the card's 12B
  Unified column (48 layers, 11.95B). The parser lives outside the Reader and is not changed here. The `gemma4`
  publication hold covers the 26B model, not this `gemma4_unified` checkpoint.
- **Qwen3.5-0.8B-Base:** the pipeline has no memory (cache) rule for Gated DeltaNet and, until its layer-pattern
  rules include `linear_attention`, does not verify the pattern. The Reader's cache follows the reference code: four
  conv taps (the pipeline's KDA rule uses kernel − 1, which does not transfer to this implementation).

## Gemma 4 12B cache assumptions

The memory figures are a logical cache estimate for one sequence (batch one), in BF16, with K and V stored
separately per layer and no KV-head expansion, allocator overhead or runtime-specific compression.

- **Global layers (8):** one KV head of width 512. The K/V projection is shared (`attention_k_eq_v`), but K and V
  differ after normalization and RoPE, so both are stored: 8 × 2 × 1 × 512 × 2 B = 16,384 B per token, growing with
  the sequence (`cache.grow`).
- **Sliding layers (40):** eight KV heads of width 256: 40 × 2 × 8 × 256 × 2 B = 327,680 B per token, capped at the
  1,024-position window (`cache.window`, `cache.window_full` = 335,544,320 B).
- **Known difference:** the memory estimate (`cacheBytes`) caps sliding layers at the full window (1,024 positions);
  the Gemma worked example (`gemma.js state()`) keeps window − 1 = 1,023 positions after a token, as a dynamic sliding
  cache does. The estimate is therefore one position per sliding layer higher (327,680 B in total).

## Specialized rendering that remains

- `diagram/muse.js`: annotated Muse examples. `build.py validate_muse` pins the values they assume.
- `diagram/gemma.js`: the Gemma 4 Unified decoder (global layers with their own head width, shared K/V). Its
  `details()` function is never called and is a candidate for removal.
- `diagram/core.js`: Qwen3.5 DeltaNet and gated GQA panels, LFM3 groups (derived from the schedule, re-phased to
  start at full attention), Gemma RoPE labels. Numbers are derived; the branches are still chosen by `model_type`.
- `src/app.js`: model-specific prose (derived numbers, fixed wording), search aliases, and gpt-oss benchmark and
  routing content tied to the model ID.

## Next reusable components

1. Specification rows as the general mechanism for every model, not only Muse and Qwen3.5.
2. One implementation contract per mechanism (MLA, DSA, KDA, Mamba-2, short conv), each with a passing record and
   negative tests, so new families plug in without new branches.
3. Prose templates that read the same helpers as the rows.
4. Evidence references stored as data next to each field, and the counting-convention label shown on the page.
