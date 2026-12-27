# Reader graph specification, version 1

ArchWatch Reader models can be described declaratively: a model entry names reusable mechanisms, binds them to
verified record fields and points at the tensor shapes that confirm them. The catalog compiler (`reader/graph.py`,
called from `reader/catalog.py`) resolves every dimension, checks it, and emits plain data for the shared renderer
(`reader/diagram/graph.js`). Nothing in a specification is executed.

## Files

| File | Holds |
|---|---|
| `reader/catalog/mechanisms.yaml` | The shared library: mechanisms, layer templates, example and icon registries. No model facts. |
| `reader/catalog/archwatch.yaml` | The approved catalog, `version: 1`. Unchanged; it cannot contain `graph:`. |
| a version-2 catalog file | `version: 2`, `models:` and optional new `concepts:`. Entries may carry `graph:`. Loaded with `build.py --add`. |
| `reader/specgen.py` | Generates a version-2 entry from an admitted pipeline record. |
| `reader/semantics.py` | Semantic validation of every compiled graph (meaning, not form); see below. |
| `reader/catalog/concepts-candidate.yaml`, `reader/concept_scope.py` | Candidate concept definitions, and the rules (over verified values) that attach them to a model. |
| `reader/profile_text.py` | Profile text whose numbers are field placeholders rendered by the compiler. |
| `reader/factsheets.py` | Deterministic fact sheets (JSON and Markdown from the same structure). |
| `reader/diagram/graph.js`, `reader/src/runtimes.js` | The shared renderer and the runtime cache choice; included only when a catalog needs them. |

## Compatibility

* Catalog `version: 1` files load exactly as before and render byte-identically (the build includes the graph
  modules only when some model has a compiled graph).
* `version: 2` files may add models and concepts. A concept defined twice must be identical. Models may not
  override approved models.
* A graph entry must not declare Reader fields the compiler derives: `context`, `params`, `cache`,
  `source_commit`, `source_url`, `config`, `card` and the drawing's `dense`.

## Values and expressions

* A **field path** names a record field, dotted for nested values: `hidden_size`, `moe_routing.topk_method`.
  An unknown path is an error ("unresolved dimension reference").
* A **parameter** is a mechanism-local name bound to a field path (`params:`); a model may rebind it to another
  existing field with `bind:` (for example `width: dense_ffn_intermediate`). Literal numbers cannot be bound.
* A **derived value** is an expression: a parameter name, an integer literal, or `[op, a, b]` with `op` in `add`,
  `sub`, `mul`, `div` (exact). Expressions nest; there is no other syntax.
* A **check** is `[eq|gt|ge, a, b]`; a string `b` that is not a parameter is a literal (`[eq, topk_method, noaux_tc]`).
* A **template** substitutes `{name}` (integers with thousands separators) or `{name|raw}`. Unknown names fail.

## Mechanism (library)

```yaml
mechanisms:
  <name>:
    title: str
    kind: attention | ffn | output | embedding | head
    label: template             # operation name in the layer (e.g. MLA, MoE)
    overview: str               # ffn only: label in the stack overview (e.g. "Dense FFN", "MoE")
    marker: experts | dense     # ffn only: overview marker
    layer_type: str             # attention only: the record layer type it draws
    placement: after_dense      # optional: layers must start right after the record's dense_layers
    params: {local: field.path}
    derived: {name: expression}
    checks: [check, ...]        # must hold for every model
    variants:                   # explicit, supported implementation variants; anything else is rejected
      <variant>: {note: str, requires: [check, ...]}
    tensors: {tensor.name: [expression, ...]}   # exact shapes expected in the model's block
    extra_params: name          # parameters not in block_shapes (e.g. routed experts), for count checks
    caches:                     # attention only: cache representations
      <representation>: {name: str, per_layer: expression, text: template}
    layer_params_check: [want, extra]   # output only: want = one decoder layer + extra (MTP count check)
    concept: str                # output only: the concept that opens this stage
    concept_label: template
    evidence: [key, ...]        # evidence keys a model must provide to use this mechanism
    lanes: [caption, ...]       # lane captions
    input: template             # section input label
    nodes: [node, ...]
```

### Nodes and connections

```yaml
- id: stable_identifier         # unique within the mechanism; referenced by edges and evidence anchors
  label: template               # unique within the section after rendering
  sub: template                 # dimensions shown in the details
  text: template                # what the operation does
  tags: [concept, ...]          # concept associations (must exist in the catalog's concepts)
  icon: registry id             # visual primitive
  at: [lane, column]            # grid cell; no two nodes share one
  from:                         # named inputs: other nodes or the section input
    - {node: id, label: template, route: down | up | {track: lane}, optional: true}
    - {input: true}
  requires: n                   # minimum number of inputs (merges)
  output: template              # section output (residual add follows in the layer template)
  loop: str                     # explicit decoding loop back to the next pass (never an edge)
  optional: true                # optional execution path (drawn dashed)
  example: {id: registry id, args: {name: parameter}}
  evidence: key                 # the primary source for this node
  qualified: str                # a stated uncertainty (e.g. a serving-runtime convention)
  op: operation                 # what the node computes (semantic vocabulary in reader/semantics.py OPS)
  tensor: header key            # the weight this node applies, resolved in the section's tensor block
  shape: [axis or dimension, ...]  # output shape; seq, batch, patches, image_tokens are symbolic axes
  attrs: {name: value}          # semantic attributes (mask, softmax_mult, factor, groups, keep, rank, order, ...)
  expand: mechanism             # a reusable sub-mechanism drawn inside this part when it is expanded
```

`attrs` values are literals or parameters/expressions resolved like dimensions. `expand` compiles the named
mechanism (for example `pixtral_layer`, kind `vision_layer`) as its own section, keyed `<section>/<node id>`, bound
to the parent's parameters and tensor block; the renderer opens it below the part with the usual expand control.

The compiler rejects: duplicate identifiers, unknown endpoints, nodes without inputs or with fewer than
`requires`, cycles (loops must be declared with `loop`), operations not reachable from the input or with no path to
an output, unknown icons or examples, wrong example arguments, unsupported routes, and evidence keys the
mechanism does not declare.

### Layer templates

`pre_norm_residual` (norm → attention → add, norm → ffn → add) is the only supported template. It contributes the
`input_layernorm` and `post_attention_layernorm` tensors and the residual connections drawn by the layer view.

## Variants and features (patches)

A mechanism's `variants` are mutually exclusive implementation variants; its `features` are optional additions.
A model section names exactly one variant and any number of features. Each is a data patch applied, in order, to a
copy of the base mechanism:

```yaml
<variant or feature>:
  note: str
  requires: [check, ...]            # must hold for the model
  params: {local: field.path}       # added or rebound (the model may still `bind` them)
  drop_params: [local, ...]         # parameters this variant does not use
  derived: {name: expression}       # added or replaced
  checks: [check, ...]
  tensors: {name: [expression]}     # added or replaced
  drop_tensors: [name, ...]         # must exist in the base
  caches: {representation: {...}}
  lanes: [caption, ...]
  nodes:
    remove: [id, ...]
    add: [node, ...]
    patch: {id: {field: value}}     # replace fields (label, sub, text, at, from, example, ...)
    append: {id: {text: str}}       # append to text fields
```

Every variant, and every variant combined with each feature, is resolved and graph-checked when the library loads.
Unknown variants or features are rejected. Library version 1 defines:

| Mechanism | Variants | Features |
|---|---|---|
| mla | q_lora, direct_query | yarn, llama4_query_scale |
| moe | sigmoid_noaux_tc, sigmoid_noaux_tc_grouped, softmax_greedy, softmax_topk_norm | multi_shared |
| swiglu | silu | |
| mtp_decoding | single_layer | |
| decoding | standard | |
| pixtral_vision (kind input) | patch_merge_projector | |
| token_embedding, output_head | untied | |

## Named functions

An expression may call a registered pure function: `[name, a, b]`. Version 1 registers `yarn_mscale_sq`
(`(0.1 · m · ln factor + 1)²`, the YaRN softmax-scale multiplier). The value is kept exact; templates round it to
four decimals for display only, and the semantic validator compares the exact value. Nothing else runs.

## Validation layers

Four independent layers, each able to reject a specification on its own:

| Layer | Code | Proves |
|---|---|---|
| Schema | `reader/graph.py` | known mechanisms and keys, resolved values, tensor shapes equal to the headers, valid wiring |
| Semantic | `reader/semantics.py` | each operation means what the checkpoint computes: MLA query path, cache sources and widths; exact YaRN multiplier; query position scale placement; score function, selection bias (selection only), group ranking, renormalization, scale, expert counts, shared-expert parallelism; SwiGLU gate/up parallelism; vision residuals and norm placement; MTP hidden-state source and concatenation order; image-token replacement; cache bytes recounted independently |
| Evidence | `reader/graph_evidence.py` `check_graph_evidence` | the specification's evidence block equals what the registries select for this exact checkpoint (no borrowed, edited, re-anchored or unpinned entry) |
| Browser | `reader/checks/*_browser.py` | the rendered diagram, from expectations computed independently of the YAML (pinned fixtures, Python router ports) |

The semantic rules use operations, wiring and values only, never a model or family name. They read code-fixed and
runtime facts (`moe_scoring`, `group_score`, `mtp_hidden_source`, `mtp_concat_order`) from the registries; for
synthetic test fixtures (`synthetic/` IDs) the fact-dependent rules are skipped. `reader/checks/mutations.py` keeps a
matrix of deliberate mutations and the layer that catches each.

## Profiles, concepts and context

* A version-2 entry's `reader.profile` is a template: numbers are field placeholders (`{num_layers}`,
  `{cache_mla_latent}`), rendered by the compiler from the verified values and the compiled cache. A digit outside a
  placeholder is an error.
* Candidate concepts are defined in `reader/catalog/concepts-candidate.yaml` and attached to a model by
  `reader/concept_scope.py` only when its verified values show the feature; a definition travels with the
  generated file of a model that uses it.
* `checkpoints/<repo>.yaml` may carry `context: {advertised: {wording, lines}, runtime_example: {tokens, runtime,
  wording, lines}, note}`. The compiler derives `context_detail` (configured maximum from the configuration, plus
  these quoted values); the candidate Reader shows them as separate rows and never converts "128K"-style wording.

## Input stage and vision blocks

`graph.input` names an `input`-kind mechanism drawn in the Reader's input stage (for example `pixtral_vision`).
Its `tensors` path may point at a vision block (`layers`, `tensors`, `stem`, `projector`); expected tensor names are
then prefixed `stem.`, `layer.` or `projector.`, and the block's layer count must equal the mechanism's `v_layers`.

## Migrating an approved model

A version-2 entry may carry `replaces: <revision>` for an approved entry with the same ID and revision. The
approved entry is not modified: it is compiled for comparison, its curated Reader content is inherited at load time,
every architecture value both entries state must agree, and the replacement takes the approved entry's place in the
order. Approved builds (`build.py` without `--add`) never see the replacement.

## Evidence registries

`reader/evidence/` holds four kinds of evidence, selected per checkpoint by `reader/graph_evidence.py`:

| File | Applies to | Holds |
|---|---|---|
| implementations.yaml | `checkpoint: repo@revision` (shipped code) or `model_type` + `requires_fields` | line anchors per mechanism.node, code-fixed facts (e.g. `moe_scoring`), cache representations, notes |
| runtimes.yaml | `model_type` (+ fields) | serving-runtime cache placement, MTP wiring, native-config remapping, runtime facts |
| reports.yaml | the exact checkpoints listed | sections used, notes per mechanism.node |
| checkpoints/<repo>.yaml | one exact revision | card lines and notes, header notes, cache labels, context wording, uncertainties, holds |
| comparisons.yaml | the models listed | independent comparison values (never a source of facts) |

Shipped code takes precedence over a library port for the same checkpoint; a checkpoint file for another revision
is an error; nothing is inherited from another checkpoint. A checkpoint's `holds` stop specification generation.

## Model graph (version-2 entry)

```yaml
graph:
  layer: pre_norm_residual
  input:     {mechanism, variant, tensors: vision}               # optional
  attention: [{mechanism, variant, features: [...], layers: [first, last], tensors: block path, bind: {...}}]
  ffn:       [{mechanism, variant, layers: [first, last], tensors: block path, bind: {...}}, ...]
  output:    {mechanism, variant}
  embedding: {mechanism, variant}
  head:      {mechanism, variant}
  cache:
    runtimes: [{representation, used_by: str, evidence: key}, ...]   # first is the default
    expect: {representation: bytes per token}                       # independent value (admission), must match
  evidence:
    <key>:
      kind: config | safetensors-headers | implementation | model-card | report | serving-runtime (synthetic: test fixtures only)
      url: pinned https URL (…/blob|tree|resolve/<40-hex commit>… or arxiv.org/abs/<id>)
      title: str
      lines: {mechanism.node: "L…"}   # line anchors in that source
      notes: {mechanism.node: str}    # model-specific facts appended to the node text
```

Layer ranges are 1-based and inclusive; each slot must cover layers 1..`num_layers` exactly once, in order.
`tensors` is a path into `block_shapes` (`mixers.full_attention_mla`, `ffns.1`); ffn blocks must cover the same
layers. Every expected tensor must match exactly, and every tensor in the block must be described by the
mechanism or the layer template. Cache bytes per token are `2 × per_layer × layers using that attention section`.

Synthetic test fixtures use evidence `kind: synthetic`, which is accepted only for IDs under `synthetic/`.

## Adding a model

1. Run the ArchWatch pipeline and publication gates; the record must pass Reader admission (`admission.py`).
2. `python reader/specgen.py <record.json> --output <model.yaml>` proposes the graph from the record's features.
3. `python reader/build.py --add <model.yaml> --output <candidate.html>` compiles, validates and renders it.

A model whose features are all covered by existing mechanisms needs no renderer change. A new mechanism is added
to the library (nodes, tensors, checks, variants) with any new worked example registered in `graph.js`.
