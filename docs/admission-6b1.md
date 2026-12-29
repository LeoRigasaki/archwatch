# Phase 6B.1 — How models enter ArchWatch

Audit of `a4107d2` on 2026-12-29. The [route table](admission-routes-46.csv) traces every released ID and revision. The [schema](candidate-v1.schema.yaml) is a design draft. Production still reads the original inputs.

## What actually ships

[release.py](../tools/release.py) calls [wave4.generate](../tools/wave4.py) in production mode. Discovery reports, popularity, and the gallery CSV have no authority to publish. Reader and Compare share the same catalog compilation. Compare receives a projection of that data. The standalone Reader is a different output.

| Input to the build | Input rows | Final models attributed to this route | Handling |
|---|---:|---:|---|
| [Version 1 base](../reader/catalog/archwatch.yaml) | 19 | 17 | Custom profiles and schedules compiled by catalog.compile_model |
| [Popular suite](../tools/reader_verify.py) | 14 | 14 | Stored JSON records, family admission, graph proposal and evidence selection |
| [Google qualification records](../reader/checks/fixtures/qualification) | 7 | 7 | Same generator with qualification enabled |
| [Hybrid pins](../reader/evidence/hybrid-review.yaml) | 8 | 8 | Rebuild from pinned inputs, hybrid.admit and compile_hybrid |
| **Total** | **48** | **46** | **Two same-revision replacements** |

DeepSeek-V2-Lite takes its graph from the popular suite. Qwen3.5-0.8B-Base takes its graph from the hybrid route. Each inherits base content at its original position. Neither adds a second model. The standalone base alone still contains both. Reject multiple replacements for the same ID before building the lookup map. The current map can overwrite an earlier replacement.

The 29 generated YAML entries pass through [specgen.generate](../reader/specgen.py). The 21 ordinary graph entries use [admission.compile_record](../reader/admission.py) and [graph.compile_graph](../reader/graph.py). Eight hybrid entries take an early return and reconstruct their exact pinned spec. All 15 marked entries need matching ID, revision and entry digest for production. [Release policy](../reader/release_policy.py) also checks exclusions and exact membership. The registry is built after page verification.

## Where to consolidate

| Current overlap or coupling | Proposed boundary |
|---|---|
| Production enumerates test suite records, a filename glob and a separate pin map. Removing a “test fixture” can remove a production input. | Give each checkpoint one explicit input descriptor. Derive suite selections separately. Keep referenced files until migration passes. |
| specgen.generate loads the base catalog for each record. Hybrid admission returns before using the ordinary drawing data. | Load a read-only base index once per build. Pass it only to adapters needing inheritance. |
| specgen.schedule groups identical adjacent layers. hybrid.spec emits a single pattern. catalog.stack expands the schedule. | Compare expanded ordered layers, including FFN differences. Preserve original encodings during migration so exception digests stay stable. |
| specgen.generate detects base replacements by ID and revision. hybrid.admit names Qwen3.5-0.8B-Base directly. | Resolve replacement once by ID and exact revision, require an explicit declaration and reject duplicates. |
| Family admission, graph proposal and hybrid inspection each interpret architecture fields. Mistral 3 routes differently with and without MLA. | Select by verified features and versioned adapter contracts. Never select by publisher or model name alone. |
| Graph and hybrid compilers recheck shapes and mechanisms after generation. Independent counters also check inventory totals. | Preserve these independent checks. Share field definitions and input handling, keeping verification independent of generation. |

## Proposed candidate contract

One immutable checkpoint per manifest. This is an intermediate record before the existing YAML compiler. It does not replace the [graph format](reader-graph-spec.md), UI profiles, palette or release allowlist. Parse with duplicate-key rejection and validate against draft 2020-12. Unknown fields fail. No candidate may declare itself approved.

- **Identity and adapter.** Pin the full repository ID and 40-character revision. Resolve a versioned adapter key against a trusted registry. A replacement must match the base ID and revision. Keep review decisions outside the candidate, bound to its digest.
- **Components.** Separate what is drawn, counted only, or held. Account for text, encoders, projectors, embeddings, heads and MTP independently. Zero layers denotes an unstacked component or an unresolved held placeholder. Never infer absence from missing evidence.
- **Execution.** A schedule group repeats a pattern of layers. Each layer lists ordered operation IDs, e.g. `{repeat: 2, pattern: [[attn, dense], [attn, moe]]}` describes four layers. Inputs identify data dependencies including residual edges. Resolve IDs per component, reject cycles, and qualify cross-component references. Reuse across layers is allowed. Expand to exactly the declared layer count.
- **Operations.** A registered mechanism defines allowed dimensions, attributes, tensor shape keys, input ports and cache or recurrent state names. Attributes carry non-dimensional values such as activation and window policy. Check ranks, positive extents, joins and state equations against evidence. Unsupported names or missing contracts hold the candidate.
- **Counting.** Use [convention 2](../config/counting-conventions.yaml). Reconcile total, embedding and separate MTP counts. A null active count requires a documented reason. Missing totals stay in the research queue before manifest creation.
- **Vocabulary (7A.3).** Both builders compare the configured `vocab_size` with the stored decoder input embedding, any separate output head and its bias (`candidate_import.vocabulary_hold`). Matching rows pass, extra rows hold and stay counted, fewer rows block with `AdmissionBlocked`, and missing or ambiguous evidence holds. Nothing is subtracted and the tokenizer is not consulted. `validate()` applies the same row rule to the manifest's own recorded shapes: a ready manifest with a finding fails, a held one must carry the vocabulary hold, and missing rows always block. The compile paths then require an exact replay of pinned evidence, so editing a shape and its vocabulary together still fails. All 46 checkpoints pass without a new hold. Building the check exposed that the Nemotron-H replay manifest recorded `embeddings.weight` under the head; it is now the embedding.
- **Provenance.** Each claim is a JSON Pointer into the manifest. Evidence IDs resolve uniquely to pinned source bytes and a locator such as a config key, tensor name or code range. Verify hashes offline. Require checkpoint-bound config and inventory, and independent implementation evidence for behavioural claims. Legacy material supports replay only. Keep restricted source bytes private.
- **Review.** Structural validation checks syntax. A separate semantic pass checks the above invariants and [6A claim holds](catalog-integrity-6a.md#claim-holds). Hold unverified behaviour even when a historical page renders. Only validated candidates may become ready for review. Release approval remains separate.

## Verification

Ran the production generator in an isolated build folder. Recorded the selected admission functions, joined input files by repository ID and checked the revision on each input against the [coverage matrix](architecture-coverage-46.csv), Reader source commit and Compare config link. All 46 matched, including Compare layer counts. Both page digests matched [the reviewed hashes](../reader/integrated/checksums.sha256). The table lists distinct admission calls in first-seen order, not the full runtime stack.

Validated the schema itself and tested 46 synthetic held envelopes using the existing IDs, revisions and inventory digests. Rejected 368 malformed variants covering revision, counting policy, hash, status, unresolved holds, empty drawn components, missing schedules and unexpected keys. These probes exercise structure only. Full semantic import and independent research remain open.

## First engineering test (see [6B.2 results](llama-import-6b2.md))

Start with an existing ordinary graph record (Meta-Llama-3-8B-Instruct). Import it in isolation and compare the emitted YAML, graph, counts and both page hashes. Reject a changed head dimension even when the manifest is structurally valid. Then exercise a base-only model, both replacement cases, Google qualification and a hybrid with mixed state. Test mismatched evidence, duplicate replacement, unknown operation and stale exception digest. Do not switch the release path until every existing record replays exactly.
