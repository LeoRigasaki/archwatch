# Phase 5A — shared diagram foundation

The 52-model Reader and Compare V4.1 use the same validated records. The goal was to preserve the reviewed layout, navigation, colours and labels. The proposed [5B overview](NEXT_STEPS.md) remains separate.

## Where to edit

| Concern | Source and contract |
|---|---|
| Data | `tools/wave4.py` passes compiled records to each renderer. Compare projects the fields it needs. Neither page extracts its input from another page's HTML. |
| Glyphs | `reader/diagram/glyph-*.js` and `draw.js` supply the drawing primitives. Compare binds each model within `modelIcon`. Switching models cannot change another icon's input. |
| Facts | `reader/diagram/block-facts.js` groups consecutive layers in order and derives head geometry, dense width, active and shared expert counts and operation captions. The existing DeepSeek and Kimi layout choices remain. Their labels follow model fields. |
| Presentation | Reader retains expanded global, sliding and vision layouts. Compare keeps compact icons and its own interaction state. Its fact catalogue and scale drawings live in `reader/diagram/architecture.js` and `drawings.js`. |
| Assembly | `reader/build.py` fills declared slots. All 29 implementation-snippet substitutions are retired. Reader source now owns panel behaviour, captions, hybrid drawing and navigation. Phone rules live in `reader/integrated/phone.css`. |
| Portable export | `reader/integrated/render.py` selects explicit site or hybrid blocks with classic alternatives for the original export. Keep marker pairs intact. The standalone candidate stayed byte-identical during 5A. |

## Reproduce the review

Prepare [pinned inputs](reader-ci.md). Save a copy of the approved site outside the release output before editing. For the 5A comparison the baseline was main at `af189a4`. Use a separate checkout of that revision to reconstruct it. Run the following from the candidate checkout with Chrome installed.

```sh
uv run --frozen pytest -q tests reader/checks/test_graph.py
uv run --frozen python tools/release.py
uv run --frozen python tools/check_diagram_parity.py /path/to/approved/site build/production/site
uv run --frozen python tools/check_release.py
```

If release stops at an unreviewed checksum, inspect the generated pages under `build/production/site`. Compare against the saved baseline before changing pins. Investigate differences, review representative screenshots, then rerun release and Chrome with the reviewed hashes. The release command builds locally.

At each of 1440 and 390 pixels, 520 Reader comparisons covered Overview, Architecture, layer groups, SVG and learning panels including first and last layer jumps. Compare contributed 3,884 comparisons per width across solo views, self and neighbouring pairs, tabs, differences, branch expansion, presets and memory settings. All 8,808 matched. This samples pairings across all 52 models. It does not exhaust every possible pair.

Twelve settled viewport captures also matched across both widths for Reader Overview and Architecture and all four Compare tabs with DeepSeek-R1 and Kimi-K2-Base. The parity script checks DOM. Screenshot sampling was a separate local check. The release smoke test separately exercises cold loads and reloads so setting state in a parity harness cannot mask missing initializers. Trusted main verification covers gated inputs. Deployment is manual.
