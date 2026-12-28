# Shared diagram foundation

Goal: the Reader and Compare draw from one set of tested modules. Neither page carries a copy of the other's code,
and the build composes pages from sources instead of rewriting them by text substitution.

## Step 1 — Compare from sources (merged in #74)

Before: `reader/integrated/compare.html` was a frozen 1,040-line export of the Compare mockup. It contained a pasted
copy of the Reader's `theme.css`, `draw.js`, layer-kind constants, `icon()` and the `graph.js` override of it, plus 46
top-level declarations and 177 style rules left over from earlier Compare designs that no state could reach.

After: `reader/integrated/render.py` assembles Compare from

| Source | Contents |
|---|---|
| `reader/compare/page.html` | Page shell and Compare-specific styles |
| `reader/compare/compare.js` | Page state, tabs, picker, layout |
| `reader/diagram/architecture.js` | Shared model logic: layer groups, block facts, fact catalogue, formatting |
| `reader/diagram/drawings.js` | Shared scale drawings: size pile, attention heads, feed-forward, experts |
| Reader files, read at build time | `src/theme.css`, `diagram/draw.js`, kind constants from `core.js`, `icon()` from `app.js`, its `graph.js` override |

The shared modules are functions of a model record and read only the page data `D` (layer-kind names). They read no
Compare state, so the Reader overview can call them unchanged.

Equivalence with the reviewed page, checked before re-pinning `compare.html`:

- Rendered markup of 7,249 states identical: all 52 models paired three ways and with themselves, every tab with and
  without "Differences only", every opened architecture branch, every Customize preset and the open picker, every
  memory precision and context, the Reader overview mode with each branch open, and the empty state.
- Seven deep links (pair, tab, facts, differences, overview, overview with an open branch) load identically.
- Computed styles of every element identical in 360 states at 1440 px and 390 px.
- `index.html` is byte-identical; only `compare.html` was re-pinned.

`tests/test_compare_sources.py` keeps it that way: no Reader code in Compare sources, assembly reads the live Reader
files, shared modules stay free of Compare state, and no top-level declaration goes unused.

## Step 2a — shared glyph sources

The step 1 table describes the previous assembly. The current assembly reads `diagram/glyph-kind.js`, `glyph-palette.js`, `glyph-icon.js` and `glyph-graph-icon.js` directly. Reader uses declared whole-line slots in core, app and graph to preserve order. Compare includes the same files in its own scope. Missing, duplicate and undeclared slots fail the Reader build. Run the graph and Compare source tests after changing these files.

The next task is [5A.2b](NEXT_STEPS.md). The shared code still relies on page-specific model context. Preserve the approved checksums until an intentional output change has been reviewed.

## Step 2c — remove Reader text substitutions

`render.py` still edits the Reader with 27 anchored `sub()` calls and 2 bare `replace()` calls. Any upstream edit to
an anchor breaks the build. Grouped by purpose:

| Purpose | Patches | Replacement |
|---|---|---|
| Learning panel beside the canvas, examples moved into it | `let scene,restoring`, the three `scene.examples` anchors, two `replace()` calls | A panel option in the Reader's own layout code |
| Group headers, paging and opening a repeated group | `pageable`, `activate`, `clearFocus…openPath` | Native options in `canvas.js` |
| Group captions: kind, range, width, feed-forward | `let caption`, the two `q.n+'×'` title rewrites, `if(q&&!numbered())` block | `architecture.js` block names and facts |
| Hand-typed numbers for two models (`numbered()`: DeepSeek-R1, Kimi-K2-Base): "18,432 wide", "2,048 wide", "8 + 1 shared", "7,168" | `let controlX`, `items.push`, `if(q&&numbered())` | `secFacts()` from `architecture.js`, for every model with a graph |
| Grouping by graph row and per-model colours | `chunking`, `layer_types.map`, `lfm3` alignment, two colour anchors | Grouping and palette in the shared module |
| Navigation and routing | `rank` route, Compare button, `startReader` | Reader navigation config |
| Text sizing and phone header | two font-size anchors, `</head>` style | `theme.css` |

Order of work: move each group into Reader source with an option or shared-module call, keep the old patch until the
Reader produces the same page, then delete the patch. Check each group with the same method as step 1 (rendered state
equality across all 52 models plus computed styles) before re-pinning `index.html`.

## Step 3 (Phase 5B) — Reader overview on the shared modules

With step 2 done, the Reader's first view can show the architecture overview (named blocks, residual paths, dimensions)
using `architecture.js` and `drawings.js`, as previewed in Compare's overview mode.
