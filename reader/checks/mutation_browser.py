"""Browser column of the mutation matrix: does the independent browser oracle catch a mutation on its own?

  python reader/checks/mutation_browser.py <work-dir> [mutation-id ...]

For each selected library-level mutation (checks/mutations.py) a mutated candidate is built with the semantic and
evidence layers switched off — the Phase 4.4 pipeline — and the browser oracle that covers the model runs on it
(checks/mla_moe_browser.py for Kimi, DeepSeek and Mistral; checks/candidate_browser.py for GLM). "caught" means the
oracle failed; its expectations come from the pinned fixtures and Python router ports, never from the YAML.
Writes <work-dir>/mutation-browser.json.
"""

import copy
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "checks")]
import mutations  # noqa: E402

import build as reader_build  # noqa: E402
import catalog  # noqa: E402
import graph  # noqa: E402
from specgen import dump  # noqa: E402

# Every mutation here is expected to be caught by the browser oracle alone; the run fails if one escapes or if the
# browser hits an infrastructure error.
DEFAULT = [
    "vision-icon-swap",
    "moe-softmax-bias-wired",
    "pos-yarn-multiplier",
    "mtp-hidden-from-logits-wired",
    "vision-add",
    "mtp-concat-order",
]


def mutated_candidate(mutation, work: Path) -> Path:
    mid_, _, _, mid, level, edit = mutation
    assert level == "library", mid_
    lib = copy.deepcopy(graph.load_library())
    edit(lib)
    specs = []
    for m, (entry, extra) in mutations.specs().items():
        p = work / "specs" / (m.replace("/", "__") + ".yaml")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(dump({"version": 2, "models": [entry], **({"concepts": extra} if extra else {})}))
        specs.append(p)
    # The Phase 4.4 pipeline: schema only (no semantic or evidence layer).
    orig = (graph.load_library, catalog.compile_model)
    graph.load_library = lambda *a, **k: lib

    def without_semantics(entry, **kw):
        import graph_evidence
        import semantics

        saved = (semantics.validate, graph_evidence.check_graph_evidence)
        semantics.validate = lambda *a, **k: None
        graph_evidence.check_graph_evidence = lambda *a, **k: None
        try:
            return orig[1](entry, **kw)
        finally:
            semantics.validate, graph_evidence.check_graph_evidence = saved

    catalog.compile_model = without_semantics
    try:
        out = work / f"{mid_}.html"
        reader_build.build(out, extra=specs, model_id=mid)
    finally:
        graph.load_library, catalog.compile_model = orig
    return out


def main(work: Path, ids):
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    rows = {r[0]: r for r in mutations.MUTATIONS}
    result = {}
    for key in ids:
        m = rows[key]
        html = mutated_candidate(m, work)
        if m[3] == mutations.GLM:
            cmd = [
                sys.executable,
                str(ROOT / "checks/candidate_browser.py"),
                str(html),
                str(work / f"{key}-shots"),
                "29",
            ]
        else:
            cmd = [sys.executable, str(ROOT / "checks/mla_moe_browser.py"), str(html), str(work / f"{key}-shots")]
        proc = subprocess.run(cmd, cwd=ROOT / "checks", capture_output=True, text=True, timeout=1800)
        text = proc.stdout + proc.stderr
        tail = text.strip().splitlines()[-1:] or [""]
        # Caught only by a failed expectation; an infrastructure error is reported as such, never as a catch.
        verdict = "not caught" if proc.returncode == 0 else "caught" if "AssertionError" in text else "error"
        result[key] = {"browser": verdict, "evidence": tail[0][:300]}
        print(key, result[key], flush=True)
    (work / "mutation-browser.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    bad = {k: v["browser"] for k, v in result.items() if v["browser"] != "caught"}
    print("mutation-browser:", "PASS" if not bad else f"FAIL {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), sys.argv[2:] or DEFAULT))
