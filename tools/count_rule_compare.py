"""Before/after comparison of the parameter-counting rules (src/archwatch/weights.py) on every available inventory.

  .venv/bin/python tools/count_rule_compare.py --output build/research/phase-4.4.1/evidence-audit

"Before" is weights.py at the committed HEAD (read with `git show`, loaded as a module from that text: repository
code, nothing downloaded); "after" is the working tree. Both classify every tensor of every real-format fixture
(tests/fixtures/real/*/tensors.json.gz) and every header inventory the local pipeline cache holds
(cache/<repo>/<revision>/_tensors.json). The report lists each inventory whose learned-element total changes, the
two totals, the tensors whose classification changed and the rule responsible. Records and gold labels are only read.
"""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import sys
import types
from collections import Counter
from math import prod
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_before():
    text = subprocess.run(
        ["git", "show", "HEAD:src/archwatch/weights.py"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout
    mod = types.ModuleType("weights_before")
    mod.__dict__["__name__"] = "weights_before"
    exec(compile(text, "HEAD:src/archwatch/weights.py", "exec"), mod.__dict__)
    return mod


def inventories():
    for p in sorted((ROOT / "tests/fixtures/real").glob("*/tensors.json.gz")):
        yield "fixture", p.parent.name, json.loads(gzip.decompress(p.read_bytes()))
    for p in sorted((ROOT / "cache").glob("*/*/_tensors.json")):
        yield "pipeline cache", f"{p.parent.parent.name}@{p.parent.name}", json.loads(p.read_text())


def reason(name, t, after):
    if name.endswith(after.BUFFER_SUFFIXES):
        return "serialized rotary buffer (BUFFER_SUFFIXES)"
    if name.endswith(("_scale_inv",)):
        return "FP8 dequantization scale (_scale_inv)"
    if name.endswith("activation_scale"):
        return "static FP8 activation scale (activation_scale)"
    if name.endswith("_weight") and t["dtype"] in ("U8", "I8"):
        return "packed FP4 fused expert stack (_weight suffix)"
    return "other rule change"


def compare():
    import archwatch.weights as after

    before = load_before()
    rows = []
    for kind, name, tensors in inventories():
        b_tot = a_tot = 0
        changed = Counter()
        delta = Counter()
        for k, t in tensors.items():
            b = before.logical_elements(k, t)
            a = after.logical_elements(k, t)
            b_tot += b or 0
            a_tot += a or 0
            if (b or 0) != (a or 0):
                r = reason(k, t, after)
                changed[r] += 1
                delta[r] += (a or 0) - (b or 0)
        rows.append({"inventory": name, "kind": kind, "tensors": len(tensors), "before": b_tot, "after": a_tot,
                     "difference": a_tot - b_tot, "changed_tensors": dict(changed), "element_change_by_rule": dict(delta)})  # fmt: skip
    return rows


def markdown(rows):
    changed = [r for r in rows if r["difference"]]
    lines = [f"Inventories compared: {len(rows)} ({sum(r['kind'] == 'fixture' for r in rows)} fixtures, "
             f"{sum(r['kind'] != 'fixture' for r in rows)} pipeline-cache inventories). Changed: {len(changed)}.", "",
             "Totals are the sum of per-tensor logical elements under each rule set (quantization bits not applied), "
             "which isolates the classification change; published counts additionally apply the pipeline's convention.", "",
             "| Inventory | Source | Before | After | Difference | Tensors reclassified (rule) |", "|---|---|---|---|---|---|"]  # fmt: skip
    for r in changed:
        why = "; ".join(f"{n} × {k}" for k, n in r["changed_tensors"].items())
        lines.append(
            f"| {r['inventory']} | {r['kind']} | {r['before']:,} | {r['after']:,} | {r['difference']:+,} | {why} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    rows = compare()
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "count-rule-comparison.json").write_text(json.dumps(rows, indent=1) + "\n")
    (a.output / "count-rule-comparison.md").write_text(markdown(rows))
    print(markdown(rows))
    _ = prod
