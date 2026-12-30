"""Report-only Hub discovery and deterministic replay."""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import selection_experiment as exp
from selection_experiment import ROOT, selection, watcher


def capture(w, p):
    now = datetime.now(timezone.utc).replace(microsecond=0)
    snap = {"listings": {}}
    source = exp.RecordingSource(w, snap)
    ids, details = exp.corrected_intake(source, w, p, ROOT, snap, now)
    ledger = exp.Ledger("public", dict(p["budgets"], code_reads=0))
    hub = source.inner
    candidates = [exp.inspect(hub, repo, ledger, {}, w) for repo in ids]
    if not details["discoverable"] or not any(c.get("config") for c in candidates):
        raise ValueError("No usable Hub discovery results")
    return dict(captured_at=now.isoformat(), intake=details, usage=dict(ledger.used), candidates=candidates)


def excluded_by_decision(mid):
    """Exact IDs removed by review decision (reader/release.json) never return as candidates."""
    decisions = json.loads((ROOT / "reader/release.json").read_text()).get("excluded", {})
    entry = next((v for k, v in decisions.items() if k.casefold() == mid.casefold()), None)  # Hub IDs ignore case
    return entry and "excluded from the catalog by decision (" + entry["decided"] + ")"


def policies():
    return watcher.load_policy(ROOT / "config/watcher.yaml"), selection.load_policy(ROOT / "config/selection.yaml")


def evaluate(snapshot, index, w, p):
    entries = index["models"]
    if sorted(m["id"] for m in entries) != json.loads((ROOT / "reader/release.json").read_text())["models"]:
        raise ValueError("Discovery requires the complete release")
    old = selection.catalog_union(ROOT, w)
    current = selection.catalog_union(ROOT, w, reader_entries=entries)
    by_id = {m["id"]: m for m in entries}

    def score(catalog, legacy):
        coverage = selection.concept_coverage(catalog, p, snapshot["captured_at"])
        excluded = {}
        rows = []
        for c in snapshot["candidates"]:
            mid = c["id"]
            why = (
                excluded_by_decision(mid)
                or c.get("budget_skipped")
                or selection.scope_exclusion(c, w)
                or selection.already_catalogued(c, catalog)
            )
            if not why:
                relation = selection.derivative(c, p)
                if relation in ("quantized", "adapter", "merge", "drafter", "auxiliary"):
                    why = "derivative: " + relation
                elif relation == "finetune" and not any(t.startswith("arxiv:") for t in c["info"].get("tags", [])):
                    why = "finetune without a linked paper"
                elif not legacy and re.search(
                    r"(?i)(?:^|[-_.])(?:dflash|dspark|drafter|draft)(?:$|[-_.])", mid.split("/")[-1]
                ):
                    why = "possible draft checkpoint, requires target verification"
                elif not legacy and (
                    not c.get("config") or not re.fullmatch(r"[0-9a-f]{40}", c["info"].get("sha") or "")
                ):
                    why = "missing pinned config"
            if why:
                excluded[mid] = why
                continue
            row = selection.assess(c, catalog, coverage, p, w)
            rows.append(row)
        if legacy:
            excluded.update(selection.redundancy(rows, catalog))
        else:
            for row in rows:
                fp = row["fingerprint"]
                matches = []
                if fp and fp["understood"] and not fp["custom_code"] and not fp["unknown"]:
                    matches = [
                        mid
                        for mid in by_id
                        if catalog[mid]["fingerprint"]["understood"]
                        and selection.structural_key(fp) == selection.structural_key(catalog[mid]["fingerprint"])
                    ]
                row["possible_reuse"] = sorted(matches)
                row["reader_examples"] = {mid: by_id[mid]["mechanisms"] for mid in matches}
                if matches and not set(row["reasons"]).intersection({"innovation", "evolution", "capability"}):
                    excluded[row["id"]] = "review for architecture reuse"
                if not fp or fp["custom_code"] or fp["unconsumed_structural"] or fp["unknown"]:
                    row["readiness"]["analysis"] = "needs architecture research"
                    row["readiness"]["research_needed"].append("unverified implementation or incomplete structure")
        pool = [a for a in rows if a["id"] not in excluded and a["priority"] != "Excluded"]
        queues = selection.queues(pool, p["budgets"]["detailed_processing"])
        return dict(queues=queues, excluded=excluded, assessments=rows)

    return dict(
        version=3,
        captured_at=snapshot["captured_at"],
        registry=selection.stable_hash(index),
        policy=selection.stable_hash([w, p]),
        snapshot=selection.stable_hash(snapshot),
        models=len(entries),
        intake=snapshot["intake"],
        usage=snapshot["usage"],
        baseline=score(old, True),
        current=score(current, False),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "build/discovery")
    args = parser.parse_args()
    w, p = policies()
    index = json.loads((ROOT / "build/production/architecture-index.json").read_text())
    snapshot = json.loads(args.replay.read_text()) if args.replay else capture(w, p)
    for c in snapshot["candidates"]:
        c.pop("code", None)
        c.pop("code_error", None)
    args.out.mkdir(parents=True, exist_ok=True)
    report = evaluate(snapshot, index, w, p)
    for filename, data in [("snapshot", snapshot), ("report", report)]:
        (args.out / (filename + ".json")).write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    for method in ("baseline", "current"):
        for queue, q in report[method]["queues"].items():
            print(method, queue, len(q["selected"]), "of", q["qualified"])


if __name__ == "__main__":
    main()
