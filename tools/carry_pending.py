"""Carry the open diagram PR's unmerged state into this run before it generates anything.

    uv run --frozen python tools/carry_pending.py --source pending                 # open diagram PR
    uv run --frozen python tools/carry_pending.py --source pending --kind daily    # open daily-update PR

Why: create-pull-request rebuilds the PR branch from main on every run. Without this step a run that happens
before the previous PR is merged throws that run's ledger entries, queue state and outputs away (what happened
to the 18, 20 and 23 Nov runs). With it, the new commit extends the open PR instead of replacing it.

Merging rules: the call ledger is the union of both (no entry is ever dropped); queue state takes the newer
entry per model and keeps every run summary; generated files are added when missing and never overwritten.

Daily (--kind daily): a record (data/models/<stem>.json with its .yaml and diagrams/<stem>.svg/.png) is taken
from the open PR when main has none or an older one (by `analyzed_at`). Watcher state in data/seen.json is
taken from the open PR per model, unless main holds the newer record for that model. Without this every
daily run restarted from main's state, re-processed the same few models and dropped the previous run's work.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = "data/gemini-requests.json"
QUEUE = "data/diagram-queue.json"
OUTPUT_DIRS = ("data/generated-diagrams/", "diagrams/generated/")


def merge_ledger(ours: list, theirs: list) -> list:
    """Multiset union: an entry appears as often as on the side that has it most. Identical entries are real
    (e.g. correction entries for several unlogged calls in the same minute), so they are never collapsed."""
    counts, first = Counter(), {}
    for side in (ours, theirs):
        side_counts = Counter(json.dumps(entry, sort_keys=True) for entry in side)
        for key, n in side_counts.items():
            counts[key] = max(counts[key], n)
    for entry in ours + theirs:
        first.setdefault(json.dumps(entry, sort_keys=True), entry)
    merged = [first[key] for key, n in counts.items() for _ in range(n)]
    return sorted(merged, key=lambda e: e.get("time", 0))


def merge_queue(ours: dict, theirs: dict) -> dict:
    models = dict(ours.get("models", {}))
    for repo, entry in theirs.get("models", {}).items():
        mine = models.get(repo)
        if mine is None or entry.get("updated", "") > mine.get("updated", ""):
            models[repo] = entry
    runs, seen = [], set()
    for run in ours.get("runs", []) + theirs.get("runs", []):
        key = json.dumps(run, sort_keys=True)
        if key not in seen:
            seen.add(key)
            runs.append(run)
    runs.sort(key=lambda r: r.get("date", ""))
    return {"models": models, "runs": runs[-50:]}


def carry(source: Path, root: Path = ROOT) -> dict:
    """Merge the state found in `source` (a checkout of the open diagram PR's branch) into `root`."""
    added, ledger_added = [], 0
    theirs = source / LEDGER
    if theirs.exists():
        path = root / LEDGER
        ours = json.loads(path.read_text()) if path.exists() else []
        merged = merge_ledger(ours, json.loads(theirs.read_text()))
        path.write_text(json.dumps(merged, indent=2) + "\n")
        ledger_added = len(merged) - len(ours)
    theirs = source / QUEUE
    if theirs.exists():
        path = root / QUEUE
        ours = json.loads(path.read_text()) if path.exists() else {"models": {}, "runs": []}
        path.write_text(json.dumps(merge_queue(ours, json.loads(theirs.read_text())), indent=2) + "\n")
    for folder in OUTPUT_DIRS:
        for file in sorted((source / folder).rglob("*")) if (source / folder).exists() else []:
            target = root / file.relative_to(source)
            if file.is_file() and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(file.read_bytes())
                added.append(target.relative_to(root).as_posix())
    return dict(ledger_entries_added=ledger_added, files_added=len(added))


SEEN = "data/seen.json"
RECORDS = "data/models"
RECORD_DIAGRAMS = "diagrams"


def _json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def carry_daily(source: Path, root: Path = ROOT) -> dict:
    """Merge the open daily-update PR's watcher state and records (checked out in `source`) into `root`."""
    taken, kept_main = [], []
    for theirs in sorted((source / RECORDS).glob("*.json")):
        ours = root / RECORDS / theirs.name
        mine, other = _json(ours), _json(theirs)
        if mine is not None and mine.get("analyzed_at", "") >= other.get("analyzed_at", ""):
            if mine != other:
                kept_main.append(other.get("id", theirs.stem))
            continue
        stem = theirs.stem
        for rel in (
            f"{RECORDS}/{stem}.json",
            f"{RECORDS}/{stem}.yaml",
            f"{RECORD_DIAGRAMS}/{stem}.svg",
            f"{RECORD_DIAGRAMS}/{stem}.png",
        ):
            if (source / rel).exists():
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_bytes((source / rel).read_bytes())
        taken.append(other.get("id", stem))
    # Records main has and the PR does not (merged from another PR, e.g. a --retry-review run): the PR's state for
    # those models predates them, so main's state stays.
    main_only = [
        _json(ours).get("id", ours.stem)
        for ours in sorted((root / RECORDS).glob("*.json"))
        if not (source / RECORDS / ours.name).exists()
    ]
    seen_added = seen_updated = 0
    theirs_seen = _json(source / SEEN)
    if theirs_seen is not None:
        ours_seen = _json(root / SEEN) or {"schema_version": theirs_seen.get("schema_version", 1), "models": {}}
        models = ours_seen.setdefault("models", {})
        for repo, entry in theirs_seen.get("models", {}).items():
            if repo in kept_main or repo in main_only or models.get(repo) == entry:
                continue
            seen_added += repo not in models
            seen_updated += repo in models
            models[repo] = entry
        (root / SEEN).write_text(json.dumps(ours_seen, indent=2, sort_keys=True) + "\n")
    return dict(
        records_taken=len(taken),
        records_kept_from_main=len(kept_main),
        records_only_on_main=len(main_only),
        seen_added=seen_added,
        seen_updated=seen_updated,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path, help="checkout of the open PR's branch")
    parser.add_argument("--kind", choices=("diagrams", "daily"), default="diagrams")
    args = parser.parse_args()
    merge = carry_daily if args.kind == "daily" else carry
    print(json.dumps(merge(args.source.resolve())))


if __name__ == "__main__":
    sys.exit(main())
