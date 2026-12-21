"""Classify new pipeline records and build one private review candidate, offline."""

import argparse
import json
from pathlib import Path

from admission import compile_record
from build import ROOT, load, render, write


def scan(folder: Path, out: Path):
    data, diagrams = load("profiles"), load("diagrams")
    known = {m["id"]: {m["diagram_commit"], m["source_commit"]} for m in data["models"]}
    report = {"unchanged": [], "review": [], "ready": []}
    for path in sorted(folder.glob("*.json")):
        try:
            record = json.loads(path.read_bytes())
            key = record["id"]
            if key in known:
                if record["source_commit"] in known[key]:
                    report["unchanged"].append(key)
                    continue
                raise ValueError("Existing ID with new revision. Review changes before replacing.")
            model, entry = compile_record(record, diagrams)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
            report["review"].append({"input": path.name, "reason": str(error)})
            continue
        data["models"].append(model)
        diagrams["models"].append(entry)
        known[key] = {entry["sha"]}
        report["ready"].append({"id": key, "revision": entry["sha"]})
    if report["ready"]:
        write(out / "candidate.html", render(data, diagrams).encode())
    elif (out / "candidate.html").exists():
        (out / "candidate.html").unlink()
    write(out / "report.json", (json.dumps(report, indent=2) + "\n").encode())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT.parent / "data/models")
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error("Record directory does not exist")
    print({k: len(v) for k, v in scan(args.folder, ROOT / "build").items()})
