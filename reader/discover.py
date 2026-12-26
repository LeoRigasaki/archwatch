"""Classify new pipeline records and build one private review candidate, offline."""

import argparse
import json
from pathlib import Path

from admission import compile_record
from archwatch.publication import render_values
from build import ROOT, render, validate, write
from catalog import load_catalog
from specgen import dump, generate


def scan(folder: Path, out: Path):
    data, diagrams = load_catalog()
    validate(data, diagrams)
    drawings = {d["id"]: d for d in diagrams["models"]}
    known = {m["id"]: {m["diagram_commit"], m["source_commit"]} for m in data["models"]}
    report = {"unchanged": [], "review": [], "ready": []}
    specs, direct = [], []
    for path in sorted(folder.glob("*.json")):
        try:
            record = json.loads(path.read_bytes())
            key = record["id"]
            if key in known:
                if record["source_commit"] in known[key]:
                    entry = drawings[key]
                    if record["source_commit"] == entry["sha"]:
                        # The filename is record metadata. Older records omit the default filename.
                        published = render_values(record)
                        published["config_file"] = record.get("config_file", "config.json")
                        conflicts = [k for k, v in entry["p"].items() if k not in published or published[k] != v]
                        if conflicts:
                            raise ValueError(f"YAML differs from published fields: {', '.join(conflicts)}")
                    report["unchanged"].append(key)
                    continue
                raise ValueError("Existing ID with new revision. Review changes before replacing.")
            model, entry = compile_record(record, diagrams)
            # A record whose verified features are covered by the mechanism library becomes a YAML specification
            # and is built by the catalog compiler and the shared graph renderer; others keep the direct adapter.
            doc = None
            try:
                doc = generate(record)
            except ValueError as error:
                # Not covered by the library, or covered but without registered evidence: keep the direct adapter.
                if not any(
                    s in str(error)
                    for s in ("not covered by the mechanism library", "no applicable reference implementation")
                ):
                    raise
            if doc is not None:
                spec = out / "catalog" / (key.replace("/", "__") + ".yaml")
                write(spec, dump(doc).encode())
                load_catalog(extra=[*specs, spec])  # validate now, so a bad spec is reported, not built
                specs.append(spec)
                via = "yaml"
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
            report["review"].append({"input": path.name, "reason": str(error)})
            continue
        if doc is None:
            direct.append((model, entry))
            via = "record"
        drawings[key] = entry
        known[key] = {entry["sha"]}
        report["ready"].append({"id": key, "revision": entry["sha"], "via": via})
    if report["ready"]:
        data, diagrams = load_catalog(extra=specs)
        for model, entry in direct:
            data["models"].append(model)
            diagrams["models"].append(entry)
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
