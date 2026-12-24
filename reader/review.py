"""Make a private, reproducible Reader and review bundle. No network or source control."""

import argparse
import hashlib
import io
import json
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from admission import TEMPLATE, compile_record
from build import ROOT, build, render, write
from catalog import load_catalog
from discover import scan

OUT = ROOT / "build"


def replay():
    # Replace the existing entry only in memory. This checks the full path from a real
    # verified record without carrying over predictions or adding a copy of the model.
    record = json.loads((ROOT.parent / "data/models/Qwen__Qwen3-0.6B-Base.json").read_bytes())
    data, diagrams = load_catalog()
    model, diagram = compile_record(record, diagrams)
    for table, entry in ((data, model), (diagrams, diagram)):
        idx = next(i for i, m in enumerate(table["models"]) if m["id"] == TEMPLATE)
        table["models"][idx] = entry
    path = OUT / "replay.html"
    write(path, render(data, diagrams).encode())
    return path


def source_files():
    """Everything a private snapshot needs to rebuild and review the Reader, including its documentation."""
    files = list(ROOT.glob("*.py")) + [ROOT / "index.html", ROOT / "README.md", ROOT / ".gitignore"]
    for folder in ("catalog", "src", "diagram", "checks", "docs"):
        files.extend(x for x in (ROOT / folder).glob("*") if x.is_file() and not x.name.startswith("."))
    return sorted(files)


def pack():
    entries = {str(f.relative_to(ROOT)): f.read_bytes() for f in source_files()}
    evidence = ROOT / "private/Cloud-source.zip"
    if evidence.exists():
        entries["private/Cloud-source.zip"] = evidence.read_bytes()
    manifest = "".join(f"{hashlib.sha256(raw).hexdigest()}  {k}\n" for k, raw in entries.items())
    entries["SHA256SUMS"] = manifest.encode()
    buf = io.BytesIO()
    with ZipFile(buf, "w") as archive:
        for name, raw in entries.items():
            archive.writestr(ZipInfo("reader/" + name), raw, compress_type=ZIP_DEFLATED)
    with ZipFile(buf) as archive:
        if archive.testzip():
            raise ValueError("Bad source archive")
    payload = buf.getvalue()
    bundle = ROOT / "private" / ("Reader-" + hashlib.sha256(payload).hexdigest()[:16] + ".zip")
    write(bundle, payload)
    print("Private snapshot", bundle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Run regression suite and pack sources after passing")
    args = parser.parse_args()
    report = scan(ROOT.parent / "data/models", OUT)
    print({key: len(rows) for key, rows in report.items()}, flush=True)
    if args.full:
        build(ROOT / "index.html")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                str(ROOT / "checks/test_reader.py"),
                str(ROOT / "checks/test_graph.py"),
                str(ROOT / "checks/test_phase44.py"),
            ],
            check=True,
        )
        subprocess.run([sys.executable, str(ROOT / "checks/browser.py"), str(replay())], check=True)
        pack()
