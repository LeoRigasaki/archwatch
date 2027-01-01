"""Generate and qualify all hybrid decoder specifications using the Reader build."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reader"
sys.path[:0] = [str(R), str(ROOT / "src")]
from reader_verify import SUITES  # noqa: E402

import build  # noqa: E402
import hybrid  # noqa: E402
import specgen  # noqa: E402
from integrated.render import compare  # noqa: E402
from release_policy import approved_records, snapshots  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build/wave4")
    parser.add_argument("--hybrids-only", action="store_true")
    args = parser.parse_args()
    generate(args)


def generate(args, *, production=False):
    if production and args.hybrids_only:
        raise ValueError("Partial production catalog")
    site = args.out / "site"
    if not args.hybrids_only:
        for name in ("index.html", "compare.html"):
            (site / name).unlink(missing_ok=True)
    dest = args.out / "catalog"
    dest.mkdir(parents=True, exist_ok=True)
    extra = []

    def add(r, q):
        path = dest / (r["id"].replace("/", "__") + ".yaml")
        path.write_text(specgen.dump(specgen.generate(r, qualification=q)))
        extra.append(path)

    if not args.hybrids_only:
        extra.extend(snapshots())
        for record in approved_records():
            add(record, False)
        for file in SUITES["popular"]["records"].values():
            add(json.loads((R / file).read_bytes()), False)
        for f in sorted((R / "checks/fixtures/qualification").glob("google*.json")):
            add(json.loads(f.read_bytes()), True)
    for mid in hybrid.PINS:
        add(hybrid.record(mid), True)
    data, diagram = build.build(
        args.out / "candidate.html",
        model_id=next(iter(hybrid.PINS)),
        extra=extra,
        qualification=not production,
        production=production,
    )

    if not args.hybrids_only:
        reader = build.render(data, diagram, site=True)
        site.mkdir(exist_ok=True)
        (site / "index.html").write_text(reader)
        (site / "compare.html").write_text(compare(build.reader_library(data, diagram)))
    return extra


if __name__ == "__main__":
    main()
