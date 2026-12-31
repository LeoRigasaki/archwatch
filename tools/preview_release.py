"""A complete local preview of the public site: the approved release plus explicitly requested candidates.

  .venv/bin/python tools/preview_release.py --name <preview> <org/name@sha> [...]
  .venv/bin/python tools/preview_release.py --serve <preview> [--port 8780]

Each candidate's specification is generated offline from its pinned evidence through the reviewed pipeline
(onboard.trace → specgen) and loaded as a marked qualification preview, so a model type under a publication hold
can be reviewed without lifting the hold. The approved inputs are generated exactly as the release builds them;
the preview must keep every approved model's Reader record and colour identical, and each candidate takes the next
unused colour. Homepage, Find a Model, Reader, Compare, concepts and clean URLs are packaged by web_release, into
build/previews/<name> only (tools/preview_dirs.py: tool-owned, staged, the previous preview kept on failure).
Nothing here touches the production catalog, evidence registries, release checksums or site/.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools"), str(ROOT / "reader")]


def reader_models(page):
    return json.loads(Path(page).read_text().split("const D=", 1)[1].splitlines()[0].rstrip(";"))["models"]


def build(name, checkpoints):
    import onboard
    import preview_dirs
    import release
    import wave4
    import web_release

    import specgen
    from integrated.render import model_colours

    with preview_dirs.staged(name, kind="release", checkpoints=[f"{m}@{r}" for m, r in checkpoints]) as out:
        approved = out / "approved"
        paths = wave4.generate(SimpleNamespace(out=approved, hybrids_only=False), production=True)
        baseline = {m["id"]: m for m in release.verify(approved / "site")}
        specs = []
        for mid, rev in checkpoints:
            if mid in baseline:
                raise ValueError(f"{mid} is already an approved model")
            report, record = onboard.trace(mid, rev)
            if record is None:
                raise ValueError(f"{mid}@{rev}: no analysis record: {'; '.join(report['blockers'])}")
            spec = specgen.generate(record, qualification=True)
            path = out / "specs" / (mid.replace("/", "__") + ".yaml")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(specgen.dump(spec))
            specs.append(path)
        build_dir = out / "build"
        build_dir.mkdir()
        data, diagram = wave4.build.build(build_dir / "candidate.html", model_id=checkpoints[0][0],
                                          extra=[*paths, *specs], qualification=True)  # fmt: skip
        (build_dir / "index.html").write_text(wave4.build.render(data, diagram, site=True))
        (build_dir / "compare.html").write_text(wave4.compare(wave4.build.reader_library(data, diagram)))
        built = {m["id"]: m for m in reader_models(build_dir / "index.html")}
        if {k: built[k] for k in baseline} != baseline:
            raise ValueError("An approved model's Reader record differs in the preview")
        if set(built) - set(baseline) != {m for m, _ in checkpoints}:
            raise ValueError("The preview holds models other than the approved ones and the requested candidates")
        colours = model_colours(sorted(built))
        approved_colours = model_colours(sorted(baseline))
        if {k: colours[k] for k in approved_colours} != approved_colours:
            raise ValueError("Approved colours changed")
        new = {m: colours[m] for m, _ in checkpoints}
        if {tuple(c) for c in new.values()} & {tuple(c) for c in approved_colours.values()}:
            raise ValueError("A candidate reuses an approved colour")
        site = out / "site"
        web_release.publish(build_dir, site)
        summary = {"approved_models": len(baseline), "models": len(built), "candidates": {m: {"colour": new[m]} for m in new},
                   "approved_records_identical": True}  # fmt: skip
        (out / "preview.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
        return summary


def serve(name, port):
    from functools import partial
    from http.server import ThreadingHTTPServer
    from urllib.parse import urlsplit

    import preview
    import preview_dirs

    site = preview_dirs.PREVIEW_ROOT / name / "site"
    if not preview_dirs.owned(site.parent, name) or not (site / "index.html").exists():
        raise SystemExit(f"no preview named {name} (build it first)")

    summary = site.parent / "preview.json"
    route = json.loads(summary.read_text()).get("visit_route") if summary.is_file() else None

    class Handler(preview.Preview):
        def translate_path(self, path):  # clean URLs exactly as the release rewrites them, over this preview
            url = urlsplit(path).path
            if route and url.rstrip("/").lower() == route:
                path = "/visits.html"
            elif not (site / url.lstrip("/")).is_file():
                path = preview.rewrite(url)
            return super(preview.Preview, self).translate_path(path)

    print(f"http://127.0.0.1:{port}/")
    ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(site))).serve_forever()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", nargs="*")
    parser.add_argument("--name", help="preview name: build/previews/<name>")
    parser.add_argument("--serve", metavar="NAME", help="serve an existing preview on loopback")
    parser.add_argument("--port", type=int, default=8780)
    args = parser.parse_args(argv)
    if args.serve:
        return serve(args.serve, args.port)
    if not args.name or not args.checkpoint:
        parser.error("--name and at least one org/name@sha are required")
    pins = []
    for c in args.checkpoint:
        m = re.fullmatch(r"([\w.-]+/[\w.-]+)@([0-9a-f]{40})", c)
        if not m:
            parser.error("expected org/name@<40-hex sha>")
        pins.append((m[1], m[2]))
    print(json.dumps(build(args.name, pins), indent=1))


if __name__ == "__main__":
    main()
