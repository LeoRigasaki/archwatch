"""Compare a fresh approved build with an isolated full-catalog candidate build."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import release
import replay_adapters as adapters
import wave4
import yaml

import candidate_import as common
import llama_import as llama
from archwatch.registry import registry


def identical(name, left, right):
    if left != right:
        raise ValueError(f"Output differs: {name}")
    print(name, hashlib.sha256(right).hexdigest(), flush=True)


def verify_checkpoint(mid):
    route = adapters.importer(mid)
    if route is None:
        raise ValueError(f"No reviewed adapter for {mid}")
    build, compile_spec = route
    candidate = build()
    spec = compile_spec(yaml.safe_dump(candidate, sort_keys=False))
    if spec["models"][0]["id"] != mid:
        raise ValueError("Wrong compiled checkpoint")
    # Change a plausible positive dimension while retaining valid syntax and graph.
    altered = deepcopy(candidate)
    decoder = next(c for c in altered["components"] if c["role"] == "decoder")
    dims = decoder["operations"][0]["dimensions"]
    key = "hidden" if "hidden" in dims else "hidden_size"
    dims[key] += 1
    common.VALIDATOR.validate(altered)
    try:
        compile_spec(yaml.safe_dump(altered, sort_keys=False))
    except common.EvidenceMismatch:
        print("PASS", mid, candidate["adapter"], candidate["review"]["status"], "rejected", key, flush=True)
        return candidate, spec
    raise ValueError(f"Accepted changed {key} for {mid}")


def check_subset(ids):
    """Input checks only, without claiming equivalence to an approved release."""
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected distinct checkpoint IDs")
    for mid in ids:
        verify_checkpoint(mid)


def check(out):
    before = out / "before"
    after = out / "after"
    after.mkdir()
    paths = wave4.generate(SimpleNamespace(out=before, hybrids_only=False), production=True)
    baseline = release.verify(before / "site")
    base = adapters.base_catalog()
    slots = common.unique(base["models"])
    extras = []
    old_registry = registry(adapters.catalog.CATALOG, paths, baseline)
    routes = sorted([*adapters.ROUTES, llama.MID], key=lambda m: m != adapters.QWEN_BASE)
    adapters.release_policy.check_replay_membership(routes)
    for mid in routes:
        candidate, spec = verify_checkpoint(mid)
        if spec["version"] == 1:
            entry = spec["models"][0]
            identical(mid, common.canonical(slots[mid]).encode(), common.canonical(entry).encode())
            base["models"][base["models"].index(slots[mid])] = entry
            continue
        extras.append(candidate)
        replacement = after / (mid.replace("/", "__") + ".yaml")
        replacement.write_text(wave4.specgen.dump(spec))
        original = before / "catalog" / replacement.name
        if paths.count(original) != 1:
            raise ValueError(f"Expected one input for {mid}")
        identical(mid, original.read_bytes(), replacement.read_bytes())
        paths[paths.index(original)] = replacement
    common.check_batch(extras, {m: e["revision"] for m, e in slots.items()})
    catalog = after / "archwatch.yaml"
    catalog.write_text(yaml.safe_dump(base, sort_keys=False, allow_unicode=True))
    data, diagram = wave4.build.build(
        after / "candidate.html", catalog=catalog, model_id=next(iter(wave4.hybrid.PINS)), extra=paths, production=True
    )
    (after / "index.html").write_text(wave4.build.render(data, diagram, site=True))
    (after / "compare.html").write_text(wave4.compare(wave4.build.reader_library(data, diagram)))
    for name in ("candidate.html", "index.html", "compare.html"):
        source = before if name == "candidate.html" else before / "site"
        identical(name, (source / name).read_bytes(), (after / name).read_bytes())
    models = release.verify(after)
    if registry(catalog, paths, models) != old_registry or models != baseline:
        raise ValueError("Architecture index or Reader models differ")
    palette = json.JSONDecoder().raw_decode((after / "index.html").read_text().split("const modelPalette=", 1)[1])[0]
    original = json.loads((common.ROOT / "tests/fixtures/palette-52.json").read_text())
    expected = {mid: original[mid] for mid in routes}
    for record in [*adapters.release_policy.approved_records(), *adapters.release_policy.snapshots().values()]:
        expected[record["id"]] = json.loads((common.ROOT / "reader/integrated/palette.json").read_text())["models"][
            record["id"]
        ]["palette"]
    if palette != expected:
        raise ValueError("Retained colours changed")
    print(
        f"PASS: {len(extras)} generated entries and {len(routes) - len(extras)} base replays, {len(baseline)} released models"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", action="store_true")
    parser.add_argument(
        "--model", action="append", help="verify one pinned input without building a release, repeatable"
    )
    args = parser.parse_args()
    if args.model:
        if args.browser:
            parser.error("--browser requires the full comparison")
        check_subset(args.model)
        sys.exit(0)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        check(root)
        if args.browser:
            subprocess.run(
                [
                    sys.executable,
                    Path(__file__).with_name("check_diagram_parity.py"),
                    root / "before/site",
                    root / "after",
                ],
                check=True,
            )
