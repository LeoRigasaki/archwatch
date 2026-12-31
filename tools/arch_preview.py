"""A local preview of the public site with generated Reader entries (tools/arch_generate.py) added or substituted.

  .venv/bin/python tools/arch_preview.py --name <preview> <generated.yaml> [...]
  .venv/bin/python tools/arch_preview.py --name <preview> --replace <generated.yaml>
  .venv/bin/python tools/preview_release.py --serve <preview> [--port 8780]

The approved inputs are generated exactly as the release builds them (wave4, production=True). Each generated file
must be a marked qualification preview. The catalog compiles it without its graph and the graph is attached to the
drawing, the same composition reader/hybrid.py applies to its pinned hybrids. A new model is added; with --replace
a generated entry takes the approved model's place (layers, context and parameters must agree), so the generated
diagram can be compared with the released one. Every other approved model's Reader record and colour must stay identical.
Reader, Compare, Finder and the clean routes are packaged by web_release into build/previews/<name> only. No HTML
is patched, and nothing here touches the production catalog, evidence registries, release checksums or site/.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "tools/arch_examples.js"  # preview-only worked example for generated operations (op_step)
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools"), str(ROOT / "reader")]


def checked_input(path):
    """Score the frozen file, then require a separate deterministic reconstruction."""
    import arch_checks
    import arch_generate
    import arch_score

    raw = Path(path).read_bytes()
    model = yaml.safe_load(raw)["models"][0]
    key = model["id"].split("/")[-1].lower()
    if key not in arch_checks.PINS:
        raise ValueError("No offline evaluation target")
    result = (arch_score.score_qwen if key.startswith("qwen") else arch_score.score_deepseek)(path)
    if result["blocking_not_passed"]:
        raise ValueError(result["blocking_not_passed"])
    with tempfile.TemporaryDirectory() as td:
        output = Path(td) / "replay.yaml"
        packet = ROOT / "build/6d6/packets" / (key + ".yaml")
        regen = arch_generate.main(packet, output)
        if raw != output.read_bytes():
            raise ValueError("YAML differs from deterministic reconstruction")
        provenance = json.loads(arch_generate.provenance_path(Path(path)).read_text())
        for data in (regen["generated"], provenance):
            data.pop("packet", None)
        if json.loads(json.dumps(regen["generated"], default=str)) != provenance:
            raise ValueError("provenance differs from reconstruction")
    return raw


def load_generated(path):
    doc = yaml.safe_load(checked_input(path))
    if doc.get("version") != 2 or len(doc.get("models") or []) != 1 or set(doc) - {"version", "models", "kinds"}:
        raise ValueError(f"{path}: expected one generated version-2 entry")
    entry = doc["models"][0]
    if entry.get("qualification") is not True:
        raise ValueError(f"{path}: generated entries load only as marked qualification previews")
    return entry, doc.get("kinds") or {}


def compile_generated(entry, concepts, approved=None):
    """The composition compile_hybrid applies after its pinned-input check: the catalog compiles the entry without
    its graph, then the graph is attached to the drawing. A migration must keep layers, context and parameters."""
    from archwatch.publication import held
    from catalog import compile_model
    from release_policy import refuse_excluded

    refuse_excluded([entry["id"]], "Preview")
    held(entry["architecture"])  # a held type is allowed here only because the entry is a marked preview
    base = {k: v for k, v in entry.items() if k not in ("graph", "qualification")}
    model, drawing = compile_model(base, concepts=concepts)
    if approved is not None and any(model[k] != approved[k] for k in ("layers", "context", "params")):
        raise ValueError(f"{entry['id']}: the generated entry conflicts with the approved one: "
                         + ", ".join(k for k in ("layers", "context", "params") if model[k] != approved[k]))  # fmt: skip
    drawing["graph"] = dict(entry["graph"]["hybrid"], autoPreview=True)
    return model, drawing


def release_gaps():
    """Run the release validator unchanged, except that a linear-attention model type with no reviewed
    implementation contract (reader/validation.LINEAR_MIXERS) is recorded instead of refused. Such a type cannot be
    released until a contract is reviewed; the record says what the release cache rule would have expected."""
    import build as reader_build
    import validation

    gaps = {}
    original = reader_build.validate_linear_attention

    def guarded(p, cache):
        if "linear_attention" in p["layer_types"] and p.get("model_type") not in validation.LINEAR_MIXERS:
            layers = p["layer_types"]
            full = layers.count("full_attention")
            gaps[p["model_type"]] = dict(
                reason="no reviewed linear-attention implementation contract in reader/validation.py",
                generated_cache=dict(grow=cache.get("grow"), fixed=cache.get("fixed")),
                release_rule_growth=full * 2 * p["num_kv_heads"] * p["head_dim"] * 2,
            )
            return None
        return original(p, cache)

    return gaps, guarded


def build(name, files, replace=False):
    import preview_dirs
    import release
    import wave4
    import web_release
    from preview_release import reader_models

    from integrated.render import model_colours

    with preview_dirs.staged(name, kind="release", checkpoints=[str(f) for f in files]) as out:
        approved = out / "approved"
        paths = wave4.generate(SimpleNamespace(out=approved, hybrids_only=False), production=True)
        baseline = {m["id"]: m for m in release.verify(approved / "site")}
        build_dir = out / "build"
        build_dir.mkdir()
        data, diagram = wave4.build.build(build_dir / "approved.html", extra=paths, production=True)
        ids, relabels = [], {}
        for f in files:
            entry, kinds = load_generated(f)
            mid = entry["id"]
            if (mid in baseline) != replace:
                raise ValueError(f"{mid}: " + ("not an approved model; it cannot replace one" if replace else
                                               "already approved; use --replace to compare with it"))  # fmt: skip
            # Approved layer-kind labels are never relabelled (catalog rule); a generated label only names new kinds.
            kept = {k: dict(approved=data["kinds"][k], generated=v) for k, v in kinds.items()
                    if k in data["kinds"] and data["kinds"][k] != v}  # fmt: skip
            data["kinds"] = {**kinds, **data["kinds"]}
            relabels[mid] = kept
            at = next((i for i, m in enumerate(data["models"]) if m["id"] == mid), None)
            model, drawing = compile_generated(entry, diagram["tags"], data["models"][at] if replace else None)
            if replace:
                data["models"][at], diagram["models"][at] = model, drawing
            else:
                data["models"].append(model)
                diagram["models"].append(drawing)
            (out / "generated").mkdir(exist_ok=True)
            (out / "generated" / Path(f).name).write_bytes(Path(f).read_bytes())
            ids.append(mid)
        data["startModel"] = ids[0]
        gaps, guarded = release_gaps()
        reviewed_source = wave4.build.diagram_source

        def with_preview_examples(name, *args, **kwargs):  # appended after graph.js, as hybrid.js adds its examples
            source = reviewed_source(name, *args, **kwargs)
            return source + "\n" + EXAMPLES.read_text() if name == "graph" else source

        with mock.patch.object(wave4.build, "validate_linear_attention", guarded), \
                mock.patch.object(wave4.build, "diagram_source", with_preview_examples):  # fmt: skip
            (build_dir / "index.html").write_text(wave4.build.render(data, diagram, site=True))
        (build_dir / "compare.html").write_text(wave4.compare(wave4.build.reader_library(data, diagram)))
        built = {m["id"]: m for m in reader_models(build_dir / "index.html")}
        untouched = set(baseline) - set(ids)
        if {k: built[k] for k in untouched} != {k: baseline[k] for k in untouched}:
            raise ValueError("An approved model's Reader record differs in the preview")
        if set(built) != set(baseline) | set(ids):
            raise ValueError("The preview holds models other than the approved ones and the generated entries")
        colours, approved_colours = model_colours(sorted(built)), model_colours(sorted(baseline))
        if {k: colours[k] for k in untouched} != {k: approved_colours[k] for k in untouched}:
            raise ValueError("Approved colours changed")
        web_release.publish(build_dir, out / "site")
        summary = {"approved_models": len(baseline), "models": len(built), "mode": "replace" if replace else "add",
                   "generated": {m: {"colour": colours[m], "fields_differing_from_release": sorted(
                       k for k in set(built[m]) | set(baseline[m]) if built[m].get(k) != baseline[m].get(k))
                       if replace else None} for m in ids},
                   "approved_records_identical": True, "release_gaps": gaps,
                   "approved_kind_labels_kept": relabels,
                   "preview_renderer_additions": [str(EXAMPLES.relative_to(ROOT))]}  # fmt: skip
        (out / "preview.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--name", required=True, help="preview name: build/previews/<name>")
    parser.add_argument("--replace", action="store_true", help="substitute approved entries of the same revision")
    args = parser.parse_args(argv)
    print(json.dumps(build(args.name, args.files, args.replace), indent=1))


if __name__ == "__main__":
    main()
