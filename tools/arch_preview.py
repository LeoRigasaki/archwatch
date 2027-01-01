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
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools"), str(ROOT / "reader")]
# A plain circle, not any publisher's mark: used in previews only when the catalog has no icon for a publisher.
PLACEHOLDER_ICON = ("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAy"
                    "NCAyNCIgZmlsbD0iY3VycmVudENvbG9yIj48Y2lyY2xlIGN4PSIxMiIgY3k9IjEyIiByPSI3Ii8+PC9zdmc+")  # fmt: skip


def reconstructed(path, packet):
    """The file must be exactly what the generator writes for the pinned packet, provenance included."""
    import arch_generate

    raw = Path(path).read_bytes()
    with tempfile.TemporaryDirectory() as td:
        output = Path(td) / "replay.yaml"
        regen = arch_generate.main(packet, output)
        if raw != output.read_bytes():
            raise ValueError("YAML differs from deterministic reconstruction")
        provenance = json.loads(arch_generate.provenance_path(Path(path)).read_text())
        for data in (regen["generated"], provenance):
            data.pop("packet", None)
        if json.loads(json.dumps(regen["generated"], default=str)) != provenance:
            raise ValueError("provenance differs from reconstruction")
    return raw


def checked_input(path, packet=None, legacy_replay=False, local_research=False):
    """A generated file enters a preview only with provable lineage: its packet, the packet's manifest and the
    lineage record beside the file must verify, and the file must equal a fresh deterministic reconstruction.

    The packet is rebuilt from its ledger and must match exactly, and the ledger must be registered in
    config/trusted_ledgers.yaml unless ``local_research`` (explicit, reported) is set.
    ``legacy_replay`` (explicit, reported) instead admits a hand-assembled 6D.6 packet, and only one whose digest is
    pinned as scored evidence (tools/arch_checks.PINS). Nothing is ever admitted without one of the two."""
    import arch_checks
    import arch_generate
    import arch_score

    raw = Path(path).read_bytes()
    model = yaml.safe_load(raw)["models"][0]
    key = model["id"].split("/")[-1].lower()
    scored = ROOT / "build/6d6/packets" / (key + ".yaml")
    if key in arch_checks.PINS:
        result = (arch_score.score_qwen if key.startswith("qwen") else arch_score.score_deepseek)(path)
        if result["blocking_not_passed"]:
            raise ValueError(result["blocking_not_passed"])
        if hashlib.sha256(scored.read_bytes()).hexdigest() != arch_checks.PINS[key]:
            raise ValueError("scored packet changed")
    if legacy_replay:
        if key not in arch_checks.PINS:
            raise ValueError(f"{model['id']}: no pinned scored packet; legacy replay is not available")
        packet = packet or scored
        if hashlib.sha256(Path(packet).read_bytes()).hexdigest() != arch_checks.PINS[key]:
            raise ValueError("packet differs from scored evidence")
        return reconstructed(path, packet)
    if packet is None:
        raise ValueError(f"{path}: pass its builder packet with --packet (or --legacy-replay for a scored hand packet)")
    manifest = Path(packet).with_name("manifest.json")
    if not manifest.is_file():
        raise ValueError(f"{packet}: no manifest.json; generated output needs a manifest-bound builder packet")
    # Qualification requires a registered ledger (config/trusted_ledgers.yaml); local research is explicit and reported.
    record = arch_generate.verify_lineage(path, packet, manifest, require_trusted=not local_research)
    if key in arch_checks.PINS:  # the builder's evidence must be exactly the scored evidence
        pinned = {e["sha256"] for e in evidence_entries(yaml.safe_load(scored.read_text()))}
        if set(record["evidence"].values()) != pinned:
            raise ValueError("builder packet evidence differs from the scored evidence")
    return reconstructed(path, packet)


def evidence_entries(packet):
    """Every pinned evidence entry of a packet (the untrusted draft excluded)."""
    for key, value in packet.items():
        if key == "draft":
            continue
        items = value if isinstance(value, list) else list(value.values()) if isinstance(value, dict) and \
            "sha256" not in value else [value]  # fmt: skip
        for item in items:
            if isinstance(item, dict) and "sha256" in item:
                yield item


def load_generated(path, packet=None, legacy_replay=False, local_research=False):
    doc = yaml.safe_load(checked_input(path, packet, legacy_replay, local_research))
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
    drawing["graph"] = dict(entry["graph"]["hybrid"], generatedLayout=True)
    return model, drawing


def complete_parameters(params, fields, packet, entry):
    """Fill Reader fields the generator left out from the pinned config through explicit mappings
    (config/preview_params.yaml). ``fields`` are the names a replaced drawing carries: required, never their values."""
    import arch_generate
    import preview_params

    key = entry["id"].split("/")[-1].lower()
    path = packet or ROOT / "build/6d6/packets" / (key + ".yaml")
    evidence = yaml.safe_load(Path(path).read_text())
    if evidence["checkpoint"] != entry["id"] + "@" + entry["revision"]:
        raise ValueError("preview configuration revision mismatch")
    config = json.loads(arch_generate.read(evidence.get("model_config") or evidence["config"]))
    resolved, provenance, unmapped = preview_params.resolve(params, config, required=fields)
    params.update(resolved)
    return dict(
        fields={k: v for k, v in provenance.items() if v != "generated"}, approved_fields_not_generated=unmapped
    )


def build(name, files, replace=False, packets=None, legacy_replay=False, local_research=False):
    import preview_dirs
    import release
    import wave4
    import web_release
    from preview_release import reader_models

    from integrated.render import model_colours

    if packets and len(packets) != len(files):
        raise ValueError("provide one packet per file when using --packet")
    with preview_dirs.staged(name, kind="release", checkpoints=[str(f) for f in files]) as out:
        approved = out / "approved"
        paths = wave4.generate(SimpleNamespace(out=approved, hybrids_only=False), production=True)
        baseline = {m["id"]: m for m in release.verify(approved / "site")}
        build_dir = out / "build"
        build_dir.mkdir()
        data, diagram = wave4.build.build(build_dir / "approved.html", extra=paths, production=True)
        ids, relabels, provenance = [], {}, {}
        for i, f in enumerate(files):
            entry, kinds = load_generated(f, (packets or [None] * len(files))[i], legacy_replay, local_research)
            mid = entry["id"]
            if mid in ids:
                raise ValueError("duplicate generated checkpoint")
            if replace and mid in baseline and baseline[mid]["diagram_commit"] != entry["revision"]:
                raise ValueError("replacement revision differs from approved checkpoint")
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
            required = diagram["models"][at]["p"].keys() if replace else ()
            provenance[mid] = complete_parameters(drawing["p"], required, packets[i] if packets else None, entry)
            if replace:
                data["models"][at], diagram["models"][at] = model, drawing
            else:
                data["models"].append(model)
                diagram["models"].append(drawing)
            (out / "generated").mkdir(exist_ok=True)
            (out / "generated" / Path(f).name).write_bytes(Path(f).read_bytes())
            ids.append(mid)
        data["startModel"] = ids[0]
        placeholders = []
        for m in data["models"]:  # a publisher the catalog has no icon for gets a neutral preview-only glyph
            key = web_release.ICONS.get(m["publisher"], m["publisher"].lower())
            if m["id"] in ids and key not in data["icons"]:
                data["icons"][key] = PLACEHOLDER_ICON
                placeholders.append(m["publisher"])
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
                   "approved_records_identical": True, "release_gaps": {},
                   "approved_kind_labels_kept": relabels, "publisher_icon_placeholders": placeholders,
                   "preview_renderer_additions": [], "parameter_provenance": provenance,
                   "lineage": "legacy scored hand packets" if legacy_replay else
                   "local research ledgers (not qualification)" if local_research else
                   "registered ledgers, packets reconstructed"}  # fmt: skip
        (out / "preview.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--name", required=True, help="preview name: build/previews/<name>")
    parser.add_argument("--replace", action="store_true", help="substitute approved entries of the same revision")
    parser.add_argument("--packet", action="append", type=Path, help="builder packet (with manifest.json) per file")
    parser.add_argument("--legacy-replay", action="store_true",
                        help="replay scored 6D.6 hand packets instead (pinned digests only; reported)")  # fmt: skip
    parser.add_argument("--local-research", action="store_true",
                        help="accept unregistered ledgers for local research; never qualification (reported)")  # fmt: skip
    args = parser.parse_args(argv)
    print(json.dumps(build(args.name, args.files, args.replace, args.packet, args.legacy_replay,
                           args.local_research), indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
