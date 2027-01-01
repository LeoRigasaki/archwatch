"""Compile the single ArchWatch YAML catalog into the Reader and canvas views."""

import re
from pathlib import Path

import yaml

from validation import ArchitectureError, linear_chain

CATALOG = Path(__file__).resolve().parent / "catalog" / "archwatch.yaml"


class CatalogLoader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    def construct_mapping(self, node, deep=False):
        values = super().construct_mapping(node, deep=deep)
        if len(values) != len(node.value):
            raise ValueError(f"Duplicate YAML key near line {node.start_mark.line + 1}")
        return values


def stack(spec):
    """Expand ordered groups. Keep the independent layer counts for validation."""
    config = spec.copy()
    total = config["num_layers"]
    if type(total) is not int or not 1 <= total <= 10000 or "layer_types" in config:
        raise ValueError("Expected 1–10000 layers and a schedule")
    groups = config.pop("schedule")
    if not isinstance(groups, list) or not groups:
        raise ValueError("Missing schedule groups")
    layers = []
    for group in groups:
        if not isinstance(group, dict) or set(group) != {"repeat", "pattern"}:
            raise ValueError("Each schedule group needs repeat and pattern")
        n, pattern = group["repeat"], group["pattern"]
        if type(n) is not int or n < 1 or not isinstance(pattern, list) or not pattern:
            raise ValueError("Expected positive repeat and nonempty pattern")
        if len(layers) + n * len(pattern) > total or not all(isinstance(k, str) for k in pattern):
            raise ValueError("Invalid schedule or too many layers")
        layers.extend(pattern * n)
    if len(layers) != total:
        raise ValueError("Incomplete layer schedule")
    config["layer_types"] = layers
    return config


# Reader fields a graph entry derives from its architecture, revision and graph (never declared twice).
DERIVED_VIEW = {"context", "context_detail", "params", "cache", "source_commit", "source_url", "config", "card"}


def compile_model(entry, *, concepts=None, library=None, allow_graph=False, approved=None):
    fields = {
        "id",
        "revision",
        "menu_rank",
        "architecture",
        "reader",
        "diagram",
        "vision",
        "attention_label",
        "full_profile",
    } | ({"graph", "replaces", "qualification"} if allow_graph else set())
    if unknown := entry.keys() - fields:
        raise ValueError(f"Unknown model keys {unknown}")
    if allow_graph and "compiled" in entry.get("graph", {}):
        from release_policy import approved as pinned

        if not pinned(entry):
            raise ValueError("Unapproved compiled graph")
        model, drawing = compile_model(
            {k: v for k, v in entry.items() if k not in ("graph", "qualification")}, concepts=concepts
        )
        drawing["graph"] = entry["graph"]["compiled"]
        return model, drawing
    if allow_graph and "hybrid" in entry.get("graph", {}):
        from hybrid import compile_hybrid

        return compile_hybrid(entry, concepts, approved)
    mid, revision = entry["id"], entry["revision"]
    if not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", mid, re.ASCII):
        raise ValueError(f"Invalid model ID {mid}")
    p = stack(entry["architecture"])
    # The configuration file the checkpoint actually ships (Mistral-native releases use params.json).
    p.setdefault("config_file", "config.json")
    view = entry["reader"].copy()
    drawing = entry["diagram"].copy()
    if {"id", "sha", "p", "vision"} & drawing.keys() or {"id", "pub", "layers", "diagram_commit"} & view.keys():
        raise ValueError(f"{mid} has conflicting generated fields")
    drawing.update(id=mid, sha=revision, p=p)
    if "vision" in entry:
        vision = entry["vision"]
        vp = stack(vision["architecture"])
        if "adapter_widths" in vp:
            raise ArchitectureError(f"{mid}: adapter_widths is derived from block_shapes.adapter; do not declare it")
        if adapter := vp.get("block_shapes", {}).get("adapter"):
            vp["adapter_widths"] = linear_chain(list(adapter["tensors"].items()))
        drawing["vision"] = dict(p=vp, tags=vision["tags"])
    pub = {k: v for k, v in p.items() if not isinstance(v, (dict, list))}
    if entry.get("full_profile"):
        pub = p.copy()
    if "attention_label" in entry:
        pub["attention_type"] = entry["attention_label"]
    if "counts" in view and view["counts"] != p["layer_type_counts"]:
        raise ValueError(f"{mid} layer counts disagree")
    if "menu_rank" in entry:
        if type(entry["menu_rank"]) is not int or entry["menu_rank"] < 1:
            raise ValueError(f"Invalid menu rank for {mid}")
        view["menu_rank"] = entry["menu_rank"]
    if "graph" in entry:
        from graph import compile_graph

        if declared := DERIVED_VIEW & view.keys() | {"dense"} & drawing.keys():
            raise ValueError(
                f"{mid}: {sorted(declared)} are derived from the graph and architecture; do not declare them"
            )
        compiled, derived = compile_graph(entry["graph"], p, concepts=concepts, library=library, model_id=mid)
        # Semantic validation (reader/semantics.py): the drawn computation against the configuration, the
        # implementation and serving-runtime facts of this exact checkpoint, and an independent cache recount.
        from graph_evidence import select
        from semantics import validate

        # Synthetic test fixtures have no registry facts; the fact-dependent rules are skipped for them only.
        sel = None if mid.startswith("synthetic/") else select(mid, revision, p)
        if sel is not None:
            from graph_evidence import check_graph_evidence

            check_graph_evidence(mid, revision, p, entry["graph"].get("evidence") or {})
        from graph import load_library

        template = (library or load_library())["layers"][compiled["layer"]]
        validate(mid, compiled, p, sel and sel["facts"], derived["cache"], template)
        drawing.update(graph=compiled, dense=derived["dense"])
        base = f"https://huggingface.co/{mid}"
        view.update(
            source_commit=revision,
            source_url=f"{base}/tree/{revision}",
            config=f"{base}/blob/{revision}/{p['config_file']}",
            card=f"{base}/blob/{revision}/README.md",
            context=p["context_length"],
            params={
                k: p[f]
                for k, f in (
                    ("total", "params_total"),
                    ("active", "params_active"),
                    ("active_non_embedding", "params_active_non_embedding"),
                    ("mtp", "params_mtp"),
                )
                if f in p
            },
        )
        if derived["cache"] is not None:
            view["cache"] = derived["cache"]
        # The stored total, split into what the drawing covers, all from the header-checked shapes and the record's
        # components: buffers (stored, not learned), tensors stored but discarded by the implementation on load, and
        # input paths the diagram does not draw. Learned = stored − buffers; runtime-used = learned − discarded.
        total, components = p["params_total"], p.get("parameter_components") or {}
        buffers = {k: v for k, v in (derived.get("buffers") or {}).items() if v}
        dropped = sum((derived.get("discarded") or {}).values())
        graph_input = (entry["graph"].get("input") or {}).get("mechanism")
        vision_drawn = bool(drawing.get("vision")) or graph_input not in (None, "text_only_input")
        paths = {
            "vision": components.get("vision", 0) + components.get("vision_projector", 0),
            "audio": components.get("audio", 0),
        }
        undrawn = {k: v for k, v in paths.items() if v and not (k == "vision" and vision_drawn)}
        notes = []
        if buffers:
            names = ", ".join(f"{k} ({v:,} values, one per layer)" for k, v in buffers.items())
            notes.append(f"{sum(buffers.values()):,} of them are buffers, not learned parameters: {names}.")
        if dropped:
            notes.append(
                f"{dropped:,} are stored for layers that reuse another layer's keys and values and are discarded by the implementation on load."
            )
        if undrawn:
            first, *rest = undrawn.items()
            said = f"{first[1]:,} belong to the {first[0]} input path" + "".join(
                f" and {v:,} to the {k} input path" for k, v in rest
            )
            notes.append(f"{said}, which the diagram does not draw.")
        if notes:
            learned = total - sum(buffers.values())
            used = learned - dropped
            text = used - sum(undrawn.values())
            active = (
                f" Active per token (the record's count, idle routed experts excluded): {p['params_active']:,}."
                if p.get("params_active") and p.get("moe_num_experts")
                else ""
            )
            view["spec_note"] = (
                f"Total parameters count every stored tensor element. {' '.join(notes)} Learned parameters: {learned:,}; "
                f"used at runtime: {used:,}" + (f" ({text:,} in the text decoder)." if undrawn else ".") + active
            )
        if "profile" in view:
            # Profile numbers are field placeholders (reader/profile_text.py), never literal text.
            from profile_text import render_profile

            reps = {r["representation"]: r["grow"] for r in (derived["cache"] or {}).get("runtimes", [])}
            for r in (derived["cache"] or {}).get("runtimes", []):
                if "window" in r:  # sliding-window layers: unbounded and windowed bytes per token, positions kept
                    rep = r["representation"]
                    reps.update(
                        {f"{rep}_grow": r["grow"], f"{rep}_windowed": r["windowed"], f"{rep}_window": r["window"]}
                    )
            view["profile"] = render_profile(view["profile"], p, reps, mid)
        if sel is not None:
            # Three different context values, kept apart: the configured maximum (positions the configuration
            # allows), the publisher's advertised wording, and a runtime example. Only the first is a number
            # ArchWatch derives; the others are quoted from the card with their lines.
            view["context_detail"] = dict(configured=p["context_length"], **(sel["checkpoint"].get("context") or {}))
        if approved is not None:
            # A migration: the approved Reader content is inherited (not copied); shared values must agree.
            old_view, old_drawing = approved
            if conflicts := sorted(k for k in old_drawing["p"].keys() & p.keys() if old_drawing["p"][k] != p[k]):
                raise ValueError(f"{mid}: migration changes approved architecture values {conflicts}")
            for k in ("params", "context"):
                if (
                    any(old_view[k].get(x) != v for x, v in view[k].items())
                    if k == "params"
                    else old_view[k] != view[k]
                ):
                    raise ValueError(f"{mid}: migration changes approved {k}")
            inherited = {
                k: v for k, v in old_view.items() if k not in DERIVED_VIEW | {"id", "diagram_commit", "pub", "layers"}
            }
            view = {**inherited, **view}
    view.update(id=mid, diagram_commit=revision, pub=pub, layers=p["layer_types"].copy())
    return view, drawing


def reorder_models(text, order=reversed):
    """The same catalog text with its model entries in another order (regression checks for order independence)."""
    head, rest = text.split("\nmodels:\n", 1)
    body, tail = rest.split("\nconcepts:\n", 1)
    parts = re.split(r"(?m)^(?=- id: )", body)  # top-level entries only; nested lists are indented
    if parts[0].strip():
        raise ValueError("Unexpected catalog layout")
    entries = [e if e.endswith("\n") else e + "\n" for e in parts[1:]]
    return head + "\nmodels:\n" + "".join(order(entries)) + "\nconcepts:\n" + tail


def load_catalog(path=CATALOG, extra=(), qualification=False, *, production=False):
    from release_policy import approved

    if production and qualification:
        raise ValueError("Production cannot enable preview mode")
    """The approved catalog (version 1), plus optional version-2 files that add graph-described models.

    A version-2 file has `version: 2`, `models:` and optionally `concepts:` that are new (never overriding). Only
    version-2 entries may carry `graph:`; the approved file renders exactly as before."""
    doc = yaml.load(Path(path).read_bytes(), Loader=CatalogLoader)
    if not isinstance(doc, dict) or doc.get("version") not in (1, 2) or not doc.get("models"):
        raise ValueError("Expected ArchWatch catalog version 1 or 2 with models")
    docs = [doc]
    # Version-2 files are read in file-name order, so the candidate does not depend on the order they are given in.
    for more in sorted(extra, key=lambda x: (Path(x).name, str(x))):
        add = yaml.load(Path(more).read_bytes(), Loader=CatalogLoader)
        if (
            not isinstance(add, dict)
            or add.get("version") != 2
            or not add.get("models")
            or set(add) - {"version", "models", "concepts", "kinds"}
        ):
            raise ValueError(f"{more}: expected a version-2 catalog with models (and new concepts or layer kinds)")
        docs.append(add)
    from release_policy import refuse_excluded

    refuse_excluded([e["id"] for d in docs for e in d["models"]], "Catalog")
    # A spec can be edited after admission. Recheck policy on both the primary
    # catalog and extras, even if the qualification marker has been stripped.
    for source in docs:
        if source["version"] != 2:
            continue
        from archwatch.publication import held

        for entry in source["models"]:
            marked = entry.get("qualification", False)
            if type(marked) is not bool:
                raise ValueError(f"{entry['id']}: qualification must be boolean")
            released = production and marked and approved(entry)
            if marked and not qualification and not released:
                raise ValueError(
                    f"{entry['id']}: a qualification preview of a held model type; load it only with qualification=True"
                )
            if reason := held(entry["architecture"]):
                if not released and not (qualification and marked):
                    raise ValueError(
                        f"{entry['id']}: publication hold requires a marked qualification preview: {reason}"
                    )
    # A version-2 file may name layer kinds the approved catalog has never drawn (e.g. indexed_mla); it can never
    # relabel an existing one. Without such files the shared kinds, and so the approved output, are unchanged.
    kinds = dict(doc["shared"].get("kinds") or {})
    for add in docs[1:]:
        new = add.get("kinds") or {}
        if not isinstance(new, dict) or not all(
            isinstance(k, str) and isinstance(v, str) and v for k, v in new.items()
        ):
            raise ValueError("Layer kinds must map a kind to a display label")
        if clash := {k for k, v in new.items() if k in kinds and kinds[k] != v}:
            raise ValueError(f"Layer kinds already defined: {sorted(clash)}")
        kinds.update(new)
    concepts = dict(doc["concepts"])
    for add in docs[1:]:
        if clash := {k for k, v in (add.get("concepts") or {}).items() if k in concepts and concepts[k] != v}:
            raise ValueError(f"Concepts already defined: {sorted(clash)}")
        concepts.update(add.get("concepts") or {})
    library = None
    if any("graph" in e for d in docs for e in d["models"]):
        from graph import load_library

        library = load_library()
    # Version-2 entries may replace an approved entry of the same revision (a migration). The approved entry is
    # compiled once for comparison and inheritance, then its place in the order is taken by the replacement.
    base = {e["id"]: e for e in doc["models"]}
    replacing = {}
    for d in docs[1:]:
        for entry in d["models"]:
            if "replaces" in entry:
                old = base.get(entry["id"])
                if old is None or old["revision"] != entry["replaces"] or entry["revision"] != entry["replaces"]:
                    raise ValueError(f"{entry['id']}: replaces must name the approved entry's revision")
                replacing[entry["id"]] = entry
    profiles, diagrams = [], []
    seen = set()
    order = [(doc, e) for e in doc["models"]] + [(d, e) for d in docs[1:] for e in d["models"] if "replaces" not in e]
    for d, entry in order:
        mid = entry["id"]
        if mid in seen:
            raise ValueError(f"Duplicate model {mid}")
        seen.add(mid)
        if d is doc and mid in replacing:
            approved = compile_model(entry, concepts=concepts)
            profile, diagram = compile_model(
                replacing[mid], concepts=concepts, library=library, allow_graph=True, approved=approved
            )
        else:
            profile, diagram = compile_model(entry, concepts=concepts, library=library, allow_graph=d["version"] == 2)
        profiles.append(profile)
        diagrams.append(diagram)
    shared = dict(doc["shared"], kinds=kinds) if kinds != (doc["shared"].get("kinds") or {}) else doc["shared"]
    return dict(shared, models=profiles), dict(tags=concepts, models=diagrams)
