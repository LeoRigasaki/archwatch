"""Select the evidence that applies to one checkpoint, from four separate registries (reader/evidence/).

  implementations.yaml   modeling code: shipped with a checkpoint (exact repo@revision) or a library
                         implementation of a model type; line anchors per mechanism node, code-fixed facts
  runtimes.yaml          serving runtimes (vLLM): cache placement, MTP wiring, native-config remapping
  reports.yaml           technical reports, applying only to the checkpoints they list
  checkpoints/<id>.yaml  card passages, header observations, uncertainties and holds for one exact revision

Nothing is inherited: an entry that does not name this checkpoint (or match its model type and fields) is not
used, and a checkpoint file for another revision is an error rather than a fallback.
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent / "evidence"
ROLES = ("reference", "vision")
CHECKPOINT_KEYS = {"version", "checkpoint", "replaces_approved", "card", "headers", "cache_used_by", "uncertainties",
                   "context", "card_rows", "holds"}  # fmt: skip


class EvidenceError(ValueError):
    pass


def load(root=None):
    root = ROOT if root is None else root  # read at call time, so an isolated preview can overlay it
    read = lambda name: yaml.safe_load((root / name).read_text())  # noqa: E731
    regs = {
        "implementations": read("implementations.yaml"),
        "runtimes": read("runtimes.yaml"),
        "reports": read("reports.yaml"),
    }
    for name, reg in regs.items():
        if reg.get("version") != 1:
            raise EvidenceError(f"{name}: expected version 1")
    checkpoints = {}
    for path in sorted((root / "checkpoints").glob("*.yaml")):
        doc = yaml.safe_load(path.read_text())
        mid, _, rev = doc.get("checkpoint", "").partition("@")
        if doc.get("version") != 1 or len(rev) != 40 or path.stem != mid.replace("/", "__"):
            raise EvidenceError(
                f"{path.name}: needs version 1 and checkpoint <repo>@<40-hex revision> matching its name"
            )
        if unknown := set(doc) - CHECKPOINT_KEYS:
            raise EvidenceError(f"{path.name}: unknown keys {sorted(unknown)}")
        context = doc.get("context") or {}
        if (
            set(context) - {"advertised", "runtime_example", "note"}
            or set(context.get("advertised") or {})
            - {
                "wording",
                "lines",
            }
            or set(context.get("runtime_example") or {}) - {"tokens", "runtime", "wording", "lines"}
        ):
            raise EvidenceError(f"{path.name}: context takes advertised {{wording, lines}}, runtime_example "
                                "{tokens, runtime, wording, lines} and note")  # fmt: skip
        checkpoints[mid] = (rev, doc)
    return regs, checkpoints


def applies(rule, mid, revision, p):
    if "checkpoint" in rule:
        return rule["checkpoint"] == f"{mid}@{revision}"
    types = rule.get("model_type")
    types = types if isinstance(types, list) else [types]
    return (
        p.get("model_type") in types
        and all(f in p for f in rule.get("requires_fields", []))
        and not any(f in p for f in rule.get("forbids_fields", []))
    )


def select(mid, revision, p, root=None):
    """Evidence for one checkpoint: {key: entry} in the graph-evidence format, plus facts, caches and holds."""
    (regs, checkpoints) = load(root)
    impls = [
        (k, v)
        for k, v in regs["implementations"]["implementations"].items()
        if applies(v["applies_to"], mid, revision, p)
    ]
    out, facts = {}, {}
    for role in ROLES:
        found = [(k, v) for k, v in impls if v.get("role", "reference") == role]
        shipped = [(k, v) for k, v in found if "checkpoint" in v["applies_to"]]
        found = shipped or found  # code shipped with this exact checkpoint takes precedence over a library port
        if len(found) > 1:
            raise EvidenceError(f"{mid}: several {role} implementations apply: {[k for k, _ in found]}")
        if found:
            key, entry = found[0]
            out[role] = dict(entry, id=key)
            for name, fact in (entry.get("facts") or {}).items():
                facts[name] = dict(fact, source=key)
    runtimes = [(k, v) for k, v in regs["runtimes"]["runtimes"].items() if applies(v["applies_to"], mid, revision, p)]
    if len(runtimes) > 1:
        raise EvidenceError(f"{mid}: several runtimes apply: {[k for k, _ in runtimes]}")
    if runtimes:
        out["runtime"] = dict(runtimes[0][1], id=runtimes[0][0])
        for name, fact in (runtimes[0][1].get("facts") or {}).items():
            if name in facts:
                raise EvidenceError(
                    f"{mid}: fact {name} is stated by both {facts[name]['source']} and {runtimes[0][0]}"
                )
            facts[name] = dict(fact, source=runtimes[0][0])
    reports = [(k, v) for k, v in regs["reports"]["reports"].items() if f"{mid}@{revision}" in v["checkpoints"]]
    if len(reports) > 1:
        raise EvidenceError(f"{mid}: several reports apply")
    if reports:
        out["report"] = dict(reports[0][1], id=reports[0][0])
    ckpt = None
    if mid in checkpoints:
        rev, ckpt = checkpoints[mid]
        if rev != revision:
            raise EvidenceError(f"{mid}: checkpoint evidence is for revision {rev}, not {revision}")
    return dict(entries=out, facts=facts, checkpoint=ckpt or {})


def graph_evidence(mid, revision, p, summary, root=None):
    """The `graph.evidence` block of a generated specification (pinned URLs, line anchors, notes)."""
    sel = select(mid, revision, p, root)
    base = f"https://huggingface.co/{mid}/blob/{revision}"
    ck = sel["checkpoint"]
    ev = {
        "config": {
            "kind": "config",
            "url": f"{base}/{p.get('config_file', 'config.json')}",
            "title": "Pinned configuration",
        },
        "headers": {
            "kind": "safetensors-headers",
            "url": f"{base}/model.safetensors.index.json",
            "title": "Safetensors headers (range requests)",
            "summary": summary,
            "notes": dict((ck.get("headers") or {}).get("notes") or {}),
        },
        "card": {
            "kind": "model-card",
            "url": f"{base}/README.md",
            "title": "Model card",
            "lines": dict((ck.get("card") or {}).get("lines") or {}),
            "notes": dict((ck.get("card") or {}).get("notes") or {}),
        },
    }
    for role, entry in sel["entries"].items():
        e = {k: entry[k] for k in ("kind", "url", "title") if k in entry}
        notes = dict(entry.get("notes") or {})
        for cache in (entry.get("caches") or {}).values():
            if cache.get("note"):
                notes["mla.cache"] = (notes.get("mla.cache", "") + " " + cache["note"]).strip()
        e["lines"] = dict(entry.get("lines") or {})
        e["notes"] = notes
        ev[role] = e
    for e in ev.values():
        for k in ("lines", "notes"):
            if k in e and not e[k]:
                e.pop(k)
    return ev, sel


def check_graph_evidence(mid, revision, p, declared, root=None):
    """Evidence validation: a specification's evidence block must equal what the registries select for this exact
    checkpoint. A borrowed, edited, re-anchored or unpinned entry, or a claim no registry makes, is an error."""
    import json

    summary = p.get("weight_header_summary")
    expected, _ = graph_evidence(
        mid, revision, p, json.dumps(summary, sort_keys=True) if summary is not None else "", root
    )
    problems = []
    for key in sorted(set(expected) | set(declared)):
        if key not in declared:
            problems.append(f"missing evidence {key!r}")
        elif key not in expected:
            problems.append(f"evidence {key!r} is not selected for {mid}@{revision[:8]} by any registry")
        elif declared[key] != expected[key]:
            fields = sorted(
                k for k in set(expected[key]) | set(declared[key]) if expected[key].get(k) != declared[key].get(k)
            )
            problems.append(f"evidence {key!r} differs from the registry in {fields}")
    if problems:
        raise EvidenceError(f"{mid}: " + "; ".join(problems))
