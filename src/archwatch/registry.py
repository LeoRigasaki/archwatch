"""Index the signed-off release inputs, including in-place replacements."""

import re
from collections import defaultdict

import yaml


def registry(base, extras, models):
    entries = {}
    for path in [base, *sorted(extras)]:
        for m in yaml.safe_load(path.read_text())["models"]:
            mid = m["id"]
            old = entries.get(mid)
            if (
                not re.fullmatch("[0-9a-f]{40}", m["revision"])
                or (old and ("replaces" in old or m.get("replaces") != old["revision"]))
                or (not old and "replaces" in m)
            ):
                raise ValueError(f"Unexpected revision or duplicate {mid}")
            entries[mid] = m
    if sorted(entries) != sorted(m["id"] for m in models):
        raise ValueError("Release registry membership mismatch")
    mechanisms = defaultdict(list)
    result = []
    for model in sorted(models, key=lambda m: m["id"]):
        mid = model["id"]
        m = entries[mid]
        a = m["architecture"]
        layers = [t for b in a["schedule"] for _ in range(b["repeat"]) for t in b["pattern"]]
        if len(layers) != a["num_layers"] or layers != model["layers"] or m["revision"] != model["diagram_commit"]:
            raise ValueError(f"Release schedule or revision mismatch for {mid}")
        g = model["diagram"].get("graph")
        variants = set()
        if g:
            for section in g["sections"].values():
                variants.add(section["mechanism"] + ":" + str(section.get("variant") or "default"))
        else:
            variants.update("legacy:" + t for t in layers)
        for variant in sorted(variants):
            mechanisms[variant].append(mid)
        result.append(
            dict(
                id=mid,
                revision=m["revision"],
                source_revision=model["source_commit"],
                architecture=a,
                reader={"tags": model.get("tags", []), "params": {"total": a.get("params_total")}},
                mechanisms=sorted(variants),
            )
        )
    return {"version": 1, "models": result, "mechanisms": dict(mechanisms)}
