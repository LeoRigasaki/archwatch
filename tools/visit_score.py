"""Offline diagnostic scoring only. Source overlap never establishes semantic correctness."""

import hashlib
import json
import sys
from pathlib import Path

import yaml

PIN = "00e11b0766eba7389e704be3c9a05261aafe4b423651ceaf519a3a71f6c7b71e"
SOURCES = dict(
    decoder="tf_model",
    vision="tf_vision",
    cache="tf_cache",
    activation="tf_activations",
    image="tf_image_processor",
    processor="tf_processor",
    drafter="sg_mtp",
    kernels="sg_mtp_kernels",
    draft_base="sg_dflash",
    draft_mixin="sg_dspark",
)


def score(doc, folder):
    manifest = (folder / "MANIFEST.sha256").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != PIN:
        raise ValueError("evaluation changed")
    for row in manifest.decode().splitlines():
        digest, name = row.split(maxsplit=1)
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)

    def read(name):
        return yaml.safe_load((folder / (name + ".yaml")).read_bytes())

    if doc["checkpoint"] != read("evidence_rules")["pinned"]["model"]:
        raise ValueError("checkpoint mismatch")
    t = doc["trace"]
    p = t["parameters"]
    s = read("schedule")
    loop = s["loop"]
    start, stop = loop["first"], loop["last"] + 1
    order = list(range(start)) + list(range(start, stop)) * loop["passes"] + list(range(stop, s["physical_layers"]))
    c = t["cache"]
    checks = {
        "layers": len(c["layers"]) == s["physical_layers"],
        "order": [r["layer"] for r in t["visits"]] == order,
        "slots": sorted(r["cache"] for r in t["visits"]) == list(range(s["visits"])),
        "full": [i for i, r in enumerate(c["layers"]) if r["kv"]["limit"] is None] == s["full_attention_layers"],
    }
    expected = read("numbers")["exact"]
    for k, name in dict(
        main="main_logical_parameters",
        text="text_logical_parameters",
        vision="vision_parameters",
        mtp="mtp_parameters",
        stored="stored_including_mtp",
        unique="unique_weights_touched_per_token",
        inactive="inactive_experts_per_token",
        routed="routed_experts_all_layers",
        padding_rows="lm_head_padding_rows",
    ).items():
        checks[k] = p[k] == expected[name]
    checks["extra"] = list(p["extra"].values()) == [expected["per_extra_pass"]] * (loop["passes"] - 1)
    checks["effective"] = (
        p["effective"]
        == expected["unique_weights_touched_per_token"] + (loop["passes"] - 1) * expected["per_extra_pass"]
    )
    for n, want in read("cache")["numbers"]["totals_transformers"].items():
        total = 0
        for visit in t["visits"]:
            layer = c["layers"][visit["layer"]]
            kv = layer["kv"]
            total += sum(slot["bytes"] for slot in layer["conv"].values()) + kv["rate"] * min(
                int(n), kv["limit"] or int(n)
            )
        checks["cache_" + str(n)] = total == want
    overlaps = {}
    for op in read("operations")["operations"]:
        overlaps[op["id"]] = [
            node["id"]
            for node in doc["correction"]["merged_nodes"]
            if 0 <= node["end_line"] - node["start_line"] < 60
            and any(
                SOURCES.get(node["source"]) == w["source_key"]
                and node["start_line"] <= w["lines"][1]
                and node["end_line"] >= w["lines"][0]
                for w in op["evidence_windows"]
            )
        ]
    return dict(
        admitted=False,
        checks=checks,
        citation_overlap_only=overlaps,
        issues=doc["correction"]["issues"],
        pending=[k for k, v in read("invariants")["invariants"].items() if v["severity"] == "blocking"],
    )


if __name__ == "__main__":
    src, folder, out = map(Path, sys.argv[1:])
    result = score(yaml.safe_load(src.read_bytes()), folder)
    out.write_text(json.dumps(result, indent=2))
    print("failed checks", [k for k, v in result["checks"].items() if not v])
