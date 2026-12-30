"""Offline evidence inventory. Run from the repository root after tools/release.py."""

import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

import yaml

from archwatch import extract, weights
from archwatch.pipeline import native_expert_bits_of
from archwatch.registry import registry

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reader"
B = ROOT / "build/production"
CACHE = ROOT / "cache"  # pipeline cache; checksum-pinned licensed sources land in CACHE/test-fixtures
sys.path.insert(0, str(R))
from hybrid_oracle import verify_decoder  # noqa: E402
from release_policy import check_membership  # noqa: E402


def load(p):
    return yaml.safe_load(p.read_text())


def pages(pins=R / "integrated/checksums.sha256"):
    result = []
    for line in pins.read_text().splitlines():
        sha, name = line.split()
        if name != ("index.html", "compare.html")[len(result)]:
            raise ValueError("Expected Reader then Compare checksums")
        raw = (B / "site" / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(name)
        models = json.JSONDecoder().raw_decode(raw.decode().split("const D=", 1)[1])[0]["models"]
        ids = [x["id"] for x in models]
        try:
            check_membership(ids)
        except ValueError as error:
            raise ValueError(name) from error
        result.append({x["id"]: x for x in models})
    if len(result) != 2:
        raise ValueError("Both page checksums required")
    return result


def inputs(mid, rev, slug, hybrid):
    cache = CACHE / slug / rev
    fetched = CACHE / "test-fixtures" / f"{slug}@{rev}"  # tools/reader_candidate.py fetch-sources
    cfg = next((d / f for f in ["config.json", "params.json"] for d in [cache, fetched] if (d / f).exists()), None)
    t = cache / "_tensors.json"
    c = cfg.read_bytes() if cfg else None
    h = t.read_bytes() if t.exists() else None
    cs = "cache" if c else "missing"
    hs = "cache" if h else "missing"
    folder = ROOT / "tests/fixtures/real" / f"{slug}@{rev}"
    approved = R / "approved" / f"{slug}.json"
    if approved.is_file():
        record = json.loads(approved.read_bytes())
        if (record["id"], record["source_commit"]) != (mid, rev):
            raise ValueError(mid)
        folder = ROOT / "tests/fixtures/candidates" / f"{slug}@{rev}"
        if not (folder / "MANIFEST.json").is_file():
            raise ValueError(f"Missing approved evidence for {mid}")
    if hybrid:
        folder = R / "checks/fixtures/hybrid" / slug
        pin = load(R / "evidence/hybrid-review.yaml")[mid]
        if pin["revision"] != rev:
            raise ValueError(mid)
        for k, key in [("config.json", "config"), ("_tensors.json", "headers")]:
            data = gzip.decompress((folder / (k + ".gz")).read_bytes())
            if hashlib.sha256(data).hexdigest() != pin["inputs"][k]:
                raise ValueError(mid)
            if key == "config":
                c, cs = data, "hybrid"
            else:
                h, hs = data, "hybrid"
    elif (folder / "MANIFEST.json").exists():
        manifest = json.loads((folder / "MANIFEST.json").read_text())
        if manifest["checkpoint"] != mid + "@" + rev:
            raise ValueError(mid)
        if "sources.json" in manifest["files"]:
            source = (folder / "sources.json").read_bytes()
            if hashlib.sha256(source).hexdigest() != manifest["files"]["sources.json"]:
                raise ValueError(mid)
            pin = json.loads(source).get(cfg.name if cfg else "config.json")
            if pin and c and hashlib.sha256(c).hexdigest() == pin["sha256"]:
                cs = "manifest"
        native = "config.json" if "config.json" in manifest["files"] else "params.json"  # the cache order
        for k in [native, "tensors.json.gz"]:
            if k not in manifest["files"]:
                continue
            data = (folder / k).read_bytes()
            if hashlib.sha256(data).hexdigest() != manifest["files"][k]:
                raise ValueError(mid)
            if k in ("config.json", "params.json"):
                c, cs = data, "fixture"
            else:
                h, hs = gzip.decompress(data), "fixture"
    return (
        cs,
        hs,
        json.loads(c) if c else {},
        json.loads(h) if h else {},
        hashlib.sha256(c).hexdigest() if c else "",
        hashlib.sha256(h).hexdigest() if h else "",
    )


def audit(candidate=None):
    reader, compare = pages(candidate) if candidate else pages()
    base = R / "catalog/archwatch.yaml"
    extras = sorted((B / "catalog").glob("*.yaml"))
    index = registry(base, extras, list(reader.values()))
    # A candidate has no published registry yet. Validate its YAML against the pinned pages above.
    if candidate is None and index != json.loads((B / "architecture-index.json").read_text()):
        raise ValueError("stale registry")
    specs = {m["id"]: m for path in [base, *extras] for m in load(path)["models"]}
    policy = json.loads((R / "release.json").read_text())["exceptions"]
    labels = {d["id"]: d for d in map(load, (ROOT / "evals/gold").glob("*.yaml"))}
    for mid, x in sorted(reader.items()):
        slug = mid.replace("/", "__")
        spec = specs[mid]
        rev = spec["revision"]
        a = spec["architecture"]
        g = x["diagram"].get("graph")
        sg = spec.get("graph", {})
        y = compare[mid]
        if any(x[k] != y[k] for k in ["layers", "params", "pub", "cache"]) or (g or {}).get("layers") != (
            y.get("graph") or {}
        ).get("layers"):
            raise ValueError(mid)
        n = len(x["layers"])
        if g and (len(g["layers"]) != n or any(k not in g["sections"] for row in g["layers"] for k in row)):
            raise ValueError(mid)
        route = "hybrid" if sg.get("hybrid") else "generated" if (B / "catalog" / f"{slug}.yaml").exists() else "base"
        cs, hs, c, h, ch, hh = inputs(mid, rev, slug, route == "hybrid")
        if route == "hybrid":
            verify_decoder(c.get("text_config", c), h, x["layers"])
        facts = (
            (extract.extract_mistral_params(c)[0] if "n_layers" in c and "dim" in c else extract.extract(c))
            if c
            else {}
        )
        keys = "num_layers hidden_size vocab_size num_attention_heads num_kv_heads head_dim".split()
        diff = [k for k in keys if k in facts and k in a and facts[k][0] != a[k]]
        unknown = [k for k in keys if k not in facts or k not in a]
        schedule = facts.get("layer_types", (None,))[0]
        order = "same" if schedule == x["layers"] else "review" if schedule else "unspecified"
        total = x["params"]["total"]
        counts = {}
        shape = {}
        if h and c:
            opts = dict(
                quant_bits=facts.get("_quant_bits", (None,))[0],
                native_expert_bits=native_expert_bits_of(c),
                num_layers=n,
            )
            counts = weights.count(h, **opts)
            shape = weights.shape_facts(h, **opts)
        count = counts.get("headline_total")
        embedding = (shape.get("vocab_rows"), shape.get("hidden_size"))
        expected = (a["vocab_size"], a["hidden_size"])
        if mid in policy and (
            policy[mid]["revision"] != rev
            or policy[mid]["sha256"]
            != hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        ):
            raise ValueError(mid)
        ev = sg.get("evidence", {})
        code = [v["url"] for v in ev.values() if v.get("kind") == "implementation"]
        refs = {s for v in x.get("evidence", {}).values() for s in v["sources"]}
        cited = sorted(s for s in refs if ".py" in s)
        label = labels.get(mid, {})
        gold = (
            ("reviewed" if label.get("human_reviewed") else "draft")
            if label.get("source_commit") == rev
            else "other revision"
            if label
            else "none"
        )
        optional = "attention_type moe_num_experts moe_active_experts moe_expert_intermediate ffn_intermediate dense_ffn_intermediate".split()
        extra = [k for k in optional if a.get(k) is not None]
        yield dict(
            model=mid,
            family=a.get("model_type") or "unspecified",
            yaml=route,
            graph="compiled" if g else "custom",
            layers=n,
            replacements=bool(spec.get("replaces")),
            hybrid_shapes="pass" if route == "hybrid" else "outside scope",
            extracted_attention=facts.get("attention_type", (None,))[0],
            additional_checked=sum(k in facts for k in extra),
            additional_diff=" ".join(k for k in extra if k in facts and facts[k][0] != a[k]),
            additional_missing=" ".join(k for k in extra if k not in facts),
            cache_fields=" ".join(sorted(x["cache"])),
            schedule=order,
            config=cs,
            headers=hs,
            dimensions=" ".join(diff) or ("partial" if unknown else "match"),
            unchecked=" ".join(unknown),
            embedding="missing" if None in embedding else "match" if embedding == expected else str(embedding),
            stored=counts.get("total"),
            mtp=counts.get("mtp_params"),
            mtp_check="missing"
            if not counts
            else "match"
            if counts["mtp_params"] == (x["params"].get("mtp") or 0)
            else "review",
            params=total,
            **{
                k: a.get(k)
                for k in keys[1:]
                + [
                    "attention_type",
                    "moe_num_experts",
                    "moe_active_experts",
                    "ffn_intermediate",
                    "moe_expert_intermediate",
                ]
            },
            recount=count,
            total_check="missing" if count is None else "match" if count == total else "review",
            code="implementation" if code else "link" if cited or x.get("implementation") else "unmapped",
            header_reference="graph"
            if "headers" in ev
            else "link"
            if any("safetensors" in s for s in refs)
            else "none",
            exception=mid in policy,
            gold=gold,
            revision_match=rev == x["source_commit"],
            revision=rev,
            reader_revision=x["source_commit"],
            config_sha256=ch,
            headers_sha256=hh,
            implementation_urls=" ".join(code or cited or [str(x.get("implementation", ""))]),
            pattern=json.dumps(a["schedule"], separators=(",", ":")),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/coverage.csv")
    parser.add_argument(
        "--candidate",
        type=Path,
        help="audit pages matching this proposed checksum list instead of reader/integrated/checksums.sha256; "
        "membership is still checked against reader/release.json",
    )
    args = parser.parse_args()
    rows = list(audit(args.candidate))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} models written to {args.output}")
