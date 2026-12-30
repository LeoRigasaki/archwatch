"""Read-only, offline Reader benchmark. No extractor, adapters or coverage-matrix answers."""

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "evals"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate key {key}")
        out[key] = value
    return out


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique)


def same(x, y):
    return json.dumps(x, sort_keys=True, allow_nan=False) == json.dumps(y, sort_keys=True, allow_nan=False)


def artifact(mid, rev, name, pin, *, binary=False):
    if not re.fullmatch("[0-9a-f]{64}", pin):
        raise ValueError("Invalid digest")
    slug = mid.replace("/", "__")
    base = ROOT / "tests/fixtures/real" / (slug + "@" + rev)
    hybrid = ROOT / "reader/checks/fixtures/hybrid" / slug
    primary = "tensors.json" if name == "_tensors.json" else name
    for path in [
        hybrid / (name + ".gz"),
        base / primary,
        base / (primary + ".gz"),
        ROOT / "cache/evidence-6c/blobs" / pin,
    ]:
        if path.is_file():
            raw = path.read_bytes()
            if path.suffix == ".gz":
                raw = gzip.decompress(raw)
            if sha(raw) != pin:
                raise ValueError(f"Wrong digest for {mid} {name}")
            return raw if binary else parse(raw)
    raise FileNotFoundError(f"Missing {mid} {name}. Restore the private 6C bundle.")


def number(obj, *keys):
    vals = [obj[k] for k in keys if obj.get(k) is not None]
    if not vals:
        return None
    if any(type(v) is not int or v <= 0 or v != vals[0] for v in vals):
        raise ValueError(f"Invalid or conflicting {keys}")
    return vals[0]


def schedule(c, n):
    if c.get("linear_attn_config"):
        linear = c["linear_attn_config"]
        full = linear["full_attn_layers"]
        recurrent = linear["kda_layers"]
        if any(type(i) is not int for i in full + recurrent) or sorted(full + recurrent) != list(range(1, n + 1)):
            raise ValueError("Invalid KDA partition")
        dsa = c.get("dsa_config", {}).get("dsa_layers", [])
        if any(type(i) is not int for i in dsa) or not set(dsa) <= set(full) or len(set(dsa)) != len(dsa):
            raise ValueError("Invalid sparse layer")
        return [
            "kda_linear" if i in recurrent else "gated_dsa_mla" if i in dsa else "full_attention_mla"
            for i in range(1, n + 1)
        ]
    if "hybrid_override_pattern" in c:
        ops = {"M": "mamba2", "-": "mlp", "*": "full_attention"}
        order = [ops[k] for k in c["hybrid_override_pattern"]]
    elif c.get("layer_types") is not None:
        order = ["short_conv" if k == "conv" else k for k in c["layer_types"]]
    elif interval := number(c, "full_attention_interval"):
        order = ["full_attention" if i % interval == 0 else "linear_attention" for i in range(1, n + 1)]
    else:
        return None
    if len(order) != n or not all(type(k) is str and k for k in order):
        raise ValueError("Incomplete schedule")
    return order


def reference(config):
    c = config.get("text_config", config)
    n = number(c, "num_hidden_layers", "n_layers")
    width = number(c, "hidden_size", "dim")
    heads = number(c, "num_attention_heads", "n_heads")
    kv = number(c, "num_key_value_heads", "n_kv_heads")
    if not all([n, width, heads, kv]) or n > 10000 or heads % kv:
        raise ValueError("Invalid decoder dimensions")
    mla = bool(c.get("kv_lora_rank"))
    if mla:
        dim = number(c, "qk_nope_head_dim") + number(c, "qk_rope_head_dim")
    else:
        dim = number(c, "head_dim", "attention_head_dim")
        if dim is None:
            if width % heads:
                raise ValueError("Ambiguous head width")
            dim = width // heads
    expected = dict(num_layers=n, hidden_size=width, num_attention_heads=heads, num_kv_heads=kv, head_dim=dim)
    if vocab := number(c, "vocab_size"):
        expected["vocab_size"] = vocab
    moe = c.get("moe") or c
    experts = number(moe, "num_experts", "n_routed_experts", "num_local_experts")
    active = number(moe, "num_experts_per_tok", "num_experts_per_token", "top_k_experts")
    if bool(active) != bool(experts) or (active and active > experts):
        raise ValueError("Invalid expert routing")
    if experts:
        expected.update(moe_num_experts=experts, moe_active_experts=active)
    return expected, schedule(c, n), mla


def score(fields, actual):
    return {
        k: "missing" if actual.get(k) is None else "match" if same(v, actual[k]) else "wrong" for k, v in fields.items()
    }


def audit_labels(models):
    frozen = parse((EVAL / "frozen-evidence.json").read_bytes())["sha256"]
    labels = {}
    files = set(EVAL.glob("gold/*.yaml")) | set(EVAL.glob("heldout/*/*.yaml"))
    if {p.relative_to(ROOT).as_posix() for p in files} != {k for k in frozen if k.startswith("evals/")}:
        raise ValueError("Label inventory drift")
    for path in sorted(files):
        raw = path.read_bytes()
        if sha(raw) != frozen[path.relative_to(ROOT).as_posix()]:
            raise ValueError("Label changed")
        label = yaml.safe_load(raw)
        mid = label["id"]
        if mid in labels:
            raise ValueError("Duplicate label")
        rev = label["source_commit"]
        m = models.get(mid)
        status = "outside" if not m else "stale" if rev != m["source_commit"] else "exact"
        row = dict(
            group=path.parent.name,
            revision=rev,
            reader_revision=m and m["source_commit"],
            status=status,
            human_reviewed=label["human_reviewed"],
            fields=len(label["expected"]),
        )
        if status == "exact":
            pub = dict(m["pub"], layer_type_counts=dict(Counter(m["layers"])))
            if "params_total" in pub:
                pub["params_total"] += m["params"].get("mtp") or 0
            row["scores"] = score(label["expected"], pub)
        labels[mid] = row
    return labels


def check_split(rows, lock, prior, families):
    ids = set()
    groups = {}
    for row in rows:
        mid = row["id"]
        key = mid + "@" + row["revision"]
        if mid in ids or mid in prior or key not in lock:
            raise ValueError("Overlapping or stale cohort")
        ids.add(mid)
        pins = lock[key]
        if row["config_sha256"] != pins.get("config.json", pins.get("params.json")):
            raise ValueError("Stale cohort config")
        for group in (row["config_sha256"], families[mid]):
            if groups.setdefault(group, row["split"]) != row["split"]:
                raise ValueError("Split leakage")
    if Counter(r["split"] for r in rows) != {"calibration": 20, "reserved": 10}:
        raise ValueError("Cohort size")


def embedding(headers):
    # Decoder input only. Auxiliary prediction layers and classifier embeddings are separate.
    matrices = [
        v["shape"]
        for k, v in headers.items()
        if k.endswith(("embed_tokens.weight", "tok_embeddings.weight", "backbone.embeddings.weight"))
        and ".layers." not in k
        and not k.startswith("cls_net.")
    ]
    if len(matrices) != 1 or len(matrices[0]) != 2 or any(type(v) is not int or v <= 0 for v in matrices[0]):
        raise ValueError("Ambiguous input embedding")
    return matrices[0]


def compare(mid, rev, pins, m):
    name = "config.json" if "config.json" in pins else "params.json"
    config = artifact(mid, rev, name, pins[name])
    fields, order, mla = reference(config)
    h = artifact(mid, rev, "_tensors.json", pins["_tensors.json"])
    shape = embedding(h)
    if shape[1] != fields["hidden_size"] or fields.setdefault("vocab_size", shape[0]) != shape[0]:
        raise ValueError(f"Config and embedding disagree for {mid}")
    artifact(mid, rev, "README.md", pins["README.md"], binary=True)
    pub = m["pub"]
    scores = score(fields, pub)
    if order is not None:
        scores["schedule"] = "match" if same(order, m["layers"]) else "wrong"
    expected = ({"mla"} if mla else set()) | ({"moe"} if "moe_num_experts" in fields else set())
    found = ({"mla"} if pub.get("attention_type") == "MLA" else set()) | (
        {"moe"} if pub.get("moe_num_experts") else set()
    )
    if order is not None:
        expected.update(order)
        found.update(m["layers"])
    root = f"https://huggingface.co/{mid}/blob/{rev}/"
    citations = score({"config": root + name, "card": root + "README.md"}, m)
    family = config.get("text_config", config).get("model_type") or config.get("model_type") or "native-mistral"
    return dict(
        family=family,
        revision=rev,
        scores=scores,
        citations=citations,
        missed=sorted(expected - found),
        extra=sorted(found - expected),
        mechanisms=len(expected),
    )


def tally(records, key="scores"):
    totals = Counter(v for row in records for v in row.get(key, {}).values())
    return dict(correct=totals["match"], wrong=totals["wrong"], missing=totals["missing"], total=totals.total())


def summary(records):
    return dict(
        models=len(records),
        fields=tally(records),
        citations=tally(records, "citations"),
        schedules=sum("schedule" in r["scores"] for r in records),
        mechanisms=sum(r["mechanisms"] for r in records),
        missed=sum(len(r["missed"]) for r in records),
        extra=sum(len(r["extra"]) for r in records),
    )


def read_models(site):
    pages = []
    for line in (ROOT / "reader/integrated/checksums.sha256").read_text().splitlines():
        pin, name = line.split()
        if name == "index.html" and (site / "reader.html").exists():
            name = "reader.html"
        raw = (site / name).read_bytes()
        if sha(raw) != pin:
            raise ValueError(f"Unreviewed page {name}")
        data = json.JSONDecoder(object_pairs_hook=unique).raw_decode(raw.decode().split("const D=", 1)[1])[0]
        pages.append(unique((m["id"], m) for m in data["models"]))
    reader, compare_page = pages
    ids = parse((ROOT / "reader/release.json").read_bytes())["models"]
    if sorted(reader) != sorted(ids) or reader.keys() != compare_page.keys():
        raise ValueError("Membership mismatch")
    for mid, m in reader.items():
        if any(not same(m[k], compare_page[mid][k]) for k in ("pub", "params", "layers", "cache")):
            raise ValueError(f"Page disagreement {mid}")
    return reader


def controls_summary(controls, models):
    if controls.keys() != models.keys():
        raise ValueError("Incomplete negative controls")
    for mid, r in controls.items():
        if (
            r["revision"] != models[mid]["source_commit"]
            or r["unsupported"] != "rejected"
            or r["status"] not in {"held", "ready_for_review"}
        ):
            raise ValueError(f"Stale or failed negative control {mid}")
    return dict(
        probes=len(controls), unsupported_accepted=0, holds=sum(r["status"] == "held" for r in controls.values())
    )


REVIEW_FIELDS = (
    "hidden_size",
    "vocab_size",
    "num_layers",
    "num_attention_heads",
    "num_kv_heads",
    "head_dim",
    "params_total",
    "layer_type_counts",
)


def templates(cohort):
    # Deliberately exclude production values, predictions and benchmark outputs.
    return [
        dict(
            **row,
            reviewer="",
            human_reviewed=False,
            expected=dict.fromkeys(REVIEW_FIELDS),
            sources={k: [] for k in REVIEW_FIELDS},
            mechanisms=[],
            citation_verdicts={},
        )
        for row in cohort
    ]


def review_scores(forms, cohort, models):
    planned = {row["id"]: row for row in cohort}
    submitted = unique((form["id"], form) for form in forms)
    if submitted.keys() != planned.keys():
        raise ValueError("Incomplete review set")
    scores = defaultdict(list)
    for mid, row in planned.items():
        form = submitted[mid]
        if (
            any(form.get(k) != v for k, v in row.items())
            or form["human_reviewed"] is not True
            or not isinstance(form.get("reviewer"), str)
            or not form["reviewer"].strip()
        ):
            raise ValueError("Unsigned or stale review")
        expected = form["expected"]
        if set(expected) != set(REVIEW_FIELDS):
            raise ValueError("Review field coverage")
        for key, v in expected.items():
            values = v.values() if key == "layer_type_counts" and isinstance(v, dict) else [v]
            sources = form["sources"].get(key)
            if (
                not values
                or any(type(i) is not int or i < 1 for i in values)
                or not isinstance(sources, list)
                or not sources
                or any(not isinstance(source, str) or not source.strip() for source in sources)
            ):
                raise ValueError("Missing review value or evidence")
        if (
            not isinstance(expected["layer_type_counts"], dict)
            or sum(expected["layer_type_counts"].values()) != expected["num_layers"]
        ):
            raise ValueError("Invalid reviewed layers")
        m = models[mid]
        if m["source_commit"] != row["revision"]:
            raise ValueError("Stale review")
        pub = dict(m["pub"], layer_type_counts=dict(Counter(m["layers"])))
        verdict = form["citation_verdicts"]
        if set(verdict) != {"config", "card"} or any(type(v) is not bool for v in verdict.values()):
            raise ValueError("Missing citation verdict")
        actual = set(m["layers"])
        if pub.get("moe_num_experts"):
            actual.add("moe")
        if pub.get("attention_type") == "MLA":
            actual.add("mla")
        items = form["mechanisms"]
        if not isinstance(items, list) or any(not isinstance(x, str) or not x.strip() for x in items):
            raise ValueError("Invalid mechanisms")
        mechanisms = set(items)
        if len(mechanisms) != len(items) or not set(expected["layer_type_counts"]) <= mechanisms:
            raise ValueError("Missing or duplicate reviewed mechanisms")
        scores[row["split"]].append(
            dict(
                scores=score(expected, pub),
                citations=score({"config": True, "card": True}, verdict),
                mechanisms=len(mechanisms),
                missed=mechanisms - actual,
                extra=actual - mechanisms,
            )
        )
    return {split: summary(records) for split, records in scores.items()}


def evaluate(site, controls, forms=None):
    models = read_models(site)
    lock = parse((ROOT / "docs/evidence-6c.json").read_bytes())
    # Score the original cohort only. Verify every later release input separately.
    for path in sorted((ROOT / "reader/approved").glob("*.json")):
        pin = parse(path.read_bytes())
        if models.pop(pin["id"])["source_commit"] != pin["source_commit"]:
            raise ValueError("Additional release revision mismatch")
    if set(lock) != {mid + "@" + m["source_commit"] for mid, m in models.items()}:
        raise ValueError("Revision mismatch")
    labels = audit_labels(models)
    rows = {}
    families = defaultdict(list)
    for mid, m in sorted(models.items()):
        rev = m["source_commit"]
        row = compare(mid, rev, lock[mid + "@" + rev], m)
        rows[mid] = row
        families[row["family"]].append(row)
    cohort = parse((EVAL / "review-7a.json").read_bytes())
    check_split(cohort, lock, labels, {mid: r["family"] for mid, r in rows.items()})
    fields = sorted({key for r in rows.values() for key in r["scores"]})
    return dict(
        human_review=review_scores(forms, cohort, models) if forms is not None else None,
        aggregate=summary(list(rows.values())),
        by_family={k: summary(v) for k, v in families.items()},
        by_field={k: dict(Counter(r["scores"][k] for r in rows.values() if k in r["scores"])) for k in fields},
        controls=controls_summary(controls, models),
        label_audit=labels,
        regression=tally(labels.values()),
        models=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=ROOT / "site")
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--reviews", type=Path)
    args = parser.parse_args()
    result = evaluate(
        args.site, parse(args.controls.read_bytes()), parse(args.reviews.read_bytes()) if args.reviews else None
    )
    print(json.dumps(result, sort_keys=True, indent=2))
