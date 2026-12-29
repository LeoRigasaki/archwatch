"""Phase 7A AI blind review: sanitize the reviewer's output, then score it against the published release.

This is not the human review. tools/benchmark_7a.py --reviews refuses unsigned forms and must keep doing so; this
tool refuses signed ones. Every validation raises an explicit error, so `python -O` cannot disable it.

  sanitize  <blind folder>                 -> evals/ai-review-7a2.json (tracked; no paths, credentials or transcripts)
  score     --review evals/ai-review-7a2.json -> results/benchmark-7a-ai.json (needs the reviewed release in site/)
"""

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import benchmark_7a as b  # noqa: E402

FIELDS = (
    "hidden_size",
    "vocab_size",
    "num_layers",
    "num_attention_heads",
    "num_kv_heads",
    "head_dim",
    "params_total",
    "layer_type_counts",
)
SCALARS = FIELDS[:-1]
# The blind reviewer chose its own layer names. Each maps to exactly one ArchWatch layer kind; the reviewer stated
# the config label it read for each (gated_delta_net <- linear_attention, short_convolution <- conv). Kinds without
# an alias (mamba2, mlp, gated_dsa_mla) can only be scored as mismatches, never matched by accident.
ALIAS = {
    "full_attention": "full_attention",
    "sliding_window_attention": "sliding_attention",
    "gated_delta_net": "linear_attention",
    "kimi_delta_attention": "kda_linear",
    "short_convolution": "short_conv",
    "mla": "full_attention_mla",
}
MECHANISMS = {"mla", "moe"}  # cross-cutting mechanisms; every other mechanism must be a layer kind
RECORD_KEYS = (
    "id",
    "revision",
    "config_sha256",
    "config_file",
    "reviewer",
    "human_reviewed",
    "citation_verdicts",
    "expected",
    "mechanisms",
    "sources",
    "notes",
)
LOCAL = re.compile(r"(?:/Users/|/home/|/private/|/tmp/|[A-Za-z]:\\|hf_[A-Za-z0-9]{20,}|Bearer\s)")
SCHEDULE = "Layer schedule (0-indexed): "


class ReviewError(ValueError):
    pass


def check_alias(alias=None):
    alias = ALIAS if alias is None else alias
    targets = Counter(alias.values())
    if dupes := sorted(k for k, n in targets.items() if n > 1):
        raise ReviewError(f"ambiguous aliases: several reviewer names map to {dupes}")
    return alias


def mapped(counts, alias):
    out = {}
    for name, n in counts.items():
        if name not in alias:
            raise ReviewError(f"unknown layer type: {name}")
        out[alias[name]] = n
    return out


def expand(note):
    """The reviewer's ordered schedule, or None when it gave none or the rule cannot be read (missing evidence)."""
    if not isinstance(note, str) or not note.startswith(SCHEDULE):
        return None
    s = re.sub(r"\. Histogram.*", "", note, flags=re.S)[len(SCHEDULE) :]

    def unit(text):
        parts = re.findall(r"(\d+)x (\w+)", text)
        if not parts or re.sub(r"(\d+)x (\w+)", "", text).strip(" +"):
            return None
        return [k for c, k in parts for _ in range(int(c))]

    if m := re.fullmatch(r"uniform, all layers 0-(\d+) are (\w+)", s):
        return [m[2]] * (int(m[1]) + 1)
    if m := re.fullmatch(
        r"repeat \[(.+?)\] \(period (\d+), layer i has type unit\[i mod (\d+)\]\) over layers 0-(\d+)", s
    ):
        u = unit(m[1])
        if u is None or len(u) != int(m[2]) or m[2] != m[3]:
            return None
        return [u[i % len(u)] for i in range(int(m[4]) + 1)]
    if m := re.fullmatch(r"repeat \[(.+?)\] (\d+) times over layers 0-(\d+), then (.+) in layers (\d+)-(\d+)", s):
        head, tail = unit(m[1]), unit(m[4])
        if head is None or tail is None:
            return None
        seq = head * int(m[2])
        if len(seq) != int(m[3]) + 1 or len(seq) + len(tail) != int(m[6]) + 1 or int(m[5]) != len(seq):
            return None
        return seq + tail
    return None


def positive_int(v):
    return type(v) is int and v > 0


def validate(review, cohort):
    """Exact coverage of the cohort, unsigned records, well-formed values. Returns {id: record}."""
    if not isinstance(review, list):
        raise ReviewError("review must be a list of records")
    ids = [r.get("id") if isinstance(r, dict) else None for r in review]
    if dupes := sorted(i for i, n in Counter(ids).items() if n > 1):
        raise ReviewError(f"duplicate models: {dupes}")
    planned = {r["id"]: r for r in cohort}
    if missing := sorted(set(planned) - set(ids)):
        raise ReviewError(f"incomplete coverage, missing: {missing}")
    if extra := sorted(set(ids) - set(planned)):
        raise ReviewError(f"models outside the cohort: {extra}")
    out = {}
    for r in review:
        mid = r["id"]
        row = planned[mid]
        if r.get("revision") != row["revision"] or not re.fullmatch(r"[0-9a-f]{40}", str(r.get("revision"))):
            raise ReviewError(f"{mid}: revision differs from the cohort")
        if r.get("config_sha256") != row["config_sha256"]:
            raise ReviewError(f"{mid}: config hash differs from the cohort")
        if r.get("human_reviewed") is not False:
            raise ReviewError(f"{mid}: an AI review must have human_reviewed false")
        if r.get("citation_verdicts") not in ({}, None):
            raise ReviewError(f"{mid}: citation verdicts belong to human review")
        if not isinstance(r.get("reviewer"), str) or not r["reviewer"].strip():
            raise ReviewError(f"{mid}: reviewer missing")
        e = r.get("expected")
        if not isinstance(e, dict) or set(e) != set(FIELDS):
            raise ReviewError(f"{mid}: expected must have exactly {FIELDS}")
        for k in SCALARS:
            if e[k] is not None and not positive_int(e[k]):
                raise ReviewError(f"{mid}: malformed {k}: {e[k]!r}")
        h = e["layer_type_counts"]
        if h is not None:
            if not isinstance(h, dict) or not h or any(not positive_int(v) for v in h.values()):
                raise ReviewError(f"{mid}: malformed layer_type_counts")
            if e["num_layers"] is not None and sum(h.values()) != e["num_layers"]:
                raise ReviewError(f"{mid}: layer histogram does not sum to num_layers")
        m = r.get("mechanisms")
        if not isinstance(m, list) or any(not isinstance(x, str) or not x for x in m) or len(set(m)) != len(m):
            raise ReviewError(f"{mid}: malformed or duplicate mechanisms")
        if unsupported := sorted(set(m) - MECHANISMS - set(ALIAS)):
            raise ReviewError(f"{mid}: unsupported mechanisms {unsupported}")
        if h is not None and not set(h) <= set(m):
            raise ReviewError(f"{mid}: every layer type must be listed under mechanisms")
        if not isinstance(r.get("sources"), dict):
            raise ReviewError(f"{mid}: sources must map fields to lists")
        out[mid] = r
    return out


def has_evidence(r, field):
    s = r["sources"].get(field)
    return isinstance(s, list) and bool(s) and all(isinstance(x, str) and x.strip() for x in s)


def compare(r, m):
    """Per-field status: match, wrong, missing_prediction, missing_evidence or missing_reference."""
    e, pub = r["expected"], m["pub"]
    ours = dict(Counter(m["layers"]))
    status = {}
    for k in FIELDS:
        reference = ours if k == "layer_type_counts" else pub.get(k)
        if e[k] is None:
            status[k] = "missing_prediction"
        elif not has_evidence(r, k):
            status[k] = "missing_evidence"
        elif reference is None:
            status[k] = "missing_reference"
        elif k == "layer_type_counts":
            status[k] = "match" if mapped(e[k], ALIAS) == ours else "wrong"
        else:
            status[k] = "match" if e[k] == reference else "wrong"
    note = next((n for n in r.get("notes") or [] if isinstance(n, str) and n.startswith(SCHEDULE)), None)
    seq = expand(note)
    if seq is None:
        order, first = "missing_evidence", None
    else:
        if unknown := sorted(set(seq) - set(ALIAS)):
            raise ReviewError(f"unknown layer type in schedule: {unknown}")
        seq = [ALIAS[k] for k in seq]
        order = "match" if seq == m["layers"] else "wrong"
        first = next((i for i, (x, y) in enumerate(zip(seq, m["layers"])) if x != y), None)
        if order == "wrong" and first is None:
            first = min(len(seq), len(m["layers"]))
    actual = set(m["layers"]) | ({"moe"} if pub.get("moe_num_experts") else set())
    actual |= {"mla"} if pub.get("attention_type") == "MLA" else set()
    claimed = {x for x in r["mechanisms"] if x in MECHANISMS}
    claimed |= {ALIAS[x] for x in r["mechanisms"] if x not in MECHANISMS}
    claimed |= set(mapped(e["layer_type_counts"] or {}, ALIAS))
    return dict(
        fields=status,
        strict_layer_names=e["layer_type_counts"] == ours,
        schedule=order,
        first_schedule_difference=first,
        layers=len(m["layers"]),
        mechanisms_missed=sorted(actual - claimed),
        mechanisms_extra=sorted(claimed - actual),
    )


def lower_bound(k, n, alpha=0.05):
    """One-sided exact (Clopper-Pearson) lower confidence bound for a binomial proportion."""
    if n == 0:
        return None
    if k == n:
        return alpha ** (1 / n)
    lo, hi = 0.0, k / n
    for _ in range(200):
        mid = (lo + hi) / 2
        tail = sum(math.comb(n, i) * mid**i * (1 - mid) ** (n - i) for i in range(k, n + 1))
        lo, hi = (mid, hi) if tail < alpha else (lo, mid)
    return lo


def tally(rows):
    per = {k: dict(Counter(r["fields"][k] for r in rows)) for k in FIELDS}
    k = sum(r["fields"][f] == "match" for r in rows for f in FIELDS)
    whole = sum(all(v == "match" for v in r["fields"].values()) for r in rows)
    return dict(
        models=len(rows),
        fields_matched=k,
        fields_scored=len(rows) * len(FIELDS),
        status=dict(Counter(v for r in rows for v in r["fields"].values())),
        per_field=per,
        models_all_fields_matched=whole,
        schedules=dict(Counter(r["schedule"] for r in rows)),
        layer_positions_matched=sum(r["layers"] for r in rows if r["schedule"] == "match"),
        layer_positions=sum(r["layers"] for r in rows),
        strict_layer_names=sum(r["strict_layer_names"] for r in rows),
        mechanisms_missed=sum(len(r["mechanisms_missed"]) for r in rows),
        mechanisms_extra=sum(len(r["mechanisms_extra"]) for r in rows),
        lower_bound_95=dict(
            models=round(lower_bound(whole, len(rows)), 4),
            fields=round(lower_bound(k, len(rows) * len(FIELDS)), 4),
        ),
    )


def score(review, cohort, models, provenance=None):
    check_alias()
    records = validate(review, cohort)
    split = {r["id"]: r["split"] for r in cohort}
    rows = []
    for mid in sorted(records):
        m = models.get(mid)
        if m is None or m["source_commit"] != records[mid]["revision"]:
            raise ReviewError(f"{mid}: not in the release at the reviewed revision")
        rows.append(dict(id=mid, split=split[mid], **compare(records[mid], m)))
    groups = {"all": rows, **{s: [r for r in rows if r["split"] == s] for s in sorted(set(split.values()))}}
    return dict(
        kind="ai_blind_review",
        human_review=None,
        scope=(
            "Agreement between one unsigned AI blind review and the published release on the evaluated checkpoints. "
            "It is not human validation, not independent proof of architecture accuracy, and not evidence of "
            "generalization: every checkpoint appeared in development and both sides read the same pinned sources."
        ),
        statistics=(
            "Lower bounds are one-sided exact binomial (Clopper-Pearson) at 95%. They assume independent, "
            "identically distributed trials. This cohort is curated rather than sampled, fields within a model are "
            "correlated, and a shared upstream error would count as agreement, so the bounds are indicative only."
        ),
        aliases=ALIAS,
        provenance=provenance,
        results={k: tally(v) for k, v in groups.items()},
        disagreements=[
            r
            for r in rows
            if any(v != "match" for v in r["fields"].values())
            or r["schedule"] != "match"
            or r["mechanisms_missed"]
            or r["mechanisms_extra"]
        ],
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sanitize(folder):
    folder = Path(folder).expanduser()
    review = json.loads((folder / "review-ai.json").read_bytes())
    if not isinstance(review, list):
        raise ReviewError("review-ai.json must be a list")
    records = []
    for r in review:
        if unexpected := sorted(set(r) - set(RECORD_KEYS) - {"source_root"}):
            raise ReviewError(f"{r.get('id')}: unexpected keys {unexpected}")
        clean = {k: r[k] for k in RECORD_KEYS if k in r}
        if LOCAL.search(json.dumps(clean)):
            raise ReviewError(f"{r.get('id')}: local path or credential in review text")
        records.append(clean)
    scripts = sorted((folder / "scripts").glob("*.py"))
    provenance = dict(
        cohort="evals/review-7a.json",
        reviewer="Claude (AI), separate session started in the blind folder",
        human_reviewed=False,
        inputs={name: sha(folder / name) for name in ("PROMPT.md", "blind-forms.json")},
        outputs={name: sha(folder / name) for name in ("review-ai.json", "review-summary.md", "header-manifest.json")},
        scripts={p.name: sha(p) for p in scripts},
        excluded="raw downloaded evidence, the reviewer's scripts, its session transcript and the Hugging Face token",
    )
    return dict(provenance=provenance, records=records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sanitize")
    s.add_argument("folder", type=Path)
    c = sub.add_parser("score")
    c.add_argument("--review", type=Path, default=ROOT / "evals/ai-review-7a2.json")
    c.add_argument("--site", type=Path, default=ROOT / "site")
    args = parser.parse_args(argv)
    if args.command == "sanitize":
        out = sanitize(args.folder)
    else:
        data = b.parse(args.review.read_bytes())
        cohort = b.parse((b.EVAL / "review-7a.json").read_bytes())
        out = score(data["records"], cohort, b.read_models(args.site), data["provenance"])
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
