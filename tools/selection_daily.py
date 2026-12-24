"""Multi-day Model Selection V2 experiment: freeze once, observe one genuine Hub snapshot per day, aggregate.

  freeze     copy the selection code, policy, starting catalog, reviewed mappings and production main's watcher
             into build/selection/daily/<freeze-id>/ with a hashed manifest (FROZEN.json)
  run-day    in the frozen copy: capture today's snapshot, replay it twice offline (hashes must match), report
  aggregate  compare production main's watcher (A_main) with the corrected architecture-first method D across days
  status     list frozen copies and completed days

Every day runs the frozen copy's own code (its tools/ and src/ on PYTHONPATH), never the working tree, so later
extractor, catalog or Reader changes on this branch cannot influence the comparison. Daily outputs are written
once and never rewritten; a date that already has a complete run is skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DAILY = ROOT / "build/selection/daily"
COPY = [
    "src",
    "config",
    "tools/selection_experiment.py",
    "tools/selection_report.py",
    "tools/selection_main_runner.py",
    "data/seen.json",
    "data/models",
    "reader/admission.py",
    "reader/catalog.py",
    "reader/build.py",
    "reader/validation.py",
    "reader/catalog",
    "reader/diagram",
    "reader/src",
    "build/selection/inputs",
]
TARGET_DAYS = 7


def sha256_tree(path: Path) -> dict[str, str]:
    files = (
        [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    )
    return {
        str(f.relative_to(path.parent if path.is_file() else path.parent)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in files
    }


def freeze() -> Path:
    sys.path.insert(0, str(ROOT / "src"))
    from archwatch import selection  # noqa: PLC0415

    policy = selection.load_policy(ROOT / "config/selection.yaml")
    files = {}
    for rel in COPY:
        src = ROOT / rel
        if not src.exists():
            raise SystemExit(f"missing input to freeze: {rel}")
        files.update(
            {
                str(Path(rel).parent / k) if src.is_file() else str(Path(rel).parent / k): v
                for k, v in sha256_tree(src).items()
            }
        )
    content = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    freeze_id = f"{policy['policy_version']}-{content[:10]}"
    out = DAILY / freeze_id
    if (out / "FROZEN.json").exists():
        print(json.dumps({"frozen": str(out), "status": "already frozen with identical content"}))
        return out
    tmp = DAILY / f".{freeze_id}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    for rel in COPY:
        src, dst = ROOT / rel, tmp / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, dst)
    main_commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "origin/main"], capture_output=True, text=True, check=True
    ).stdout.strip()
    archive = subprocess.run(
        ["git", "-C", str(ROOT), "archive", main_commit, "src", "config"], capture_output=True, check=True
    ).stdout
    (tmp / "main-src").mkdir()
    subprocess.run(["tar", "-x", "-C", str(tmp / "main-src")], input=archive, check=True)
    # Hub files are cached by repository revision and never change; sharing the cache saves requests only.
    (tmp / "cache").symlink_to(ROOT / "cache")
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True
    ).stdout.splitlines()
    manifest = {
        "freeze_id": freeze_id,
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "policy_version": policy["policy_version"],
        "policy_hash": selection.stable_hash(policy),
        "git_head": head,
        "working_tree_changes": dirty,
        "main_commit": main_commit,
        "content_sha256": content,
        "files": files,
        "target_days": TARGET_DAYS,
        "methods_compared": {
            "A_main": "production main's watcher (unmodified, from main-src)",
            "D": "architecture-first, corrected intake",
        },
    }
    (tmp / "FROZEN.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    os.chmod(tmp / "FROZEN.json", 0o444)
    tmp.rename(out)
    print(
        json.dumps(
            {"frozen": str(out), "freeze_id": freeze_id, "files": len(files), "main_commit": main_commit}, indent=1
        )
    )
    return out


def frozen_dirs() -> list[Path]:
    return sorted(p for p in DAILY.glob("selection-*") if (p / "FROZEN.json").exists())


def resolve(frozen: str | None) -> Path:
    if frozen:
        path = Path(frozen) if Path(frozen).is_absolute() else DAILY / frozen
    else:
        found = frozen_dirs()
        if len(found) != 1:
            raise SystemExit(f"expected exactly one frozen copy, found {len(found)}; pass --frozen")
        path = found[0]
    if not (path / "FROZEN.json").exists():
        raise SystemExit(f"{path} is not a frozen experiment copy")
    return path


def verify_frozen(path: Path) -> None:
    manifest = json.loads((path / "FROZEN.json").read_text())
    for rel, digest in manifest["files"].items():
        f = path / rel
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"frozen copy modified: {rel}")


def run_tool(path: Path, *args, log) -> tuple[int, float, str]:
    env = {**os.environ, "PYTHONPATH": str(path / "src"), "PYTHONHASHSEED": "0"}
    start = time.monotonic()
    proc = subprocess.run(
        [sys.executable, str(path / "tools/selection_experiment.py"), *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(path),
    )
    seconds = round(time.monotonic() - start, 1)
    log.write(
        f"\n$ selection_experiment.py {' '.join(args)}  ({seconds}s, exit {proc.returncode})\n{proc.stdout[-4000:]}{proc.stderr[-4000:]}"
    )
    log.flush()
    return proc.returncode, seconds, proc.stdout


def run_day(frozen: str | None, day: str | None) -> int:
    path = resolve(frozen)
    verify_frozen(path)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    day = day or today
    run_id = f"day-{day}"
    run_dir = path / "build/selection" / run_id
    if day != today and not (run_dir / "snapshot/snapshot.json").exists():
        # Observation days are real capture dates: a past or future label may only resume an existing capture.
        raise SystemExit(f"refusing to start day {day}: only today's date ({today}) can start a new observation")
    status_path = run_dir / "day.json"
    if status_path.exists() and json.loads(status_path.read_text()).get("status") == "complete":
        print(json.dumps({"day": day, "status": "already complete; original results preserved"}))
        return 0
    if (run_dir / "snapshot/snapshot.json").exists() and not status_path.exists():
        print(json.dumps({"day": day, "status": "snapshot exists without a status file; resuming replays"}))
    (path / "logs").mkdir(exist_ok=True)
    status = {
        "day": day,
        "run_id": run_id,
        "freeze_id": path.name,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "steps": {},
    }
    with open(path / "logs" / f"{run_id}.log", "a") as log:
        if not (run_dir / "snapshot/snapshot.json").exists():
            code, seconds, _ = run_tool(path, "capture", "--run", run_id, log=log)
            status["steps"]["capture"] = {"exit": code, "seconds": seconds}
            if code:
                status["status"] = "capture failed"
                return write_status(status_path, status, path)
        hashes = []
        for label in ("1", "2"):
            code, seconds, out = run_tool(path, "replay", "--run", run_id, "--label", label, log=log)
            status["steps"][f"replay-{label}"] = {"exit": code, "seconds": seconds}
            if code:
                status["status"] = f"replay {label} failed"
                return write_status(status_path, status, path)
            hashes.append(json.loads((run_dir / f"decisions-{label}.json").read_text())["decision_hash"])
        status["decision_hashes"] = hashes
        if len(set(hashes)) != 1:
            status["status"] = "replays differ"
            return write_status(status_path, status, path)
        code, seconds, _ = run_tool(path, "report", "--run", run_id, log=log)
        status["steps"]["report"] = {"exit": code, "seconds": seconds}
        status["status"] = "complete" if code == 0 else "report failed"
    return write_status(status_path, status, path)


def write_status(status_path: Path, status: dict, path: Path) -> int:
    status["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(status, indent=1, sort_keys=True))
    print(json.dumps(status, indent=1))
    return 0 if status["status"] == "complete" else 1


# ---------------------------------------------------------------- aggregate

MEANINGFUL = ("P0", "P1", "P2")
SIGNIFICANT = ("P0", "P1")


BUDGET = ("budget exhausted", "budget")


def excluded_reason(d: dict, repo: str, method: str) -> str | None:
    """A substantive V2 exclusion (catalogued, derivative, redundant...) for this pick. Budget limits of other
    methods say nothing about a model, and a method's own picks are never excluded by that method."""
    for m in ("D", "E", "C1", "C2", "R"):
        if m == method:
            continue
        reason = ((d["methods"].get(m) or {}).get("excluded") or {}).get(repo)
        if reason and not any(b in reason for b in BUDGET):
            return reason
    return None


def packaging_name(repo: str, suffixes: list[str]) -> bool:
    import re  # noqa: PLC0415

    pattern = "|".join(re.escape(x) for x in suffixes)
    return bool(pattern and re.search(rf"(?i)[-_](?:{pattern})(?:[-_][\w.]+)?$", repo.split("/", 1)[1]))


def day_metrics(d: dict, snap: dict, status: dict, defer_suffixes: list[str] | None = None) -> dict:
    assessments, analysis, ev = d["assessments"], d["analysis"], d["evidence"]
    methods = {
        "A_main": {"picks": (d.get("A_main") or {}).get("selected") or [], "research": []},
        "D": {
            "picks": d["methods"]["D"]["analysis"]["selected"],
            "research": d["methods"]["D"]["research"]["selected"],
        },
    }
    catalogued = {r for r, i in d["catalog"].items() if set(i["status"]) & {"displayed", "verified", "held"}}
    significant = sorted(
        r
        for r, a in assessments.items()
        if a["priority"] in SIGNIFICANT
        and r not in catalogued
        and a.get("relation") is None
        and not excluded_reason(d, r, "")
        and not packaging_name(r, defer_suffixes or [])
    )
    out = {
        "day": status["day"],
        "captured_at": d["captured_at"],
        "decision_hash": d["decision_hash"],
        "significant_pool": significant,
        "methods": {},
    }
    for name, m in methods.items():
        surfaced = m["picks"] + m["research"]
        rows = []
        for r in surfaced:
            a = assessments.get(r) or {}
            fp = a.get("fingerprint") or {}
            reports = (ev.get(r) or {}).get("reports", [])
            rows.append(
                {
                    "id": r,
                    "queue": "processing" if r in m["picks"] else "research",
                    "priority": a.get("priority") or "not assessed by V2",
                    "excluded": excluded_reason(d, r, name),
                    "derivative": a.get("relation"),
                    "family": a.get("family"),
                    "tokens": sorted(fp.get("tokens", {})),
                    "concepts": sorted(c["key"] for c in a.get("concepts", [])),
                    "report": "own"
                    if any(x["relationship"].startswith("exact") for x in reports)
                    else "family"
                    if any(x["relationship"].startswith("family") for x in reports)
                    else "cited only"
                    if reports
                    else "none"
                    if r in ev
                    else "evidence not gathered",
                    "affirmative_concepts": sorted({c for x in reports for c in x.get("affirmative_concepts", [])}),
                    "outcome": (analysis.get(r) or {}).get("outcome") or "not analysed",
                    "reader": (analysis.get(r) or {}).get("reader"),
                }
            )
        picks = [x for x in rows if x["queue"] == "processing"]
        out["methods"][name] = {
            "rows": rows,
            "processing": len(picks),
            "meaningful": [
                x["id"] for x in picks if x["priority"] in MEANINGFUL and not x["excluded"] and not x["derivative"]
            ],
            "redundant": [
                x["id"]
                for x in picks
                if x["excluded"] or x["derivative"] in ("quantized", "drafter", "auxiliary", "merge", "adapter")
            ],
            "missed_significant": [r for r in significant if r not in surfaced],
            "tokens": sorted({t for x in picks for t in x["tokens"]}),
            "concepts": sorted({c for x in picks for c in x["concepts"]}),
            "families": sorted({x["family"] for x in picks if x["family"]}),
            "reports": dict(Counter(x["report"] for x in picks)),
            "outcomes": dict(Counter(x["outcome"].split(" (")[0] for x in picks)),
            "passes_gates": [x["id"] for x in picks if x["outcome"].startswith("passes")],
        }
    cost = {
        "capture_seconds": snap.get("capture_seconds"),
        "hub_requests": {k: v for k, v in (snap.get("source_log") or {}).items() if k != "seconds"},
        "document_requests": (snap.get("evidence_log") or {}).get("requests"),
        "document_bytes": (snap.get("evidence_log") or {}).get("bytes"),
        "analyses": len(analysis),
        "analysis_seconds": round(sum((v or {}).get("seconds") or 0 for v in analysis.values()), 1),
        "replay_seconds": [status["steps"].get(f"replay-{x}", {}).get("seconds") for x in ("1", "2")],
        "production_workload": {
            k: (d.get("A_main") or {}).get(k)
            for k in ("metadata_calls", "config_calls", "listing_calls", "live_requests")
        },
        "D_ledger": d["methods"]["D"]["ledger"]["used"],
    }
    out["cost"] = cost
    return out


def aggregate(frozen: str | None) -> dict:
    path = resolve(frozen)
    manifest = json.loads((path / "FROZEN.json").read_text())
    days = []
    for run_dir in sorted((path / "build/selection").glob("day-*")):
        status_path = run_dir / "day.json"
        if not status_path.exists() or json.loads(status_path.read_text()).get("status") != "complete":
            continue
        status = json.loads(status_path.read_text())
        d = json.loads((run_dir / "decisions-1.json").read_text())
        snap = json.loads((run_dir / "snapshot/snapshot.json").read_text())
        policy_file = path / "config/selection.yaml"
        defer = yaml.safe_load(policy_file.read_text())["intake"]["defer_suffixes"] if policy_file.exists() else []
        days.append(day_metrics(d, snap, status, defer))
    summary = {
        "freeze_id": manifest["freeze_id"],
        "policy_version": manifest["policy_version"],
        "policy_hash": manifest["policy_hash"],
        "main_commit": manifest["main_commit"],
        "days_complete": len(days),
        "target_days": manifest["target_days"],
        "methods": {},
    }
    for name in ("A_main", "D"):
        seen = defaultdict(list)
        for day in days:
            for x in day["methods"][name]["rows"]:
                if x["queue"] == "processing":
                    seen[x["id"]].append(day["day"])
        per = [day["methods"][name] for day in days]
        summary["methods"][name] = {
            "processing_slots": sum(p["processing"] for p in per),
            "meaningful": sum(len(p["meaningful"]) for p in per),
            "distinct_meaningful": sorted({r for p in per for r in p["meaningful"]}),
            "redundant": sum(len(p["redundant"]) for p in per),
            "missed_significant": sum(len(p["missed_significant"]) for p in per),
            "distinct_tokens": sorted({t for p in per for t in p["tokens"]}),
            "distinct_concepts": sorted({c for p in per for c in p["concepts"]}),
            "distinct_families": sorted({f for p in per for f in p["families"]}),
            "repeated_across_days": {r: ds for r, ds in seen.items() if len(ds) > 1},
            "reports": dict(sum((Counter(p["reports"]) for p in per), Counter())),
            "outcomes": dict(sum((Counter(p["outcomes"]) for p in per), Counter())),
            "passes_gates": sum(len(p["passes_gates"]) for p in per),
        }
    summary["cost"] = {
        "capture_seconds": sum(d["cost"]["capture_seconds"] or 0 for d in days),
        "analysis_seconds": sum(d["cost"]["analysis_seconds"] for d in days),
        "analyses": sum(d["cost"]["analyses"] for d in days),
        "hub_requests": dict(sum((Counter(d["cost"]["hub_requests"]) for d in days), Counter())),
        "document_requests": sum(d["cost"]["document_requests"] or 0 for d in days),
    }
    out = {"summary": summary, "days": days}
    (path / "aggregate.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    (path / "aggregate.md").write_text(aggregate_markdown(out))
    (path / "aggregate.html").write_text(aggregate_html(out))
    print(
        json.dumps(
            {
                "aggregate": str(path / "aggregate.html"),
                "days_complete": len(days),
                "target_days": manifest["target_days"],
            },
            indent=1,
        )
    )
    return out


def aggregate_markdown(out) -> str:
    s = out["summary"]
    lines = [
        f"# Multi-day selection: production watcher vs method D ({s['days_complete']}/{s['target_days']} days)",
        "",
        f"Freeze `{s['freeze_id']}`, policy `{s['policy_version']}` `{s['policy_hash'][:12]}`, production main `{s['main_commit'][:12]}`.",
        "",
    ]
    lines += ["| measure | production (A_main) | D |", "|---|---|---|"]
    a, d = s["methods"]["A_main"], s["methods"]["D"]
    for label, key, fn in (
        ("processing slots", "processing_slots", str),
        ("meaningful picks (V2 P0-P2, not redundant)", "meaningful", str),
        ("redundant picks", "redundant", str),
        ("significant releases missed (P0/P1 pool)", "missed_significant", str),
        ("distinct mechanisms", "distinct_tokens", len),
        ("distinct concepts", "distinct_concepts", len),
        ("distinct families", "distinct_families", len),
        ("models repeated across days", "repeated_across_days", len),
        ("pass verification + publication gates", "passes_gates", str),
    ):
        lines.append(f"| {label} | {fn(a[key])} | {fn(d[key])} |")
    lines += [
        "",
        f"Reports (picks): production {a['reports']}; D {d['reports']}",
        f"Outcomes: production {a['outcomes']}; D {d['outcomes']}",
        f"Cost: {s['cost']}",
        "",
    ]
    for day in out["days"]:
        lines.append(f"## {day['day']} (hash `{day['decision_hash'][:12]}`)")
        for name in ("A_main", "D"):
            m = day["methods"][name]
            lines.append(
                f"- {name}: "
                + ", ".join(
                    f"`{x['id']}` [{x['queue']}, {x['priority']}, {x['outcome'].split(' (')[0]}]" for x in m["rows"]
                )
            )
            lines.append(f"  - missed significant: {', '.join(m['missed_significant']) or '—'}")
    return "\n".join(lines) + "\n"


def aggregate_html(out) -> str:
    s = out["summary"]
    a, d = s["methods"]["A_main"], s["methods"]["D"]

    def row(label, x, y):
        return f"<tr><td>{escape(label)}</td><td>{escape(str(x))}</td><td>{escape(str(y))}</td></tr>"

    rows = "".join(
        [
            row("processing slots", a["processing_slots"], d["processing_slots"]),
            row("meaningful picks (V2 P0–P2, not redundant)", a["meaningful"], d["meaningful"]),
            row("redundant picks", a["redundant"], d["redundant"]),
            row("significant releases missed", a["missed_significant"], d["missed_significant"]),
            row(
                "distinct mechanisms / concepts / families",
                f"{len(a['distinct_tokens'])} / {len(a['distinct_concepts'])} / {len(a['distinct_families'])}",
                f"{len(d['distinct_tokens'])} / {len(d['distinct_concepts'])} / {len(d['distinct_families'])}",
            ),
            row("models repeated across days", len(a["repeated_across_days"]), len(d["repeated_across_days"])),
            row("technical reports among picks", a["reports"], d["reports"]),
            row("verification / publication outcomes", a["outcomes"], d["outcomes"]),
            row("pass verification + publication gates", a["passes_gates"], d["passes_gates"]),
        ]
    )
    days = ""
    for day in out["days"]:
        cells = ""
        for name in ("A_main", "D"):
            m = day["methods"][name]
            items = "".join(
                f"<li><code>{escape(x['id'])}</code> <small>{escape(x['queue'])} · {escape(x['priority'])} · {escape(x['outcome'])} · report {escape(x['report'])}</small></li>"
                for x in m["rows"]
            )
            cells += (
                f"<td><ul>{items}</ul><small>missed: {escape(', '.join(m['missed_significant']) or '—')}</small></td>"
            )
        days += f"<tr><td>{escape(day['day'])}<br><small><code>{escape(day['decision_hash'][:12])}</code></small></td>{cells}</tr>"
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'"><title>Multi-day selection</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;max-width:1150px;margin:auto;padding:16px;color:#1d1d1b;background:#fbfaf7}}@media (prefers-color-scheme:dark){{body{{color:#ecebe6;background:#141413}}}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #8884;padding:6px;text-align:left;vertical-align:top}}code{{font-size:.85em;overflow-wrap:anywhere}}small{{opacity:.75}}.scroll{{overflow-x:auto}}</style></head><body>
<h1>Multi-day selection: production watcher vs method D</h1><p>{s["days_complete"]} of {s["target_days"]} days · freeze <code>{escape(s["freeze_id"])}</code> · policy {escape(s["policy_version"])} <code>{escape(s["policy_hash"][:12])}</code> · production main <code>{escape(s["main_commit"][:12])}</code></p>
<p><small>“Meaningful” and “significant” use the frozen V2 assessment, so they favour D by construction; verification outcomes come from the existing pipeline and are independent of either ranking.</small></p>
<div class="scroll"><table><tr><th>measure</th><th>production (A_main)</th><th>D</th></tr>{rows}</table></div>
<h2>Cost</h2><p><code>{escape(json.dumps(s["cost"]))}</code></p>
<h2>Days</h2><div class="scroll"><table><tr><th>day</th><th>production</th><th>D (processing + research)</th></tr>{days}</table></div></body></html>"""


def status(frozen: str | None):
    for path in frozen_dirs():
        manifest = json.loads((path / "FROZEN.json").read_text())
        days = []
        for run_dir in sorted((path / "build/selection").glob("day-*")):
            st = run_dir / "day.json"
            days.append(
                {
                    "day": run_dir.name[4:],
                    "status": json.loads(st.read_text()).get("status") if st.exists() else "incomplete",
                }
            )
        print(
            json.dumps(
                {
                    "frozen": path.name,
                    "policy": manifest["policy_version"],
                    "days": days,
                    "target_days": manifest["target_days"],
                },
                indent=1,
            )
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["freeze", "run-day", "aggregate", "status"])
    ap.add_argument("--frozen", help="freeze id or path (default: the only frozen copy)")
    ap.add_argument("--day", help="UTC date label YYYY-MM-DD (default: today)")
    args = ap.parse_args()
    if args.command == "freeze":
        freeze()
    elif args.command == "run-day":
        sys.exit(run_day(args.frozen, args.day))
    elif args.command == "aggregate":
        aggregate(args.frozen)
    else:
        status(args.frozen)


if __name__ == "__main__":
    main()
