"""Model Selection V2 experiment: capture once, replay offline, report locally.

  capture --run ID                     live, bounded reads through a recording source -> build/selection/ID/
  replay  --run ID [--label N] [--variant NAME]   offline (network disabled, frozen clock) from the snapshot
  report  --run ID [--variant NAME]    report.json, report.md, preview.html and fact sheets

`--variant NAME` writes to build/selection/ID/variants/NAME/ and leaves the run's original outputs untouched
(used to replay a corrected policy against an earlier frozen snapshot).

Methods, all on one snapshot, one starting state and one frozen clock, each with its own ledger:
  A       this branch's watcher (watcher.run + observe hook; normal discovery and every gate; never --process)
  A_main  production main's unmodified watcher, from a read-only `git archive` extract (followed_publishers)
  R       changed ranking only: V2 ranking of A's admitted pool (legacy eligibility)
  E_eq    + changed eligibility: V2 gates and ranking on A's intake, config inspections capped at A's count
  E       + increased inspection budget (budgets.config_inspections)
  D       + corrected intake allocation (bounded revisit reserve, new releases next)
  C1      + expanded discovery feeds (publisher namespaces in any pipeline tag, HF daily papers, Transformers)
  C2      + optional editorial leads
Every V2 method reports two queues: models ready for detailed analysis (its five processing picks) and
significant models that first need architecture research. A bounded shortlist then gets the existing detailed
analysis (pipeline.analyze: config, code, card, safetensors headers) during capture.
Nothing here writes tracked files, calls an LLM, runs model code or downloads weights.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from archwatch import concepts, evidence, hub, selection, watcher  # noqa: E402
from archwatch.selection import stable_hash  # noqa: E402

OUT = ROOT / "build/selection"
V2_METHODS = ("R", "E_eq", "E", "D", "C1", "C2")


# ---------------------------------------------------------------- sources


def _model_dict(m) -> dict:
    created = getattr(m, "created_at", None)
    return {
        "id": m.id,
        "created_at": created.isoformat() if hasattr(created, "isoformat") else created,
        "downloads": getattr(m, "downloads", None),
        "likes": getattr(m, "likes", None),
        "pipeline_tag": getattr(m, "pipeline_tag", None),
        # Conversion markers only (base_model relation, gguf/mlx): enough to order intake without metadata calls.
        "tags": [
            t for t in (getattr(m, "tags", None) or []) if t.startswith("base_model:") or t in ("gguf", "mlx", "onnx")
        ],
    }


def _err(error) -> dict:
    status = watcher.error_status(error)
    return {"type": type(error).__name__, "status": status, "detail": "" if status is not None else str(error)[:160]}


def _replayed(err: dict) -> Exception:
    error = type(err["type"], (Exception,), {})(err.get("detail", ""))
    error.code = err.get("status")
    return error


class RecordingSource:
    """Wraps the watcher's own HubSource; every answer and failure is written to the snapshot."""

    def __init__(self, policy, snap):
        self.inner, self.snap = watcher.HubSource(policy), snap
        self.log = {"listing": 0, "metadata": 0, "config": 0, "code": 0, "readme": 0, "seconds": 0.0}

    def _timed(self, kind, fn):
        start = time.monotonic()
        try:
            return fn()
        finally:
            self.log[kind] += 1
            self.log["seconds"] = round(self.log["seconds"] + time.monotonic() - start, 3)

    def listing(self, **kwargs):
        key = stable_hash(kwargs)
        if key in self.snap["listings"]:
            entry = self.snap["listings"][key]
            if "error" in entry:
                raise _replayed(entry["error"])
            return [SimpleNamespace(**r) for r in entry["models"]]
        try:
            rows = [_model_dict(m) for m in self._timed("listing", lambda: self.inner.listing(**kwargs))]
        except Exception as error:
            self.snap["listings"][key] = {"kwargs": kwargs, "error": _err(error)}
            raise
        self.snap["listings"][key] = {"kwargs": kwargs, "models": rows}
        return [SimpleNamespace(**r) for r in rows]

    def metadata(self, repo):
        if repo in self.snap["metadata"]:
            entry = self.snap["metadata"][repo]
            if "error" in entry:
                raise _replayed(entry["error"])
            return copy.deepcopy(entry["info"])
        try:
            info = self._timed("metadata", lambda: self.inner.metadata(repo))
        except Exception as error:
            self.snap["metadata"][repo] = {"error": _err(error)}
            raise
        self.snap["metadata"][repo] = {"info": info}
        return copy.deepcopy(info)

    def config(self, repo, commit):
        key = f"{repo}@{commit}"
        if key in self.snap["configs"]:
            entry = self.snap["configs"][key]
            if "error" in entry:
                raise _replayed(entry["error"])
            return copy.deepcopy(entry["config"])
        try:
            config = self._timed("config", lambda: self.inner.config(repo, commit))
        except Exception as error:
            self.snap["configs"][key] = {"error": _err(error)}
            raise
        name = "config.json"
        raw = hub.get_text(repo, "config.json", revision=commit)
        if raw is None:
            name, raw = "params.json", hub.get_text(repo, "params.json", revision=commit)
        self.snap["configs"][key] = {"config": config, "file": name, "raw": raw}
        return copy.deepcopy(config)

    def code(self, repo, commit, files):
        key = f"{repo}@{commit}"
        if key not in self.snap["code"]:
            try:
                self.snap["code"][key] = self._timed("code", lambda: self.inner.code(repo, commit, files))
            except KeyError:
                raise
            except Exception as error:
                self.snap["code"][key] = {"__error__": _err(error)}
        entry = self.snap["code"][key]
        if "__error__" in entry:
            raise _replayed(entry["__error__"])
        return copy.deepcopy(entry)

    def readme(self, repo, commit):
        key = f"{repo}@{commit}"
        if key not in self.snap["readmes"]:
            try:
                self.snap["readmes"][key] = self._timed(
                    "readme", lambda: hub.get_text(repo, "README.md", revision=commit)
                )
            except KeyError:
                raise
            except Exception as error:
                self.snap["readmes"][key] = None
                self.snap["failures"].append({"repo": repo, "what": "README.md", **_err(error)})
        return self.snap["readmes"][key]

    def analysis(self, repo, info):
        """The existing detailed analysis (config, code, card, safetensors headers), captured once."""
        key = f"{repo}@{info['sha']}"
        store = self.snap.setdefault("analysis", {})
        if key not in store:
            from archwatch import pipeline  # noqa: PLC0415

            start = time.monotonic()
            try:
                record = pipeline.analyze(repo, info=info)
                record.pop("analyzed_at", None)
                store[key] = {"record": record, "seconds": round(time.monotonic() - start, 1)}
            except Exception as error:
                store[key] = {
                    "error": f"{type(error).__name__}: {str(error)[:200]}",
                    "seconds": round(time.monotonic() - start, 1),
                }
            self.log["analysis"] = self.log.get("analysis", 0) + 1
        return copy.deepcopy(store[key])

    def analyze(self, repo, info):
        raise RuntimeError("the selection comparison never processes through the watcher")


class FrozenSource(RecordingSource):
    """Answers only from the snapshot; anything not captured is a recorded miss, never a network call."""

    def __init__(self, snap):
        self.snap = snap
        self.log = {"listing": 0, "metadata": 0, "config": 0, "code": 0, "readme": 0, "seconds": 0.0}
        self.misses = []

    def _timed(self, kind, fn):
        self.log[kind] += 1
        self.misses.append(kind)
        raise KeyError(f"{kind} not captured in the snapshot")

    def readme(self, repo, commit):
        key = f"{repo}@{commit}"
        if key not in self.snap["readmes"]:
            self.log["readme"] += 1
            self.misses.append(f"readme:{repo}")
            return None
        return self.snap["readmes"][key]

    def analysis(self, repo, info):
        entry = self.snap.get("analysis", {}).get(f"{repo}@{info['sha']}")
        if entry is None:
            self.misses.append(f"analysis:{repo}")
            return {"error": "not captured in this snapshot"}
        return copy.deepcopy(entry)


class CountingSource:
    """Counts the calls one method makes through a shared source (per-method workload for the legacy watcher)."""

    def __init__(self, inner):
        self.inner, self.counts = inner, Counter()

    def __getattr__(self, name):
        attr = getattr(self.inner, name)
        if not callable(attr):
            return attr

        def call(*a, **k):
            self.counts[name] += 1
            return attr(*a, **k)

        return call


def frozen_clock(moment: datetime):
    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return moment if tz else moment.replace(tzinfo=None)

    return Frozen


def disable_network():
    def refuse(*args, **kwargs):
        raise OSError("network disabled during offline replay")

    socket.socket.connect = refuse
    socket.create_connection = refuse
    socket.getaddrinfo = refuse


# ---------------------------------------------------------------- method A and A_main


def run_watcher(source, state_root: Path, work: Path, policy: dict, moment: datetime) -> dict:
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(state_root, work)
    seen = {}

    def observe(candidates, admitted, selected):
        seen["candidates"] = [dict(c) for c in candidates]
        seen["admitted"] = [c["id"] for c, _, _ in admitted]
        seen["selected"] = [c["id"] for c, _, _ in selected]

    counted = CountingSource(source)
    original = watcher.datetime
    watcher.datetime = frozen_clock(moment)
    try:
        report = watcher.run(work, policy, source=counted, process=False, observe=observe)
    finally:
        watcher.datetime = original
    after = json.loads((work / "data/seen.json").read_text())["models"]
    shutil.rmtree(work)
    return {
        "intake": seen["candidates"],
        "admitted": seen["admitted"],
        "selected": seen["selected"],
        "outcomes": report["outcomes"],
        "reasons": {r: after.get(r, {}).get("reason") for r in report["outcomes"]},
        "discovery_errors": report["discovery_errors"],
        "workload": dict(counted.counts),
    }


def frozen_manifest() -> dict | None:
    """Present only in a frozen experiment copy (tools/selection_daily.py freeze)."""
    path = ROOT / "FROZEN.json"
    return json.loads(path.read_text()) if path.exists() else None


def baseline_head() -> str:
    frozen = frozen_manifest()
    if frozen:
        return f"frozen:{frozen['freeze_id']} (from {frozen['git_head']})"
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def analyse_production_picks(decisions: dict, source) -> None:
    """Production main's picks get the same detailed analysis as the V2 shortlist (evaluation only)."""
    picks = [r for r in ((decisions.get("A_main") or {}).get("selected") or []) if r not in decisions["analysis"]]
    cache = {}
    for repo in picks:
        try:
            cache[repo] = {"info": source.metadata(repo)}
        except Exception as error:
            decisions["analysis"][repo] = {"outcome": "metadata unavailable", "reason": watcher.error_reason(error)}
    if cache:
        decisions["analysis"].update(detailed_analysis(list(cache), source, {"cache": cache}))


def run_main(run_dir: Path, out_dir: Path, snapshot_path: Path, live: bool) -> dict:
    """Production main's watcher on the same snapshot, from a read-only extract of origin/main."""
    main_src = run_dir / "snapshot/main-src"
    commit_file = run_dir / "snapshot/main-commit.txt"
    frozen = frozen_manifest()
    if frozen and not main_src.exists():
        # Frozen experiment copy: production main was extracted once at freeze time; every day uses that copy.
        shutil.copytree(ROOT / "main-src", main_src)
        commit_file.write_text(frozen["main_commit"])
    if not main_src.exists():
        commit = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "origin/main"], capture_output=True, text=True, check=True
        ).stdout.strip()
        main_src.mkdir(parents=True)
        archive = subprocess.run(
            ["git", "-C", str(ROOT), "archive", commit, "src", "config"], capture_output=True, check=True
        ).stdout
        subprocess.run(["tar", "-x", "-C", str(main_src)], input=archive, check=True)
        commit_file.write_text(commit)
    out = out_dir / "main-watcher.json"
    env = {**os.environ, "PYTHONPATH": str(main_src / "src")}
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/selection_main_runner.py"),
            "--snapshot",
            str(snapshot_path),
            "--extra",
            str(run_dir / "snapshot/main-source.json"),
            "--state",
            str(run_dir / "snapshot/state"),
            "--work",
            str(out_dir / "main-work"),
            "--policy",
            str(main_src / "config/watcher.yaml"),
            "--out",
            str(out),
            *(["--live"] if live else []),
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(main_src),
    )
    if proc.returncode != 0:
        return {
            "error": proc.stderr[-1500:],
            "main_commit": commit_file.read_text().strip() if commit_file.exists() else None,
        }
    result = json.loads(out.read_text())
    result["main_commit"] = commit_file.read_text().strip()
    return result


# ---------------------------------------------------------------- per-method inspection


class Ledger:
    """One method's budget and accounting. The network cache is shared; every inspection stage still counts."""

    def __init__(self, name, budget):
        self.name, self.budget, self.used, self.assessed = name, dict(budget), Counter(), {}

    def charge(self, repo, kind) -> bool:
        if kind in self.assessed.get(repo, []):
            return True  # already paid by this method (stage 2 re-reads the same candidate)
        if self.budget.get(kind, 0) <= 0:
            return False
        self.budget[kind] -= 1
        self.used[kind] += 1
        self.assessed.setdefault(repo, []).append(kind)
        return True

    def summary(self):
        return {"used": dict(self.used), "left": self.budget, "candidates_assessed": len(self.assessed)}


def inspect(source, repo, ledger, cache, wpolicy):
    """Metadata, then (in scope only) config and custom code. Shared network cache, per-method charges."""
    raw = cache.setdefault(repo, {"id": repo})
    if not ledger.charge(repo, "metadata_lookups"):
        return {"id": repo, "budget_skipped": "metadata budget exhausted for this method"}
    if "info" not in raw and "error" not in raw:
        try:
            raw["info"] = source.metadata(repo)
        except Exception as error:
            raw["error"] = watcher.error_reason(error)
    view = {k: v for k, v in raw.items() if k in ("id", "info", "error")}
    if "info" not in raw or selection.scope_exclusion(view, wpolicy):
        return view
    if not ledger.charge(repo, "config_inspections"):
        return {**view, "budget_skipped": "config inspection budget exhausted for this method"}
    files = raw["info"].get("files") or []
    if "extraction" not in raw:
        try:
            raw["config"] = source.config(repo, raw["info"]["sha"])
        except Exception as error:
            raw["config"], raw["config_error"] = None, watcher.error_reason(error)
        raw["config_file"] = "config.json" if "config.json" in files else "params.json"
        raw["extraction"] = selection.extract_config(raw["config"], raw["config_file"])
    view.update({k: raw[k] for k in ("config", "config_file", "extraction", "config_error") if k in raw})
    if any(f.endswith(".py") and "/" not in f and f.startswith(("modeling_", "configuration_")) for f in files):
        if ledger.charge(repo, "code_reads"):
            if "code" not in raw and "code_error" not in raw:
                try:
                    raw["code"] = source.code(repo, raw["info"]["sha"], files)
                except Exception as error:
                    raw["code_error"] = watcher.error_reason(error)
            view.update({k: raw[k] for k in ("code", "code_error") if k in raw})
    return view


def packaging_base(source, a, ledger, cache, wpolicy, policy):
    suffixes = "|".join(re.escape(x) for x in policy.get("packaging_suffixes", []))
    org, name = a["id"].split("/", 1)
    base = re.sub(rf"(?i)[-_](?:{suffixes})(?:[-_][\w.]+)?$", "", name) if suffixes else name
    if base == name or not a["fingerprint"]:
        return None
    o = inspect(source, f"{org}/{base}", ledger, cache, wpolicy)
    if not (o.get("extraction") or {}).get("values") or selection.scope_exclusion(o, wpolicy):
        return None
    return o["id"]


def mirror_of(source, a, ledger, cache, wpolicy):
    """An earlier same-name repo under another org with verified identical structural config."""
    if not a.get("identity"):
        return None
    name = a["id"].split("/", 1)[1]
    try:
        hits = source.listing(search=name, sort="downloads", limit=30, full=True)
    except Exception:
        return None
    mine = a.get("created_at") or "9999"
    others = sorted(
        (str(m.created_at or "9999"), m.id)
        for m in hits
        if m.id.split("/", 1)[1].casefold() == name.casefold()
        and m.id != a["id"]
        and str(m.created_at or "9999") < mine
    )
    for _, repo in others[:2]:
        o = inspect(source, repo, ledger, cache, wpolicy)
        if (o.get("extraction") or {}).get("identity") == a["identity"]:
            return repo
    return None


def assess_pool(repos, source, ctx, ledger, evidence_by_repo=None, substitutions=True):
    catalog, coverage, P, W, cache = ctx["catalog"], ctx["coverage"], ctx["policy"], ctx["wpolicy"], ctx["cache"]
    evidence_by_repo = evidence_by_repo or {}
    excluded, assessed, swaps = {}, {}, {}
    for repo in repos:
        cand = inspect(source, repo, ledger, cache, W)
        why = cand.get("budget_skipped") or cand.get("error") or selection.scope_exclusion(cand, W)
        relation = selection.derivative(cand, P) if not why else None
        if relation in ("quantized", "adapter", "merge", "drafter", "auxiliary"):
            why = f"derivative ({relation}) per Hub metadata; associated with its base or target model"
        if not why and relation == "finetune" and not any(t.startswith("arxiv:") for t in cand["info"].get("tags", [])):
            why = "derivative (finetune) with no linked paper: no evidence of an independent contribution"
        why = why or selection.already_catalogued(cand, catalog)
        if why:
            excluded[repo] = why
            continue
        assessed[repo] = selection.assess(cand, catalog, coverage, P, W, evidence_by_repo.get(repo))
    if substitutions:
        for a in list(assessed.values()):
            original = packaging_base(source, a, ledger, cache, W, P) or mirror_of(source, a, ledger, cache, W)
            if not original:
                continue
            swaps[a["id"]] = original
            excluded[a["id"]] = f"packaging variant or mirror of {original}; the original is assessed instead"
            assessed.pop(a["id"])
            o = cache[original]
            reason = selection.scope_exclusion(o, W) or selection.already_catalogued(o, catalog)
            if reason:
                excluded[a["id"]] += f" (original: {reason})"
            elif original not in assessed and o.get("extraction"):
                assessed[original] = selection.assess(o, catalog, coverage, P, W, evidence_by_repo.get(original))
                assessed[original]["note"] = f"assessed in place of {a['id']}"
    pool = list(assessed.values())
    for repo, why in selection.redundancy(pool, catalog).items():
        excluded[repo] = "redundant: " + why
    pool = [a for a in pool if a["id"] not in excluded]
    for a in pool:
        if a["priority"] == "Excluded":
            excluded[a["id"]] = a["priority_basis"]
    pool = [a for a in pool if a["priority"] != "Excluded"]
    q = selection.queues(pool, P["budgets"]["detailed_processing"])
    return {
        "assessed": assessed,
        "excluded": excluded,
        "substitutions": swaps,
        "lookalikes": selection.related_lookalikes(pool),
        "analysis": q["analysis"],
        "research": q["research"],
        "selected": q["analysis"]["selected"],
    }


# ---------------------------------------------------------------- discovery


def corrected_intake(source, W, P, state: Path, snap: dict, moment: datetime) -> tuple[list[str], dict]:
    """The watcher's own discovery listings and order, with two corrections before the same 80-candidate cap:
    obvious packaging variants (GGUF/FP8/NVFP4..., by Hub conversion tag or name suffix) go behind real releases,
    and revisits (pending/error first, then the watcher's own rotation) keep a bounded reserve."""
    discovered, errors = watcher.discover(source, dict(W, max_candidates=10**6))
    tags = {}
    for entry in snap["listings"].values():
        for m in entry.get("models", []):
            tags.setdefault(m["id"], m.get("tags") or [])
    suffixes = "|".join(re.escape(x) for x in P["intake"]["defer_suffixes"])
    packaging = re.compile(rf"(?i)[-_](?:{suffixes})(?:[-_][\w.]+)?$")
    deferred_tags = ("base_model:quantized:", "base_model:adapter:", "base_model:finetune:", "base_model:merge:")

    def is_packaging(repo):
        t = tags.get(repo) or []
        return bool(
            packaging.search(repo.split("/", 1)[1])
            or any(x.startswith(deferred_tags) or x in ("gguf", "mlx", "onnx") for x in t)
        )

    def round_robin(rows):
        """The watcher's own ordering (explicit, core pool, trending rank, id) and per-org round-robin."""
        pending_rows = sorted(
            rows, key=lambda c: (not c["explicit"], c["pool"] != "core", c["trending_rank"] or 10**9, c["id"])
        )
        ordered = []
        while pending_rows:
            used, rest = set(), []
            for c in pending_rows:
                org = c["id"].split("/")[0].casefold()
                (rest if org in used else ordered).append(c)
                used.add(org)
            pending_rows = rest
        return [c["id"] for c in ordered]

    # Packaging variants are removed before the round-robin, so they cannot use up their publisher's turn.
    # Tracked publishers (the watcher's core and followed lists) may take up to `tracked_per_org` slots each first:
    # a discovery signal only, never a priority signal.
    tracked = {o.casefold() for o in list(W["core_publishers"]) + list(W.get("followed_publishers") or [])}
    real = [c for c in discovered if not is_packaging(c["id"])]
    first, counts = [], Counter()
    for repo in round_robin([c for c in real if c["id"].split("/")[0].casefold() in tracked]):
        org = repo.split("/")[0].casefold()
        if counts[org] < P["intake"]["tracked_per_org"]:
            first.append(repo)
            counts[org] += 1
    primary = first + [r for r in round_robin(real) if r not in first]
    deferred = round_robin([c for c in discovered if is_packaging(c["id"])])
    order = primary + deferred
    entries = json.loads((state / "data/seen.json").read_text())["models"]
    pending = sorted(
        (r for r, e in entries.items() if e.get("status") in ("pending", "error")),
        key=lambda r: (entries[r].get("attempts", 0), r),
    )
    others = sorted(set(entries) - set(pending))
    if others:  # the watcher's own date-based rotation of older entries, reproduced
        reserve_n = max(1, W["max_candidates"] // 2)
        offset = (moment.date().toordinal() * reserve_n) % len(others)
        others = others[offset:] + others[:offset]
    reserve = (pending + others)[: P["intake"]["revisit_reserve"]]
    rest = [r for r in primary + deferred if r not in reserve]
    intake = (reserve + rest)[: W["max_candidates"]]
    return intake, {
        "discoverable": len(order),
        "revisits": reserve,
        "new": [r for r in rest if r in intake],
        "deferred_packaging": len(deferred),
        "dropped_new": [r for r in primary if r not in intake],
        "discovery_errors": errors,
    }


def expanded_feeds(source, fetcher, P, leads):
    feeds = {"publisher_recent": [], "daily_papers": [], "transformers_new": [], "leads": []}
    cost = Counter()
    notes = []
    f = P["feeds"]
    for namespaces in P["publishers"].values():
        for ns in namespaces:
            cost["publisher_recent"] += 1
            try:
                feeds["publisher_recent"] += [
                    m.id
                    for m in source.listing(author=ns, sort="created_at", limit=f["publisher_recent_limit"], full=True)
                ]
            except Exception as error:
                notes.append(f"{ns}: {type(error).__name__}")
    cost["daily_papers"] += 1
    papers = fetcher.get(f"https://huggingface.co/api/daily_papers?limit={f['daily_papers_limit']}")
    if papers:
        terms = re.compile("|".join(re.escape(t) for t in f["paper_title_terms"]), re.I)
        for item in json.loads(papers["body"]):
            paper = item.get("paper") or {}
            if not terms.search(paper.get("title") or "") or not paper.get("id"):
                continue
            cost["daily_papers"] += 1
            try:
                feeds["daily_papers"] += [
                    m.id
                    for m in source.listing(
                        filter=f"arxiv:{paper['id']}",
                        sort="downloads",
                        limit=f["daily_papers_models_per_paper"],
                        full=True,
                    )
                ]
            except Exception as error:
                notes.append(f"paper {paper['id']}: {type(error).__name__}")
    else:
        notes.append("daily papers feed unavailable")
    cost["transformers_new"] += 1
    releases = fetcher.get(
        f"https://api.github.com/repos/huggingface/transformers/releases?per_page={f['transformers_releases']}"
    )
    if releases:
        for rel in json.loads(releases["body"])[: f["transformers_releases"]]:
            body = (rel.get("body") or "").replace("\r\n", "\n")
            section = re.split(r"(?im)^#+\s*new model[^\n]*\n", body, maxsplit=1)
            section = re.split(r"(?m)^##\s", section[1], maxsplit=1)[0] if len(section) > 1 else ""
            for name in re.findall(r"(?m)^#{3,4}\s+([A-Z][\w.\- ]{1,40}?)\s*$", section)[
                : f["transformers_searches_per_release"]
            ]:
                cost["transformers_new"] += 1
                try:
                    feeds["transformers_new"] += [
                        m.id
                        for m in source.listing(search=name.strip().split(" ")[0], sort="downloads", limit=2, full=True)
                    ]
                except Exception as error:
                    notes.append(f"transformers {name}: {type(error).__name__}")
    else:
        notes.append("Transformers release feed unavailable")
    for title in (leads or [])[: f["leads_searches"]]:
        query = re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()
        cost["leads"] += 1
        try:
            feeds["leads"] += [
                m.id for m in source.listing(search=query.replace(" ", "-"), sort="downloads", limit=1, full=True)
            ]
        except Exception as error:
            notes.append(f"lead {query}: {type(error).__name__}")
    return {k: [r for r in dict.fromkeys(v) if watcher.valid_repo(r)] for k, v in feeds.items()}, dict(cost), notes


# ---------------------------------------------------------------- evidence stage


def gather_evidence(repo, source, fetcher, ctx):
    """Card, linked documents (with relationship and statement polarity), verifier claims, mechanisms the card
    states, comparable capability and canonical-source statements. Network-cached; charged per method by caller."""
    if repo in ctx["evidence"]:
        return ctx["evidence"][repo]
    cand = ctx["cache"].get(repo)
    if not cand or "info" not in cand:
        return None
    P, W = ctx["policy"], ctx["wpolicy"]
    readme = source.readme(repo, cand["info"]["sha"])
    links = evidence.card_links(cand["info"], readme or "", P["evidence"]["official_hosts"])
    fam = watcher.family(repo, W)
    reports = []
    for ref in links["papers"][: P["budgets"]["reports_per_model"]]:
        doc = ctx["documents"].get(f"arXiv:{ref['arxiv']}") or evidence.read_arxiv(
            fetcher, ref["arxiv"], ctx["terms"], ctx["terms"].keys()
        )
        ctx["documents"][doc["id"]] = doc
        rel = evidence.relationship(
            repo, fam, doc.get("title"), doc.get("_abstract"), designated=ref.get("designated", False)
        )
        reports.append({"id": doc["id"], "found_by": ref["found_by"], "relationship": rel})
    for kind, urls in (
        ("reference implementation", links["github"][:1]),
        ("official page", links["official"][:1]),
        ("PDF", links["pdfs"][:1]),
    ):
        for url in urls:
            doc = ctx["documents"].get(url) or evidence.read_page(fetcher, url, ctx["terms"], ctx["terms"].keys(), kind)
            ctx["documents"][url] = doc
            reports.append(
                {
                    "id": url,
                    "found_by": f"model card ({kind})",
                    "relationship": evidence.relationship(repo, fam, doc.get("title"), doc.get("_abstract")),
                }
            )
    for r in reports:
        doc = ctx["documents"][r["id"]]
        r["leads"] = sorted({m["concept"] for m in doc.get("concepts", [])})
        r["affirmative_concepts"] = sorted(
            {m["concept"] for m in doc.get("concepts", []) if m.get("polarity") == "affirmative"}
        )
    facts = (cand.get("extraction") or {}).get("facts") or {}
    verification = selection.light_verify(facts, readme, cand.get("code")) if facts else None
    rows = evidence.card_evaluations(readme or "", P["benchmark_terms"])
    out = {
        "readme_sha256": hashlib.sha256(readme.encode()).hexdigest() if readme else None,
        "readme_available": readme is not None,
        "links": links,
        "reports": reports,
        "evaluations": rows,
        "capability": evidence.comparable_capability(rows, repo),
        "card_mechanisms": evidence.card_mechanisms(readme or "", ctx["terms"], fam),
        "canonical": evidence.canonical_source(readme or ""),
        "verification": verification,
        "missing": []
        if reports
        else ["no technical report, official page or reference implementation linked from the Hub tags or model card"],
    }
    ctx["evidence"][repo] = out
    return out


def resolve_canonical(name, source, ctx, ledger):
    """Hub search for a canonical architecture named in a card; the most downloaded match from a known publisher."""
    if not ledger.charge(name, "canonical_lookups"):
        return None
    query = re.sub(r"(?i)^(nvidia|meta|google|mistral|alibaba|microsoft)\s+", "", name).strip().replace(" ", "-")
    try:
        hits = source.listing(search=query, sort="downloads", limit=8, full=True)
    except Exception:
        return None
    for m in hits:
        if selection.publisher_of(m.id, ctx["policy"]) and not re.search(
            r"(?i)gguf|fp8|nvfp4|fp4|awq|gptq|int4|mlx", m.id
        ):
            return m.id
    return None


def method(name, repos, source, fetcher, ctx, budget):
    """Stage 1 (config-level assessment), evidence for the shortlist (charged to this method), canonical sources,
    then the final queues."""
    P = ctx["policy"]
    ledger = Ledger(name, budget)
    stage1 = assess_pool(repos, source, ctx, ledger)
    shortlist = [o["id"] for o in stage1["analysis"]["ordering"][: P["budgets"]["evidence_shortlist"]]]
    shortlist += [o["id"] for o in stage1["research"]["ordering"][: P["budgets"]["evidence_shortlist"] // 2]]
    ev = {}
    for repo in dict.fromkeys(shortlist):
        if ledger.charge(repo, "card_reads"):
            e = gather_evidence(repo, source, fetcher, ctx)
            if e:
                ev[repo] = e
    extra = []
    for repo, e in ev.items():
        if e.get("canonical"):
            original = resolve_canonical(e["canonical"]["name"], source, ctx, ledger)
            e = dict(e, canonical=dict(e["canonical"], repo=original))
            ev[repo] = e
            if original and original not in repos:
                extra.append(original)
    final = assess_pool(list(dict.fromkeys(list(repos) + extra)), source, ctx, ledger, ev)
    final["canonical_additions"] = extra
    final["stage1_selected"] = stage1["selected"]
    final["ledger"] = ledger.summary()
    final["evidence_ids"] = sorted(ev)
    return final


# ---------------------------------------------------------------- experiment


def reader_configs(source, state: Path) -> dict:
    """Pinned configs for every Reader entry and pipeline record (verified identity and config-level parity)."""
    import yaml  # noqa: PLC0415

    out = {}
    records = {
        json.loads(p.read_text())["id"]: json.loads(p.read_text()) for p in (state / "data/models").glob("*.json")
    }
    for repo, rec in records.items():
        try:
            out[repo] = {
                "config": source.config(repo, rec["source_commit"]),
                "file": rec.get("config_file", "config.json"),
                "created_at": rec.get("hub_created_at"),
            }
        except Exception as error:
            out[repo] = {"error": watcher.error_reason(error)}
    for entry in yaml.safe_load((state / "reader/catalog/archwatch.yaml").read_text())["models"]:
        if entry["id"] in records:
            continue
        try:
            config = source.config(entry["id"], entry["revision"])
            info = source.metadata(entry["id"])
        except Exception as error:
            out[entry["id"]] = {"error": watcher.error_reason(error)}
            continue
        out[entry["id"]] = {
            "config": config,
            "file": "config.json" if "config.json" in info["files"] else "params.json",
            "created_at": info.get("created_at"),
        }
    return out


def detailed_analysis(repos, source, ctx) -> dict:
    """Existing pipeline.analyze on the shortlist, then the existing gates: verifier review queue, publication
    (render_values/render_cache and holds) and Reader admission (reader/admission.compile_record)."""
    from archwatch.publication import PublicationError, held, render_cache, render_values  # noqa: PLC0415

    sys.path.insert(0, str(ROOT / "reader"))  # Reader modules, imported after the path is set
    from admission import compile_record  # noqa: PLC0415
    from catalog import load_catalog  # noqa: PLC0415

    _, diagrams = load_catalog()
    out = {}
    for repo in repos:
        cand = ctx["cache"].get(repo) or {}
        if "info" not in cand:
            continue
        result = source.analysis(repo, cand["info"])
        row = {"seconds": result.get("seconds")}
        record = result.get("record")
        if not record:
            row.update(
                outcome="analysis failed",
                reason=result.get("error"),
                needs="extractor work"
                if "extractor" in str(result.get("error")) or "KeyError" in str(result.get("error"))
                else "investigate",
            )
            out[repo] = row
            continue
        review = [f"{r['field']}: {r['status']}" for r in record.get("review_queue", [])]
        counted = (record.get("params") or {}).get("counted_from_weights") or {}
        row.update(
            review_queue=review,
            unconsumed=record.get("config_coverage", {}).get("unconsumed", []),
            params={
                "headline_total": counted.get("headline_total"),
                "total": counted.get("total"),
                "mtp": counted.get("mtp_params"),
                "by_component": counted.get("by_component"),
                "active": (record.get("params") or {}).get("active"),
            },
        )
        try:
            values = render_values(record)
            render_cache(values)
            row["publication"] = "passes the publication gate"
        except PublicationError as error:
            row["publication"] = f"held: {error}"
        except Exception as error:
            row["publication"] = f"gate error: {type(error).__name__}: {str(error)[:160]}"
        hold = held(
            {k: v for k, v in record.get("published", {}).items()}
            | {k: v["value"] for k, v in record.get("facts", {}).items() if k in ("generation_type", "model_type")}
        )
        row["hold"] = hold
        try:
            compile_record(record, diagrams)
            row["reader"] = "admissible with the existing Reader adapter"
        except Exception as error:
            row["reader"] = f"Reader: {error}"
        pub = row["publication"]
        if pub.startswith("passes") and not review:
            row["outcome"] = "passes verification and publication gates"
        elif hold:
            row["outcome"] = "held by an existing publication hold"
        elif "cache" in pub.lower() or "layer type" in pub.lower():
            row["outcome"] = "verified facts, but no qualified cache/rendering rule (publication-rule work)"
        elif review or "pattern" in pub.lower() or "unavailable" in pub.lower():
            row["outcome"] = "needs extractor/verifier work (" + (", ".join(review[:3]) or pub[:80]) + ")"
        else:
            row["outcome"] = "held for review"
        row["needs_reader_adapter"] = not row["reader"].startswith("admissible")
        out[repo] = row
    return out


def retrospective(source, ctx, wpolicy, moment):
    state, P = ctx["state"], ctx["policy"]
    ledger = Ledger("retro", P["budgets"])
    out = {"history": [], "cases": [], "variants": [], "regressions": [], "legacy": None}
    for path in sorted((state / "data/models").glob("*.json")):
        rec = json.loads(path.read_text())
        when = rec.get("hub_created_at")
        if not when or watcher.derivative_relation(rec.get("hub_metadata") or {}):
            continue
        before = selection.catalog_union(state, wpolicy, configs=ctx["configs"], before=when)
        cov = selection.concept_coverage(before, P, when)
        cand = {
            "id": rec["id"],
            "info": {
                "sha": rec["source_commit"],
                "created_at": when,
                "files": rec.get("code_scan", {}).get("files", []),
                "tags": [],
            },
            "config_file": rec.get("config_file", "config.json"),
            "extraction": {
                "values": {k: v["value"] for k, v in rec["facts"].items()},
                "evidence": {k: v["evidence"] for k, v in rec["facts"].items()},
                "unconsumed_structural": [
                    k for k in rec.get("config_coverage", {}).get("unconsumed", []) if not selection.structural_noise(k)
                ],
                "identity": selection.config_identity((ctx["configs"].get(rec["id"]) or {}).get("config")),
            },
        }
        a = selection.assess(cand, before, cov, P, wpolicy, {"analysis": rec})
        out["history"].append(
            {
                "id": rec["id"],
                "created_at": when,
                "catalog_size_then": len([i for i in before.values() if selection._live(i)]),
                "priority": a["priority"],
                "basis": a["priority_basis"],
                "readiness": a["readiness"]["analysis"],
                "reasons": list(a["reasons"]),
            }
        )
    cases = (
        [c["id"] for c in P["retrospective"]["cases"]]
        + P["retrospective"]["regressions"]
        + [r for g in P["retrospective"]["variants"] for r in g]
    )
    for repo in dict.fromkeys(cases):
        cand = inspect(source, repo, ledger, ctx["cache"], wpolicy)
        row = {
            "id": repo,
            "kind": next(
                (c["kind"] for c in P["retrospective"]["cases"] if c["id"] == repo),
                "regression" if repo in P["retrospective"]["regressions"] else "variant",
            ),
        }
        row["excluded"] = cand.get("error") or selection.scope_exclusion(cand, wpolicy)
        row["derivative"] = selection.derivative(cand, P)
        row["catalogued"] = selection.already_catalogued(cand, ctx["catalog"])
        if cand.get("extraction"):
            a = selection.assess(cand, ctx["catalog"], ctx["coverage"], P, wpolicy)
            row.update(
                priority=a["priority"],
                basis=a["priority_basis"],
                reasons=a["reasons"],
                flags=a["flags"],
                fingerprint=a["fingerprint"],
                confidence=a["confidence"],
                readiness=a["readiness"],
            )
        out["cases"].append(row)
    for group in P["retrospective"]["variants"]:
        for x, y in zip(group, group[1:]):
            ex, ey = (ctx["cache"].get(r, {}).get("extraction") for r in (x, y))
            if not (ex and ey and ex.get("values") and ey.get("values")):
                out["variants"].append({"a": x, "b": y, "result": "not comparable (config unavailable)"})
                continue
            fx, fy = (
                selection.fingerprint(ex["values"], ex["evidence"], unconsumed=ex["unconsumed_structural"]),
                selection.fingerprint(ey["values"], ey["evidence"], unconsumed=ey["unconsumed_structural"]),
            )
            out["variants"].append(
                {
                    "a": x,
                    "b": y,
                    "verified_identical": bool(ex.get("identity")) and ex.get("identity") == ey.get("identity"),
                    "similar_structure": selection.structural_key(fx) == selection.structural_key(fy),
                    "only_a": sorted(set(fx["tokens"]) - set(fy["tokens"])),
                    "only_b": sorted(set(fy["tokens"]) - set(fx["tokens"])),
                    "dims": {k: [fx["dims"][k], fy["dims"][k]] for k in fx["dims"] if fx["dims"][k] != fy["dims"][k]},
                    "depth": [fx["depth"], fy["depth"]],
                }
            )
    for repo in P["retrospective"]["regressions"]:
        ext = ctx["cache"].get(repo, {}).get("extraction") or {}
        fp = selection.fingerprint(ext["values"], ext["evidence"]) if ext.get("values") else None
        out["regressions"].append(
            {
                "id": repo,
                "tokens": sorted(fp["tokens"]) if fp else None,
                "schedule": fp["schedule"] if fp else None,
                "depth": fp["depth"] if fp else None,
                "config_file": ctx["cache"].get(repo, {}).get("config_file"),
            }
        )
    ids = [r for r in dict.fromkeys(cases) if "info" in ctx["cache"].get(r, {})]
    infos = {r: ctx["cache"][r]["info"] for r in ids}

    class RetroSource:
        def listing(self, **kw):
            return [SimpleNamespace(id=r) for r in ids if not kw.get("author") or r.split("/")[0] == kw["author"]]

        def metadata(self, repo):
            return copy.deepcopy(infos[repo])

        def config(self, repo, commit):
            return source.config(repo, commit)

        def code(self, repo, commit, files):
            return source.code(repo, commit, files)

    legacy = run_watcher(RetroSource(), state, ctx["out_dir"] / "retro-work", wpolicy, moment)
    out["legacy"] = {k: legacy[k] for k in ("outcomes", "reasons", "selected", "admitted")}
    return out


def experiment(source, snap, run_dir: Path, out_dir: Path, *, offline: bool) -> dict:
    W = watcher.load_policy(ROOT / "config/watcher.yaml")
    P = selection.load_policy(ROOT / "config/selection.yaml")
    moment = datetime.fromisoformat(snap["captured_at"])
    state = run_dir / "snapshot/state"
    fetcher = evidence.Fetcher(run_dir / "snapshot/evidence-cache", P["evidence"], offline=offline)
    ctx = {
        "policy": P,
        "wpolicy": W,
        "state": state,
        "run_dir": run_dir,
        "out_dir": out_dir,
        "cache": {},
        "documents": {},
        "evidence": {},
    }
    ctx["terms"] = evidence.concept_terms(concepts.registry())
    ctx["configs"] = reader_configs(source, state)
    ctx["catalog"] = selection.catalog_union(state, W, configs=ctx["configs"])
    ctx["coverage"] = selection.concept_coverage(ctx["catalog"], P, snap["captured_at"])

    a = run_watcher(source, state, out_dir / "a-work", W, moment)
    intake = [c["id"] for c in a["intake"]]
    budget = P["budgets"]
    # A inspects configs only for candidates that pass its metadata gates (its admitted pool).
    a_config_reads = len(a["admitted"])
    methods = {}
    methods["R"] = method("R", a["admitted"], source, fetcher, ctx, budget)
    methods["E_eq"] = method("E_eq", intake, source, fetcher, ctx, dict(budget, config_inspections=a_config_reads))
    methods["E"] = method("E", intake, source, fetcher, ctx, budget)
    d_intake, d_info = corrected_intake(source, W, P, state, snap, moment)
    methods["D"] = method("D", d_intake, source, fetcher, ctx, budget)
    leads = snap.get("leads")
    feeds, feed_cost, feed_notes = expanded_feeds(source, fetcher, P, leads)
    # Same budget as D; revisits keep their reserve, then every other candidate competes by recency (Hub
    # creation date from the listings), so no feed is starved merely by being listed later.
    created = {}
    for entry in snap["listings"].values():
        for m in entry.get("models", []):
            created.setdefault(m["id"], m.get("created_at") or "")

    def by_recency(ids):
        revisits = [r for r in d_info["revisits"] if r in ids]
        rest = sorted(
            (r for r in dict.fromkeys(ids) if r not in revisits), key=lambda r: (created.get(r) or "", r), reverse=True
        )
        return revisits + rest

    c1_ids = by_recency(d_intake + feeds["publisher_recent"] + feeds["daily_papers"] + feeds["transformers_new"])
    methods["C1"] = method("C1", c1_ids, source, fetcher, ctx, budget)
    methods["C2"] = (
        method("C2", by_recency(c1_ids + feeds["leads"]), source, fetcher, ctx, budget) if feeds["leads"] else None
    )

    # Feed value: what each extra feed contributed to C1/C2 that D's intake did not already contain.
    feed_value = {}
    for feed, ids in feeds.items():
        arm = methods["C2"] if feed == "leads" else methods["C1"]
        new = [r for r in ids if r not in d_intake]
        if not arm:
            continue
        sel = set(arm["analysis"]["selected"]) | set(arm["research"]["selected"])
        feed_value[feed] = {
            "requests": feed_cost.get(feed, 0),
            "new_candidates": len(new),
            "eligible": sum(1 for r in new if r in arm["assessed"]),
            "qualified": sum(
                1
                for r in new
                if r in arm["assessed"] and arm["assessed"][r]["priority"] in selection.PRIORITY_ORDER[:5]
            ),
            "selected": sorted(r for r in new if r in sel),
        }

    # Detailed analysis on a bounded shortlist of the V2 methods' picks (analysis first, then research queue).
    # Bounded shortlist: processing picks first, with places reserved for the research queue's leaders, so the
    # significant-but-unread models also get the existing analysis (which shows what blocks them).
    cap, reserve_research = P["budgets"]["analysis_shortlist"], P["budgets"]["analysis_research_reserve"]
    picks, research = [], []
    for m in ("E", "D", "C1", "C2"):
        if methods.get(m):
            picks += methods[m]["analysis"]["selected"]
    for m in ("E", "D", "C1", "C2"):
        if methods.get(m):
            research += methods[m]["research"]["selected"][:2]
    research = list(dict.fromkeys(research))[:reserve_research]
    picks = [r for r in dict.fromkeys(picks + a["selected"]) if r not in research][: cap - len(research)]
    shortlist = picks + research
    analysis = detailed_analysis(shortlist, source, ctx)
    for repo in a["selected"]:  # A's picks get the same evidence for comparable fact sheets (not charged to A)
        if "info" in ctx["cache"].get(repo, {}):
            gather_evidence(repo, source, fetcher, ctx)
    retro = retrospective(source, ctx, W, moment)
    documents = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in ctx["documents"].items()}
    origins = {}
    for entry in snap["listings"].values():
        kw = entry["kwargs"]
        label = (
            "search:" + str(kw.get("search") or kw.get("filter"))
            if (kw.get("search") or kw.get("filter"))
            else ("publisher:" + kw["author"] if kw.get("author") else f"{kw.get('sort')}:{kw.get('pipeline_tag')}")
        )
        for m in entry.get("models", []):
            origins.setdefault(m["id"], set()).add(label)
    all_assess = {}
    for m in methods.values():
        if m:
            all_assess.update(m["assessed"])
    return {
        "schema": selection.SCHEMA,
        "policy_version": P["policy_version"],
        "policy_hash": stable_hash(P),
        "watcher_policy_hash": stable_hash(W),
        "snapshot_hash": snap.get("snapshot_hash"),
        "captured_at": snap["captured_at"],
        "A": {
            **{k: a[k] for k in ("selected", "admitted", "outcomes", "reasons", "discovery_errors", "workload")},
            "intake": intake,
        },
        "methods": {
            k: ({kk: vv for kk, vv in v.items() if kk != "assessed"} if v else None) for k, v in methods.items()
        },
        "intake_D": d_info,
        "feeds": feeds,
        "feed_value": feed_value,
        "feed_notes": feed_notes,
        "origins": {r: sorted(v) for r, v in sorted(origins.items())},
        "assessments": all_assess,
        "evidence": ctx["evidence"],
        "documents": documents,
        "analysis": analysis,
        "retrospective": retro,
        "catalog": {
            r: {
                "status": i["status"],
                "family": i["family"],
                "revision": i["revision"],
                "created_at": i.get("created_at"),
                "concepts": i["concepts"],
                "identity": i.get("identity"),
            }
            for r, i in ctx["catalog"].items()
        },
        "concept_coverage": ctx["coverage"],
        "inspected": {
            r: {k: v for k, v in c.items() if k not in ("config", "code")}
            | (
                {"extraction": {k: v for k, v in c["extraction"].items() if k != "facts"}}
                if c.get("extraction")
                else {}
            )
            for r, c in sorted(ctx["cache"].items())
        },
        "leads_used": bool(feeds["leads"]),
        "evidence_log": fetcher.log,
        "source_log": source.log,
        "replay_misses": sorted(set(getattr(source, "misses", []))),
    }


def snapshot_state(run_dir: Path):
    state = run_dir / "snapshot/state"
    (state / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "data/seen.json", state / "data/seen.json")
    shutil.copytree(ROOT / "data/models", state / "data/models", dirs_exist_ok=True)
    (state / "reader/catalog").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "reader/catalog/archwatch.yaml", state / "reader/catalog/archwatch.yaml")


def comparable(decisions: dict) -> str:
    body = {
        k: v for k, v in decisions.items() if k not in ("source_log", "evidence_log", "decision_hash", "replay_misses")
    }
    if isinstance(body.get("A_main"), dict):
        body["A_main"] = {k: v for k, v in body["A_main"].items() if k not in ("live_requests",)}
    return stable_hash(json.loads(json.dumps(body, sort_keys=True, default=str)))


def capture(run_id: str):
    run_dir = OUT / run_id
    if (run_dir / "snapshot/snapshot.json").exists():
        raise SystemExit(f"{run_dir} already has a snapshot; choose a new --run")
    snapshot_state(run_dir)
    P = selection.load_policy(ROOT / "config/selection.yaml")
    leads_path = ROOT / P["feeds"]["leads_file"]
    snap = {
        "captured_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "baseline_head": baseline_head(),
        "freeze": frozen_manifest(),
        "listings": {},
        "metadata": {},
        "configs": {},
        "code": {},
        "readmes": {},
        "analysis": {},
        "failures": [],
        "leads": json.loads(leads_path.read_text())["titles"] if leads_path.exists() else None,
    }
    source = RecordingSource(watcher.load_policy(ROOT / "config/watcher.yaml"), snap)
    start = time.monotonic()
    decisions = experiment(source, snap, run_dir, run_dir, offline=False)
    snap["capture_seconds"] = round(time.monotonic() - start, 1)
    snap["source_log"], snap["evidence_log"] = source.log, decisions["evidence_log"]
    snap["snapshot_hash"] = stable_hash(
        {k: snap[k] for k in ("listings", "metadata", "configs", "code", "readmes", "leads", "analysis")}
    )
    decisions["snapshot_hash"] = snap["snapshot_hash"]
    path = run_dir / "snapshot/snapshot.json"
    path.write_text(json.dumps(snap, sort_keys=True, default=str))
    decisions["A_main"] = run_main(run_dir, run_dir, path, live=True)
    analyse_production_picks(decisions, source)
    # Production picks' metadata and analyses are now part of the snapshot: re-hash and rewrite it.
    snap["source_log"] = source.log
    snap["snapshot_hash"] = stable_hash(
        {k: snap[k] for k in ("listings", "metadata", "configs", "code", "readmes", "leads", "analysis")}
    )
    decisions["snapshot_hash"] = snap["snapshot_hash"]
    path.write_text(json.dumps(snap, sort_keys=True, default=str))
    (run_dir / "capture-decisions.json").write_text(json.dumps(decisions, indent=1, sort_keys=True, default=str))
    print(
        json.dumps(summary(decisions) | {"seconds": snap["capture_seconds"], "hub": source.log}, indent=1, default=str)
    )


def summary(d):
    out = {"A": d["A"]["selected"], "A_main": (d.get("A_main") or {}).get("selected")}
    for k, v in d["methods"].items():
        if v:
            out[k] = {"analysis": v["analysis"]["selected"], "research": v["research"]["selected"]}
    return out


def replay(run_id: str, label: str, variant: str | None):
    run_dir = OUT / run_id
    out_dir = run_dir / "variants" / variant if variant else run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "snapshot/snapshot.json"
    snap = json.loads(path.read_text())
    a_main = run_main(run_dir, out_dir, path, live=False)  # before the network is disabled in this process
    disable_network()
    source = FrozenSource(snap)
    decisions = experiment(source, snap, run_dir, out_dir, offline=True)
    decisions["A_main"] = a_main
    analyse_production_picks(decisions, source)
    decisions["replay_misses"] = sorted(set(source.misses))
    decisions["decision_hash"] = comparable(decisions)
    (out_dir / f"decisions-{label}.json").write_text(json.dumps(decisions, indent=1, sort_keys=True, default=str))
    print(
        json.dumps(
            {
                "written": str(out_dir / f"decisions-{label}.json"),
                "decision_hash": decisions["decision_hash"],
                "misses": len(decisions["replay_misses"]),
                **summary(decisions),
            },
            indent=1,
            default=str,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["capture", "replay", "report"])
    parser.add_argument("--run", required=True, help="run id; outputs go to build/selection/<run>/")
    parser.add_argument("--label", default="1", help="replay label (decisions-<label>.json)")
    parser.add_argument("--variant", help="write replay/report under variants/<name>/ (original outputs untouched)")
    args = parser.parse_args()
    for value in (args.run, args.variant or "x"):
        if not re.fullmatch(r"[A-Za-z0-9._-]+", value):
            raise SystemExit("ids: letters, digits, '.', '_' and '-' only")
    if args.command == "capture":
        capture(args.run)
    elif args.command == "replay":
        replay(args.run, args.label, args.variant)
    else:
        sys.path.insert(0, str(ROOT / "tools"))
        from selection_report import build_report  # noqa: PLC0415

        build_report(OUT / args.run, args.variant)


if __name__ == "__main__":
    main()
