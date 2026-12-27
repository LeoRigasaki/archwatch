"""Run production main's unmodified watcher against a captured selection snapshot (read-only experiment).

Invoked by tools/selection_experiment.py in a subprocess whose PYTHONPATH points at a `git archive` extract of
origin/main (not a checkout), so `archwatch` here is main's code. main's watcher has no observe hook, so it runs
with process=True on a throwaway copy of the state and a source whose analyze() records the call and raises:
the order of analyze calls is exactly main's selection, and nothing is analysed or written outside the copy.

  record: answer from the feature-branch snapshot first; fetch anything else live (main's own HubSource) and
          record it to --extra. replay: snapshot + extra only; anything else is a recorded miss.
"""

import argparse
import copy
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from archwatch import watcher


def stable(kwargs):
    import hashlib

    return hashlib.sha256(json.dumps(kwargs, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


class Analyzed(Exception):
    pass


class Source:
    def __init__(self, snap, extra, live, policy):
        self.snap, self.extra, self.live = snap, extra, live
        self.inner = watcher.HubSource(policy) if live else None
        self.calls = {"metadata": [], "config": [], "analyze": [], "listing": 0, "misses": [], "live": 0}

    def _get(self, kind, key, fetch):
        for store in (self.snap.get(kind, {}), self.extra.setdefault(kind, {})):
            if key in store:
                entry = store[key]
                if isinstance(entry, dict) and "__error__" in entry or (kind == "metadata" and "error" in entry):
                    err = entry.get("__error__") or entry.get("error")
                    e = type(err["type"], (Exception,), {})(err.get("detail", ""))
                    e.code = err.get("status")
                    raise e
                return copy.deepcopy(entry)
        if not self.live:
            self.calls["misses"].append(f"{kind}:{key}")
            raise KeyError(f"{kind} not captured: {key}")
        self.calls["live"] += 1
        try:
            value = fetch()
        except Exception as error:
            status = watcher.error_status(error)
            self.extra[kind][key] = {
                "__error__": {
                    "type": type(error).__name__,
                    "status": status,
                    "detail": "" if status else str(error)[:160],
                }
            }
            raise
        self.extra[kind][key] = value
        return copy.deepcopy(value)

    def listing(self, **kwargs):
        # Config reads before the first listing are main's record-dedupe phase, not admission.
        self.calls.setdefault("record_phase", len(self.calls["config"]))
        self.calls["listing"] += 1
        key = stable(kwargs)
        entry = self.snap["listings"].get(key) or self.extra.setdefault("listings", {}).get(key)
        if entry is None:
            if not self.live:
                self.calls["misses"].append(f"listing:{kwargs}")
                raise KeyError(f"listing not captured: {kwargs}")
            self.calls["live"] += 1
            rows = [{"id": m.id} for m in self.inner.listing(**kwargs)]
            entry = self.extra["listings"][key] = {"kwargs": kwargs, "models": rows}
        if "error" in entry:
            raise RuntimeError(entry["error"].get("type", "listing error"))
        return [SimpleNamespace(id=r["id"]) for r in entry["models"]]

    def metadata(self, repo):
        self.calls["metadata"].append(repo)
        entry = self.snap["metadata"].get(repo)
        if entry is not None:
            if "error" in entry:
                err = entry["error"]
                e = type(err["type"], (Exception,), {})(err.get("detail", ""))
                e.code = err.get("status")
                raise e
            return copy.deepcopy(entry["info"])
        return self._get("metadata_extra", repo, lambda: self.inner.metadata(repo))

    def config(self, repo, commit):
        self.calls["config"].append(repo)
        entry = self.snap["configs"].get(f"{repo}@{commit}")
        if entry is not None:
            if "error" in entry:
                err = entry["error"]
                e = type(err["type"], (Exception,), {})(err.get("detail", ""))
                e.code = err.get("status")
                raise e
            return copy.deepcopy(entry["config"])
        return self._get("configs_extra", f"{repo}@{commit}", lambda: self.inner.config(repo, commit))

    def code(self, repo, commit, files):
        entry = self.snap["code"].get(f"{repo}@{commit}")
        if entry is not None:
            if "__error__" in entry:
                err = entry["__error__"]
                e = type(err["type"], (Exception,), {})("")
                e.code = err.get("status")
                raise e
            return copy.deepcopy(entry)
        return self._get("code_extra", f"{repo}@{commit}", lambda: self.inner.code(repo, commit, files))

    def analyze(self, repo, info):
        self.calls["analyze"].append(repo)
        raise Analyzed("selection recorded; the experiment never analyses")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--extra", type=Path, required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()
    snap = json.loads(args.snapshot.read_text())
    extra = json.loads(args.extra.read_text()) if args.extra.exists() else {}
    policy = watcher.load_policy(args.policy)
    source = Source(snap, extra, args.live, policy)
    moment = datetime.fromisoformat(snap["captured_at"])

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return moment if tz else moment.replace(tzinfo=None)

    watcher.datetime = Frozen
    if args.work.exists():
        shutil.rmtree(args.work)
    shutil.copytree(args.state, args.work)
    report = watcher.run(args.work, policy, source=source, process=True)
    after = json.loads((args.work / "data/seen.json").read_text())["models"]
    shutil.rmtree(args.work)
    if args.live:
        args.extra.write_text(json.dumps(extra, sort_keys=True))
    intake = list(dict.fromkeys(source.calls["metadata"]))
    out = {
        "selected": source.calls["analyze"],
        "intake": intake,
        "admitted": [r for r in intake if r in set(source.calls["config"][source.calls.get("record_phase", 0) :])],
        "outcomes_before_processing": {r: after.get(r, {}).get("status") for r in intake},
        "reasons": {r: after.get(r, {}).get("reason") for r in intake},
        "discovery_errors": report["discovery_errors"],
        "followed_publishers": policy.get("followed_publishers"),
        "misses": source.calls["misses"],
        "live_requests": source.calls["live"],
        "metadata_calls": len(source.calls["metadata"]),
        "config_calls": len(source.calls["config"]),
        "listing_calls": source.calls["listing"],
    }
    args.out.write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps({k: out[k] for k in ("selected", "live_requests")}, default=str))


if __name__ == "__main__":
    sys.exit(main())
