"""`verify` and `fresh-env` for tools/reader_candidate.py: build and verify the MLA/MoE candidate from pinned evidence.

verify (orchestrates the existing Reader code; no separate build system):
   1. prerequisites (Python, packages, Chrome) and the import paths actually used;
   2. pinned fixtures: every stored file matches its MANIFEST.json; every checksum-pinned source is present (or the
      checks needing it are reported as not run);
   3. the five YAML specifications from the admitted records (specgen.py), built --repeat times and compared;
   4. the combined candidate and one preview per model (build.py), built --repeat times and compared;
   5. schema, semantic and evidence validation (catalog.py → graph.py, semantics.py, graph_evidence.py);
   6. the independent tensor oracle (checks/mla_moe_oracle.py) on the raw header inventories;
   7. the mutation matrix (checks/mutations.py);
   8. the Reader test suites (pytest);
   9. browser checks (checks/mla_moe_browser.py, checks/candidate_browser.py, checks/responsive_browser.py);
  10. fact sheets, JSON and Markdown (factsheets.py);
  11. the approved standalone Reader rebuilt and compared byte for byte; the frozen selection manifest;
  12. results/verify.json and checksums.sha256.
With --offline every outbound connection from Python is refused (an import-time socket guard also loaded into
every child process); the browser checks already fail on any http(s) request.

fresh-env: copies the tracked and non-ignored source files (never build/, cache/, .venv or user files) into two
directories under the output, fetches the checksum-pinned sources there (the one documented online step, unless
--no-fetch), then runs `verify --offline` in each with different PYTHONHASHSEED, TZ, LC_ALL and input order, and
compares the YAML, HTML, validation and oracle results with each other.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
READER = ROOT / "reader"
APPROVED_SHA = "ff0ca36ea5fd710ede0c8eafe1644eb99ceed8d1bb7c553a1a0348bdbc82d826"
FROZEN = ROOT / "build" / "selection" / "daily" / "selection-v2.1-c1094ef357"
RECORDS = {
    "zai-org/GLM-4.7-Flash": "checks/fixtures/zai-org__GLM-4.7-Flash.json",
    "moonshotai/Kimi-K2-Base": "checks/fixtures/phase44/moonshotai__Kimi-K2-Base.json",
    "deepseek-ai/DeepSeek-V3-Base": "checks/fixtures/phase44/deepseek-ai__DeepSeek-V3-Base.json",
    "deepseek-ai/DeepSeek-V2-Lite": "checks/fixtures/phase44/deepseek-ai__DeepSeek-V2-Lite.json",
    "mistralai/Mistral-Small-4-119B-2603": "checks/fixtures/phase44/mistralai__Mistral-Small-4-119B-2603.json",
}
POPULAR_RECORDS = {
    **{m: f"checks/fixtures/popular/{m.replace('/', '__')}.json" for m in (
        "deepseek-ai/DeepSeek-R1", "deepseek-ai/DeepSeek-V3", "moonshotai/Kimi-K2-Instruct",
        "meta-llama/Meta-Llama-3-8B-Instruct", "Qwen/Qwen3-30B-A3B", "Qwen/Qwen3-235B-A22B",
        "Qwen/Qwen3-Coder-30B-A3B-Instruct", "microsoft/phi-4", "mistralai/Mistral-Small-3.1-24B-Instruct-2503")},
}  # fmt: skip
# Suites: the reviewed MLA/MoE candidate, and the popular-models checkpoint built on it.
# Held or blocked checkpoints (Qwen/Qwen3-0.6B: conflicting output tying; meta-llama/Llama-3.2-3B-Instruct: gated,
# no record) are not in any suite until their evidence is resolved.
SUITES = {
    "mla-moe": {"records": RECORDS, "start": "moonshotai/Kimi-K2-Base"},
    "popular": {
        "records": {**RECORDS, **POPULAR_RECORDS},
        "start": "meta-llama/Meta-Llama-3-8B-Instruct",
    },
}
GUARD = '''"""Offline guard (written by tools/reader_verify.py): refuse every non-local connection."""
import socket

_connect = socket.socket.connect


def _guarded(self, address):
    host = address[0] if isinstance(address, tuple) else address
    if host not in ("127.0.0.1", "::1", "localhost") and not str(host).startswith("/"):
        raise OSError(f"network blocked by the offline verification guard: {address!r}")
    return _connect(self, address)


socket.socket.connect = _guarded
_resolve = socket.getaddrinfo


def _no_lookup(host, *args, **kwargs):
    if host not in (None, "127.0.0.1", "::1", "localhost"):
        raise OSError(f"name lookup blocked by the offline verification guard: {host!r}")
    return _resolve(host, *args, **kwargs)


socket.getaddrinfo = _no_lookup
'''


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(cmd, *, env=None, cwd=ROOT, log=None, timeout=3600):
    t = time.monotonic()
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    if log:
        log.write_text(proc.stdout + ("\n--- stderr ---\n" + proc.stderr if proc.stderr else ""))
    return proc.returncode, round(time.monotonic() - t, 1), proc.stdout


def child_env(guard_dir: Path | None):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONSTARTUP")}
    paths = [str(ROOT / "src")] + ([str(guard_dir)] if guard_dir else [])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env.setdefault("PYTHONHASHSEED", "0")
    return env


class BuildFailure(RuntimeError):
    pass


def build_html(cmd, target: Path, *, env, log: Path | None = None, cwd=ROOT) -> str:
    """Run one build and return the sha256 of its output, never of a file left by an earlier run.

    The target is removed first; a nonzero exit, or a missing output after a zero exit, raises BuildFailure."""
    target.unlink(missing_ok=True)
    code, _, text = run(cmd, env=env, cwd=cwd, log=log)
    if code != 0:
        raise BuildFailure(f"build exited {code} for {target.name}" + (f" (log: {log.name})" if log else ""))
    if not target.exists():
        raise BuildFailure(f"build exited 0 but wrote no {target.name}")
    return sha(target)


def compare_baseline(steps: dict, baseline: dict) -> dict:
    """Checksums and outcomes that must equal a reference verify.json (the independent baseline)."""
    b = baseline.get("steps", baseline)
    keys = {
        "yaml": lambda r: (r.get("yaml") or {}).get("sha256"),
        "candidate": lambda r: (r.get("candidate") or {}).get("sha256"),
        "previews": lambda r: r.get("previews"),
        "factsheets": lambda r: r.get("factsheet_sha256"),
        "oracle": lambda r: r.get("oracle"),
        "approved": lambda r: (r.get("approved") or {}).get("sha256"),
        "models": lambda r: (
            (r.get("validation") or {}).get("unique"),
            sorted((r.get("validation") or {}).get("graph_models") or []),
        ),
    }
    out = {}
    for k, f in keys.items():
        want = f(b)
        out[k] = "not in baseline" if want is None else ("match" if f(steps) == want else "MISMATCH")
    return out


def install_guard(out: Path) -> Path:
    d = out / "results" / "offline-guard"
    d.mkdir(parents=True, exist_ok=True)
    (d / "sitecustomize.py").write_text(GUARD)
    exec(compile(GUARD, "offline-guard", "exec"), {})  # this process too
    return d


def verify(args) -> int:
    out: Path = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "results").mkdir(exist_ok=True)
    results = {"started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "offline": args.offline, "steps": {}}
    steps = results["steps"]
    guard = install_guard(out) if args.offline else None
    env = child_env(guard)
    sys.path[:0] = [str(READER), str(READER / "checks"), str(ROOT / "src"), str(ROOT / "tools")]

    # 1. Prerequisites and import paths
    mods = {}
    for name in (
        "yaml",
        "playwright",
        "pytest",
        "archwatch",
        "catalog",
        "graph",
        "semantics",
        "graph_evidence",
        "specgen",
        "build",
    ):
        try:
            m = importlib.import_module(name)
            mods[name] = getattr(m, "__file__", None)
        except ImportError as e:
            mods[name] = f"missing: {e}"
    local = {
        k: v
        for k, v in mods.items()
        if k in ("archwatch", "catalog", "graph", "semantics", "graph_evidence", "specgen", "build")
    }
    outside = {k: v for k, v in local.items() if not (v and Path(v).resolve().is_relative_to(ROOT))}
    third = {k: v for k, v in mods.items() if k in ("yaml", "playwright", "pytest")}
    steps["prerequisites"] = {"python": platform.python_version(), "platform": platform.platform(), "modules": mods,
                              "imports_inside_checkout": not outside, "outside": outside, "interpreter": sys.executable,
                              "environment": sys.prefix,
                              "third_party_in_environment": all(v and Path(v).resolve().is_relative_to(Path(sys.prefix).resolve()) for v in third.values())}  # fmt: skip
    if outside or sys.version_info < (3, 12):
        steps["prerequisites"]["status"] = "fail"
        return finish(out, results, 1)

    # 2. Pinned fixtures
    import reader_candidate as rc

    suite = SUITES[getattr(args, "suite", "mla-moe")]
    records = suite["records"]
    results["suite"] = getattr(args, "suite", "mla-moe")

    missing_sources = []
    for mid, rev in ((m, rc.PINNED[m]) for m in records):
        for name in rc.FILES[mid]:
            try:
                rc.read_file(mid, rev, name)
            except FileNotFoundError:
                missing_sources.append(f"{mid}: {name}")
    manifest = rc.check_manifests()
    omitted = results["omitted"] = []
    partial = getattr(args, "partial", False)
    if missing_sources:
        omitted.append(f"checks needing unfetched pinned sources: {missing_sources}")
    steps["fixtures"] = {"manifest_problems": manifest, "sources_not_fetched": missing_sources,
                         "status": "fail" if manifest or (missing_sources and not partial) else "partial" if missing_sources else "pass"}  # fmt: skip
    if steps["fixtures"]["status"] == "fail":
        steps["fixtures"]["reason"] = (
            "fixture manifest mismatch"
            if manifest
            else "required evidence missing (run fetch-sources, or pass --partial)"
        )
        return finish(out, results, 1)

    # 3. YAML specifications, repeated
    from specgen import dump, generate

    order = list(records)[::-1] if getattr(args, "reverse_order", False) else list(records)
    cat = out / "catalog"
    cat.mkdir(exist_ok=True)
    digests = []
    for _ in range(max(1, args.repeat)):
        texts = {mid: dump(generate(json.loads((READER / records[mid]).read_text()))) for mid in order}
        digests.append({mid: hashlib.sha256(t.encode()).hexdigest() for mid, t in sorted(texts.items())})
    for mid, t in texts.items():
        (cat / (mid.replace("/", "__") + ".yaml")).write_text(t)
    steps["yaml"] = {"sha256": digests[0], "repeatable": all(d == digests[0] for d in digests), "builds": len(digests)}

    # 4-5. Candidate, previews (build.py: compiles every specification through schema, semantic and evidence checks)
    specs = [str(cat / (mid.replace("/", "__") + ".yaml")) for mid in order]
    add = [x for s in specs for x in ("--add", s)]
    builds, previews = [], {}
    (out / "preview").mkdir(exist_ok=True)
    try:
        for i in range(max(1, args.repeat)):
            builds.append(build_html([sys.executable, str(READER / "build.py"), *add, "--model", suite["start"],
                                      "--output", str(out / "candidate.html")], out / "candidate.html", env=env,
                                     log=out / "results" / f"build-candidate-{i}.log"))  # fmt: skip
        for mid in records:
            target = out / "preview" / (mid.split("/")[1] + ".html")
            previews[mid] = build_html([sys.executable, str(READER / "build.py"), *add, "--model", mid, "--output", str(target)],
                                       target, env=env, log=out / "results" / f"build-preview-{mid.split('/')[1]}.log")  # fmt: skip
    except BuildFailure as e:
        steps["candidate"] = {"status": "fail", "reason": str(e)}
        return finish(out, results, 1)
    steps["candidate"] = {"sha256": builds[0], "repeatable": len(set(builds)) == 1, "builds": len(builds)}
    steps["previews"] = previews
    from catalog import load_catalog

    expected_ids = {m["id"] for m in load_catalog()[0]["models"]} | set(records)
    data, diagrams = load_catalog(extra=specs)
    ids = [m["id"] for m in data["models"]]
    graph_ids = [d["id"] for d in diagrams["models"] if "graph" in d]
    steps["validation"] = {"models": len(ids), "unique": len(set(ids)), "graph_models": graph_ids,
                           "schema": "pass", "semantic": "pass", "evidence": "pass",
                           "status": "pass" if len(set(ids)) == len(ids) and set(ids) == expected_ids and sorted(graph_ids) == sorted(records) else "fail"}  # fmt: skip

    # 6. Independent tensor oracle
    import gqa_oracle
    from mla_moe_oracle import LAYOUTS, compare

    oracle = {}
    for mid, rev in ((m, rc.PINNED[m]) for m in records):
        try:
            cfg = rc.config(mid, rev)
        except FileNotFoundError as e:
            oracle[mid] = {"status": "not run", "reason": str(e)}
            omitted.append(f"tensor oracle for {mid}")
            continue
        if mid in gqa_oracle.LAYOUTS:
            oracle[mid] = gqa_oracle.compare(cfg, rc.headers(mid, rev), gqa_oracle.LAYOUTS[mid])
        else:
            layout, artifacts = LAYOUTS[mid]
            oracle[mid] = compare(cfg, rc.headers(mid, rev), layout, artifacts)
    (out / "results" / "oracle.json").write_text(json.dumps(oracle, indent=1, sort_keys=True) + "\n")
    steps["oracle"] = {mid: o.get("matches", o.get("status")) for mid, o in oracle.items()}

    # 7. Mutation matrix
    import mutations

    rows = mutations.run_all()
    (out / "results" / "mutations.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
    steps["mutations"] = {"total": len(rows), "caught": sum(1 for r in rows if r["caught_by"]),
                          "not_caught": [r["id"] for r in rows if not r["caught_by"]]}  # fmt: skip

    # 8. Reader tests
    code, secs, text = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "checks/"], env=env, cwd=READER,
                           log=out / "results" / "pytest-reader.txt")  # fmt: skip
    steps["reader_tests"] = {
        "exit": code,
        "summary": text.strip().splitlines()[-1] if text.strip() else "",
        "seconds": secs,
    }

    # 9. Browser checks
    if args.skip_browser:
        steps["browser"] = "not run (--skip-browser)"
        omitted.append("browser checks (--skip-browser)")
    else:
        b = {}
        b["phase44"] = run([sys.executable, "mla_moe_browser.py", str(out / "candidate.html"), str(out / "screenshots")], env=env,
                           cwd=READER / "checks", log=out / "results" / "browser-phase44.log")[0]  # fmt: skip
        b["candidate"] = run([sys.executable, str(READER / "checks/candidate_browser.py"), str(out / "candidate.html"),
                              str(out / "screenshots/glm"), str(len(expected_ids))], env=env, log=out / "results" / "browser-candidate.log")[0]  # fmt: skip
        b["parts"] = run([sys.executable, str(READER / "checks/parts_browser.py"), str(out / "candidate.html")], env=env,
                         log=out / "results" / "browser-parts.log")[0]  # fmt: skip
        if results["suite"] == "mla-moe":
            b["phase441"] = run([sys.executable, str(READER / "checks/responsive_browser.py"), str(out)], env=env,
                                log=out / "results" / "browser-phase441.log")[0]  # fmt: skip
        else:  # the popular checkpoint: its own oracles; Phase 4.4.1's responsive suite is the reviewed MLA/MoE one
            b["phase44_popular"] = run([sys.executable, "mla_moe_browser.py", str(out / "candidate.html"), str(out / "screenshots/popular"), "--popular"],
                                       env=env, cwd=READER / "checks", log=out / "results" / "browser-phase44-popular.log")[0]  # fmt: skip
            b["gqa"] = run([sys.executable, "gqa_browser.py", str(out / "candidate.html"), str(out / "screenshots/gqa")], env=env,
                           cwd=READER / "checks", log=out / "results" / "browser-gqa.log")[0]  # fmt: skip
        steps["browser"] = {k: "pass" if v == 0 else f"fail (exit {v})" for k, v in b.items()}

    # 10. Fact sheets
    import factsheets

    verification = {mid: {"schema": "pass", "semantic": "pass", "evidence": "pass",
                          "oracle": "exact match" if oracle[mid].get("matches") else oracle[mid].get("status", "mismatch"),
                          "browser": "see results/browser-*.log" if not args.skip_browser else "not run"} for mid in records}  # fmt: skip
    steps["factsheets"] = factsheets.write(specs, out / "factsheets", oracle, verification)
    steps["factsheet_sha256"] = {p.name: sha(p) for p in sorted((out / "factsheets").glob("*.json"))}

    # 11. Approved Reader and frozen selection experiment
    approved = out / "results" / "approved-rebuild.html"
    try:
        digest = build_html([sys.executable, str(READER / "build.py"), "--output", str(approved)], approved, env=env,
                            log=out / "results" / "build-approved.log")  # fmt: skip
    except BuildFailure as e:
        steps["approved"] = {"status": "fail", "reason": str(e), "identical": False}
        return finish(out, results, 1)
    steps["approved"] = {"sha256": digest, "expected": APPROVED_SHA, "identical": digest == APPROVED_SHA}
    if FROZEN.exists():
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            from selection_daily import verify_frozen

            verify_frozen(FROZEN)
            steps["frozen_selection"] = "manifest verified"
        except SystemExit as e:
            steps["frozen_selection"] = f"FAILED: {e}"
    else:
        steps["frozen_selection"] = "not present in this checkout (build/ is not copied)"

    if getattr(args, "baseline", None):
        steps["baseline"] = {
            "path": str(args.baseline),
            **compare_baseline(steps, json.loads(Path(args.baseline).read_text())),
        }
    results["failures"] = failures(steps, args)
    ok = not results["failures"]
    return finish(out, results, 0 if ok else 1)


def failures(steps: dict, args) -> list[str]:
    """Every required check that did not pass. Omissions are allowed only when requested (--skip-browser for the
    browser layer, --partial for checks that need unfetched pinned sources)."""
    partial = getattr(args, "partial", False)
    browser = steps.get("browser")
    out = []
    if steps["fixtures"]["status"] not in (("pass", "partial") if partial else ("pass",)):
        out.append(f"fixtures: {steps['fixtures']['status']}")
    out += [f"baseline: {k} mismatch" for k, v in (steps.get("baseline") or {}).items() if v == "MISMATCH"]
    if not steps["yaml"]["repeatable"]:
        out.append("yaml: not repeatable")
    if not steps["candidate"]["repeatable"]:
        out.append("candidate: not repeatable")
    if steps["validation"]["status"] != "pass":
        out.append("validation failed")
    for mid, v in steps["oracle"].items():
        if v is not True and not (partial and v == "not run"):
            out.append(f"oracle {mid}: {v}")
    if steps["mutations"]["not_caught"]:
        out.append(f"mutations not caught: {steps['mutations']['not_caught']}")
    if steps["reader_tests"]["exit"] != 0:
        out.append(f"reader tests: {steps['reader_tests']['summary']}")
    if not steps["approved"].get("identical"):
        out.append("approved Reader differs")
    if not getattr(args, "skip_browser", False):
        if not isinstance(browser, dict):
            out.append("browser checks did not run")
        else:
            out += [f"browser {k}: {v}" for k, v in browser.items() if v != "pass"]
    if str(steps.get("frozen_selection", "")).startswith("FAILED"):
        out.append(f"frozen selection: {steps['frozen_selection']}")
    return out


def finish(out: Path, results: dict, code: int) -> int:
    # pass: every check ran and passed; partial: every check that ran passed and the omitted ones were requested
    # (--skip-browser, --partial); fail: anything else.
    results["exit"] = code
    results["verdict"] = "fail" if code else ("partial" if results.get("omitted") else "pass")
    (out / "results" / "verify.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    )
    files = sorted(p for p in out.rglob("*") if p.is_file() and "fresh-env" not in p.parts and p.name != "checksums.sha256"
                   and "offline-guard" not in p.parts and not p.name.endswith(".log"))  # fmt: skip
    (out / "checksums.sha256").write_text("".join(f"{sha(p)}  {p.relative_to(out)}\n" for p in files))
    print(
        json.dumps(
            {k: v for k, v in results["steps"].items() if k != "prerequisites"},
            indent=1,
            ensure_ascii=False,
            default=str,
        )[:6000]
    )
    print("verify:", results["verdict"].upper(), "→", out / "results" / "verify.json")
    for o in results.get("omitted") or []:
        print("  omitted:", o)
    return code


# ---------------------------------------------------------------- fresh environment


def source_files():
    tracked = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout.split(b"\0")
    other = subprocess.run(
        ["git", "ls-files", "-z", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, check=True
    ).stdout.split(b"\0")
    files = sorted({f.decode() for f in tracked + other if f})
    skip = ("build/", "cache/", ".venv/", ".claude/", ".git/")
    return [f for f in files if not f.startswith(skip) and (ROOT / f).is_file()]


def fresh_env(args) -> int:
    """Two clean copies, each with its own virtual environment from the committed uv.lock; pinned sources fetched
    during setup (the only network step); then the full offline verification, browser checks included."""
    base = args.output.resolve()
    if not base.is_relative_to(ROOT / "build"):
        raise SystemExit("fresh-env output must be inside the repository's ignored build/ directory")
    files = source_files()
    runs = {
        "a": {"dir": base / "a" / "archwatch", "PYTHONHASHSEED": "0", "TZ": "UTC", "LC_ALL": "C", "reverse": False},
        "b": {"dir": base / "b-elsewhere" / "nested" / "archwatch-copy", "PYTHONHASHSEED": "4242", "TZ": "Asia/Tokyo",
              "LC_ALL": "en_US.UTF-8", "reverse": True},
    }  # fmt: skip
    report = {"files_copied": len(files), "lockfile_sha256": sha(ROOT / "uv.lock"), "runs": {}}
    clean = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONSTARTUP", "UV_PROJECT_ENVIRONMENT", "PYTHONHOME")
    }
    for key, r in runs.items():
        d: Path = r["dir"]
        rec = report["runs"][key] = {
            "directory": str(d.relative_to(ROOT)),
            "env": {k: r[k] for k in ("PYTHONHASHSEED", "TZ", "LC_ALL", "reverse")},
        }
        if d.exists():
            shutil.rmtree(d)
        for f in files:
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / f, d / f)
        env = dict(clean, PYTHONHASHSEED=r["PYTHONHASHSEED"], TZ=r["TZ"], LC_ALL=r["LC_ALL"])
        # 1. A fresh environment from the lockfile (hash-checked packages); no reuse of the original .venv.
        if getattr(args, "reuse_env", False):
            python, rec["environment"] = sys.executable, "reused (--reuse-env)"
        else:
            code, secs, _ = run(
                ["uv", "sync", "--locked", "--python", "3.12"], env=env, cwd=d, log=base / f"{key}-uv-sync.log"
            )
            rec["uv_sync"] = code
            python = str(d / ".venv" / "bin" / "python")
            rec["environment"] = str((d / ".venv").relative_to(ROOT))
            if code:
                rec["exit"] = "setup failed (uv sync)"
                continue
        env["PYTHONPATH"] = str(d / "src")
        # 2. Pinned sources (checksum-verified); a failed fetch fails the run.
        if not args.no_fetch:
            code, secs, _ = run(
                [python, str(d / "tools/reader_candidate.py"), "fetch-sources"],
                env=env,
                cwd=d,
                log=base / f"{key}-fetch.log",
            )
            rec["fetch"] = code
            if code:
                rec["exit"] = "setup failed (fetch-sources)"
                continue
        # 3. The full offline verification.
        cmd = [
            python,
            str(d / "tools/reader_candidate.py"),
            "verify",
            "--offline",
            "--output",
            str(d / "build/out"),
            "--repeat",
            "2",
        ]
        if r["reverse"]:
            cmd.append("--reverse-order")
        if args.skip_browser:
            cmd.append("--skip-browser")
        if args.no_fetch:
            cmd.append("--partial")
        code, secs, _ = run(cmd, env=env, cwd=d, log=base / f"{key}-verify.log", timeout=7200)
        res = (
            json.loads((d / "build/out/results/verify.json").read_text())
            if (d / "build/out/results/verify.json").exists()
            else {}
        )
        rec.update(
            exit=code,
            seconds=secs,
            verdict=res.get("verdict"),
            omitted=res.get("omitted"),
            results=res.get("steps", {}),
        )
        pre = res.get("steps", {}).get("prerequisites", {})
        rec["imports_in_copy"] = pre.get("imports_inside_checkout") and all(
            Path(v).resolve().is_relative_to(d.resolve()) for k, v in (pre.get("modules") or {}).items()
            if v and k in ("archwatch", "catalog", "graph", "semantics", "graph_evidence", "specgen", "build"))  # fmt: skip
        rec["third_party_in_copy_env"] = getattr(args, "reuse_env", False) or (
            pre.get("third_party_in_environment")
            and Path(pre.get("environment", "/")).resolve().is_relative_to(d.resolve())
        )

    def pick(r):
        return {
            "yaml": (r.get("yaml") or {}).get("sha256"),
            "candidate": (r.get("candidate") or {}).get("sha256"),
            "previews": r.get("previews"),
            "factsheets": r.get("factsheet_sha256"),
            "oracle": r.get("oracle"),
            "approved": (r.get("approved") or {}).get("sha256"),
            "validation": {k: sorted(v) if isinstance(v, list) else v for k, v in (r.get("validation") or {}).items()},
            "mutations": r.get("mutations"),
            "browser": r.get("browser"),
        }

    a, b = (report["runs"][k].get("results", {}) for k in ("a", "b"))
    report["identical_between_runs"] = {k: pick(a)[k] == pick(b)[k] and pick(a)[k] is not None for k in pick(a)}
    ref = Path(args.baseline) if getattr(args, "baseline", None) else None
    if ref and ref.exists():
        main = json.loads(ref.read_text()).get("steps", {})
        report["baseline"] = str(ref)
        report["identical_to_baseline"] = {
            k: pick(a)[k] == pick(main)[k]
            for k in ("yaml", "candidate", "previews", "factsheets", "oracle", "approved")
            if pick(main)[k] is not None
        }
    (base / "fresh-env.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False, sort_keys=True, default=str) + "\n"
    )
    ok = (
        all(r.get("exit") == 0 for r in report["runs"].values())
        and all(
            r.get("verdict") == "pass" or (args.skip_browser and r.get("verdict") == "partial")
            for r in report["runs"].values()
        )
        and all(r.get("imports_in_copy") and r.get("third_party_in_copy_env") for r in report["runs"].values())
        and all(report["identical_between_runs"].values())
        and all((report.get("identical_to_baseline") or {"-": True}).values())
    )
    report["verdict"] = "pass" if ok else "fail"
    (base / "fresh-env.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False, sort_keys=True, default=str) + "\n"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=1, default=str)[:4000])
    for k, r in report["runs"].items():
        print(
            k,
            "exit",
            r.get("exit"),
            "verdict",
            r.get("verdict"),
            "imports_in_copy",
            r.get("imports_in_copy"),
            "env",
            r.get("environment"),
        )
    print("fresh-env:", report["verdict"].upper(), "→", base / "fresh-env.json")
    return 0 if ok else 1


# ---------------------------------------------------------------- Gemma 4 qualification (review only)

QUALIFY_MODEL = "google/gemma-4-31B-it"  # the held representative of the first qualified group
HELD_MESSAGE = "qualification preview of a held model type"


def qualify(args) -> int:
    """Review-only qualification of every Gemma checkpoint in reader_candidate.QUALIFICATION from pinned inputs: never
    a publishable build. Passes only if every step passes, the qualification tests run with zero skips, every hold is
    unchanged, a normal build refuses every qualification specification and a normal specification refuses every held
    model type. Builds one combined review-only candidate (the popular checkpoint plus the qualification models) and one
    preview per qualification model."""
    out: Path = args.output.resolve()
    if getattr(args, "fresh", False):
        return qualify_fresh(args)
    (out / "results").mkdir(parents=True, exist_ok=True)
    results = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "offline": args.offline,
        "checkout": str(ROOT),
        "steps": {},
    }
    steps = results["steps"]
    env = child_env(install_guard(out) if args.offline else None)
    sys.path[:0] = [str(READER), str(READER / "checks"), str(ROOT / "src"), str(ROOT / "tools")]
    import qualification_inputs as qi
    import reader_candidate as rc
    from gemma_family_oracle import compare

    from specgen import dump, generate

    models = list(rc.QUALIFICATION)
    # 1. Pinned records and fixtures (checksums).
    problems = qi.check_all()
    steps["pins"] = {"problems": problems, "records": qi.manifest(), "status": "fail" if problems else "pass"}
    if problems:
        return qualify_finish(out, results)
    # 2. Independent tensor oracle on every pinned header inventory.
    oracle = {mid: compare(*qi.raw(mid)) for mid in models}
    steps["oracle"] = {"models": {m: {"matches": o["matches"], "cache": o["cache"], "split": o["split"]} for m, o in oracle.items()},
                       "status": "pass" if all(o["matches"] for o in oracle.values()) else "fail"}  # fmt: skip
    # 3. Specifications from the pinned records, twice each; the popular checkpoint's specifications once.
    (out / "catalog").mkdir(exist_ok=True)
    specs, spec_steps = {}, {}
    for mid in models:
        texts = [dump(generate(qi.record(mid), qualification=True)) for _ in range(2)]
        specs[mid] = out / "catalog" / (mid.replace("/", "__") + ".yaml")
        specs[mid].write_text(texts[0])
        spec_steps[mid] = {
            "sha256": sha(specs[mid]),
            "repeatable": texts[0] == texts[1],
            "qualification_marked": "qualification: true" in texts[0],
        }
    steps["spec"] = {
        "models": spec_steps,
        "status": "pass" if all(v["repeatable"] and v["qualification_marked"] for v in spec_steps.values()) else "fail",
    }
    popular = SUITES["popular"]
    base_specs = []
    for mid, path in popular["records"].items():
        f = out / "catalog-popular" / (mid.replace("/", "__") + ".yaml")
        f.parent.mkdir(exist_ok=True)
        f.write_text(dump(generate(json.loads((READER / path).read_text()))))
        base_specs.append(f)
    add = [x for f in [*base_specs, *specs.values()] for x in ("--add", str(f))]
    # 4. Combined review-only candidate (twice) and one preview per qualification model.
    candidate = out / "qualification-candidate.html"
    try:
        digests = [build_html([sys.executable, str(READER / "build.py"), *add, "--qualification", "--model", models[0], "--output", str(candidate)],
                              candidate, env=env, log=out / "results" / f"build-candidate-{i}.log") for i in range(2)]  # fmt: skip
        previews = {}
        (out / "preview").mkdir(exist_ok=True)
        for mid in models:
            target = out / "preview" / (mid.split("/")[1] + ".html")
            previews[mid] = build_html([sys.executable, str(READER / "build.py"), *add, "--qualification", "--model", mid, "--output", str(target)],
                                       target, env=env, log=out / "results" / f"build-preview-{mid.split('/')[1]}.log")  # fmt: skip
    except BuildFailure as e:
        steps["preview"] = {"status": "fail", "reason": str(e)}
        return qualify_finish(out, results)
    from catalog import load_catalog

    data, _ = load_catalog(extra=[str(f) for f in [*base_specs, *specs.values()]], qualification=True)
    ids = [m["id"] for m in data["models"]]
    expected = len({m["id"] for m in load_catalog()[0]["models"]} | set(popular["records"])) + len(models)
    steps["preview"] = {"sha256": digests[0], "repeatable": len(set(digests)) == 1, "previews": previews, "models": len(ids),
                        "unique": len(set(ids)), "expected": expected,
                        "status": "pass" if len(set(digests)) == 1 and len(ids) == len(set(ids)) == expected else "fail"}  # fmt: skip
    # 5. Qualification tests: zero skips required (a skip means an input was missing).
    junit = out / "results" / "pytest-qualification.xml"
    code, secs, text = run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", f"--junitxml={junit}",
                            "checks/test_local_global.py", "checks/test_gemma_family.py", "checks/test_graph.py"],
                           env=env, cwd=READER, log=out / "results" / "pytest-qualification.txt")  # fmt: skip
    import xml.etree.ElementTree as ET

    suite = ET.parse(junit).getroot()
    suite = suite if suite.tag == "testsuite" else suite.find("testsuite")
    counts = {k: int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
    steps["qualification_tests"] = {"exit": code, "seconds": secs, **counts, "summary": text.strip().splitlines()[-1] if text.strip() else "",
                                    "status": "pass" if code == 0 and counts["skipped"] == 0 and counts["tests"] > 0 else "fail"}  # fmt: skip
    # 5b. Evidence matrix by checkpoint (from pinned inputs).
    import gemma_matrix

    rows = gemma_matrix.main(out)
    steps["matrix"] = {"checkpoints": len(rows), "sha256": sha(out / "gemma-evidence-matrix.json"),
                       "status": "pass" if all(r["oracle"]["text_tensors_exact"] for r in rows.values()) else "fail"}  # fmt: skip
    # 6. Browser: the new connections on every qualification model; the combined candidate (count, every part,
    #    picker icons) with the existing runners.
    if args.skip_browser:
        steps["browser"] = {"status": "not run (--skip-browser)"}
    else:
        b = {
            "gemma": run(
                [sys.executable, "gemma_browser.py", str(candidate), str(out / "screenshots/gemma"), *models],
                env=env,
                cwd=READER / "checks",
                log=out / "results" / "browser-gemma.log",
                timeout=7200,
            )[0],  # fmt: skip
            "candidate": run(
                [
                    sys.executable,
                    "candidate_browser.py",
                    str(candidate),
                    str(out / "screenshots/candidate"),
                    str(expected),
                ],
                env=env,
                cwd=READER / "checks",
                log=out / "results" / "browser-candidate.log",
                timeout=7200,
            )[0],  # fmt: skip
            "parts": run(
                [sys.executable, "parts_browser.py", str(candidate), *models],
                env=env,
                cwd=READER / "checks",
                log=out / "results" / "browser-parts.log",
                timeout=7200,
            )[0],  # fmt: skip
        }
        steps["browser"] = {**{k: "pass" if v == 0 else f"fail (exit {v})" for k, v in b.items()},
                            "status": "pass" if not any(b.values()) else "fail"}  # fmt: skip
    # 7. Every hold stands: a normal build refuses every qualification specification; a normal specification refuses
    #    every held model type.
    import yaml

    holds = yaml.safe_load((ROOT / "config" / "publication.yaml").read_text())["holds"]["model_types"]
    refused, normal_spec = {}, {}
    for mid in models:
        normal = out / "results" / "normal-build.html"
        normal.unlink(missing_ok=True)
        proc = subprocess.run([sys.executable, str(READER / "build.py"), "--add", str(specs[mid]), "--model", mid, "--output", str(normal)],
                              env=env, cwd=ROOT, capture_output=True, text=True)  # fmt: skip
        refused[mid] = proc.returncode != 0 and HELD_MESSAGE in proc.stderr and not normal.exists()
        model_type = qi.record(mid)["published"]["model_type"]
        try:
            generate(qi.record(mid))
            normal_spec[mid] = {"model_type": model_type, "held": model_type in holds, "refused": False}
        except Exception as e:  # noqa: BLE001  (the publication gate raises its own error type)
            normal_spec[mid] = {
                "model_type": model_type,
                "held": model_type in holds,
                "refused": "not qualified" in str(e),
            }
    steps["hold"] = {"gemma4_held": "gemma4" in holds, "normal_build_refused": refused, "normal_spec": normal_spec}
    ok = all(refused.values()) and "gemma4" in holds and all(v["refused"] for v in normal_spec.values() if v["held"])
    steps["hold"]["status"] = "pass" if ok else "fail"
    # 8. The approved Reader is byte-identical.
    approved = out / "results" / "approved-rebuild.html"
    digest = build_html(
        [sys.executable, str(READER / "build.py"), "--output", str(approved)],
        approved,
        env=env,
        log=out / "results" / "build-approved.log",
    )
    steps["approved"] = {
        "sha256": digest,
        "identical": digest == APPROVED_SHA,
        "status": "pass" if digest == APPROVED_SHA else "fail",
    }
    return qualify_finish(out, results)


def qualify_finish(out: Path, results: dict) -> int:
    bad = [k for k, v in results["steps"].items() if v.get("status") not in ("pass", "not run (--skip-browser)")]
    results["failures"], results["verdict"] = bad, "fail" if bad else "pass"
    (out / "results" / "qualify.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False, sort_keys=True, default=str) + "\n"
    )
    print(
        json.dumps(
            {
                k: {
                    x: y
                    for x, y in v.items()
                    if x in ("status", "sha256", "skipped", "tests", "problems", "repeatable")
                }
                for k, v in results["steps"].items()
            },
            indent=1,
        )
    )
    print("qualify:", results["verdict"].upper(), "→", out / "results" / "qualify.json")
    return 1 if bad else 0


def qualify_fresh(args) -> int:
    """The same qualification in a clean copy of the source tree (tracked and non-ignored files only: no build/,
    cache/ or .venv); checksum-pinned sources fetched first (the one online step), then the offline run."""
    base = args.output.resolve()
    if not base.is_relative_to(ROOT / "build"):
        raise SystemExit("qualify --fresh output must be inside the repository's ignored build/ directory")
    d = base / "clean-checkout" / "archwatch"
    if d.exists():
        shutil.rmtree(d)
    files = source_files()
    for f in files:
        (d / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, d / f)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONSTARTUP", "PYTHONHOME")}
    env.update(PYTHONPATH=str(d / "src"), PYTHONHASHSEED="0")
    report = {"files_copied": len(files), "directory": str(d.relative_to(ROOT)),
              "present_in_copy_before_run": [x for x in ("build", "cache", ".venv") if (d / x).exists()]}  # fmt: skip
    report["fetch_exit"] = run(
        [sys.executable, str(d / "tools/reader_candidate.py"), "fetch-sources"],
        env=env,
        cwd=d,
        log=base / "clean-fetch.log",
    )[0]
    cmd = [
        sys.executable,
        str(d / "tools/reader_candidate.py"),
        "qualify",
        "--offline",
        "--output",
        str(d / "build/qualify"),
    ]
    if args.skip_browser:
        cmd.append("--skip-browser")
    report["qualify_exit"], report["seconds"], _ = run(
        cmd, env=env, cwd=d, log=base / "clean-qualify.log", timeout=7200
    )
    res_path = d / "build/qualify/results/qualify.json"
    res = json.loads(res_path.read_text()) if res_path.exists() else {}
    report.update(verdict=res.get("verdict"), steps=res.get("steps"))
    ok = (
        report["qualify_exit"] == 0
        and report["fetch_exit"] == 0
        and res.get("verdict") == "pass"
        and not report["present_in_copy_before_run"]
    )
    report["verdict"] = "pass" if ok else "fail"
    base.mkdir(parents=True, exist_ok=True)
    (base / "clean-checkout.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False, sort_keys=True, default=str) + "\n"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "steps"}, indent=1, default=str))
    print("qualify --fresh:", report["verdict"].upper(), "→", base / "clean-checkout.json")
    return 0 if ok else 1
