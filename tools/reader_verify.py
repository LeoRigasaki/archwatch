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
   9. browser checks (checks/phase44_browser.py, checks/candidate_browser.py, checks/phase441_browser.py);
  10. fact sheets, JSON and Markdown (factsheets.py);
  11. the approved 25-model Reader rebuilt and compared byte for byte; the frozen selection manifest;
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
APPROVED_SHA = "74fca79017d12182bd94a86c45f630f6fae311a74980690df210c27015f492f3"
FROZEN = ROOT / "build" / "selection" / "daily" / "selection-v2.1-c1094ef357"
RECORDS = {
    "zai-org/GLM-4.7-Flash": "checks/fixtures/zai-org__GLM-4.7-Flash.json",
    "moonshotai/Kimi-K2-Base": "checks/fixtures/phase44/moonshotai__Kimi-K2-Base.json",
    "deepseek-ai/DeepSeek-V3-Base": "checks/fixtures/phase44/deepseek-ai__DeepSeek-V3-Base.json",
    "deepseek-ai/DeepSeek-V2-Lite": "checks/fixtures/phase44/deepseek-ai__DeepSeek-V2-Lite.json",
    "mistralai/Mistral-Small-4-119B-2603": "checks/fixtures/phase44/mistralai__Mistral-Small-4-119B-2603.json",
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

    missing_sources = []
    for mid, rev in rc.SUITE.items():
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

    order = list(RECORDS)[::-1] if getattr(args, "reverse_order", False) else list(RECORDS)
    cat = out / "catalog"
    cat.mkdir(exist_ok=True)
    digests = []
    for _ in range(max(1, args.repeat)):
        texts = {mid: dump(generate(json.loads((READER / RECORDS[mid]).read_text()))) for mid in order}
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
            builds.append(build_html([sys.executable, str(READER / "build.py"), *add, "--model", "moonshotai/Kimi-K2-Base",
                                      "--output", str(out / "candidate.html")], out / "candidate.html", env=env,
                                     log=out / "results" / f"build-candidate-{i}.log"))  # fmt: skip
        for mid in RECORDS:
            target = out / "preview" / (mid.split("/")[1] + ".html")
            previews[mid] = build_html([sys.executable, str(READER / "build.py"), *add, "--model", mid, "--output", str(target)],
                                       target, env=env, log=out / "results" / f"build-preview-{mid.split('/')[1]}.log")  # fmt: skip
    except BuildFailure as e:
        steps["candidate"] = {"status": "fail", "reason": str(e)}
        return finish(out, results, 1)
    steps["candidate"] = {"sha256": builds[0], "repeatable": len(set(builds)) == 1, "builds": len(builds)}
    steps["previews"] = previews
    from catalog import load_catalog

    data, diagrams = load_catalog(extra=specs)
    ids = [m["id"] for m in data["models"]]
    graph_ids = [d["id"] for d in diagrams["models"] if "graph" in d]
    steps["validation"] = {"models": len(ids), "unique": len(set(ids)), "graph_models": graph_ids,
                           "schema": "pass", "semantic": "pass", "evidence": "pass",
                           "status": "pass" if len(set(ids)) == len(ids) == 29 and sorted(graph_ids) == sorted(RECORDS) else "fail"}  # fmt: skip

    # 6. Independent tensor oracle
    from mla_moe_oracle import LAYOUTS, compare

    oracle = {}
    for mid, rev in rc.SUITE.items():
        try:
            cfg = rc.config(mid, rev)
        except FileNotFoundError as e:
            oracle[mid] = {"status": "not run", "reason": str(e)}
            omitted.append(f"tensor oracle for {mid}")
            continue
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
        b["phase44"] = run([sys.executable, "phase44_browser.py", str(out / "candidate.html"), str(out / "screenshots")], env=env,
                           cwd=READER / "checks", log=out / "results" / "browser-phase44.log")[0]  # fmt: skip
        b["candidate"] = run([sys.executable, str(READER / "checks/candidate_browser.py"), str(out / "candidate.html"),
                              str(out / "screenshots/glm"), "29"], env=env, log=out / "results" / "browser-candidate.log")[0]  # fmt: skip
        b["phase441"] = run([sys.executable, str(READER / "checks/phase441_browser.py"), str(out)], env=env,
                            log=out / "results" / "browser-phase441.log")[0]  # fmt: skip
        steps["browser"] = {k: "pass" if v == 0 else f"fail (exit {v})" for k, v in b.items()}

    # 10. Fact sheets
    import factsheets

    verification = {mid: {"schema": "pass", "semantic": "pass", "evidence": "pass",
                          "oracle": "exact match" if oracle[mid].get("matches") else oracle[mid].get("status", "mismatch"),
                          "browser": "see results/browser-*.log" if not args.skip_browser else "not run"} for mid in RECORDS}  # fmt: skip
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
