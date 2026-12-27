"""Regression tests for the verification tooling (tools/reader_verify.py, tools/reader_candidate.py).

A full verification must fail when a required step fails: a failed build (even with a stale output left from an
earlier run), missing pinned evidence, a failed evidence fetch, a failed browser run or a baseline mismatch. An
intentional partial run is reported as partial with its omitted checks.
"""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
import reader_candidate as rc  # noqa: E402
import reader_verify as rv  # noqa: E402

PY = sys.executable


def steps_ok(**over):
    s = {
        "fixtures": {"status": "pass"},
        "yaml": {"repeatable": True},
        "candidate": {"repeatable": True},
        "validation": {"status": "pass"},
        "oracle": {"m": True},
        "mutations": {"not_caught": []},
        "reader_tests": {"exit": 0, "summary": "ok"},
        "approved": {"identical": True},
        "browser": {"phase44": "pass", "candidate": "pass", "phase441": "pass"},
        "frozen_selection": "manifest verified",
    }
    s.update(over)
    return s


FULL = SimpleNamespace(skip_browser=False, partial=False)


# --- builds never hash a stale file ---------------------------------------------------------------------------------


def test_a_failed_build_in_a_reused_directory_does_not_hash_the_stale_output(tmp_path):
    target = tmp_path / "candidate.html"
    target.write_text("stale output from an earlier run")
    with pytest.raises(rv.BuildFailure, match="exited 3"):
        rv.build_html([PY, "-c", "import sys; sys.exit(3)"], target, env=None)
    assert not target.exists()  # removed before the build, so nothing stale can be read afterwards


def test_a_zero_exit_without_output_fails(tmp_path):
    target = tmp_path / "preview.html"
    target.write_text("stale")
    with pytest.raises(rv.BuildFailure, match="wrote no preview.html"):
        rv.build_html([PY, "-c", "pass"], target, env=None)


def test_a_successful_build_hashes_the_new_output(tmp_path):
    target = tmp_path / "a.html"
    target.write_text("stale")
    digest = rv.build_html([PY, "-c", f"open({str(target)!r}, 'w').write('new')"], target, env=None)
    assert digest == hashlib.sha256(b"new").hexdigest()


# --- required steps --------------------------------------------------------------------------------------------------


def test_every_required_step_failure_is_reported():
    assert rv.failures(steps_ok(), FULL) == []
    assert rv.failures(
        steps_ok(browser={"phase44": "fail (exit 1)", "candidate": "pass", "phase441": "pass"}), FULL
    ) == ["browser phase44: fail (exit 1)"]
    assert rv.failures(steps_ok(browser="not run (--skip-browser)"), FULL) == ["browser checks did not run"]
    assert rv.failures(steps_ok(fixtures={"status": "partial"}), FULL) == ["fixtures: partial"]
    assert rv.failures(steps_ok(oracle={"m": "not run"}), FULL) == ["oracle m: not run"]
    assert rv.failures(steps_ok(baseline={"candidate": "MISMATCH", "yaml": "match"}), FULL) == [
        "baseline: candidate mismatch"
    ]
    assert rv.failures(steps_ok(approved={"identical": False}), FULL) == ["approved Reader differs"]


def test_requested_omissions_are_allowed_and_reported_as_partial(tmp_path):
    partial = SimpleNamespace(skip_browser=True, partial=True)
    s = steps_ok(browser="not run (--skip-browser)", fixtures={"status": "partial"}, oracle={"m": "not run"})
    assert rv.failures(s, partial) == []
    (tmp_path / "results").mkdir()
    results = {"steps": s, "omitted": ["browser checks (--skip-browser)", "tensor oracle for m"]}
    assert rv.finish(tmp_path, results, 0) == 0 and results["verdict"] == "partial"
    assert json.loads((tmp_path / "results/verify.json").read_text())["omitted"] == results["omitted"]
    results = {"steps": s, "omitted": []}
    rv.finish(tmp_path, results, 1)
    assert results["verdict"] == "fail"


def test_missing_required_evidence_stops_a_full_verification(tmp_path, monkeypatch):
    def missing(mid, rev, name, **kw):
        raise FileNotFoundError(f"{mid}: {name} must be fetched first")

    monkeypatch.setattr(rc, "read_file", missing)
    args = SimpleNamespace(output=tmp_path, offline=False, skip_browser=False, repeat=1, partial=False, baseline=None)
    assert rv.verify(args) == 1
    res = json.loads((tmp_path / "results/verify.json").read_text())
    assert res["verdict"] == "fail" and res["steps"]["fixtures"]["status"] == "fail"
    assert "required evidence missing" in res["steps"]["fixtures"]["reason"]


def test_baseline_comparison_detects_a_changed_checksum():
    base = {"steps": {"candidate": {"sha256": "a"}, "yaml": {"sha256": {"m": "1"}}, "approved": {"sha256": "x"}}}
    same = {"candidate": {"sha256": "a"}, "yaml": {"sha256": {"m": "1"}}, "approved": {"sha256": "x"}}
    assert set(rv.compare_baseline(same, base).values()) <= {"match", "not in baseline"}
    changed = dict(same, candidate={"sha256": "b"})
    assert rv.compare_baseline(changed, base)["candidate"] == "MISMATCH"


# --- evidence fetching -----------------------------------------------------------------------------------------------


def test_fetch_sources_verifies_cached_bytes_before_reporting_success(tmp_path, monkeypatch, capsys):
    mid = "moonshotai/Kimi-K2-Base"
    monkeypatch.setattr(rc, "SUITE", {mid: rc.SUITE[mid]})
    monkeypatch.setattr(rc, "DOWNLOADS", tmp_path)
    folder = rc.folder(mid, rc.SUITE[mid])
    sources = json.loads((folder / "sources.json").read_text())
    for name in sources:
        (tmp_path / folder.name / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / folder.name / name).write_bytes(b"not the pinned bytes")
    monkeypatch.setattr(rc, "fetch_source", lambda *a: pytest.fail("a cached file must be verified, not refetched"))
    with pytest.raises(SystemExit, match="does not match its pinned sha256"):
        rc.fetch_sources()
    assert "ok" not in capsys.readouterr().out


def test_fresh_env_fails_when_the_evidence_fetch_fails(monkeypatch):
    base = REPO / "build" / "research" / "phase-4.4.1-closeout" / "test-fresh-env"
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if "fetch-sources" in cmd:
            return 1, 0.0, "fetch failed"
        return 0, 0.0, ""

    monkeypatch.setattr(rv, "run", fake_run)
    monkeypatch.setattr(rv, "source_files", lambda: ["pyproject.toml"])
    args = SimpleNamespace(output=base, skip_browser=False, no_fetch=False, reuse_env=False, baseline=None)
    assert rv.fresh_env(args) == 1
    report = json.loads((base / "fresh-env.json").read_text())
    assert report["verdict"] == "fail" and all(
        r["exit"] == "setup failed (fetch-sources)" for r in report["runs"].values()
    )
    assert not any("verify" in c for c in calls)  # no verification on unverified evidence
