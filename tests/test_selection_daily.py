"""Multi-day selection runner: frozen-copy integrity, no backfilled days, preserved results, aggregate metrics."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import selection_daily as daily  # noqa: E402


def frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(daily, "DAILY", tmp_path)
    path = tmp_path / "selection-v2.1-abc"
    (path / "src").mkdir(parents=True)
    (path / "src/x.py").write_text("print(1)\n")
    files = {"src/x.py": daily.hashlib.sha256(b"print(1)\n").hexdigest()}
    (path / "FROZEN.json").write_text(
        json.dumps(
            {
                "freeze_id": path.name,
                "files": files,
                "target_days": 7,
                "policy_version": "v",
                "policy_hash": "h" * 12,
                "main_commit": "m" * 12,
            }
        )
    )
    return path


def test_tampered_frozen_copy_is_rejected(tmp_path, monkeypatch):
    path = frozen(tmp_path, monkeypatch)
    daily.verify_frozen(path)
    (path / "src/x.py").write_text("print(2)\n")
    with pytest.raises(SystemExit, match="frozen copy modified"):
        daily.verify_frozen(path)


def test_new_observation_only_for_today(tmp_path, monkeypatch):
    frozen(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="only today's date"):
        daily.run_day(None, "2001-01-01")


def test_completed_day_is_never_rewritten(tmp_path, monkeypatch, capsys):
    path = frozen(tmp_path, monkeypatch)
    today = daily.datetime.now(daily.timezone.utc).strftime("%Y-%m-%d")
    run = path / f"build/selection/day-{today}"
    run.mkdir(parents=True)
    (run / "day.json").write_text(json.dumps({"status": "complete", "day": today}))
    monkeypatch.setattr(daily, "run_tool", lambda *a, **k: pytest.fail("a completed day must not run again"))
    assert daily.run_day(None, None) == 0 and "original results preserved" in capsys.readouterr().out


def decisions():
    assess = {
        "lab/New-1B": {
            "priority": "P1",
            "relation": None,
            "family": "new",
            "fingerprint": {"tokens": {"mixer:x": "c"}},
            "concepts": [{"key": "moe"}],
        },
        "lab/Missed-2B": {
            "priority": "P0",
            "relation": None,
            "family": "missed",
            "fingerprint": {"tokens": {}},
            "concepts": [],
        },
        "lab/Old-7B": {
            "priority": "P2",
            "relation": None,
            "family": "old",
            "fingerprint": {"tokens": {}},
            "concepts": [],
        },
    }
    return {
        "captured_at": "2026-12-23T00:00:00+00:00",
        "decision_hash": "d" * 64,
        "assessments": assess,
        "analysis": {"lab/New-1B": {"outcome": "passes verification and publication gates", "seconds": 2.0}},
        "evidence": {
            "lab/New-1B": {"reports": [{"relationship": "exact release (x)", "affirmative_concepts": ["moe"]}]}
        },
        "catalog": {"lab/Old-7B": {"status": ["displayed"]}},
        "A_main": {"selected": ["lab/Old-7B", "copy/Draft"], "metadata_calls": 80},
        "methods": {
            "D": {
                "analysis": {"selected": ["lab/New-1B"]},
                "research": {"selected": []},
                "excluded": {
                    "lab/Old-7B": "already catalogued at this revision (displayed)",
                    "copy/Draft": "derivative (drafter)",
                },
                "ledger": {"used": {"config_inspections": 3}},
            },
        },
    }


def test_day_metrics_compare_production_and_d():
    m = daily.day_metrics(
        decisions(),
        {"capture_seconds": 10, "source_log": {"metadata": 5, "seconds": 1}, "evidence_log": {"requests": 2}},
        {"day": "2026-12-23", "steps": {}},
    )
    prod, d = m["methods"]["A_main"], m["methods"]["D"]
    assert prod["redundant"] == ["lab/Old-7B", "copy/Draft"] and prod["meaningful"] == []
    assert d["meaningful"] == ["lab/New-1B"] and d["passes_gates"] == ["lab/New-1B"] and d["reports"] == {"own": 1}
    assert m["significant_pool"] == ["lab/Missed-2B", "lab/New-1B"]
    assert d["missed_significant"] == ["lab/Missed-2B"] and set(prod["missed_significant"]) == {
        "lab/Missed-2B",
        "lab/New-1B",
    }
    assert m["cost"]["hub_requests"] == {"metadata": 5} and m["cost"]["analysis_seconds"] == 2.0


def test_aggregate_counts_repeats_across_days(tmp_path, monkeypatch):
    path = frozen(tmp_path, monkeypatch)
    for day in ("2026-12-23", "2026-12-24"):
        run = path / f"build/selection/day-{day}"
        (run / "snapshot").mkdir(parents=True)
        (run / "decisions-1.json").write_text(json.dumps(decisions()))
        (run / "snapshot/snapshot.json").write_text(
            json.dumps({"capture_seconds": 1, "source_log": {}, "evidence_log": {}})
        )
        (run / "day.json").write_text(json.dumps({"status": "complete", "day": day, "steps": {}}))
    out = daily.aggregate(None)
    assert out["summary"]["days_complete"] == 2
    assert out["summary"]["methods"]["D"]["repeated_across_days"] == {"lab/New-1B": ["2026-12-23", "2026-12-24"]}
    assert (path / "aggregate.html").exists() and "production watcher vs method D" in (
        path / "aggregate.md"
    ).read_text()


def test_budget_limits_never_count_as_redundancy_and_packaging_copies_leave_the_pool():
    d = decisions()
    d["methods"]["E"] = {"excluded": {"lab/New-1B": "config inspection budget exhausted for this method"}}
    d["assessments"]["lab/New-1B-NVFP4"] = dict(d["assessments"]["lab/New-1B"])
    m = daily.day_metrics(d, {}, {"day": "x", "steps": {}}, ["NVFP4", "GGUF"])
    assert m["methods"]["D"]["redundant"] == [] and m["methods"]["D"]["meaningful"] == ["lab/New-1B"]
    assert "lab/New-1B-NVFP4" not in m["significant_pool"]
