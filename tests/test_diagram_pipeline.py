"""Diagram pipeline safety: one logged retry on 5xx only, a run stops on provider errors, a run with work but no
response fails loudly, the configured priority goes first, and an open review PR's state is carried, not erased."""

import importlib.util
import json
import urllib.error
from datetime import date
from pathlib import Path

import pytest
import yaml

from archwatch import gemini
from archwatch.gemini import Gemini, ProviderError

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "config/providers.yaml").read_text())


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"tools/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


queue = load("diagram_queue")
carry = load("carry_pending")


class Ok:
    def __init__(self):
        self.body = json.dumps(
            {"candidates": [{"content": {"parts": [{"text": "<svg/>"}]}, "finishReason": "STOP"}]}
        ).encode()

    def read(self, n):
        return self.body[:n]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def client(tmp_path, monkeypatch, outcomes):
    """A Gemini client whose transport answers with `outcomes` in order: an int is an HTTP error, None is 200."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    waits, sent = [], []

    def opener(request, timeout):
        sent.append(request)
        code = outcomes.pop(0)
        if code is None:
            return Ok()
        raise urllib.error.HTTPError(request.full_url, code, "err", {}, None)

    clock = iter(range(1000, 100_000, 100))
    c = Gemini(CONFIG, tmp_path / "ledger.json", opener=opener, clock=lambda: next(clock), wait=waits.append)
    return c, waits, sent


def ledger(tmp_path):
    return json.loads((tmp_path / "ledger.json").read_text())


def test_one_retry_after_a_server_error_logged_as_its_own_call(tmp_path, monkeypatch):
    c, waits, sent = client(tmp_path, monkeypatch, [503, None])
    assert c.generate("S", "P", tag={"for": "org/m"})[0] == "<svg/>"
    entries = ledger(tmp_path)
    assert len(sent) == 2 and len(entries) == 2 and gemini.RETRY_WAIT_SECONDS in waits
    assert entries[0]["for"] == entries[1]["for"] == "org/m" and entries[1]["retry"] == "after HTTP 503"


@pytest.mark.parametrize("outcomes, requests", [([500, 502], 2), ([429], 1), ([400], 1)])
def test_no_other_retries(tmp_path, monkeypatch, outcomes, requests):
    c, waits, sent = client(tmp_path, monkeypatch, list(outcomes))
    with pytest.raises(ProviderError) as error:
        c.generate("S", "P")
    assert len(sent) == requests and len(ledger(tmp_path)) == requests and error.value.status == outcomes[-1]
    assert waits.count(gemini.RETRY_WAIT_SECONDS) == (1 if outcomes[0] >= 500 else 0)


READY = ["meta-llama/Llama-3.1-8B", "moonshotai/Kimi-K3", "nvidia/Nemotron-H-8B-Base-8K"]


def root_with(tmp_path, repos):
    (tmp_path / "data/models").mkdir(parents=True)
    for repo in repos:
        stem = repo.replace("/", "__")
        (tmp_path / "data/models" / f"{stem}.json").write_text((ROOT / "data/models" / f"{stem}.json").read_text())
    (tmp_path / "data/seen.json").write_text(json.dumps({"models": {r: {"status": "recorded"} for r in repos}}))
    return tmp_path


@pytest.fixture(autouse=True)
def no_publish(monkeypatch):
    monkeypatch.setattr(queue, "publish", lambda root, record, svg: None)
    monkeypatch.setattr(queue, "published_for", lambda root, record: None)


def runner(results, log):
    def run_model(repo, config, client, *, out, spec, record):
        log.append(repo)
        passed, calls, responses, errors = results.get(repo, (True, 1, 1, []))
        return dict(passed=passed, calls=calls, responses=responses, errors=errors, final_version=calls)

    return run_model


def test_the_configured_priority_goes_first():
    assert CONFIG["schedule"]["diagrams"]["priority"][0] == "moonshotai/Kimi-K3"


def test_priority_order_and_a_provider_error_stops_the_run(tmp_path, monkeypatch):
    root = root_with(tmp_path, READY)
    log = []
    error = ["Gemini request failed (HTTP 503); no fallback attempted"]
    monkeypatch.setattr(queue.diagram_gen, "run_model", runner({"moonshotai/Kimi-K3": (False, 2, 0, error)}, log))
    summary = queue.run(root, CONFIG, client=None, today=date(2026, 11, 26))
    assert log == ["moonshotai/Kimi-K3"]  # first by priority, and the failed retry stops every later model
    assert summary["stopped"].startswith("provider error") and summary["responses"] == 0 and summary["calls"] == 2
    assert queue.failed(summary) == f"all 2 call(s) failed ({summary['stopped']})"


def test_success_means_at_least_one_response(tmp_path, monkeypatch):
    root = root_with(tmp_path, READY)
    monkeypatch.setattr(queue.diagram_gen, "run_model", runner({}, []))
    summary = queue.run(root, CONFIG, client=None, today=date(2026, 11, 26))
    assert summary["responses"] == 3 and queue.failed(summary) is None
    assert queue.failed(dict(queued=0, calls=0, responses=0, stopped=None)) is None  # nothing to do is fine
    assert "no call was made" in queue.failed(dict(queued=4, calls=0, responses=0, stopped="run call budget"))


def test_a_failed_run_exits_non_zero_and_notifies(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(queue, "run", lambda root, config, client: dict(queued=2, calls=2, responses=0, stopped="x"))
    monkeypatch.setattr("archwatch.gemini.Gemini.__init__", lambda self, *a, **k: None)
    monkeypatch.setattr("archwatch.notifications.send_text", lambda text, **k: sent.append(text) or True)
    monkeypatch.setattr("sys.argv", ["diagram_queue.py"])
    with pytest.raises(SystemExit, match="diagram run failed"):
        queue.main()
    assert sent and sent[0].startswith("ArchWatch diagram run failed: all 2 call(s) failed")


def test_carry_keeps_every_ledger_entry_newer_queue_state_and_missing_files(tmp_path):
    ours, theirs = tmp_path / "ours", tmp_path / "theirs"
    for root in (ours, theirs):
        (root / "data/generated-diagrams/m/abc").mkdir(parents=True)
        (root / "diagrams/generated").mkdir(parents=True)
    a, b, c = (dict(time=t, day="2026-11-2" + str(t), model="g") for t in (1, 2, 3))
    (ours / carry.LEDGER).write_text(json.dumps([a, c]))
    (theirs / carry.LEDGER).write_text(json.dumps([a, b]))
    (ours / carry.QUEUE).write_text(
        json.dumps({"models": {"x": {"status": "error", "updated": "2026-11-18"}}, "runs": [{"date": "2026-11-26"}]})
    )
    (theirs / carry.QUEUE).write_text(
        json.dumps(
            {
                "models": {
                    "x": {"status": "passed", "updated": "2026-11-20"},
                    "y": {"status": "passed", "updated": "2026-11-20"},
                },
                "runs": [{"date": "2026-11-20"}],
            }
        )
    )
    (theirs / "data/generated-diagrams/m/abc/v1.svg").write_text("<svg>theirs</svg>")
    (ours / "diagrams/generated/k.svg").write_text("<svg>reviewed</svg>")
    (theirs / "diagrams/generated/k.svg").write_text("<svg>other</svg>")
    result = carry.carry(theirs, ours)
    assert json.loads((ours / carry.LEDGER).read_text()) == [a, b, c] and result["ledger_entries_added"] == 1
    state = json.loads((ours / carry.QUEUE).read_text())
    assert state["models"]["x"]["status"] == "passed" and "y" in state["models"]
    assert [r["date"] for r in state["runs"]] == ["2026-11-20", "2026-11-26"]
    assert (ours / "data/generated-diagrams/m/abc/v1.svg").read_text() == "<svg>theirs</svg>"
    assert (ours / "diagrams/generated/k.svg").read_text() == "<svg>reviewed</svg>"  # never overwritten
    assert result["files_added"] == 1


def test_the_workflow_carries_the_open_pr_before_generating_and_reports_failures():
    workflow = yaml.safe_load((ROOT / ".github/workflows/diagrams.yml").read_text())
    steps = workflow["jobs"]["run"]["steps"]
    names = [s.get("name") or s.get("uses", "") for s in steps]
    assert names.index("Carry its unmerged state") < names.index("Generate diagrams for changed architectures")
    generate = next(s for s in steps if s.get("id") == "generate")
    assert "DISCORD_WEBHOOK_URL" in generate["env"] and "ARCHWATCH_RUN_URL" in generate["env"]
    pr = next(s for s in steps if "create-pull-request" in s.get("uses", ""))
    assert pr["with"]["branch"] == "diagram-review" and "diagram-review" in json.dumps(steps)
    carry_step = next(s for s in steps if s.get("name") == "Carry its unmerged state")
    assert "rm -rf pending" in carry_step["run"]  # the side checkout never lands in the commit


def test_the_lost_runs_are_in_the_ledger():
    entries = json.loads((ROOT / "data/gemini-requests.json").read_text())
    carried = [
        e
        for e in entries
        if e.get("run_id") in (44301688691, 44733223773, 45185607805, 45623762927)
        and e.get("note", "").startswith("carried")
    ]
    assert sorted({e["day"] for e in carried}) == ["2026-11-18", "2026-11-20", "2026-11-23", "2026-11-25"]
    assert len(carried) == 22


# ---------------------------------------------------------------- dimensions connect

from archwatch import diagram_checks, diagram_spec, generated  # noqa: E402


def test_glm_rejected_svg_fails_dimensions_connect():
    root = diagram_checks.parse((ROOT / "tests/fixtures/diagrams/glm-4-9b-0414-rejected.svg").read_text())
    assert diagram_checks.svg_dimension_problems(root) == [
        'ffn: "down: Linear 13696 -> 4096" takes 13696 but is fed 27392'
    ]


@pytest.mark.parametrize("svg", sorted((ROOT / "diagrams/generated").glob("*.svg")), ids=lambda p: p.stem)
def test_every_approved_diagram_passes_dimensions_connect(svg):
    assert diagram_checks.svg_dimension_problems(diagram_checks.parse(svg.read_text())) == []


def test_split_and_multiply_explain_width_changes_and_per_head_norms_keep_width():
    nodes = {
        "in": "input (4096)",
        "gu": "gate_up: Linear 4096 -> 27392",
        "split": "split: 2 x 13696",
        "act": "SiLU",
        "mul": "multiply",
        "down": "down: Linear 13696 -> 4096",
        "out": "output (4096)",
    }
    edges = [
        ("in", "gu"),
        ("gu", "split"),
        ("split", "act"),
        ("act", "mul"),
        ("split", "mul"),
        ("mul", "down"),
        ("down", "out"),
    ]
    assert diagram_checks.dimension_problems(nodes, edges) == []
    bad = dict(nodes, split="split: 2 x 12000")
    assert diagram_checks.dimension_problems(bad, edges)[0].startswith('"split: 2 x 12000" splits 24000 but is fed')
    heads = {
        "in": "input (1152)",
        "q": "q: Linear 1152 -> 1024",
        "n": "q norm (256)",
        "o": "output projection: 1024 -> 1152",
    }
    assert diagram_checks.dimension_problems(heads, [("in", "q"), ("q", "n"), ("n", "o")]) == []


def test_fused_gate_up_specs_draw_an_explicit_split():
    spec = diagram_spec.build_spec(json.loads((ROOT / "data/models/zai-org__GLM-4-9B-0414.json").read_text()))
    ffn = next(p for k, p in spec["zoom_panels"].items() if "ffn" in k)
    labels = [n["label"] for n in ffn["nodes"]]
    assert "gate_up: Linear 4096 -> 27392" in labels and "split: 2 x 13696" in labels and "multiply" in labels
    assert diagram_checks.spec_dimension_problems(spec) == []


def test_a_spec_whose_widths_do_not_connect_costs_no_call(tmp_path, monkeypatch):
    root = root_with(tmp_path, READY)
    log = []
    monkeypatch.setattr(queue.diagram_gen, "run_model", runner({}, log))
    monkeypatch.setattr(queue, "spec_dimension_problems", lambda spec: ['ffn: "down" takes 1 but is fed 2'])
    summary = queue.run(root, CONFIG, client=None, today=date(2026, 11, 26))
    assert log == [] and summary["calls"] == 0 and all("do not connect" in s["reason"] for s in summary["skipped"])


# ---------------------------------------------------------------- timeouts


def test_a_timeout_gets_the_same_single_logged_retry(tmp_path, monkeypatch):
    import socket

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    answers = [urllib.error.URLError(socket.timeout("timed out")), None]
    waits = []

    def opener(request, timeout):
        answer = answers.pop(0)
        if answer is None:
            return Ok()
        raise answer

    clock = iter(range(1000, 100_000, 100))
    c = Gemini(CONFIG, tmp_path / "ledger.json", opener=opener, clock=lambda: next(clock), wait=waits.append)
    assert c.generate("S", "P", tag={"for": "org/m"})[0] == "<svg/>"
    entries = ledger(tmp_path)
    assert len(entries) == 2 and entries[1]["retry"] == "after a timeout" and gemini.RETRY_WAIT_SECONDS in waits
    answers[:] = [TimeoutError("timed out"), TimeoutError("timed out")]
    with pytest.raises(ProviderError) as error:
        c.generate("S", "P")
    assert error.value.status == "timeout" and len(ledger(tmp_path)) == 4  # one retry, then the run stops


# ---------------------------------------------------------------- spec template versions


def test_v2_template_shows_exact_vocabulary_and_title_rounding_v1_is_unchanged():
    record = json.loads((ROOT / "data/models/deepseek-ai__DeepSeek-V2-Lite.json").read_text())
    v1, v2 = diagram_spec.build_spec(record, "v1"), diagram_spec.build_spec(record, "v2")
    assert diagram_spec.CURRENT_TEMPLATE == "v2"
    assert v1["model"]["summary_line"].startswith("16B parameters") and "Vocabulary: 100K" in diagram_spec.dump(
        v1, record
    )
    assert v2["model"]["summary_line"].startswith("15.7B parameters") and v2["model"]["title_label"].endswith("(15.7B)")
    assert "Vocabulary: 102,400" in diagram_spec.dump(v2, record) and "100K" not in v2["model"]["vocabulary"]


def test_approved_diagrams_keep_their_template_and_are_not_requeued(monkeypatch):
    monkeypatch.setattr(queue, "published_for", lambda root, record: generated.select(record, root))  # undo the stub
    for meta in sorted((ROOT / "diagrams/generated").glob("*.json")):
        record = json.loads((ROOT / "data/models" / meta.name).read_text())
        assert generated.select(record, ROOT) is not None, meta.stem  # still selected under its own template
    plan, _ = queue.plan(
        ROOT, queue.load_state(ROOT / CONFIG["schedule"]["diagrams"]["state"]), CONFIG["schedule"]["diagrams"]
    )
    approved = {json.loads(m.read_text())["model"] for m in (ROOT / "diagrams/generated").glob("*.json")}
    assert not approved & {q["model"] for q in plan}


def test_bot_prs_use_bot_pat_only_for_create_pull_request():
    for name in ("daily.yml", "diagrams.yml"):
        workflow = yaml.safe_load((ROOT / ".github/workflows" / name).read_text())
        steps = [s for job in workflow["jobs"].values() for s in job["steps"]]
        for step in steps:
            uses_pat = "BOT_PAT" in json.dumps(step)
            if "create-pull-request" in step.get("uses", ""):
                assert step["with"]["token"] == "${{ secrets.BOT_PAT || github.token }}", name  # falls back if missing
                bot = "archwatch-bot <41898282+github-actions[bot]@users.noreply.github.com>"
                assert step["with"]["author"] == step["with"]["committer"] == bot, name
            else:
                assert not uses_pat, (name, step.get("name") or step.get("uses"))
    for path in (ROOT / ".github/workflows").glob("*.yml"):
        if path.name not in ("daily.yml", "diagrams.yml"):
            assert "BOT_PAT" not in path.read_text(), path.name


def test_daily_carry_continues_from_the_open_pr_without_losing_newer_main_records(tmp_path):
    ours, theirs = tmp_path / "ours", tmp_path / "theirs"
    for root in (ours, theirs):
        (root / "data/models").mkdir(parents=True)
        (root / "diagrams").mkdir()

    def record(root, stem, analyzed, **extra):
        (root / f"data/models/{stem}.json").write_text(json.dumps(dict(id=stem, analyzed_at=analyzed, **extra)))
        (root / f"data/models/{stem}.yaml").write_text(f"id: {stem}\n")
        (root / f"diagrams/{stem}.svg").write_text(f"<svg>{analyzed}</svg>")

    record(theirs, "new", "2026-12-05")  # processed by the last run, not on main
    record(ours, "same", "2026-11-01")
    record(theirs, "same", "2026-12-05", source_commit="b")  # re-analyzed at a newer commit in the PR
    record(ours, "main_newer", "2026-12-06", source_commit="m")  # merged to main after the PR's run
    record(theirs, "main_newer", "2026-12-01", source_commit="p")
    (ours / "data/seen.json").write_text(
        json.dumps(dict(schema_version=1, models=dict(same={"status": "pending"}, main_newer={"status": "recorded"})))
    )
    (theirs / "data/seen.json").write_text(
        json.dumps(
            dict(
                schema_version=1,
                discovery_errors=["stale"],
                models=dict(
                    new={"status": "ready_for_diagram"},
                    same={"status": "recorded"},
                    main_newer={"status": "review"},
                    waiting={"status": "pending", "attempts": 1},
                ),
            )
        )
    )
    record(ours, "retried", "2026-12-06")  # merged to main from another PR; the open PR has no record of it
    seen = json.loads((ours / "data/seen.json").read_text())
    seen["models"]["retried"] = {"status": "ready_for_diagram"}
    (ours / "data/seen.json").write_text(json.dumps(seen))
    pr_seen = json.loads((theirs / "data/seen.json").read_text())
    pr_seen["models"]["retried"] = {"status": "review"}  # stale: from before that record existed
    (theirs / "data/seen.json").write_text(json.dumps(pr_seen))
    result = carry.carry_daily(theirs, ours)
    assert result == dict(
        records_taken=2, records_kept_from_main=1, records_only_on_main=1, seen_added=2, seen_updated=1
    )
    assert json.loads((ours / "data/models/new.json").read_text())["analyzed_at"] == "2026-12-05"
    assert (ours / "diagrams/new.svg").exists() and (ours / "data/models/new.yaml").exists()
    assert json.loads((ours / "data/models/same.json").read_text())["source_commit"] == "b"
    assert json.loads((ours / "data/models/main_newer.json").read_text())["source_commit"] == "m"
    seen = json.loads((ours / "data/seen.json").read_text())
    assert seen["models"] == dict(
        new={"status": "ready_for_diagram"},
        same={"status": "recorded"},
        main_newer={"status": "recorded"},  # main's record is newer, so main's state stays
        waiting={"status": "pending", "attempts": 1},
        retried={"status": "ready_for_diagram"},
    )
    assert "discovery_errors" not in seen  # the run recomputes these


def test_daily_workflow_carries_the_open_pr_before_the_watcher_runs():
    steps = yaml.safe_load((ROOT / ".github/workflows/daily.yml").read_text())["jobs"]["run"]["steps"]
    names = [s.get("name", "") for s in steps]
    carry_step = names.index("Carry its unmerged state")
    assert "--kind daily" in steps[carry_step]["run"]
    assert carry_step < names.index("Analyze watched models")
    assert carry_step < names.index("Discover or process Hub candidates")
    checkout = steps[carry_step - 1]
    assert checkout["with"]["ref"] == "daily-update" and checkout["with"]["persist-credentials"] is False


def test_ledger_merge_never_collapses_identical_entries():
    a, b = dict(time=1, model="m"), dict(time=2, model="m", note="correction")
    assert carry.merge_ledger([a, b, b, b], [a, b]) == [a, b, b, b]  # three identical corrections stay three
    assert carry.merge_ledger([a], [a, b, b]) == [a, b, b]
    assert carry.merge_ledger([], []) == []


def test_a_run_that_changed_nothing_opens_no_pr():
    steps = yaml.safe_load((ROOT / ".github/workflows/diagrams.yml").read_text())["jobs"]
    steps = [s for job in steps.values() for s in job["steps"]]
    names = [s.get("name", "") for s in steps]
    work = steps[names.index("Anything to propose")]
    pr = next(s for s in steps if "create-pull-request" in s.get("uses", ""))
    assert steps.index(work) < steps.index(pr)
    assert "steps.work.outputs.changed == 'true'" in pr["if"]
    for path in ("data/gemini-requests.json", "data/generated-diagrams", "diagrams/generated", '.get("models")'):
        assert path in work["run"]  # calls, outputs or model state; the run log alone does not count


def test_gpt_oss_router_named_mlp_router_builds_a_spec_with_its_expert_count():
    from archwatch import diagram_checks, diagram_spec

    record = json.loads((ROOT / "data/models/openai__gpt-oss-20b.json").read_text())
    spec = diagram_spec.build_spec(record, diagram_spec.CURRENT_TEMPLATE)
    spec = spec if isinstance(spec, dict) else yaml.safe_load(spec)
    labels = [n["label"] for n in spec["zoom_panels"]["moe"]["nodes"]]
    assert "router: 32 experts, top 4" in labels and "4 experts: 2880 -> 2880 -> 2880" in labels
    assert diagram_checks.spec_dimension_problems(spec) == []


def test_request_timeout_leaves_room_for_the_slowest_successful_diagram_call():
    config = yaml.safe_load((ROOT / "config/providers.yaml").read_text())
    slowest = max(
        json.loads(p.read_text()).get("elapsed_seconds") or 0
        for p in (ROOT / "data/generated-diagrams").glob("*/*/v*.metadata.json")
    )
    assert config["request_timeout_seconds"] >= 2 * slowest  # a slow healthy answer must not be cut off


def test_a_box_edge_through_text_is_caught_but_text_inside_its_box_is_not():
    from archwatch.diagram_checks import browser_checks

    settings = yaml.safe_load((ROOT / "config/providers.yaml").read_text())["diagram_gen"]

    def svg(caption_y):
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 200" width="400" height="200">'
            '<rect x="0" y="0" width="400" height="200" fill="white"/>'
            '<rect x="150" y="60" width="100" height="36" fill="white" stroke="#333" stroke-width="1.5"/>'
            '<text x="200" y="83" font-size="14" text-anchor="middle">input (1024)</text>'
            f'<text x="40" y="{caption_y}" font-size="14">16 query heads, 8 key/value heads, head size 128</text>'
            "</svg>"
        )

    crossing = browser_checks(svg(100), settings)["no_box_edge_through_text"]  # caption runs into the box
    clear = browser_checks(svg(160), settings)["no_box_edge_through_text"]  # caption well below it
    assert not crossing["passed"] and "head size 128" in crossing["problems"][0]
    assert clear["passed"]


def test_the_diagram_model_is_a_configured_free_model():
    config = yaml.safe_load((ROOT / "config/providers.yaml").read_text())
    model = config["models"]["diagram"]
    assert model["id"] == "gemini-3.6-flash" and model["free"] is True and model["rpd"] == 20
