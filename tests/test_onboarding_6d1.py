"""Phase 6D.1: owner requests resolve to pinned official checkpoints, and the onboarding gap is reproduced offline.

The resolver runs against a fake Hub API. The traces run the unmodified production analysis, admission and
specification code on pinned fixtures with every outbound connection refused: DeepSeek-V3.2 is the acceptance case
and DeepSeek-V3, already released, is the control.
"""

import copy
import datetime as dt
import gzip
import json
import shutil
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "reader")]

import onboard  # noqa: E402
from evidence_status import MissingEvidence  # noqa: E402

from archwatch import hub, weights  # noqa: E402

V32 = ("deepseek-ai/DeepSeek-V3.2", "a7e62ac04ecb2c0a54d736dc46601c5606cf10a6")
V3 = ("deepseek-ai/DeepSeek-V3", "e815299b0bcbac849fa540c768ef21845365c9eb")
FILES = ["config.json", "README.md", "model.safetensors.index.json", "model-00001-of-00002.safetensors"]


# ---------------------------------------------------------------- a fake Hub for the resolver


def repo(id, sha="a" * 40, files=FILES, base=None, relation=None, tags=(), task="text-generation"):
    tag_list = list(tags) + ([f"base_model:{relation}:{base}"] if base and relation else [])
    return dict(id=id, sha=sha, files=files, base=base, relation=relation, tags=tag_list, task=task)


HUB = {
    r["id"]: r
    for r in [
        repo("deepseek-ai/DeepSeek-V3.2", "b" * 40, base="deepseek-ai/DeepSeek-V3.2-Exp-Base", relation="finetune"),
        repo("deepseek-ai/DeepSeek-V3.2-Exp", "c" * 40),
        repo("deepseek-ai/DeepSeek-V3.2-Speciale", "d" * 40),
        repo("nvidia/DeepSeek-V3.2-NVFP4", base="deepseek-ai/DeepSeek-V3.2", relation="quantized"),
        repo("someone/DeepSeek-V3.2-GGUF", files=["model.gguf"]),
        repo("moonshotai/Kimi-K2-Base"),
        repo("moonshotai/Kimi-K2-Instruct"),
        repo("moonshotai/Kimi-K2-Thinking"),
        repo(
            "moonshotai/Kimi-K2-Conflicted",
            base="moonshotai/Kimi-K2-Base",
            relation="finetune",
            tags=["base_model:quantized:moonshotai/Kimi-K2-Base"],
        ),  # fmt: skip
        repo("microsoft/Aion-1.0-Instruct-2.3B"),
        repo("Qwen/Qwen4-35B-A3B", "e" * 40),
        repo("nvidia/Qwen4-35B-A3B-FP4-Local", base="Qwen/Qwen4-35B-A3B", relation="quantized"),
        repo("inclusionAI/Uni-Merge-Qwen4-35B-A3B", base="Qwen/Qwen4-35B-A3B", relation="merge"),
        repo("tencent/Qwen4-35B-A3B-Tuned", base="Qwen/Qwen4-35B-A3B", relation="finetune"),
        repo("thirdparty/Clone-Only-Model-7B"),
        repo("google/no-weights-model", files=["config.json", "model.gguf"]),
        repo("google/no-config-model", files=["model.safetensors"]),
        repo("deepseek-ai/DeepSeek-V3", V3[1]),
    ]
}


class FakeApi:
    def __init__(self):
        self.calls = []

    def list_models(self, search, limit, author=None):
        term = search.casefold().replace("-", "")
        return [
            SimpleNamespace(id=k)
            for k in HUB
            if term in k.casefold().replace("-", "")
            and (author is None or k.split("/")[0].casefold() == author.casefold())
        ][:limit]

    def model_info(self, id, revision=None, files_metadata=False):
        self.calls.append((id, revision))
        r = next(v for k, v in HUB.items() if k.casefold() == id.casefold())  # the Hub ignores capitalisation
        sha = r["sha"]  # the head; a different pinned revision is refused by hub.repo_info, never substituted
        card = {"base_model": r["base"], "base_model_relation": r["relation"]} if r["base"] else {}
        return SimpleNamespace(
            sha=sha, created_at=dt.datetime(2026, 1, 1), last_modified=dt.datetime(2026, 1, 2),
            siblings=[SimpleNamespace(rfilename=f) for f in r["files"]], card_data=card, downloads=1, likes=1,
            pipeline_tag=r["task"], tags=r["tags"], id=r["id"],
        )  # fmt: skip


@pytest.fixture
def ask(monkeypatch, tmp_path):
    monkeypatch.setattr(hub, "CACHE", tmp_path)
    api = FakeApi()
    released = {"deepseek-ai/DeepSeek-V3": V3[1], "moonshotai/Kimi-K2-Instruct": "f" * 40}

    def run(*queries, **kw):
        out = onboard.resolve_many(queries, api=api, released=released, **kw)
        return out[0] if len(out) == 1 else out

    run.api = api
    return run


def test_a_name_pins_the_exact_official_repository(ask):
    r = ask("DeepSeek V3.2")
    assert (r.status, r.repo, r.revision) == ("pinned", "deepseek-ai/DeepSeek-V3.2", "b" * 40)
    assert "first-party finetune of deepseek-ai/DeepSeek-V3.2-Exp-Base" in r.reason
    assert "deepseek-ai/DeepSeek-V3.2-Exp" in r.alternatives and "nvidia/DeepSeek-V3.2-NVFP4" in r.alternatives
    assert not any("GGUF" in a for a in r.alternatives)  # third-party namespaces are never offered


def test_ambiguous_names_ask_for_clarification(ask):
    r = ask("Kimi K2")
    assert r.status == "ambiguous" and r.repo is None
    assert {"moonshotai/Kimi-K2-Base", "moonshotai/Kimi-K2-Instruct", "moonshotai/Kimi-K2-Thinking"} <= set(r.choices)


def test_derivatives_from_other_official_namespaces_are_not_choices(ask):
    r = ask("Qwen4")
    assert (r.status, r.repo) == ("pinned", "Qwen/Qwen4-35B-A3B")


def test_ids_pin_and_never_substitute_a_revision(ask):
    assert ask("deepseek-ai/DeepSeek-V3.2-Exp").revision == "c" * 40
    assert ask("deepseek-ai/DeepSeek-V3.2-Exp@" + "c" * 40).status == "pinned"
    with pytest.raises(ValueError, match="resolved"):
        ask("deepseek-ai/DeepSeek-V3.2-Exp@" + "9" * 40)  # the Hub answers with another sha
    assert ask("deepseek-ai/DeepSeek-V3.2@short").status == "not_found"


@pytest.mark.parametrize(
    "query,status,why",
    [
        ("Totally Made Up Model", "not_found", "no official repository"),
        ("Clone Only Model", "not_found", "third-party"),
        ("microsoft/Aion-1.0-Instruct-2.3B", "excluded", "excluded by decision"),
        ("deepseek-ai/DeepSeek-V3.2-FP8", "derivative", "packaging variant; request deepseek-ai/DeepSeek-V3.2"),
        ("nvidia/DeepSeek-V3.2-NVFP4", "derivative", "packaging variant"),
        ("tencent/Qwen4-35B-A3B-Tuned", "derivative", "finetune of"),
        ("thirdparty/Clone-Only-Model-7B", "unofficial", "not an official publisher"),
        ("google/no-weights-model", "out_of_scope", "no root safetensors"),
        ("google/no-config-model", "out_of_scope", "no root config.json"),
        ("deepseek-ai/DeepSeek-V3", "catalogued", "already in the catalog at this revision"),
        ("moonshotai/Kimi-K2-Instruct", "catalogued", "catalogued at " + "f" * 40),
    ],
)
def test_requests_that_cannot_be_onboarded_say_why(ask, query, status, why):
    r = ask(query)
    assert r.status == status and why in r.reason, r


def test_unofficial_ids_need_an_explicit_override(ask):
    assert ask("thirdparty/Clone-Only-Model-7B", allow_unofficial=True).status == "pinned"


def test_a_batch_keeps_each_checkpoint_once(ask):
    a, b, c = ask("DeepSeek V3.2", "deepseek-ai/DeepSeek-V3.2", "Qwen4")
    assert (a.status, b.status, c.status) == ("pinned", "duplicate", "pinned")


def test_empty_requests_are_refused(ask):
    with pytest.raises(ValueError, match="empty"):
        ask("  ")


# ---------------------------------------------------------------- the offline trace


@pytest.fixture(scope="module")
def traced_v32():
    """Self-contained: the DeepSeek-V3.2 candidate evidence is committed in full (MIT licence)."""
    return onboard.trace(*V32)


@pytest.fixture(scope="module")
def traced_v3():
    """The control needs its licensed sources fetched by checksum (tools/reader_candidate.py fetch-sources)."""
    report, record = onboard.trace(*V3)
    if report["stages"]["evidence"]["status"] != "passed":
        pytest.skip(report["stages"]["evidence"]["error"])
    return report, record


def test_deepseek_v32_uses_the_approved_record(traced_v32):
    """Indexed MLA is released through its pinned specification."""
    report, record = traced_v32
    s = report["stages"]
    assert {k: v["status"] for k, v in s.items()} == {
        "evidence": "passed",
        "analysis": "passed",
        "registry": "unchecked",  # supported; required facts come from config.json alone (the ledger verifies them)
        "claims": "collected",
        "publication": "passed",
        "memory": "passed",
        "admission": "passed",
        "specification": "passed",
        "candidate_v1": "approved_record",
    }
    assert report["blockers"] == []
    assert s["candidate_v1"]["importer"] == "specgen"
    assert s["memory"]["layer_kinds_without_rule"] == [] and s["admission"]["model_type"] == "deepseek_v32"
    assert report["missing_operations"] == {}
    assert report["counts"] == {"params_total": 671_877_944_064, "params_mtp": 13_477_385_728,
                                "params_active": 37_477_143_296, "num_layers": 61}  # fmt: skip


def test_an_empty_review_queue_is_not_verified_behaviour(traced_v32):
    a = traced_v32[0]["stages"]["analysis"]
    assert a["failed_checks"] == []  # nothing failed...
    assert {"dsa_index_topk", "dsa_index_num_heads", "dsa_index_head_dim", "layer_types"} <= set(a["unchecked_claims"])
    assert not set(a["unchecked_claims"]) & set(a["verified_fields"])
    assert a["code_scanned"] == [] and "inference/model.py" in a["implementation_files_not_scanned"]
    assert a["layer_kinds"] == ["indexed_mla"]


def test_the_next_refusal_after_the_adapter_is_the_indexer_fields(traced_v32):
    record = traced_v32[1]
    assert "dsa_index_topk" in onboard.probe_with_family(record, "deepseek_v3")


def test_the_control_passes_every_stage_and_matches_production(traced_v3):
    from specgen import generate

    report, record = traced_v3
    production = {k: v for k, v in report["stages"].items() if k not in ("registry", "claims")}
    assert report["blockers"] == [] and all(v["status"] in ("passed", "replay") for v in production.values())
    # Supported, but the MLA widths come from config.json alone: the registry says so instead of claiming a pass.
    registry = report["stages"]["registry"]
    assert (registry["status"], registry["capability"], registry["evidence"]) == ("unchecked", "supported", "unchecked")
    assert registry["error"] is None
    claims = report["stages"]["claims"]
    assert claims["status"] == "collected" and claims["summary"]["conflicting"] == 0
    assert report["counts"]["params_total"] == 671_026_419_200
    # The trace and the reviewed production record compile to the same Reader specification.
    reviewed = json.loads((ROOT / "reader/checks/fixtures/popular/deepseek-ai__DeepSeek-V3.json").read_text())
    assert generate(record) == generate(reviewed)


def test_the_indexer_is_the_only_parameter_difference():
    def counted(mid, rev):
        h = json.loads(gzip.decompress((onboard.folder_for(mid, rev) / "tensors.json.gz").read_bytes()))
        return weights.count(h, 8, num_layers=61)

    a, b = counted(*V32), counted(*V3)
    per_layer = 8192 * 1536 + 128 * 7168 + 64 * 7168 + 128 + 128  # wq_b, wk, weights_proj, k_norm weight and bias
    assert a["headline_total"] - b["headline_total"] == 61 * per_layer == 851_524_864
    assert a["mtp_params"] - b["mtp_params"] == per_layer


def test_traces_are_offline_and_reproducible(traced_v32, monkeypatch):
    with onboard.offline(), pytest.raises(OSError, match="refused"):
        socket.create_connection(("huggingface.co", 443), timeout=1)
    cache = sorted(p for p in (ROOT / "cache").rglob("*") if "DeepSeek-V3.2" in str(p))
    again, _ = onboard.trace(*V32)
    assert again == traced_v32[0]
    assert sorted(p for p in (ROOT / "cache").rglob("*") if "DeepSeek-V3.2" in str(p)) == cache  # nothing written
    assert hub.CACHE == ROOT / "cache" and hub.get_text.__module__ == "archwatch.hub"


def candidate_copy(tmp_path):
    src = onboard.folder_for(*V32)
    dst = tmp_path / src.name
    shutil.copytree(src, dst)
    return dst


def rewrite_manifest(folder):
    files = {p.name: onboard.rc.sha256(p.read_bytes()) for p in sorted(folder.iterdir()) if p.name != "MANIFEST.json"}
    (folder / "MANIFEST.json").write_text(json.dumps({"checkpoint": "{}@{}".format(*V32), "files": files}))


@pytest.mark.parametrize(
    "damage,message",
    [
        (lambda f: (f / "README.md").unlink() or rewrite_manifest(f), "README.md is neither stored"),
        (lambda f: (f / "config.json").write_text("{}"), "differ from MANIFEST"),
        (
            lambda f: (f / "MANIFEST.json").write_text(json.dumps({"checkpoint": "x/y@" + "0" * 40, "files": {}})),
            "differ from MANIFEST",
        ),
    ],
)
def test_missing_or_tampered_evidence_blocks_the_trace(tmp_path, damage, message):
    folder = candidate_copy(tmp_path)
    damage(folder)
    report, record = onboard.trace(*V32, folder=folder)
    assert record is None and report["stages"]["evidence"]["status"] == "blocked"
    assert message in report["blockers"][0]


def test_a_fixture_for_another_revision_is_refused(tmp_path):
    folder = candidate_copy(tmp_path)
    info = json.loads((folder / "repo_info.json").read_text())
    (folder / "repo_info.json").write_text(json.dumps(dict(copy.deepcopy(info), sha="0" * 40)))
    rewrite_manifest(folder)
    report, _ = onboard.trace(*V32, folder=folder)
    assert "repo_info is for" in report["blockers"][0]


# ---------------------------------------------------------------- independent review findings (Codex, 6D.1)


@pytest.mark.parametrize(
    "query,status,repo",
    [
        ("microsoft/aion-1.0-instruct-2.3b", "excluded", "microsoft/Aion-1.0-Instruct-2.3B"),
        ("MICROSOFT/AION-1.0-INSTRUCT-2.3B", "excluded", "microsoft/Aion-1.0-Instruct-2.3B"),
        ("deepseek-ai/deepseek-v3", "catalogued", "deepseek-ai/DeepSeek-V3"),
        ("qwen/qwen4-35b-a3b", "pinned", "Qwen/Qwen4-35B-A3B"),  # canonical spelling comes from the Hub
    ],
)
def test_capitalisation_never_bypasses_identity_checks(ask, query, status, repo):
    r = ask(query)
    assert (r.status, r.repo) == (status, repo), r


def test_duplicates_are_detected_whatever_the_capitalisation(ask):
    a, b = ask("Qwen/Qwen4-35B-A3B", "qwen/QWEN4-35b-a3b")
    assert (a.status, b.status) == ("pinned", "duplicate")


def test_conflicting_derivative_metadata_is_held(ask):
    r = ask("moonshotai/Kimi-K2-Conflicted")
    assert r.status == "conflicting" and "finetune, quantized" in r.reason
    assert not onboard.first_party(
        {"base_model": "moonshotai/Kimi-K2-Base", "base_model_relation": "finetune",
         "tags": ["base_model:quantized:moonshotai/Kimi-K2-Base"]},
        "Moonshot AI", "finetune", onboard.policies()[0],
    )  # fmt: skip


@pytest.mark.parametrize(
    "checkpoint,why",
    [
        ("microsoft/aion-1.0-instruct-2.3b", "excluded"),
        ("deepseek-ai/DeepSeek-V3", "catalogued"),
        ("thirdparty/Clone-Only-Model-7B", "unofficial"),
        ("nvidia/DeepSeek-V3.2-NVFP4", "derivative"),
    ],
)
def test_pin_refuses_ineligible_checkpoints_before_writing(ask, tmp_path, checkpoint, why):
    rev = HUB[next(k for k in HUB if k.casefold() == checkpoint.casefold())]["sha"]
    released = {"deepseek-ai/DeepSeek-V3": V3[1]}
    with pytest.raises(ValueError, match=why):
        onboard.pin(checkpoint, rev, tmp_path / "pins", api=ask.api, released=released)
    assert not (tmp_path / "pins").exists()


def test_a_failing_analysis_is_a_report_not_a_crash(tmp_path):
    folder = candidate_copy(tmp_path)
    config = json.loads((folder / "config.json").read_text())
    del config["num_hidden_layers"]
    (folder / "config.json").write_text(json.dumps(config))
    rewrite_manifest(folder)
    report, record = onboard.trace(*V32, folder=folder)
    assert record is None
    assert report["stages"]["evidence"]["status"] == "passed" and report["stages"]["analysis"]["status"] == "blocked"
    assert report["blockers"] == [f"analysis: {report['stages']['analysis']['error']}"]
    assert "num_layers" in report["stages"]["analysis"]["error"] or "num_hidden_layers" in report["blockers"][0]


def test_every_stage_runs_offline(monkeypatch):
    seen = []
    real = onboard.candidate_v1_stage

    def spy(mid, rev):
        try:
            socket.create_connection(("huggingface.co", 443), timeout=1)
            seen.append("connected")
        except OSError as error:
            seen.append(str(error))
        return real(mid, rev)

    monkeypatch.setattr(onboard, "candidate_v1_stage", spy)
    onboard.trace(*V32)
    assert seen and "offline trace: refused" in seen[0]


def test_the_control_goes_through_the_real_importer(traced_v3):
    v1 = traced_v3[0]["stages"]["candidate_v1"]
    assert (v1["status"], v1["importer"], v1["error"]) == ("replay", "compile", None)


def test_catalog_revisions_come_from_the_release_inputs():
    import csv

    revisions = onboard.catalog()
    assert sorted(revisions) == json.loads((ROOT / "reader/release.json").read_text())["models"]
    with (ROOT / "docs/architecture-coverage-46.csv").open() as f:
        assert all(r["revision"] in revisions[r["model"]] for r in csv.DictReader(f))


def test_official_repositories_are_found_even_when_copies_flood_the_search(ask, monkeypatch):
    flood = {f"fan{i}/DeepSeek-V3.2-copy-{i}": repo(f"fan{i}/DeepSeek-V3.2-copy-{i}") for i in range(300)}
    monkeypatch.setattr(sys.modules[__name__], "HUB", {**flood, **HUB})  # copies listed first, beyond any page size
    r = ask("DeepSeek V3.2")
    assert (r.status, r.repo) == ("pinned", "deepseek-ai/DeepSeek-V3.2")


def test_production_exclusion_checks_ignore_capitalisation():
    import discovery

    import release_policy

    with pytest.raises(ValueError, match="excluded by catalog policy"):
        release_policy.refuse_excluded(["microsoft/aion-1.0-instruct-2.3b"], "Catalog")
    assert discovery.excluded_by_decision("MICROSOFT/AION-1.0-INSTRUCT-2.3B")
    release_policy.refuse_excluded(["deepseek-ai/DeepSeek-V3"], "Catalog")  # unaffected IDs still pass


# ---------------------------------------------------------------- second review (Codex): importer identity


@pytest.mark.evidence
def test_a_stale_revision_never_borrows_the_approved_replay(tmp_path):
    src = onboard.folder_for(*V3)
    with onboard.pinned_hub(*V3, src):  # raises MissingEvidence unless every pinned analysis file is present
        pass
    stale = "1" * 40
    dst = tmp_path / f"deepseek-ai__DeepSeek-V3@{stale}"
    shutil.copytree(src, dst)
    fetched = onboard.rc.DOWNLOADS / src.name
    shutil.copytree(fetched, onboard.rc.DOWNLOADS / dst.name, dirs_exist_ok=True)  # same pinned bytes, new name
    try:
        info = json.loads((dst / "repo_info.json").read_text())
        (dst / "repo_info.json").write_text(json.dumps(dict(info, sha=stale)))
        files = {p.name: onboard.rc.sha256(p.read_bytes()) for p in sorted(dst.iterdir()) if p.name != "MANIFEST.json"}
        (dst / "MANIFEST.json").write_text(json.dumps({"checkpoint": f"{V3[0]}@{stale}", "files": files}))
        report, _ = onboard.trace(V3[0], stale, folder=dst)
    finally:
        shutil.rmtree(onboard.rc.DOWNLOADS / dst.name, ignore_errors=True)
    v1 = report["stages"]["candidate_v1"]
    assert v1["status"] == "unsupported" and f"not the requested {V3[0]}@{stale}" in v1["error"]
    assert report["stages"]["admission"]["status"] == "unsupported"
    assert any(b.startswith("candidate_v1:") for b in report["blockers"])


def test_identity_stage_is_recorded_even_when_analysis_evidence_is_blocked(tmp_path):
    """9D root cause: an incomplete evidence folder used to end the trace before the importer-identity stage."""
    stale = "1" * 40
    dst = tmp_path / f"deepseek-ai__DeepSeek-V3@{stale}"
    dst.mkdir()
    (dst / "MANIFEST.json").write_text(json.dumps({"checkpoint": f"{V3[0]}@{stale}", "files": {}}))
    report, record = onboard.trace(V3[0], stale, folder=dst)
    assert record is None and report["stages"]["evidence"]["status"] == "blocked"
    v1 = report["stages"]["candidate_v1"]
    assert v1["status"] == "unsupported" and any(b.startswith("candidate_v1:") for b in report["blockers"])


@pytest.mark.parametrize("step", ["build", "compile"])
def test_mismatched_importer_identity_is_refused(monkeypatch, step):
    import replay_adapters

    manifest = {"checkpoint": {"repo": V3[0], "revision": V3[1]}, "review": {"status": "held"}}
    spec = {"models": [{"id": V3[0], "revision": V3[1]}]}
    if step == "build":
        manifest = dict(manifest, checkpoint={"repo": "deepseek-ai/DeepSeek-V3-Base", "revision": V3[1]})
    else:
        spec = {"models": [{"id": V3[0], "revision": "2" * 40}]}
    monkeypatch.setattr(replay_adapters, "importer", lambda mid: (lambda: manifest, lambda text: spec))
    v1 = onboard.candidate_v1_stage(*V3)
    assert v1["status"] == "unsupported" and v1["importer"] == step and "not the requested" in v1["error"]


@pytest.mark.evidence
def test_every_released_model_has_a_verified_importer_route():
    """All 46, including the Llama 3 pilot, import and compile at exactly their released revision."""
    import llama_import

    catalog = onboard.catalog()
    assert llama_import.MID in catalog and len(catalog) == 49
    missing = []
    for mid, revisions in sorted(catalog.items()):
        try:
            results = [onboard.candidate_v1_stage(mid, rev) for rev in sorted(revisions)]
        except MissingEvidence:  # gated Llama config without access
            missing.append(mid)
            continue
        if all((r.get("error") or "").startswith("MissingEvidence:") for r in results if r["status"] == "unsupported") \
                and not any(r["status"] in ("approved_record", "replay") for r in results):  # fmt: skip
            missing.append(mid)
            continue
        assert any(
            r["status"]
            == (
                "approved_record"
                if mid in (V32[0], "Qwen/Qwen4-35B-A3B", "thinkingmachines/Inkling-2-Mini")
                else "replay"
            )
            for r in results
        ), (mid, results)
    if missing:
        raise MissingEvidence(f"{len(missing)} of {len(catalog)} released models lack local evidence: {missing}")


def test_hybrid_models_are_traced_through_their_own_route():
    import hybrid

    mid = "Qwen/Qwen3.6-27B"
    report, record = onboard.trace(mid, hybrid.PINS[mid]["revision"])
    assert record is None and report["blockers"] == []
    assert report["stages"]["evidence"]["status"] == "other_route"
    assert report["stages"]["candidate_v1"]["status"] == "replay"
