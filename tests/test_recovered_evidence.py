"""Phase 6A evidence recovery: exact-revision tensor inventories, checked independently and against the catalog.

Inputs are the fixture folders written by `tools/reader_candidate.py refresh` for its RECOVERY pins. Licensed files
are not stored; `tools/reader_candidate.py fetch-sources` downloads them by checksum before these tests run.
"""

import copy
import gzip
import hashlib
import json
import shutil
import sys
import urllib.error
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "reader"), str(ROOT / "tools")]

import reader_candidate as rc  # noqa: E402

pytestmark = pytest.mark.evidence

from archwatch import hub  # noqa: E402
from hybrid_oracle import inventory  # noqa: E402

CATALOG = {m["id"]: m for m in yaml.safe_load((ROOT / "reader/catalog/archwatch.yaml").read_text())["models"]}
RECOVERED = ("LiquidAI/LFM3-1.7B-Base", "moonshotai/Kimi-K3", "moonshotai/Kimi-K3.1-Pro")  # no inventory before 6A
DIAGRAM = {mid: rev for mid, rev in rc.RECOVERY if mid in RECOVERED and CATALOG[mid]["revision"] == rev}


def evidence(mid, rev):
    return json.loads(rc.read_file(mid, rev, "config.json")), rc.headers(mid, rev)


_CACHE = {}


def checked(mid, rev):
    if (mid, rev) not in _CACHE:
        pair = evidence(mid, rev)
        _CACHE[mid, rev] = pair + (inventory(*pair),)
    return _CACHE[mid, rev]


def expanded(entry):
    return [k for group in entry["architecture"]["schedule"] for _ in range(group["repeat"]) for k in group["pattern"]]


def test_recovery_pins_are_the_exact_catalog_revisions():
    assert set(DIAGRAM) == set(RECOVERED)
    kimi = "moonshotai/Kimi-K3.1-Pro"
    parent = (kimi, "80aff651e9b2d2f5b9f70f92a0a7a77054418e16")
    assert parent in rc.RECOVERY
    assert (kimi, DIAGRAM[kimi]) != parent
    for mid, rev in rc.RECOVERY:
        if (mid, rev) != parent:
            assert rev == CATALOG[mid]["revision"] == CATALOG[mid]["reader"]["source_commit"]
    for mid, rev in rc.RECOVERY:
        info = json.loads((rc.folder(mid, rev) / "repo_info.json").read_text())
        assert info["sha"] == rev and len(rev) == 40
    assert not [p for p in rc.check_manifests() if any(p.startswith(m) for m, _ in rc.RECOVERY)]


def test_every_base_catalog_checkpoint_has_portable_evidence():
    """No retained base-catalog diagram depends on an uncommitted cache: each has a fixture at its exact revision."""
    import release_policy  # noqa: PLC0415

    retained = set(release_policy.release()["models"])
    hybrid = yaml.safe_load((ROOT / "reader/evidence/hybrid-review.yaml").read_text())
    for mid, entry in CATALOG.items():
        assert mid in retained
        if mid in hybrid:  # reviewed hybrid inputs: committed gz files pinned by sha256
            folder = ROOT / "reader/checks/fixtures/hybrid" / mid.replace("/", "__")
            assert hybrid[mid]["revision"] == entry["revision"]
            for name, digest in hybrid[mid]["inputs"].items():
                assert hashlib.sha256(gzip.decompress((folder / (name + ".gz")).read_bytes())).hexdigest() == digest
            continue
        manifest = json.loads((rc.folder(mid, entry["revision"]) / "MANIFEST.json").read_text())
        assert manifest["checkpoint"] == f"{mid}@{entry['revision']}" and "tensors.json.gz" in manifest["files"]


@pytest.mark.parametrize("mid", sorted(DIAGRAM))
def test_independent_inventory_reproduces_the_catalog(mid):
    rev = DIAGRAM[mid]
    config, headers, found = checked(mid, rev)
    reader = CATALOG[mid]["reader"]
    assert found["total"] == reader["params"]["total"]
    assert found["mtp"] == 0 and not reader["params"]["mtp"]  # no multi-token prediction weights are stored
    assert found["active"] == reader["params"]["active"]
    if found["active"] is not None:
        assert found["active_non_embedding"] == reader["params"]["active_non_embedding"]
    schedule = [{"conv": "short_conv"}.get(k, k) for k in found["schedule"]]
    assert schedule == expanded(CATALOG[mid])
    arch = CATALOG[mid]["architecture"]
    assert arch["num_layers"] == len(schedule) and found["embedding"] == arch["vocab_size"] * arch["hidden_size"]
    index = rc.read_file(mid, rev, "model.safetensors.index.json") if "Kimi" in mid else None
    if index:  # the shard index names exactly the tensors whose headers were read
        assert set(json.loads(index)["weight_map"]) == set(headers)


def test_kimi_k31_revisions_are_architecturally_equivalent():
    mid = "moonshotai/Kimi-K3.1-Pro"
    a, b = (rev for m, rev in rc.RECOVERY if m == mid)
    for name in ("config.json", "README.md", "configuration_kimi_k3.py", "model.safetensors.index.json"):
        assert rc.read_file(mid, a, name) == rc.read_file(mid, b, name), name
    assert rc.headers(mid, a) == rc.headers(mid, b)
    files = [json.loads((rc.folder(mid, r) / "repo_info.json").read_text())["files"] for r in (a, b)]
    assert files[0] == files[1] and "modeling_kimi_k3.py" not in files[0]  # no implementation at either revision


# ---------------------------------------------------------------- negative cases: every one must fail closed


def mutate(mid, change):
    config, headers, _ = checked(mid, DIAGRAM[mid])
    config, headers = copy.deepcopy(config), dict(headers)
    change(config, headers)
    return config, headers


def test_wrong_tensor_dimension_is_rejected():
    def change(config, headers):
        k = "model.layers.0.feed_forward.w1.weight"
        headers[k] = {**headers[k], "shape": [7681, 2048]}

    with pytest.raises(ValueError, match="feed_forward.w1"):
        inventory(*mutate("LiquidAI/LFM3-1.7B-Base", change))


def test_missing_and_truncated_inventories_are_rejected(tmp_path):
    def drop_layer(config, headers):
        for k in [k for k in headers if k.startswith("model.layers.23.")]:
            del headers[k]

    with pytest.raises(ValueError, match="do not cover"):
        inventory(*mutate("LiquidAI/LFM3-1.7B-Base", drop_layer))

    def drop_expert(config, headers):
        for k in [k for k in headers if ".layers.5.block_sparse_moe.experts.7." in k]:
            del headers[k]

    with pytest.raises(ValueError, match="routed experts stored"):
        inventory(*mutate("moonshotai/Kimi-K3", drop_expert))
    blob = (rc.folder("LiquidAI/LFM3-1.7B-Base", DIAGRAM["LiquidAI/LFM3-1.7B-Base"]) / "tensors.json.gz").read_bytes()
    with pytest.raises((EOFError, gzip.BadGzipFile, ValueError)):
        json.loads(gzip.decompress(blob[: len(blob) // 2]))


def test_unsupported_quantization_is_rejected():
    def fp8(config, headers):
        config["text_config"]["quantization_config"]["format"] = "float-quantized"

    with pytest.raises(ValueError, match="unsupported quantization"):
        inventory(*mutate("moonshotai/Kimi-K3", fp8))

    def packed(config, headers):
        k = "model.layers.0.conv.in_proj.weight"
        headers[k] = {**headers[k], "dtype": "U8"}

    with pytest.raises(ValueError, match="unsupported quantization"):
        inventory(*mutate("LiquidAI/LFM3-1.7B-Base", packed))

    def scales(config, headers):
        k = "language_model.model.layers.9.block_sparse_moe.experts.0.w2.weight_scale"
        headers[k] = {**headers[k], "shape": [3584, 48]}

    with pytest.raises(ValueError, match="scales do not match"):
        inventory(*mutate("moonshotai/Kimi-K3", scales))


def test_mtp_weights_are_never_folded_into_the_main_model():
    def mtp(config, headers):
        headers["language_model.model.mtp.0.proj.weight"] = {"dtype": "BF16", "shape": [7168, 14336]}

    with pytest.raises(ValueError, match="multi-token prediction"):
        inventory(*mutate("moonshotai/Kimi-K3", mtp))


def test_conflicting_architecture_evidence_is_rejected():
    def layers(config, headers):
        lin = config["text_config"]["linear_attn_config"]
        lin["full_attn_layers"][0], lin["kda_layers"][3] = lin["kda_layers"][3], lin["full_attn_layers"][0]

    with pytest.raises(ValueError):
        inventory(*mutate("moonshotai/Kimi-K3", layers))

    def experts(config, headers):
        config["text_config"]["num_experts"] = 895

    with pytest.raises(ValueError):
        inventory(*mutate("moonshotai/Kimi-K3", experts))

    def sliding(config, headers):
        config["layer_types"][0] = "full_attention"  # config says attention where the checkpoint stores a conv

    with pytest.raises(ValueError):
        inventory(*mutate("LiquidAI/LFM3-1.7B-Base", sliding))


def test_corrupt_evidence_checksums_are_detected(tmp_path, monkeypatch):
    mid, rev = "LiquidAI/LFM3-1.7B-Base", DIAGRAM["LiquidAI/LFM3-1.7B-Base"]
    copy_dir = tmp_path / rc.folder(mid, rev).name
    shutil.copytree(rc.folder(mid, rev), copy_dir)
    monkeypatch.setattr(rc, "FIXTURES", tmp_path)
    assert rc.fixture_manifest(mid, rev) == json.loads((copy_dir / "MANIFEST.json").read_text())["files"]
    tensors = copy_dir / "tensors.json.gz"
    tensors.write_bytes(gzip.compress(b"{}", mtime=0))
    assert rc.fixture_manifest(mid, rev) != json.loads((copy_dir / "MANIFEST.json").read_text())["files"]
    downloads = tmp_path / "downloads"
    monkeypatch.setattr(rc, "DOWNLOADS", downloads)
    (downloads / copy_dir.name).mkdir(parents=True)
    (downloads / copy_dir.name / "config.json").write_bytes(b'{"model_type": "lfm3"}')
    with pytest.raises(ValueError, match="pinned sha256"):
        rc.read_file(mid, rev, "config.json")


def test_wrong_revision_and_missing_access_fail_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(hub, "CACHE", tmp_path)

    class Moved:
        def model_info(self, repo, revision=None, files_metadata=False):
            class Info:
                sha = "f" * 40

            return Info()

    with pytest.raises(ValueError, match="resolved"):
        hub.repo_info("moonshotai/Kimi-K3", revision="0" * 40, api=Moved())
    with pytest.raises(ValueError, match="full 40-character"):
        hub.repo_info("moonshotai/Kimi-K3", revision="0352df4")

    with pytest.raises(ValueError, match="full 40-character"):
        hub.repo_info("moonshotai/Kimi-K3", revision="z" * 40)
    cached = tmp_path / "moonshotai__Kimi-K3" / ("0" * 40) / "_revision_info.json"
    cached.write_text(json.dumps({"sha": "f" * 40}))
    with pytest.raises(ValueError, match="cached revision mismatch"):
        hub.repo_info("moonshotai/Kimi-K3", revision="0" * 40)

    def denied(url, headers=None):
        raise urllib.error.HTTPError(url, 401, "gated", {}, None)

    monkeypatch.setattr(hub, "_get", denied)
    with pytest.raises(urllib.error.HTTPError):  # an access failure is an error, never a missing file
        hub.get_text("google/gemma-3-27b-it", "config.json", revision="1" * 40)
    with pytest.raises(urllib.error.HTTPError):
        hub._header("google/gemma-3-27b-it", "model-00001-of-00012.safetensors", "1" * 40)


def test_header_reads_refuse_whole_files(monkeypatch):
    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n=-1):
            return b"\0" * 8

    monkeypatch.setattr(hub.urllib.request, "urlopen", lambda req, timeout=0: Response())
    monkeypatch.setattr(hub, "get_token", lambda: None)
    with pytest.raises(ValueError, match="ignored the byte range"):
        hub._get("https://huggingface.co/x/y/resolve/" + "1" * 40 + "/a.safetensors", {"Range": "bytes=0-7"})
