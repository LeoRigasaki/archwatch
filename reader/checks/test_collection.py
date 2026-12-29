"""Phase 6C tests use local fixtures only. No gated files or network needed."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "reader"), str(ROOT / "tools")]
import collect_evidence as e  # noqa: E402


def test_complete_lock():
    rows = e.reviewed()
    pins = e.parse(e.LOCK.read_bytes())
    assert set(pins) == {"@".join(k) for k in rows}
    for key, row in rows.items():
        files = pins["@".join(key)]
        assert files["_tensors.json"] == row["headers_sha256"]
        assert files.get("config.json", files.get("params.json")) == row["config_sha256"]
        assert {"README.md", e.SHARDS, *e.code_urls(row)} <= files.keys()
        for sha in files.values():
            e.blob(sha)


def test_plan_by_exact_pair():
    a, b = "a" * 40, "b" * 40
    keys = [("org/a", a), ("org/a", b), ("org/b", a)]
    report = {
        "current": {
            "assessments": [
                dict(id=m, revision=r) for m, r in [*keys, *keys, ("org/x", a), ("org/a", "main"), ("org/a", None)]
            ]
        }
    }
    selected, held = e.plan(report, keys)
    assert selected == keys
    assert len(held) == 3


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example/test.py",
        "https://huggingface.co/other/repo/blob/main/model.py",
        "file:///foo",
        "https://github.com/huggingface/transformers/blob/main/model.py",
    ],
)
def test_untrusted_url(url):
    with pytest.raises(ValueError):
        e.code_urls(dict(model="org/model", revision="a" * 40, implementation_urls=url))


@pytest.mark.parametrize("bad", ["../file", "a" * 63, "0" * 64 + "\n", "A" * 64])
def test_bad_digest(bad):
    with pytest.raises(ValueError):
        e.blob(bad)


def test_duplicate_json():
    with pytest.raises(ValueError, match="Duplicate"):
        e.parse('{"weight_map":{"t":"a","t":"b"}}')


def test_index_and_extra_shard():
    gate = {"y": {"shape": [4], "dtype": "F16"}}
    data = {e.SHARDS: ["m.safetensors", e.GATE], e.INDEX: {"weight_map": {"x": "m.safetensors"}}, e.GATE: gate}
    h = {"x": {}, **gate}
    assert e.check_index(data, h) == 2
    for altered in [{"x": {}}, {**h, "z": {}}, {**h, "y": {}}]:
        with pytest.raises(ValueError):
            e.check_index(data, altered)
    data[e.SHARDS].pop()
    with pytest.raises(ValueError, match="Shard mismatch"):
        e.check_index(data, h)


@pytest.mark.parametrize("names", [[], ["a.safetensors"] * 2, ["../a.safetensors"], ["config.json"]])
def test_shard_list(names):
    with pytest.raises(ValueError):
        e.check_index({e.SHARDS: names}, {})


def test_private_replay(monkeypatch, tmp_path):
    monkeypatch.setattr(e, "STORE", tmp_path)
    monkeypatch.setattr(e, "metadata", lambda row: {"files": ["m.safetensors"]})
    monkeypatch.setattr(e, "fixture", lambda *_: None)
    source = {"config.json": b"{}", e.SHARDS: b'["m.safetensors"]', "_tensors.json": b'{"x":{}}', "README.md": b"card"}
    pins = {name: e.digest(data) for name, data in source.items()}
    row = dict(
        model="org/m",
        revision="a" * 40,
        implementation_urls="",
        config_sha256=pins["config.json"],
        headers_sha256=pins["_tensors.json"],
    )
    monkeypatch.setattr(e, "retrieve", lambda *_: pytest.fail("offline retrieval"))
    with pytest.raises(FileNotFoundError):
        e.replay_files(row, pins)
    monkeypatch.setattr(e, "retrieve", lambda r, key, fetch: source[key])
    e.replay_files(row, pins, collect=True)
    card = e.blob(pins["README.md"])
    assert card.stat().st_mode & 0o077 == 0
    card.write_bytes(b"stale")
    with pytest.raises(ValueError, match="Corrupt"):
        e.replay_files(row, pins)
    with pytest.raises(ValueError, match="Incomplete"):
        e.replay_files(row, {**pins, "unknown": "f" * 64})
    card.unlink()
    source["README.md"] = b"changed"
    with pytest.raises(ValueError, match="Stale"):
        e.replay_files(row, pins, collect=True)
    assert not card.exists()


def test_cache_window_and_unknown():
    facts = dict(layer_types=["sliding_attention", "full_attention"], sliding_window=4, head_dim=8, num_kv_heads=2)
    assert e.cache_math(facts, True) == dict(fixed=0, grow=64, window=3, window_full=192)
    assert e.cache_math(facts, False)["window_full"] == 256
    with pytest.raises(ValueError, match="Unsupported"):
        e.cache_math(dict(layer_types=["future"]), False)


def test_real_counts_and_corruption():
    row = next(r for r in e.reviewed().values() if r["model"] == "Qwen/Qwen3-0.6B-Base")
    data = {name: json.loads(e.fixture(row, name)) for name in ("config.json", "_tensors.json")}
    data[e.SHARDS] = ["model.safetensors"]
    page = dict(
        id=row["model"],
        source_commit=row["revision"],
        params={"total": int(row["params"])},
        layers=["full_attention"] * 28,
        cache=dict(grow=114688, fixed=0, window=0, window_full=0),
    )
    e.validate(row, data, page)
    with pytest.raises(ValueError, match="revision mismatch"):
        e.validate(row, data, {**page, "source_commit": "a" * 40})
    for key, value in [("cache", {**page["cache"], "grow": 0}), ("params", {"total": 0}), ("layers", [])]:
        with pytest.raises(ValueError):
            e.validate(row, data, {**page, key: value})
    with pytest.raises(ValueError, match="Dimension"):
        e.validate({**row, "hidden_size": "1"}, data, page)


def test_locked_index_cannot_disappear():
    rows = e.reviewed()
    lock = e.parse(e.LOCK.read_bytes())
    for key, row in rows.items():
        pins = lock["@".join(key)]
        info = e.metadata(row)
        if info:
            assert e.digest(e.shard_list(info)) == pins[e.SHARDS]
        if e.INDEX in pins:
            with pytest.raises(ValueError, match="Weight index"):
                e.replay_files(row, {k: v for k, v in pins.items() if k != e.INDEX})


def test_consolidated_export():
    files = ["model.safetensors", "consolidated.safetensors", "nested/file.safetensors"]
    assert e.parse(e.shard_list({"files": [*files, e.INDEX]})) == ["model.safetensors"]
    assert e.parse(e.shard_list({"files": files})) == sorted(files[:2])


def test_gate_header_only(monkeypatch):
    row = {"model": "microsoft/Mage-VL", "revision": "a" * 40}

    def header(repo, name, revision):
        assert (repo, name, revision) == (row["model"], e.GATE, row["revision"])
        return {"gate": {"shape": [2], "dtype": "F32", "data_offsets": [0, 8]}}

    monkeypatch.setattr(e.hub, "_header", header)
    with pytest.raises(FileNotFoundError):
        e.retrieve(row, e.GATE, False)
    assert e.parse(e.retrieve(row, e.GATE, True)) == {"gate": {"shape": [2], "dtype": "F32"}}


def test_wrong_remote_revision(monkeypatch, tmp_path):
    monkeypatch.setattr(e.audit, "CACHE", tmp_path)
    monkeypatch.setattr(e.rc, "get", lambda url: b'{"sha":"moved"}')
    row = dict(model="org/m", revision="a" * 40, yaml="hybrid")
    with pytest.raises(ValueError, match="Wrong revision"):
        e.read_source(row, e.SHARDS, True)


def test_recurrent_history():
    f = dict(layer_types=["kda_linear"], linear_attn_num_heads=96, linear_attn_head_dim=128, linear_attn_conv_kernel=4)
    assert e.cache_math(dict(f, model_type="kimi_k3"), False)["fixed"] * 69 == 449372160
    assert e.cache_math(dict(f, model_type="kimi_linear"), False)["fixed"] == 6586368
