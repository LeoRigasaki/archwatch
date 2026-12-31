"""Offline constructor, visit and accounting regressions."""

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import arch_account as ac  # noqa: E402
import arch_generate as gen  # noqa: E402
import arch_ir as ir  # noqa: E402
import arch_visits as visits  # noqa: E402


def test_constructor_dispatch_and_pure_config():
    src = ir.Source(
        {
            "module": """
class C:
    attribute_map={"width":"dim"}
    sizes: list=None
    def __post_init__(self,**kwargs):
        if (opts:=kwargs.get("nested")) is not None:
            self.count=opts.get("count",1)
        if self.sizes is None:
            self.sizes=[i%2 for i in range(self.count)]
        raise AssertionError("never executed")
class A:
    def __init__(self,c):
        dims=(c.dim,c.count)
        self.weight=nn.Parameter(torch.zeros(*dims))
class B(A):pass
class Stack:
    def __init__(self,c:C):
        self.layers=nn.ModuleList()
        table={(0,False):A,(1,False):B}
        for i in range(c.count):
            cls=table[(c.sizes[i],False)]
            self.layers.append(cls(c))
"""
        }
    )
    cfg = ir.config_view(src, {"width": 7, "nested": {"count": 3}}, "Stack")
    stack = ir.Builder(src, cfg).instantiate("Stack", [cfg], {}, "")
    assert [x.cls for x in stack.attrs["layers"]] == ["A", "B", "A"]
    assert ir.params(stack) == 63
    with pytest.raises(ValueError, match="conflicting"):
        ir.make_config(src, {"width": 7, "dim": 9}, "C")


def test_logical_storage():
    row = dict(dtype="U8", shape=[2, 3, 5])
    assert ac.logical(row, "NVFP4") == 60
    with pytest.raises(ValueError):
        ac.logical(row, "unknown")
    assert ac.logical(dict(row, dtype="F8_E4M3"), "MXFP8") == 30
    with pytest.raises(ValueError):
        ac.inventory({"main": {"a": row}, "aux": {"a": row}}, {"a": row})


def test_retention_disagreement():
    code = "self.keys = k[:, :, -self.sliding_window+2:, :]\nself.values = v[:, :, -self.sliding_window+2:, :]"
    assert ac.retention(code) == 2
    with pytest.raises(ValueError):
        ac.retention(code.replace("+2", "+1", 1))


@pytest.fixture
def packet():
    path = ROOT / "build/6d6e4/analysis/packet.yaml"
    if not path.exists():
        pytest.skip("pinned analysis files absent")
    return path


def test_saved_analysis_against_separate_frozen_pack(packet, tmp_path):
    out = tmp_path / "analysis.json"
    gen.main(packet, out, analysis=True)
    doc = json.loads(out.read_text())
    base = packet.parents[1] / "evaluation" / "Inkling-2-Mini"
    numbers = yaml.safe_load((base / "numbers.yaml").read_text())["exact"]
    cache = yaml.safe_load((base / "cache.yaml").read_text())["numbers"]
    sched = yaml.safe_load((base / "schedule.yaml").read_text())
    p = doc["parameters"]
    assert [
        p[k] for k in ("main", "text", "vision", "mtp", "stored", "unique", "routed", "inactive", "padding_rows")
    ] == [
        numbers[k]
        for k in (
            "main_logical_parameters",
            "text_logical_parameters",
            "vision_parameters",
            "mtp_parameters",
            "stored_including_mtp",
            "unique_weights_touched_per_token",
            "routed_experts_all_layers",
            "inactive_experts_per_token",
            "lm_head_padding_rows",
        )
    ]
    assert set(p["extra"].values()) == {numbers["per_extra_pass"]}
    rows = doc["visits"]
    loop = sched["loop"]
    a, b = loop["first"], loop["last"] + 1
    assert [r["layer"] for r in rows] == list(range(a)) + list(range(a, b)) * loop["passes"] + list(
        range(b, sched["physical_layers"])
    )
    assert [r["message"]["final"] for r in rows if r.get("message", {}).get("index") == 0] == [17, 29]
    assert rows[18]["message"]["blocks"] == [11] and rows[30]["message"]["blocks"] == [23]
    c = doc["cache"]
    for size, want in cache["totals_transformers"].items():
        total = c["conv_fixed"]
        for r in rows:
            kv = c["layers"][r["layer"]]["kv"]
            total += kv["rate"] * min(int(size), kv["limit"] or int(size))
        assert total == want
    assert {r["status"] for r in doc["draft_state"]["claims"]} >= {
        "partial",
        "module buffer, reject",
        "in-place update, no additional state",
    }
    _, sources, *_, draft = gen.load(packet)
    draft["state"][0]["shape"] = "[B, 1, K, 9]"
    assert ac.reconcile(doc, draft, next(iter(sources.values())))["missing_sites"]
    out = gen.main(packet, tmp_path / "reader.yaml")  # cross-pass models now lower to Reader YAML
    execution = out["models"][0]["graph"]["hybrid"]["execution"]
    assert [r["visit"] for r in execution["restarts"]] == [18, 30]
    assert [r["previous_blocks"] for r in execution["restarts"]] == [[11], [23]]
    states = execution["cache_states"]
    assert (
        sum(r["per_token_bytes"] * len(r["slots"]) for r in states if r["kind"] == "kv" and r["window"] is None)
        == (out["models"][0]["reader"]["cache"]["grow"])
    )


def test_counterfactual_visits(packet):
    p, s, _, _, raw, *_ = gen.load(packet)
    path = p["draft_source"]

    def run(code):
        src = ir.Source({**s, path: code})
        name = gen.find_root(src, raw)
        cfg = ir.config_view(src, raw, name)
        inst = ir.Builder(src, cfg).instantiate(name, [cfg], {}, "")
        return visits.Visits(src, cfg).trace(visits.sliced_stack(src, inst))

    raw["text_config"]["loop_config"].update(core_start=6, core_end=12, num_passes=2)
    assert len(run(s[path])["visits"]) == 30
    for old, new, reason in [
        (
            "previous_hidden_states = hidden_states",
            "previous_hidden_states = pre_loop_hidden_states",
            "invalid restart or previous pass",
        ),
        (
            "cache_offset=cache_offset,\n                    position_ids",
            "cache_offset=0,\n                    position_ids",
            "overlapping or missing cache slots",
        ),
        ("copy.deepcopy(layer)", "layer", "independent copies"),
    ]:
        assert old in s[path]
        with pytest.raises(ValueError, match=reason):
            run(s[path].replace(old, new))


@pytest.fixture
def replay(packet, tmp_path):
    import hashlib

    def run(transform):
        p = yaml.safe_load(packet.read_text())

        def edit(entry, change):
            path = Path(entry["path"])
            data = change(path.read_text()).encode()
            assert data != path.read_bytes()
            new = tmp_path / path.name
            new.write_bytes(data)
            entry.update(path=str(new), sha256=hashlib.sha256(data).hexdigest())
            if p["draft_source"] == str(path):
                p["draft_source"] = str(new)

        transform(p, edit)
        modified = tmp_path / "repinned.yaml"
        modified.write_text(yaml.safe_dump(p))
        return gen.main(modified, tmp_path / "analysis.json", analysis=True)

    return run


@pytest.mark.parametrize(
    "old,new,reason",
    [
        (
            "key_states, value_states = cache.update",
            "cache_layer_idx = self.layer_idx\n            key_states, value_states = cache.update",
            "KV cache ownership",
        ),
        (
            "cache_layer_idx,\n            state_idx=self.conv_idx",
            "self.layer_idx,\n            state_idx=self.conv_idx",
            "convolution cache ownership",
        ),
        (
            "self.layer_idx + cache_offset,\n            state_idx=self.conv_idx",
            "self.layer_idx,\n            unused=self.layer_idx + cache_offset, state_idx=self.conv_idx",
            "convolution cache ownership",
        ),
        (
            "self.k_message_gate(hidden_states, key_message)",
            "self.k_message_gate(hidden_states, value_message)",
            "missing message gate",
        ),
    ],
)
def test_write_provenance(replay, old, new, reason):
    with pytest.raises(ValueError, match=reason):
        replay(lambda p, edit: edit(p["sources"][0], lambda s: s.replace(old, new)))


def test_storage_follows_data_and_retention(replay):
    def dtype(s):
        return s.replace(
            "hidden_states = hidden_states.float()\n\n        residual = hidden_states\n",
            "residual = hidden_states.float()\n",
        ).replace(
            "hidden_states = hidden_states.float()\n        residual = hidden_states\n",
            "residual = hidden_states.float()\n",
        )

    cache = replay(lambda p, edit: edit(p["sources"][0], dtype))["cache"]
    assert {slot["dtype"] for layer in cache["layers"] for slot in layer["conv"].values()} == {"bfloat16"}
    assert cache["conv_fixed"] == 2555904
    cache = replay(
        lambda p, edit: edit(
            p["cache_source"],
            lambda s: s.replace("-self.conv_kernel_size[state_idx] :", "-(self.conv_kernel_size[state_idx] - 1) :"),
        )
    )["cache"]
    assert cache["conv_fixed"] == 3833856


@pytest.mark.parametrize(
    "suffix,field,value,reason",
    [
        ("w13_weight", "dtype", "F8_E4M3", "expert format"),
        ("w2_weight", "shape", [128, 1152, 1152], "expert layout"),
        ("w2_weight_scale", "dtype", "U8", "expert metadata"),
    ],
)
def test_packed_tensor_contract(replay, suffix, field, value, reason):
    def change(s):
        rows = json.loads(s)
        row = rows["model.llm.layers.2.mlp.experts." + suffix]
        row[field] = value
        if field == "dtype" and suffix == "w13_weight":
            row["shape"][-1] *= 2
        return json.dumps(rows)

    def mutate(p, edit):
        for e in [p["tensors"], p["headers"]["main"]]:
            edit(e, change)

    with pytest.raises(ValueError, match=reason):
        replay(mutate)


def test_variant_history_is_observed(replay):
    def variant(s):
        return s.replace("block_states", "history").replace("num_pre_loop_blocks + 1 :", "num_pre_loop_blocks :")

    rows = replay(lambda p, edit: edit(p["sources"][0], variant))["visits"]
    assert rows[18]["message"]["blocks"] == (5, 11)
