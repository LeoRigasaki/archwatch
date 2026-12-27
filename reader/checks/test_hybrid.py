"""Independent layer and state checks, including semantic counterexamples."""

import gzip
import json
import sys
from pathlib import Path

import pytest

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root.parent / "src")]
import hybrid  # noqa: E402
from catalog import compile_model  # noqa: E402


@pytest.mark.parametrize("mid", sorted(hybrid.PINS))
def test_decoder(mid):
    entry = hybrid.admit(hybrid.record(mid), True)
    folder = root / "checks/fixtures/hybrid" / mid.replace("/", "__")
    cfg = json.loads(gzip.decompress((folder / "config.json.gz").read_bytes()))
    t = cfg.get("text_config", cfg)
    h = json.loads(gzip.decompress((folder / "_tensors.json.gz").read_bytes()))
    g = entry["graph"]["hybrid"]
    cache = entry["reader"]["cache"]
    grow = fixed = 0
    assert len(g["layers"]) == t["num_hidden_layers"]
    for i, (a, f) in enumerate(g["layers"]):
        prefix = ("model.language_model." if "model.language_model.norm.weight" in h else "model.") + f"layers.{i}."

        def width(key):
            return h[prefix + key]["shape"][0]

        moe = any(prefix + k in h for k in ("mlp.gate.weight", "block_sparse_moe.gate.weight"))
        assert f == ("experts" if moe else "dense")
        if prefix + "self_attn.kv_b_proj.weight" in h:
            assert a == "full_attention_mla"
            grow += 2 * (width("self_attn.q_proj.weight") + t["v_head_dim"] * t["num_attention_heads"])
        elif prefix + "self_attn.k_proj.weight" in h and prefix + "self_attn.b_proj.weight" not in h:
            assert a == "full_attention"
            grow += 2 * (width("self_attn.k_proj.weight") + width("self_attn.v_proj.weight"))
        else:
            if prefix + "linear_attn.A_log" in h:
                assert a == "linear_attention"
                heads = width("linear_attn.A_log")
                channels, _, kernel = h[prefix + "linear_attn.conv1d.weight"]["shape"]
                vd = width("linear_attn.norm.weight")
                kd = t["linear_key_head_dim"]
            else:
                assert a == "kda_linear"
                heads = width("self_attn.b_proj.weight")
                dim, _, kernel = h[prefix + "self_attn.q_conv1d.weight"]["shape"]
                channels = 3 * dim
                kd = vd = dim // heads
            fixed += 4 * heads * kd * vd + 2 * channels * kernel
    assert (grow, fixed) == (cache["grow"], cache["fixed"])
    assert all(s["nodes"] for s in g["sections"].values())
    with pytest.raises(ValueError):
        hybrid.admit(hybrid.record(mid), False)
    cache["fixed"] += 1
    with pytest.raises(ValueError, match="differ from pinned"):
        compile_model(entry, allow_graph=True)


def test_production_exception_rejects_modified_evidence():
    from release_policy import approved

    mid = next(iter(hybrid.PINS))
    entry = hybrid.admit(hybrid.record(mid), True)
    assert approved(entry)
    assert not approved({**entry, "revision": "0" * 40})
    assert not approved({**entry, "graph": {}})
    assert not approved({**entry, "id": mid + "-copy"})
