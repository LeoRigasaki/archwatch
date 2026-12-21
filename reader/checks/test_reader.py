"""Use real repository records without adding demonstration models to the approved catalog."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from admission import compile_record  # noqa: E402
from build import load, render, validate  # noqa: E402
from discover import scan  # noqa: E402


def example():
    return json.loads((ROOT.parent / "data/models/Qwen__Qwen3-0.6B-Base.json").read_bytes())


def test_repeatable():
    data, drawing = load("profiles"), load("diagrams")
    assert len(data["models"]) == 25
    assert render(data, drawing) == render(load("profiles"), load("diagrams"))


def test_replay_real_record():
    d = load("diagrams")
    model, compiled = compile_record(example(), d)
    prior = next(x for x in d["models"] if x["id"] == model["id"])
    assert prior["p"] == compiled["p"]
    assert prior["sha"] == compiled["sha"]
    assert "traces" not in compiled and model["bench"] == []
    assert model["cache"]["grow"] == 114688


def test_candidate_and_quarantine(tmp_path):
    r = example()
    # Synthetic ID only for the isolated candidate test. No external calls.
    r["id"] = "fixture/known"
    (tmp_path / "known.json").write_text(json.dumps(r))
    r["id"] = "fixture/unknown"
    r["config_coverage"]["unconsumed"].append("novel_attention_route")
    (tmp_path / "novel.json").write_text(json.dumps(r))
    out = tmp_path / "out"
    report = scan(tmp_path, out)
    assert len(report["ready"]) == len(report["review"]) == 1
    assert "Unrecognized" in report["review"][0]["reason"]
    html = (out / "candidate.html").read_text()
    assert "fixture/known" in html and "fixture/unknown" not in html
    (tmp_path / "known.json").unlink()
    scan(tmp_path, out)
    assert not (out / "candidate.html").exists()


def test_unknown_real_architecture(tmp_path):
    r = json.loads((ROOT.parent / "data/models/nvidia__NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16.json").read_bytes())
    with pytest.raises(ValueError, match="latent_recurrent"):
        compile_record(r, load("diagrams"))


def test_wrong_weights():
    r = example()
    for values in [r["published"], {c["field"]: c["value"] for c in r["checks"]}]:
        values["block_shapes"]["mixers"]["full_attention"]["tensors"]["self_attn.q_proj.weight"][0] += 1
    with pytest.raises(ValueError, match="Checkpoint tensor"):
        compile_record(r, load("diagrams"))


@pytest.mark.parametrize("change", ["vision", "decoder", "gate", "ffn", "cache", "duplicate", "novel"])
def test_corrupt_catalog(change):
    data, d = load("profiles"), load("diagrams")
    muse = d["models"][-1]
    if change == "duplicate":
        d["models"].append(muse)
    elif change == "vision":
        muse["vision"]["p"]["layer_types"].reverse()
    elif change == "decoder":
        muse["p"]["layer_types"].reverse()
        data["models"][-1]["layers"].reverse()
    elif change == "gate":
        muse["p"]["block_shapes"]["mixers"]["full_attention"]["tensors"]["self_attn.gate_proj.weight"].reverse()
    elif change == "ffn":
        muse["p"]["block_shapes"]["ffns"][0]["tensors"]["mlp.up_proj.weight"].reverse()
    elif change == "cache":
        data["models"][-1]["cache"]["grow"] += 1
    else:
        muse["p"]["layer_types"][0] = "unsupported"
        muse["p"]["layer_type_counts"]["unsupported"] = 1
        muse["p"]["layer_type_counts"]["sliding_attention"] -= 1
    with pytest.raises(ValueError):
        validate(data, d)
