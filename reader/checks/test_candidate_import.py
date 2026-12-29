"""The isolated Llama importer must fail closed before any production output is considered."""

import copy
import sys
from pathlib import Path

import pytest
import yaml
from jsonschema import ValidationError

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "reader"), str(ROOT / "tools")]
import candidate_import as common  # noqa: E402
import llama_import as llama  # noqa: E402
import specgen  # noqa: E402


@pytest.fixture
def candidate(request):
    if request.config.getoption("--public-reader"):
        pytest.skip("Llama config requires gated evidence")
    return llama.import_candidate()


def test_llama_yaml_matches(candidate):
    assert candidate["counts"] == dict(
        policy=2, total=8030261248, embedding=525336576, active=7504924672, mtp=0, evidence=["headers"]
    )
    decoder = candidate["components"][1]
    a = decoder["operations"][0]["dimensions"]
    assert (decoder["layers"], a["heads"], a["kv_heads"], a["head_dim"]) == (32, 32, 8, 128)
    assert decoder["layers"] * a["cache_bytes_per_token"] == 131072
    actual = common.compile_candidate(yaml.safe_dump(candidate))
    assert specgen.dump(actual) == specgen.dump(specgen.generate(llama.load_record()))


@pytest.mark.parametrize(
    "path,value,reason",
    [
        ("components.1.operations.0.dimensions.head_dim", 64, "components"),
        ("components.1.operations.0.tensors.self_attn/k_proj/weight.0", 512, "components"),
        ("components.1.operations.0.dimensions.cache_bytes_per_token", 2048, "components"),
        ("components.1.operations.0.inputs", ["ffn"], "cycle"),
        ("components.1.operations.0.mechanism", "unknown", "components"),
        ("components.1.operations.1.evidence", ["missing"], "Unknown operation evidence"),
        ("components.1.schedule.0.repeat", 31, "Schedule length"),
        ("components.1.schedule.0.pattern.0.0", "other", "Unknown scheduled"),
        ("components.1.operations.1.id", "attn", "Duplicate ID"),
        ("checkpoint.revision", "0" * 40, "checkpoint"),
        ("counts.total", 8030261247, "counts"),
        ("evidence.0.sha256", "0" * 64, "evidence"),
        ("review.status", "draft", "not ready"),
        ("components.2.operations.0.inputs", ["unknown.out"], "Unknown operation input"),
        ("adapter", "unregistered", "Unsupported adapter"),
    ],
)
def test_reject_mutations(candidate, path, value, reason):
    target = candidate
    keys = [int(k) if k.isdigit() else k.replace("/", ".") for k in path.split(".")]
    for k in keys[:-1]:
        target = target[k]
    target[keys[-1]] = value
    common.VALIDATOR.validate(candidate)
    with pytest.raises(ValueError, match=reason):
        common.compile_candidate(yaml.safe_dump(candidate))


def test_duplicate_and_stale_replacements(candidate):
    candidate["checkpoint"]["replaces"] = llama.REV
    base = {llama.MID: llama.REV}
    common.check_batch([candidate], base)
    with pytest.raises(ValueError, match="Duplicate candidate"):
        common.check_batch([candidate, copy.deepcopy(candidate)], base)
    with pytest.raises(ValueError, match="Invalid replacement"):
        common.check_batch([candidate], {llama.MID: "0" * 40})


def test_untrusted_yaml():
    with pytest.raises(ValueError, match="Duplicate YAML"):
        common.compile_candidate("version: 1\nversion: 2")
    with pytest.raises(ValidationError):
        common.compile_candidate("version: 1\nreview: {status: approved}")


def test_tampered_source(tmp_path):
    path = tmp_path / "config.json"
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        llama.checked(path, "0" * 64)
