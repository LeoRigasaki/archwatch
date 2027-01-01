"""Kimi-K3 stores KDA A_log as [128]; its pinned modelling code allocates [96]. Recorded, held, never generalised.

Inputs are the checksum-pinned config, header inventory and modelling source (tools/reader_candidate.py
fetch-sources). The source is read as text; nothing downloaded is executed.
"""

import copy
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "reader"), str(ROOT / "tools")]

import reader_candidate as rc  # noqa: E402

import implementation_conflicts as ic  # noqa: E402
from hybrid_oracle import inventory  # noqa: E402

pytestmark = pytest.mark.evidence

MID, REV = "moonshotai/Kimi-K3", "0352df43ab9ad7b90c37b473adbcdda2d4a7a66b"
CHECKPOINT = f"{MID}@{REV}"
SOURCE = "modeling_kimi_linear.py"
PUBLISHED_TOTAL = 2_779_931_837_184


@pytest.fixture(scope="module")
def pinned():
    config = json.loads(rc.read_file(MID, REV, "config.json"))
    source = rc.read_file(MID, REV, SOURCE)
    return config, rc.headers(MID, REV), source.decode() if isinstance(source, bytes) else source


def test_the_conflict_is_reproduced_from_pinned_bytes_and_recorded_exactly(pinned):
    config, headers, source = pinned
    found = ic.kda_a_log(config, headers, source, SOURCE)
    assert [(f["stored"], f["implementation"], f["layers"]) for f in found] == [([128], [96], 69)]
    (entry,) = ic.check(CHECKPOINT, found)
    assert entry["params_effect"] == -2208 and entry["counted"] == "stored" and entry["published"] == "unchanged"
    # The two claims are separate: stored tensors agree with the config and are counted as stored...
    lin = config["text_config"]["linear_attn_config"]
    assert entry["stored"] == [lin["head_dim"]] and entry["implementation"] == [lin["num_heads"]]
    found_total = inventory(config, headers)["total"]
    assert found_total == PUBLISHED_TOTAL
    # ...and the published total would move by exactly params_effect under the implementation shape.
    catalog = {m["id"]: m for m in yaml.safe_load((ROOT / "reader/catalog/archwatch.yaml").read_text())["models"]}
    assert catalog[MID]["reader"]["params"]["total"] == PUBLISHED_TOTAL
    assert catalog[MID]["revision"] == REV


def test_unexpected_stored_shapes_fail(pinned):
    config, headers, source = pinned
    for shape in ([96], [64], [1, 1, 96, 1]):
        changed = copy.deepcopy(headers)
        for k in changed:
            if k.endswith(".self_attn.A_log"):
                changed[k]["shape"] = shape
        with pytest.raises(ValueError, match="A_log"):  # the stored-shape oracle stays strict
            inventory(config, changed)
        if shape == [96]:  # agreeing with the code would still differ from the record: review, not silent acceptance
            with pytest.raises(ic.ConflictError, match="differ"):
                ic.check(CHECKPOINT, ic.kda_a_log(config, changed, source, SOURCE))
    one = copy.deepcopy(headers)
    one[next(k for k in one if k.endswith(".self_attn.A_log"))]["shape"] = [96]
    with pytest.raises(ic.ConflictError, match="one shape"):
        ic.kda_a_log(config, one, source, SOURCE)


def test_a_changed_source_or_record_fails(pinned, monkeypatch, tmp_path):
    config, headers, source = pinned
    fixed = source.replace("torch.empty(\n            self.num_heads,", "torch.empty(\n            self.head_dim,")
    assert fixed != source
    with pytest.raises(ic.ConflictError, match="differ"):  # conflict no longer reproduced
        ic.check(CHECKPOINT, ic.kda_a_log(config, headers, fixed, SOURCE))
    with pytest.raises(ic.ConflictError, match="exactly once"):
        ic.kda_a_log(config, headers, source.replace("self.A_log = torch.nn.Parameter", "self.A_log = make("), SOURCE)
    with pytest.raises(ic.ConflictError, match="differ"):  # any edit to the pinned file changes its sha256
        ic.check(CHECKPOINT, ic.kda_a_log(config, headers, source + "\n", SOURCE))
    record = yaml.safe_load(ic.REGISTRY.read_text())
    record["conflicts"][CHECKPOINT][0]["implementation"] = [100]
    tampered = tmp_path / "conflicts.yaml"
    tampered.write_text(yaml.safe_dump(record))
    monkeypatch.setattr(ic, "REGISTRY", tampered)
    with pytest.raises(ic.ConflictError, match="params_effect"):
        ic.check(CHECKPOINT, ic.kda_a_log(config, headers, source, SOURCE))


def test_no_general_exception_exists(pinned):
    config, headers, source = pinned
    found = ic.kda_a_log(config, headers, source, SOURCE)
    for other in (
        "moonshotai/Kimi-K3@" + "0" * 40,  # another revision of the same model
        "moonshotai/Kimi-K3.1-Pro@c51ef0766d2cef8b78c972f97710245f9866c939",  # same shapes, no pinned implementation
        "moonshotai/Kimi-Linear-48B-A3B-Base@3b171c17bfc4ee348599b6781a2ca8715c21c8dc",
    ):
        with pytest.raises(ic.ConflictError, match="differ"):
            ic.check(other, found)
    with pytest.raises(ic.ConflictError, match="exact checkpoint"):
        ic.check(MID, found)
    assert set(yaml.safe_load(ic.REGISTRY.read_text())["conflicts"]) == {CHECKPOINT}


def test_the_whole_registry_is_validated_on_every_read(pinned, monkeypatch, tmp_path):
    config, headers, source = pinned
    found = ic.kda_a_log(config, headers, source, SOURCE)
    record = yaml.safe_load(ic.REGISTRY.read_text())
    for key in ("moonshotai/*", "moonshotai/Kimi-K3", "moonshotai/Kimi-K3@main"):
        widened = copy.deepcopy(record)
        widened["conflicts"][key] = record["conflicts"][CHECKPOINT]
        path = tmp_path / "conflicts.yaml"
        path.write_text(yaml.safe_dump(widened, allow_unicode=True))
        monkeypatch.setattr(ic, "REGISTRY", path)
        with pytest.raises(ic.ConflictError, match="not an exact checkpoint"):
            ic.check(CHECKPOINT, found)  # even the valid checkpoint is refused while the file is malformed


def test_the_conflict_holds_the_replayed_record():
    import replay_adapters as a

    manifest = a.import_candidate(MID)
    assert manifest["review"]["status"] == "held"
    assert ic.holds(CHECKPOINT)[0] in manifest["review"]["holds"]
    assert a.project(manifest)[1]["params_total"] == PUBLISHED_TOTAL
