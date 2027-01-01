"""Phase 6E.0 M2: the evidence-to-packet builder on synthetic, renamed and hostile ledgers (offline, no publisher
code is run), plus the three proving checkpoints when their local evidence is present."""

import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import evidence_ledger as ledgers  # noqa: E402
import packet_builder as pb  # noqa: E402
import synthetic_models as sm  # noqa: E402
from evidence_status import MissingEvidence  # noqa: E402

TREV, CREV, RREV = "a" * 40, "b" * 40, "c" * 40


def lib(prefix):
    low = prefix.lower()
    model = sm.modeling(prefix)
    model = model.replace("import torch\n", f"import torch\n\nfrom ...cache_utils import DynamicCache\n"
                                            f"from ..auto import AutoModel\nfrom .configuration_{low} import "
                                            f"{prefix}Config\n", 1)  # fmt: skip
    model += (f"\n\nclass {prefix}ForConditionalGeneration(nn.Module):\n"
              f"    def __init__(self, config: {prefix}Config):\n        super().__init__()\n"
              f"        self.language_model = {prefix}ForCausalLM(config)\n"
              f"        self.vision = AutoModel.from_config(config.vision_config)\n\n"
              f"    def forward(self, input_ids):\n        return self.language_model(input_ids)\n")  # fmt: skip
    config = (f"class PreTrainedConfig:\n    pass\n\n\nclass {prefix}Config(PreTrainedConfig):\n"
              f"    model_type = \"{low}\"\n    hidden_size: int = 64\n")  # fmt: skip
    vision_cfg = f'class {prefix}VisionConfig:\n    model_type = "{low}_vision"\n    width: int = 32\n'
    vision = (f"from torch import nn\n\nfrom .configuration_{low}_vision import {prefix}VisionConfig\n\n\n"
              f"class {prefix}VisionModel(nn.Module):\n    config: {prefix}VisionConfig\n\n"
              f"    def __init__(self, config):\n        super().__init__()\n        self.proj = nn.Linear(4, 4)\n\n"
              f"    def forward(self, x):\n        return self.proj(x)\n")  # fmt: skip
    cache = "class DynamicCache:\n    def update(self, k, v, layer):\n        return k, v\n"
    mapping = f'mapping = {{}}\nmapping["{low}"] = [("model.", "language_model.model.")]\n'
    return model, config, vision_cfg, vision, cache, mapping


def synthetic(root, prefix="Toy", *, rename_files=False, config_extra=None):
    """Write a synthetic checkpoint ledger under ``root`` (an authorized layout: root/build/...)."""
    low = prefix.lower()
    mid = f"synthetic-lab/{prefix}-1"
    model, config, vision_cfg, vision, cache, mapping = lib(prefix)
    cfg = {**sm.BASE_CONFIG, "architectures": [f"{prefix}ForConditionalGeneration"], "model_type": low,
           "vision_config": {"model_type": f"{low}_vision", "width": 32}, **(config_extra or {})}  # fmt: skip
    store = root / "build" / "evidence"
    store.mkdir(parents=True, exist_ok=True)
    name = (
        (lambda n: "x" + hashlib.sha1(n.encode()).hexdigest()[:8] + Path(n).suffix) if rename_files else (lambda n: n)
    )
    t = f"https://github.com/huggingface/transformers/blob/{TREV}/src/transformers"
    h = f"https://huggingface.co/{mid}/blob/{CREV}"
    files = {
        f"{t}/models/{low}/modeling_{low}.py": model, f"{t}/models/{low}/configuration_{low}.py": config,
        f"{t}/models/{low}_vision/configuration_{low}_vision.py": vision_cfg,
        f"{t}/models/{low}_vision/modeling_{low}_vision.py": vision, f"{t}/cache_utils.py": cache,
        f"{t}/conversion_mapping.py": mapping, f"{h}/config.json": json.dumps(cfg),
        f"{h}/README.md": "# Synthetic\n",
    }  # fmt: skip
    rows = []
    for url, text in files.items():
        local = store / name(url.rsplit("/", 1)[-1] if not rename_files else url)
        local.write_text(text)
        rows.append(ledgers.entry(str(local.relative_to(root)), url, root=root))
    inv = store / name("tensors.json")
    inv.write_text(json.dumps(sm.tensors(cfg)))
    rows.append(ledgers.entry(str(inv.relative_to(root)), derived_from=[f"{h}/model.safetensors.index.json"],
                              root=root))  # fmt: skip
    ledger = dict(version=1, checkpoint=f"{mid}@{CREV}", files=rows)
    path = root / "build" / "ledger.json"
    ledgers.write(ledger, path)
    return path, ledger


def build(root, **kw):
    return pb.build(root / "build" / "ledger.json", root=root, **kw)


def test_synthetic_novel_architecture_roles_and_dependencies(tmp_path):
    synthetic(tmp_path)
    packet, manifest, report = build(tmp_path)
    roles = report["roles"]
    assert (
        roles["primary"].endswith("models/toy/modeling_toy.py") and roles["root_class"] == "ToyForConditionalGeneration"
    )
    assert {Path(u).name for u in roles["sources"]} == {"modeling_toy.py", "configuration_toy.py",
                                                         "configuration_toy_vision.py", "modeling_toy_vision.py"}  # fmt: skip
    assert Path(roles["cache"][0]).name == "cache_utils.py" and Path(roles["mapping"]).name == "conversion_mapping.py"
    assert any(e[1] == "DynamicCache" for e in report["dependency_graph"])
    assert manifest["packet_sha256"] == pb.sha(pb.canonical(packet)) and not report["missing"]
    assert "draft" not in packet and not manifest["untrusted"]


def test_renamed_files_classes_and_keys_give_the_same_roles(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    synthetic(a)
    synthetic(b, prefix="Quillon", rename_files=True, config_extra={"unrelated_key": 3})
    ra, rb = build(a)[2]["roles"], build(b)[2]["roles"]
    shape = lambda r: {k: (len(v) if isinstance(v, list) else bool(v)) for k, v in r.items()}  # noqa: E731
    assert shape(ra) == shape(rb) and rb["root_class"] == "QuillonForConditionalGeneration"
    packet = build(b)[0]
    assert all(Path(e["path"]).name.startswith("x") for e in packet["sources"])  # local names carry no meaning


def test_build_is_deterministic(tmp_path):
    synthetic(tmp_path)
    one, two = build(tmp_path), build(tmp_path)
    assert pb.canonical(one[0]) == pb.canonical(two[0]) and one[1] == two[1]


def test_untrusted_draft_is_kept_apart(tmp_path):
    synthetic(tmp_path)
    draft = dict(path="build/draft.json", sha256="d" * 64, origin="untrusted research draft")
    packet, manifest, report = build(tmp_path, draft=draft)
    assert packet["draft"] == dict(path="build/draft.json", sha256="d" * 64)
    assert "build/draft.json" not in manifest["files"] and manifest["untrusted"] == {"draft": "d" * 64}
    assert report["untrusted"]["draft"]["origin"] == "untrusted research draft"


@pytest.mark.parametrize(
    "change, error",
    [
        (
            lambda d, r: d["files"][0].update(url=d["files"][0]["url"].replace("/blob/" + TREV, "/blob/main")),
            "unpinned",
        ),
        (lambda d, r: d["files"][0].update(local="../outside.py"), "traversal"),
        (lambda d, r: d["files"][0].update(local="/etc/hosts"), "relative"),
        (lambda d, r: d["files"][0].update(local="docs/elsewhere.py"), "outside the authorized"),
        (lambda d, r: d["files"][0].update(sha256="0" * 64), "changed evidence"),
        (lambda d, r: d.update(checkpoint=d["checkpoint"].split("@")[0] + "@main"), "pinned checkpoint"),
        (lambda d, r: d["files"].append(dict(d["files"][0])), "duplicate"),
        (lambda d, r: d["files"][0].update(path="src/other.py"), "disagrees with its URL"),
        (lambda d, r: d["files"].__setitem__(-1, dict(d["files"][-1], derived_from=[])), "names no pinned sources"),
    ],
)
def test_hostile_ledgers_are_refused(tmp_path, change, error):
    path, ledger = synthetic(tmp_path)
    ledger["files"].sort(key=lambda f: f["path"] != "src/transformers/cache_utils.py")
    change(ledger, tmp_path)
    path.write_text(json.dumps(ledger))
    with pytest.raises((pb.PacketError, ledgers.LedgerError), match=error):
        build(tmp_path)


def test_checkpoint_files_at_another_revision_are_refused(tmp_path):
    path, ledger = synthetic(tmp_path)
    row = next(f for f in ledger["files"] if f["path"] == "config.json")
    row["url"] = row["url"].replace(CREV, RREV)
    row["revision"] = RREV
    path.write_text(json.dumps(ledger))
    with pytest.raises(pb.PacketError, match="not the checkpoint revision"):
        build(tmp_path)


def test_missing_evidence_is_reported_not_guessed(tmp_path):
    path, ledger = synthetic(tmp_path)
    ledger["files"] = [f for f in ledger["files"] if not f["path"].endswith("modeling_toy.py")]
    path.write_text(json.dumps(ledger))
    with pytest.raises(MissingEvidence, match="define the configured class"):
        build(tmp_path)
    path, ledger = synthetic(tmp_path / "x")
    next(f for f in ledger["files"] if f["path"].endswith("cache_utils.py"))["local"] = None
    path.write_text(json.dumps(ledger))
    report = build(tmp_path / "x")[2]
    assert report["missing"][0]["path"].endswith("cache_utils.py") and not report["roles"]["cache"]


def test_fabricated_evidence_cannot_pass_as_upstream(tmp_path):
    path, ledger = synthetic(tmp_path)
    fake = tmp_path / "build/evidence/fake.py"
    fake.write_text("class Backdoor: pass\n")
    row = next(f for f in ledger["files"] if f["path"].endswith("modeling_toy.py"))
    row["local"] = str(fake.relative_to(tmp_path))  # the ledger's digest still names the real file
    path.write_text(json.dumps(ledger))
    with pytest.raises(pb.PacketError, match="changed evidence"):
        build(tmp_path)


def test_manifest_binding_refuses_substitution(tmp_path, monkeypatch):
    monkeypatch.setattr(ledgers, "ROOT", tmp_path)
    synthetic(tmp_path)
    out = tmp_path / "out"
    pb.write(out, *build(tmp_path))
    pb.verify(out / "packet.yaml", out / "manifest.json", root=tmp_path)
    packet = yaml.safe_load((out / "packet.yaml").read_text())
    for mutate, error in [
        (lambda p: p.update(checkpoint="synthetic-lab/Other@" + CREV), "digest"),
        (lambda p: p["sources"].pop(), "digest"),
    ]:
        changed = json.loads(json.dumps(packet))
        mutate(changed)
        (out / "packet.yaml").write_bytes(pb.canonical(changed))
        with pytest.raises(pb.PacketError, match=error):
            pb.verify(out / "packet.yaml", out / "manifest.json", root=tmp_path)
    (out / "packet.yaml").write_bytes(pb.canonical(packet))
    source = tmp_path / packet["sources"][0]["path"]
    source.write_text(source.read_text() + "\n# changed\n")
    with pytest.raises(pb.PacketError, match="changed evidence"):
        pb.verify(out / "packet.yaml", out / "manifest.json", root=tmp_path)


def test_collector_ledger_conversion(tmp_path):
    folder = tmp_path / "tests/fixtures/candidates/synthetic-lab__T@" / ""
    folder = tmp_path / "tests/fixtures/candidates" / f"synthetic-lab__T@{CREV}"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    (folder / "tensors.json.gz").write_bytes(gzip.compress(b"{}"))
    stored = b"print('x')\n"
    (folder / "card.md").write_bytes(stored)
    evidence = dict(checkpoint=f"synthetic-lab/T@{CREV}", links=[], sources=[
        dict(status="pinned", url=f"https://huggingface.co/synthetic-lab/T/resolve/{CREV}/README.md",
             sha256=hashlib.sha256(stored).hexdigest(), stored="card.md"),
        dict(status="pinned", url=f"https://raw.githubusercontent.com/o/r/{RREV}/m.py", sha256="e" * 64)])  # fmt: skip
    (folder / "evidence.json").write_text(json.dumps(evidence))
    (folder / "MANIFEST.json").write_text(json.dumps({"files": {"config.json": "", "tensors.json.gz": ""}}))
    ledger = ledgers.from_collector(folder, root=tmp_path)
    by_path = {f["path"]: f for f in ledger["files"]}
    assert by_path["m.py"]["local"] is None  # pinned upstream, no local copy: listed, later reported missing
    assert by_path["README.md"]["local"].endswith("card.md")
    derived = next(f for f in ledger["files"] if f["origin"] == "derived")
    assert derived["url"] is None and derived["derived_from"][0].endswith("model.safetensors.index.json")


# ---------------------------------------------------------------------------------------------- proving cases
CASES = yaml.safe_load((ROOT / "tests/fixtures/ledgers/cases.yaml").read_text())


@pytest.mark.evidence
@pytest.mark.parametrize("name", sorted(CASES))
def test_proving_checkpoints_build_complete_packets(name):
    case = CASES[name]
    packet, manifest, report = pb.build(ROOT / case["ledger"])
    assert not report["missing"] and not report["unsupported"]
    assert packet["checkpoint"] == manifest["checkpoint"] and manifest["files"]
    assert all(not Path(e["path"]).is_absolute() for e in pb._entries(packet))
    for entry in pb._entries(packet):
        assert hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]


@pytest.mark.evidence
def test_proving_checkpoint_generation_carries_lineage(tmp_path):
    import arch_generate

    case = CASES["qwen4-35b-a3b"]
    pb.load(ROOT / case["ledger"])
    if not (ROOT / case["draft"]).is_file():
        raise MissingEvidence(case["draft"])
    draft = dict(path=case["draft"], sha256=pb.sha((ROOT / case["draft"]).read_bytes()), origin="untrusted")
    pb.write(tmp_path, *pb.build(ROOT / case["ledger"], draft=draft))
    arch_generate.main(tmp_path / "packet.yaml", tmp_path / "out.yaml")
    record = arch_generate.verify_lineage(tmp_path / "out.yaml", tmp_path / "packet.yaml")
    assert record["untrusted"]["draft"] == draft["sha256"]
    lineage = arch_generate.lineage_path(tmp_path / "out.yaml")
    original = lineage.read_text()
    for field, value in [("ledger_sha256", "0" * 64), ("builder", "x"), ("untrusted", {}), ("ledger", "other.json"),
                         ("generator", "x"), ("evidence", {}), ("checkpoint", "a/b@" + "0" * 40), ("extra", 1)]:  # fmt: skip
        changed = json.loads(original)
        changed[field] = value
        lineage.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="lineage does not match"):
            arch_generate.verify_lineage(tmp_path / "out.yaml", tmp_path / "packet.yaml")
    for field in json.loads(original):
        changed = json.loads(original)
        del changed[field]
        lineage.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="lineage does not match"):
            arch_generate.verify_lineage(tmp_path / "out.yaml", tmp_path / "packet.yaml")
    lineage.write_text(original)
    (tmp_path / "out.yaml").write_text((tmp_path / "out.yaml").read_text() + "# edited\n")
    with pytest.raises(ValueError, match="lineage does not match"):
        arch_generate.verify_lineage(tmp_path / "out.yaml", tmp_path / "packet.yaml")
    shutil.copy(tmp_path / "packet.yaml", tmp_path / "copy.yaml")
    with pytest.raises(OSError):  # no manifest: no provable lineage
        arch_generate.verify_lineage(tmp_path / "out.yaml", tmp_path / "copy.yaml", tmp_path / "missing.json")


def test_manifest_binds_the_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(ledgers, "ROOT", tmp_path)
    path, ledger = synthetic(tmp_path)
    out = tmp_path / "out"
    packet, manifest, _ = build(tmp_path)
    assert manifest["ledger"] == "build/ledger.json" and manifest["builder"] == pb.BUILDER_VERSION
    pb.write(out, packet, manifest, {})
    pb.verify(out / "packet.yaml", out / "manifest.json", root=tmp_path)
    original = (out / "manifest.json").read_text()
    for change, error in [
        (lambda m: m.update(builder="other"), "builder"),
        (lambda m: m.update(ledger_sha256="0" * 64), "ledger"),
        (lambda m: m.update(ledger="../elsewhere.json"), "traversal"),
        (lambda m: m.update(untrusted={"draft": "d" * 64}), "untrusted"),
        (lambda m: m.update(extra=1), "fields"),
        (lambda m: m.update(revision="0" * 40), "revision"),
    ]:
        m = json.loads(original)
        change(m)
        (out / "manifest.json").write_text(json.dumps(m))
        with pytest.raises((pb.PacketError, ledgers.LedgerError), match=error):
            pb.verify(out / "packet.yaml", out / "manifest.json", root=tmp_path)
    (out / "manifest.json").write_text(original)
    path.write_text(path.read_text().replace('"version": 1', '"version": 1 '))  # ledger edited after the build
    with pytest.raises(pb.PacketError, match="ledger missing or changed"):
        pb.verify(out / "packet.yaml", out / "manifest.json", root=tmp_path)
