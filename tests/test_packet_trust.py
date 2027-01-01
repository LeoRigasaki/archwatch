"""Phase 6E.0.2: a packet is trusted only as the deterministic reconstruction of a registered evidence ledger.

Every case keeps the packet and manifest self-consistent (digests recomputed), which the 6E.0.1 verifier accepted.
The synthetic cases run offline from tests/synthetic_models.py; the generation-to-preview cases use the registered
Inkling ledger and are marked ``evidence``."""

import hashlib
import json
import shutil
import sys
import uuid
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import evidence_ledger as ledgers  # noqa: E402
import packet_builder as pb  # noqa: E402
from test_packet_builder import synthetic  # noqa: E402


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_registry(root, path, ledger_path):
    reg = root / "registry.yaml"
    ck = json.loads(ledger_path.read_text())["checkpoint"]
    reg.write_text(yaml.safe_dump(dict(version=1, ledgers={ck: dict(
        path=str(ledger_path.relative_to(root)), sha256=sha(ledger_path.read_bytes()), approved_by="test",
        reason="test")})))  # fmt: skip
    return reg


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setattr(ledgers, "ROOT", tmp_path)
    ledger_path, _ = synthetic(tmp_path)
    out = tmp_path / "out"
    pb.write(out, *pb.build(ledger_path, root=tmp_path))
    registry = write_registry(tmp_path, out, ledger_path)
    pb.verify(out / "packet.yaml", out / "manifest.json", tmp_path, require_trusted=True, registry_path=registry)
    return tmp_path, out, registry, ledger_path


def rewrite(out, change):
    """Apply ``change`` to the packet, then make packet and manifest agree again (the 6E.0.1 bypass)."""
    packet = yaml.safe_load((out / "packet.yaml").read_text())
    change(packet)
    data = pb.canonical(packet)
    (out / "packet.yaml").write_bytes(data)
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["packet_sha256"] = sha(data)
    manifest["files"] = {e["path"]: e["sha256"] for e in pb._entries(packet) if e is not packet.get("draft")}
    (out / "manifest.json").write_text(json.dumps(manifest))


def entry_for(root, text, name):
    path = root / "build" / "evidence" / name
    path.write_text(text)
    return dict(path=str(path.relative_to(root)), sha256=sha(path.read_bytes()))


MUTATIONS = {
    "altered source URL": lambda p, r: p["sources"][0].update(url="https://example.invalid/wrong-source.py"),
    "altered repository": lambda p, r: p["sources"][0].update(url=p["sources"][0]["url"].replace("huggingface/", "attacker/")),
    "altered revision": lambda p, r: p["sources"][0].update(url=p["sources"][0]["url"].replace("a" * 40, "f" * 40)),
    "substituted configuration": lambda p, r: p.update(config=entry_for(r, json.dumps({"architectures": ["X"]}), "c.json")),
    "changed local path": lambda p, r: p["sources"][0].update(**{k: v for k, v in entry_for(
        r, (r / p["sources"][0]["path"]).read_text(), "copy.py").items()}),  # fmt: skip
    "unlisted evidence with valid digest": lambda p, r: p["documents"].append(entry_for(r, "# extra card\n", "x.md")),
    "swapped roles": lambda p, r: p.update(cache_source=p["mapping_source"], mapping_source=p["cache_source"]),
    "missing required evidence": lambda p, r: p["sources"].pop(),
    "duplicate evidence entry": lambda p, r: p["sources"].append(dict(p["sources"][0])),
    "reordered sources": lambda p, r: p["sources"].reverse(),
    "dropped role": lambda p, r: p.pop("cache_source"),
    "relabelled title": lambda p, r: p["sources"][0].update(title="Official reference"),
    "draft promoted to evidence": lambda p, r: p["documents"].append(entry_for(r, '{"nodes": []}', "draft.json")),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_self_consistent_packets_the_ledger_does_not_produce_are_refused(case, name):
    root, out, registry, _ = case
    rewrite(out, lambda p: MUTATIONS[name](p, root))
    for trusted in (False, True):
        with pytest.raises((pb.PacketError, ledgers.LedgerError, OSError)):
            pb.verify(out / "packet.yaml", out / "manifest.json", root, require_trusted=trusted, registry_path=registry)


def test_substituted_ledger_with_recomputed_manifest_is_never_trusted(case):
    """A replacement ledger (here: a changed derived-file origin and a foreign source) plus a manifest and packet
    rebuilt from it agree with each other, but the registry names a different ledger."""
    root, out, registry, ledger_path = case
    ledger = json.loads(ledger_path.read_text())
    derived = next(f for f in ledger["files"] if f["origin"] == "derived")
    derived["derived_from"] = [derived["derived_from"][0].replace("model.safetensors.index.json", "other.json")]
    forged = root / "build" / "forged.json"
    ledgers.write(ledger, forged)
    forged_out = root / "forged-out"
    pb.write(forged_out, *pb.build(forged, root=root))
    pb.verify(
        forged_out / "packet.yaml", forged_out / "manifest.json", root, registry_path=registry
    )  # local: consistent
    manifest = json.loads((forged_out / "manifest.json").read_text())
    assert pb.trust_level(manifest, registry) == "local"
    with pytest.raises(pb.PacketError, match="not registered"):
        pb.verify(forged_out / "packet.yaml", forged_out / "manifest.json", root, require_trusted=True,
                  registry_path=registry)  # fmt: skip
    # Editing the registered ledger in place changes its digest: refused as changed evidence or unregistered.
    ledgers.write(ledger, ledger_path)
    with pytest.raises(pb.PacketError):
        pb.verify(out / "packet.yaml", out / "manifest.json", root, require_trusted=True, registry_path=registry)


def test_conflicting_ledger_entries_are_refused(case):
    root, out, registry, ledger_path = case
    ledger = json.loads(ledger_path.read_text())
    ledger["files"].append(
        dict(ledger["files"][0], local=ledger["files"][1]["local"], sha256=ledger["files"][1]["sha256"])
    )
    ledger_path.write_text(json.dumps(ledger))
    with pytest.raises(pb.PacketError, match="duplicate"):
        pb.build(ledger_path, root=root)


def test_registry_is_strict(tmp_path):
    reg = tmp_path / "r.yaml"
    for text in ("version: 2\nledgers: {}\n", "version: 1\nledgers: {bad: {}}\n",
                 "version: 1\nledgers:\n  a/b@" + "0" * 40 + ": {path: x, sha256: short, approved_by: o, reason: r}\n"):  # fmt: skip
        reg.write_text(text)
        with pytest.raises(pb.PacketError):
            pb.registry(reg)


def test_shipped_registry_names_existing_ledgers():
    for checkpoint, row in pb.registry().items():
        path = ROOT / row["path"]
        assert sha(path.read_bytes()) == row["sha256"] and json.loads(path.read_text())["checkpoint"] == checkpoint


# ---------------------------------------------------------------------------------------------- generation to preview
CASE = yaml.safe_load((ROOT / "tests/fixtures/ledgers/cases.yaml").read_text())["inkling-2-mini"]


@pytest.fixture(scope="module")
def inkling():
    """A registered Inkling packet and its generated YAML, built under an ignored build/ folder."""
    import arch_generate
    from evidence_status import MissingEvidence

    pb.load(ROOT / CASE["ledger"])  # MissingEvidence: a named skip, or a failure under ARCHWATCH_REQUIRE_EVIDENCE=1
    if not (ROOT / CASE["draft"]).is_file():
        raise MissingEvidence(CASE["draft"])
    base = ROOT / "build" / f"test-trust-{uuid.uuid4().hex[:8]}"
    draft = dict(path=CASE["draft"], sha256=sha((ROOT / CASE["draft"]).read_bytes()), origin="untrusted")
    pb.write(base / "good", *pb.build(ROOT / CASE["ledger"], draft=draft))
    arch_generate.main(base / "good/packet.yaml", base / "good/out.yaml")
    yield base
    shutil.rmtree(base, ignore_errors=True)


def copy(base, name):
    target = base / name
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(base / "good", target)
    return target


@pytest.mark.evidence
def test_registered_packet_passes_generation_and_preview(inkling):
    import arch_generate
    import arch_preview

    record = arch_generate.verify_lineage(inkling / "good/out.yaml", inkling / "good/packet.yaml", require_trusted=True)
    assert record["trust"] == "registered"
    arch_preview.checked_input(inkling / "good/out.yaml", inkling / "good/packet.yaml")


@pytest.mark.evidence
@pytest.mark.parametrize("name", ["altered source URL", "substituted configuration", "swapped roles"])
def test_changed_packet_cannot_be_generated_or_previewed(inkling, name):
    """Codex experiments A and B end to end: generation refuses, and a YAML plus lineage forged by copying the
    good ones next to the changed packet is refused by the preview."""
    import arch_generate
    import arch_preview

    d = copy(inkling, name.replace(" ", "-"))
    rewrite(d, lambda p: MUTATIONS[name](p, ROOT) if name != "substituted configuration" else p.update(
        config=entry_for_root(d, p)))  # fmt: skip
    with pytest.raises(pb.PacketError, match="not the one its ledger produces"):
        arch_generate.main(d / "packet.yaml", d / "fresh.yaml")
    assert not (d / "fresh.yaml").exists()
    with pytest.raises(pb.PacketError):
        arch_preview.checked_input(d / "out.yaml", d / "packet.yaml")
    with pytest.raises(pb.PacketError):
        arch_preview.checked_input(d / "out.yaml", d / "packet.yaml", local_research=True)


def entry_for_root(d, packet):
    cfg = json.loads((ROOT / packet["config"]["path"]).read_bytes())
    cfg["injected_field"] = 1
    path = d / "config.json"
    path.write_text(json.dumps(cfg))
    return dict(packet["config"], path=str(path.relative_to(ROOT)), sha256=sha(path.read_bytes()))


@pytest.mark.evidence
def test_unregistered_ledger_is_local_research_only(inkling):
    """A copied ledger produces a consistent packet, YAML and lineage, but never qualifies: preview refuses it
    unless local research is requested explicitly, and the lineage says ``local``."""
    import arch_generate
    import arch_preview

    d = inkling / "local"
    d.mkdir(exist_ok=True)
    ledger = d / "ledger.json"
    shutil.copy(ROOT / CASE["ledger"], ledger)
    ledger.write_text(ledger.read_text() + "\n")  # same evidence, different ledger bytes: not the registered one
    draft = dict(path=CASE["draft"], sha256=sha((ROOT / CASE["draft"]).read_bytes()), origin="untrusted")
    pb.write(d, *pb.build(ledger, draft=draft))
    arch_generate.main(d / "packet.yaml", d / "out.yaml")
    assert json.loads(arch_generate.lineage_path(d / "out.yaml").read_text())["trust"] == "local"
    with pytest.raises(pb.PacketError, match="not registered"):
        arch_preview.checked_input(d / "out.yaml", d / "packet.yaml")
    assert arch_preview.checked_input(d / "out.yaml", d / "packet.yaml", local_research=True)
    record = json.loads(arch_generate.lineage_path(d / "out.yaml").read_text())
    record["trust"] = "registered"  # forging the label is caught by exact lineage recomputation
    arch_generate.lineage_path(d / "out.yaml").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="lineage does not match"):
        arch_preview.checked_input(d / "out.yaml", d / "packet.yaml", local_research=True)
