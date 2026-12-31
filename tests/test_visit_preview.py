"""Check the serialized preview against the independent evaluator, offline."""

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import visit_preview as preview  # noqa: E402
import visit_score as scoring  # noqa: E402


def test_local_dependencies(tmp_path):
    import hashlib

    path = tmp_path / "layers.py"
    path.write_text("class Layer:\n def forward(self,x):\n  y=self.proj(x)\n  return y+x\n")
    entries = {"decoder": {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}
    a, b = preview.operations(entries)
    assert a["scope"] == "Layer.forward" and b["dependencies"] == [a["line"]]
    path.write_text("")
    with pytest.raises(ValueError, match="changed evidence"):
        preview.operations(entries)


def test_serialized_visit_mutations(tmp_path):
    packet = ROOT / "build/6d6e4/analysis/packet.yaml"
    exchange = ROOT / "build/6d6e8/typed"
    evaluation = ROOT / "build/6d6e4/evaluation/Inkling-2-Mini"
    if not all(x.exists() for x in (packet, exchange, evaluation)):
        pytest.skip("local frozen evidence required")
    path = preview.generate(packet, exchange, tmp_path)
    doc = yaml.safe_load(path.read_bytes())
    report = scoring.score(doc, evaluation)
    assert all(report["checks"].values()) and not report["admitted"]
    row = next(a for a in doc["visit_graph"] if a["messages"])
    visit = doc["trace"]["visits"][row["visit"]]
    graph = doc["flow"]
    layer = graph["modules"][graph["layers"][0]]["nodes"]
    attn = next(n for n in layer if n["kind"] == "attention")
    gate = next(n for n in layer if n["label"] == "gate_proj")
    router = next(n for n in layer if n["kind"] == "topk")
    step = next(
        n
        for m in graph["modules"].values()
        if m["source"] == "drafter"
        for n in m["nodes"]
        if "rnn_gates(self.rnn_proj(" in n["expression"]
    )
    targets = [
        (step, "inputs", [], "draft_recurrence"),
        (attn, "inputs", attn["inputs"][:-1], "sink_path"),
        (attn, "inputs", [attn["inputs"][0], *reversed(attn["inputs"][1:3]), *attn["inputs"][3:]], "kv_path"),
        (gate["inputs"][0], "node", attn["id"], "attention_gate"),
        (router, "inputs", [], "router_path"),
        (row, "hidden", row["visit"] - 1, "history"),
        (row, "messages", {}, "messages"),
        (visit, "cache", visit["layer"], "ownership"),
        (doc["model"]["params"], "total", 0, "display_parameters"),
        (doc["model"]["cache"], "grow", 0, "display_cache"),
        (doc["model"]["pub"], "head_dim", 1, "profile"),
        (doc, "release", True, "preview_only"),
    ]
    for obj, key, bad, check in targets:
        orig = obj[key]
        obj[key] = bad
        assert not scoring.score(doc, evaluation)["checks"][check], check
        obj[key] = orig
