"""6D.6E.9-10: drafter derivation, semantic kinds, traced previous-pass validation and the serialized evaluation."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "reader", ROOT / "src", ROOT / "tools"):
    sys.path.insert(0, str(p))

import arch_draft  # noqa: E402
import arch_ir as ir  # noqa: E402
import arch_semantics  # noqa: E402
import inkling_review  # noqa: E402

CONFIG_BUILDER = """
class DraftConfig:
    @classmethod
    def from_target(cls, config):
        text = config.text_config
        draft = dict(config.draft_config)
        local = draft["local_layer_ids"]
        n = draft["num_hidden_layers"]
        if n <= 0:
            raise ValueError("bad")
        draft.update(
            is_causal=False,
            layer_types=["sliding_attention" if i in local else "full_attention" for i in range(n)],
            sliding_window=draft["window"],
            vocab_size=text.vocab_size,
            unknown=text.not_in_checkpoint,
        )
        return cls(**draft)


def attention_type(config):
    flag = getattr(config, "is_causal", None)
    return "decoder" if flag else "encoder"
"""


def test_drafter_config_and_causality_from_code():
    raw = {
        "text_config": {"vocab_size": 11},
        "draft_config": {"local_layer_ids": [0, 2], "num_hidden_layers": 3, "window": 64},
    }
    derived = arch_draft.derive_config({"cfg.py": CONFIG_BUILDER}, raw)
    v = derived["values"]
    assert v["layer_types"] == ["sliding_attention", "full_attention", "sliding_attention"]
    assert (v["is_causal"], v["sliding_window"], v["vocab_size"]) == (False, 64, 11)
    assert v["unknown"] is None and "unknown" in derived["unknown"]  # unknown inputs stay unknown, never guessed
    c = arch_draft.causality({"cfg.py": CONFIG_BUILDER}, v)
    assert c["explicit"] and c["causal"] is False and c["lines"][0] > 1


def test_first_definition_keeps_its_file():
    src = ir.Source({"a.py": "def f(x):\n    return x\n", "b.py": "\n\ndef f(x):\n    return x + 1\n"})
    assert src.where["f"] == "a.py" and src.functions["f"].lineno == 1


def test_semantic_kinds_from_structure_and_code():
    code = "def conv(x, w):\n    return torch.nn.functional.conv1d(x, w)\n"

    def node(n, op, frm=(), **attrs):
        return {"n": n, "from": [{"n": f} for f in frm], "source": {"op": op, "file": "m.py", "attrs": attrs}}

    sections = {"s": {"nodes": [
        node("cat", "concat"), node("mix", "attention", ["cat"], query=[2, 8]),
        node("sig", "sigmoid"), node("g", "multiply", ["sig", "mix"]),
        node("c", "helper", ["g"], callee_span=[1, 2], callee_file="m.py"),
        node("b", "gather", ["c"], role="position_bias"), node("a", "activation", ["b"], fn="softcap"),
    ]}}  # fmt: skip
    arch_semantics.kinds(sections, {"m.py": code})
    kinds = {n["n"]: n["source"]["attrs"].get("kind") for n in sections["s"]["nodes"]}
    assert kinds == {"cat": None, "mix": "attention_residual", "sig": None, "g": "gate", "c": "conv",
                     "b": "position_bias", "a": "softcap"}  # fmt: skip


def test_previous_pass_edges_follow_the_trace():
    rows = [dict(visit=i, layer=i, ordinal=1, line=50, span=[10, 20]) for i in range(3)]
    rows += [dict(visit=3, layer=1, ordinal=2, line=50, span=[10, 20], hidden=0,
                  message=dict(blocks=["embedding"], final=2, index=0, line=40, span=[30, 35]))]  # fmt: skip
    rows[0]["hidden"] = 0
    trace = {"visits": rows}
    layer_out = dict(id="out", start_line=15, end_line=15, inputs=[])
    saved = dict(id="saved", start_line=60, end_line=61, inputs=[])
    good = dict(id="msg", start_line=31, end_line=34, inputs=["previous:out"])
    wrong = dict(id="msg2", start_line=31, end_line=34, inputs=["previous:saved"])
    restart = dict(id="restart", start_line=70, end_line=71, inputs=["previous:out"])
    nodes = {n["id"]: n for n in (layer_out, saved, good, wrong, restart)}
    errors = inkling_review.check_previous(list(nodes.values()), nodes, trace)
    assert not any("-> msg:" in e for e in errors)  # message built in the traced builder, producer runs at visit 2
    assert any("previous:saved -> msg2" in e for e in errors)  # same consumer, producer is not a carried visit
    assert any("previous:out -> restart" in e and "saved before the loop" in e for e in errors)


EVAL = ROOT / "build/6d6e9/eval.json"


@pytest.fixture(scope="module")
def evaluation():
    if not (ROOT / "build/6d6e9/packet/packet.yaml").exists() or not EVAL.exists():
        pytest.skip("pinned 6D.6E.9 packet or evaluation output absent")
    return json.loads(EVAL.read_text())


def test_serialized_evaluation(evaluation):
    g = evaluation["generated"]
    assert evaluation["determinism"]["identical"] and evaluation["determinism"]["matches_saved"]
    assert all(v["match"] for v in g["numbers"].values()) and all(v["match"] for v in g["cache"].values())
    assert all(n["fails"] for n in g["negatives"]), [n["id"] for n in g["negatives"] if not n["fails"]]
    assert not any(f["violated"] for f in g["forbidden"])
    assert g["blocking_defects_adjudicated"] == ["path vis.preprocess→mm.scatter"]
