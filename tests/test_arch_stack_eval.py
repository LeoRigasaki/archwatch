"""6D.6E.9-10: drafter derivation, semantic kinds, traced previous-pass validation and the serialized evaluation."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "reader", ROOT / "src", ROOT / "tools"):
    sys.path.insert(0, str(p))

import arch_draft  # noqa: E402
import arch_image  # noqa: E402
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
    if not (ROOT / "build/6d6e9/packet/extended.yaml").exists() or not EVAL.exists():
        pytest.skip("pinned 6D.6E.9 packet or evaluation output absent")
    return json.loads(EVAL.read_text())


def test_serialized_evaluation(evaluation):
    g = evaluation["generated"]
    assert evaluation["determinism"]["identical"] and evaluation["determinism"]["matches_saved"]
    assert all(v["match"] for v in g["numbers"].values()) and all(v["match"] for v in g["cache"].values())
    assert all(n["fails"] for n in g["negatives"]), [n["id"] for n in g["negatives"] if not n["fails"]]
    assert not any(f["violated"] for f in g["forbidden"])
    assert not g["qualification_gaps"]
    assert not g["blocking_defects_adjudicated"]
    assert all(n["baseline_passes"] and n["right_reason"] for n in g["negatives"])
    assert g["adjudicated"]["paths"]["required"] == g["adjudicated"]["paths"]["of"]
    assert g["operation_rows"]["vis.preprocess"]["status"] == "matched"
    assert g["operation_rows"]["vis.cls"]["status"] == "matched"


def test_dynamic_image_transform():
    src = """class Processor:
    size={"height":12,"width":12}
    do_normalize=True
    do_rescale=True
    image_mean=[0.3]
    image_std=[0.7]
    def _preprocess(self, image, size):
        rows, cols=math.ceil(height/size.height), math.ceil(width/size.width)
        image=self.pad(image, fill_value=-2)
        image=self.rescale_and_normalize(image)
        image=image.reshape(channels,rows,size.height,cols,size.width).permute(1,3,2,4,0)
        return dict(data={"pixels":image.flatten(0,1),"shape":[1,rows,cols]})
"""
    keys, _, facts = arch_image.processor(src)
    assert keys == {"pixels", "shape"}
    assert (facts["height"], facts["width"], facts["fill"]) == (12, 12, -2)
    with pytest.raises(ValueError, match="unsupported image transform"):
        arch_image.processor(src.replace("self.pad(image", "self.pad(self.resize(image)"))
    with pytest.raises(ValueError, match="unsupported tile grid"):
        arch_image.processor(src.replace("math.ceil", "math.floor"))


def test_mask_verdict_compares_candidate_and_dispatch():
    from types import SimpleNamespace

    import arch_eval

    evidence = {"dispatch": "example/module.py#L8", "expected": True}
    draft = dict(
        explicit_causality=True,
        causal=True,
        uncertain=["tap unknown"],
        causal_source=dict(file="module.py", lines=[7, 9]),
    )
    g = SimpleNamespace(meta={"drafter": draft})

    def score():
        return arch_eval.evid02_adjudication(g, evidence, {"EVID-02": {"result": "fail"}})["adjudicated"]

    assert score() == "pass"
    draft["causal"] = False
    assert score() == "fail"
    draft["causal"] = True
    draft["causal_source"]["lines"] = [1, 2]
    assert score() == "fail"


def test_prepend_requires_a_gap_before_the_first_patch():
    from types import SimpleNamespace

    source = """def embed(patches, index):
    prefix=(self.class_embedding+self.position).to(patches.dtype)
    buffer=prefix.repeat(patches.shape[0]+batch,1)
    buffer[index]=patches
    return buffer

def forward(counts):
    ids=torch.arange(1, batch+1)
    index=torch.arange(total)+torch.repeat_interleave(ids,counts)
    return self.embed(features,index)
"""

    def lower(code):
        node = SimpleNamespace(file="vision", op="scatter", lines=[4, 4], attrs={})
        arch_image.classify_insertions([node], {"vision": code})
        return node.op

    assert lower(source) == "prepend"
    with pytest.raises(ValueError, match="unsupported class token layout"):
        lower(source.replace("arange(1,", "arange(0,"))
