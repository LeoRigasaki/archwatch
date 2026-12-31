"""6D.6B/C offline checks: cache-state validation and reference-free correction findings."""

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import qwen_correct  # noqa: E402
import qwen_state  # noqa: E402

LAB = ROOT / "build/lab66/qwen"

SOURCE = """\
def helper(x):
    return x * 2


class Router:
    def forward(self, x):
        y = helper(x)
        if self.renorm_flag:
            y /= y.sum(dim=-1)
        return y
"""
CONFIG = {"text_config": {"layer_types": ["a", "a", "b"], "num_hidden_layers": 3}}


def node(id, text, start, end, inputs=()):
    return dict(
        id=id,
        component="C",
        operation=text,
        inputs=list(inputs),
        output_shape="(B, S)",
        stages=["prefill"],
        start_line=start,
        end_line=end,
    )


def draft(*nodes):
    return dict(nodes=list(nodes), unknowns=[], state=[])


def test_findings_flag_undescribed_lines_branches_and_callees():
    found = qwen_correct.findings(draft(node("r", "route tokens (3 layers)", 7, 9)), SOURCE, CONFIG)
    text = "\n".join(found)
    assert "calls `helper`" in text
    assert "branches on `self.renorm_flag`" in text
    assert "L9 `y /= y.sum(dim=-1)` is cited but its operation is not described" in text
    assert "no node or edge states where each layer type sits" in text


def test_described_draft_yields_no_node_findings():
    d = draft(
        node("h", "helper doubles x", 1, 2),
        node("r", "renorm flag: divide by the sum; layers a, a then b in order (3 layers)", 7, 9, ["h"]),
    )
    found = qwen_correct.findings(d, SOURCE, CONFIG)
    assert [x for x in found if not x.startswith("graph: the repeated")] == []


def test_count_annotations_and_vocabulary_do_not_count_as_order():
    d = draft(node("a", "interleaved rope, select token indices (3 layers)", 1, 1))
    assert any("sits in the stack" in x for x in qwen_correct.findings(d, SOURCE, CONFIG))


def test_repeated_stack_needs_a_link_between_layers():
    first, last = node("a", "mix (3 layers)", 1, 1), node("b", "combine (3 layers)", 2, 2, ["a"])
    assert any("one layer's output" in x for x in qwen_correct.findings(draft(first, last), SOURCE, CONFIG))
    # A back edge is impossible in a topologically ordered draft; a stated connection satisfies the rule.
    last["operation"] += "; its output feeds the next layer"
    assert not any("one layer's output" in x for x in qwen_correct.findings(draft(first, last), SOURCE, CONFIG))


def test_layer_numbers_must_state_their_base():
    found = qwen_correct.findings(draft(node("p", "lookup (layer 2 only)", 1, 2)), SOURCE, CONFIG)
    assert any("0- or 1-based" in x for x in found)


def test_state_rules_are_bound_to_the_pinned_source():
    with pytest.raises(ValueError, match="unsupported source revision"):
        qwen_state.check([], SOURCE, {})


@pytest.mark.skipif(not (LAB / "model.py").is_file(), reason="pinned Qwen lab sources are local-only")
def test_cache_states_check_call_slot_owner_dims_and_dtype():
    source = (LAB / "model.py").read_text()
    config = json.loads((LAB / "config.json").read_text())
    good = [
        dict(name="conv", shape="(B, 8192, 4)", dtype="bfloat16", source_line=219),
        dict(name="recurrent", shape="(B, 32, 128, 128)", dtype="float32", source_line=631),
        dict(name="ple_conv", shape="(B, 8192, 9)", dtype="bf16", source_line=948),
        dict(name="ngram", shape="(B, 2)", dtype="torch.int64", source_line=870),
        dict(name="k", shape="(B, 2, S, 256)", dtype="bfloat16", source_line=1472),
        dict(name="v", shape="(B, 2, S, 256)", dtype="bfloat16", source_line=1472),
        dict(name="compressed", shape="(B, G, 128)", dtype="bfloat16", source_line=1375),
        dict(name="tail", shape="(B, 4, 256)", dtype="bfloat16", source_line=1375),
        dict(name="rope_deltas", shape="(B, 1)", dtype="int64", source_line=2317),
    ]
    assert all(v == [] for v in qwen_state.check(good, source, config).values())
    assert qwen_state.missing(good, source, config) == []
    for i, change in [
        (0, {"shape": "(B, 8192, 3)"}),
        (1, {"dtype": "bfloat16"}),
        (2, {"source_line": 219}),
        (4, {"source_line": 1375}),
    ]:
        bad = copy.deepcopy(good)
        bad[i].update(change)
        assert qwen_state.check(bad, source, config)[bad[i]["name"]], change
    third = copy.deepcopy(good) + [dict(name="k2", shape="(B, 2, S, 256)", dtype="bfloat16", source_line=1472)]
    assert qwen_state.check(third, source, config)["k2"]
    bad = copy.deepcopy(good)
    bad[8]["source_line"] = 2316
    assert qwen_state.check(bad, source, config)["rope_deltas"]


@pytest.mark.parametrize(
    ("index", "change"),
    [
        (4, {"shape": "(2, 256)"}),  # rank too short (Codex case 2)
        (4, {"shape": "(B, 2, S, 256, 1)"}),  # rank too long
        (4, {"shape": "(B, S, 2, 256)"}),  # axis order swapped
        (4, {"shape": "(S, 2, S, 256)"}),  # batch axis not batch-like
        (4, {"shape": "(B, 2, 4096, 256)"}),  # sequence axis made concrete
        (4, {"shape": "B, 2, S, 256"}),  # malformed
        (4, {"shape": "(B, , S, 256)"}),  # empty axis
        (6, {"shape": "(B, 128)"}),  # compressed keys lose the group axis
        (7, {"shape": "(B, 4, 128)"}),  # tail without cos/sin
        (8, {"dtype": "float32"}),  # rope_deltas dtype (Codex case 3)
        (8, {"shape": "(B,)"}),  # rope_deltas rank
        (8, {"name": "position_cache"}),  # name does not match the cited attribute
    ],
)
@pytest.mark.skipif(not (LAB / "model.py").is_file(), reason="pinned Qwen lab sources are local-only")
def test_state_shape_rank_order_and_attribute_dtype(index, change):
    source = (LAB / "model.py").read_text()
    config = json.loads((LAB / "config.json").read_text())
    states = _good()
    states[index].update(change)
    assert qwen_state.check(states, source, config)[states[index]["name"]], change


@pytest.mark.skipif(not (LAB / "model.py").is_file(), reason="pinned Qwen lab sources are local-only")
def test_missing_and_unknown_states_are_reported():
    source = (LAB / "model.py").read_text()
    config = json.loads((LAB / "config.json").read_text())
    for name in ("v", "recurrent", "tail", "ngram"):
        states = [s for s in _good() if s["name"] != name]  # Codex case 1 is "v"
        assert qwen_state.missing(states, source, config), name
    # Dropping the optional rope_deltas attribute leaves every cache write covered.
    assert qwen_state.missing([s for s in _good() if s["name"] != "rope_deltas"], source, config) == []
    # A line that is neither a cache write nor a known attribute is rejected.
    unknown = _good() + [dict(name="inv_freq", shape="(32,)", dtype="float32", source_line=1049)]
    assert qwen_state.check(unknown, source, config)["inv_freq"]


@pytest.mark.skipif(not (LAB / "model.py").is_file(), reason="pinned Qwen lab sources are local-only")
def test_frozen_hydrogen_response_still_passes_and_mutations_fail():
    import qwen_review

    path = ROOT / "build/lab66/gemini-4-hydrogen-1798657944058345000/0.json"
    if not path.is_file():
        pytest.skip("frozen Hydrogen response is local-only")
    raw = path.read_bytes()
    assert qwen_review.assess(raw, LAB)["status"] == "structurally_valid"
    doc = json.loads(raw)
    for mutate in (
        lambda d: d.update(state=[s for s in d["state"] if s["name"] != "qsa_kv_cache_values"]),
        lambda d: next(s for s in d["state"] if s["name"] == "qsa_kv_cache_keys").update(shape="(2, 256)"),
        lambda d: next(s for s in d["state"] if s["name"] == "rope_deltas").update(dtype="float32"),
    ):
        copy_ = copy.deepcopy(doc)
        mutate(copy_)
        assert qwen_review.assess(json.dumps(copy_).encode(), LAB)["status"] == "rejected"


def _good():
    return [
        dict(name="conv", shape="(B, 8192, 4)", dtype="bfloat16", source_line=219),
        dict(name="recurrent", shape="(batch_size, 32, 128, 128)", dtype="float32", source_line=631),
        dict(name="ple_conv", shape="(B, 8192, 9)", dtype="bf16", source_line=948),
        dict(name="ngram", shape="(B, 2)", dtype="torch.int64", source_line=870),
        dict(name="k", shape="(B, 2, S_total, 256)", dtype="bfloat16", source_line=1472),
        dict(name="v", shape="(B, 2, S_total, 256)", dtype="bfloat16", source_line=1472),
        dict(name="compressed", shape="(B, N_groups, 128)", dtype="bfloat16", source_line=1375),
        dict(name="tail", shape="(B, 4, 256)", dtype="bfloat16", source_line=1375),
        dict(name="rope_deltas", shape="(B, 1)", dtype="int64", source_line=2317),
    ]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("qsa_kv_cache_keys", "key"),
        ("key_cache", "key"),
        ("layers.k_cache", "key"),
        ("cachedKeys", "key"),
        ("value_states", "value"),
        ("v", "value"),
        ("kv", None),
        ("past_key_values", None),
        ("cache", None),
    ],
)
def test_role_aliases(name, expected):
    assert qwen_state.role(name) == expected


@pytest.mark.skipif(not (LAB / "model.py").is_file(), reason="pinned Qwen lab sources are local-only")
def test_identical_shapes_need_distinct_roles():
    source = (LAB / "model.py").read_text()
    config = json.loads((LAB / "config.json").read_text())
    for k, v in [("key_cache", "value_cache"), ("cachedKeys", "cachedValues"), ("k", "v")]:
        states = [dict(s, name={"k": k, "v": v}.get(s["name"], s["name"])) for s in _good()]
        assert all(x == [] for x in qwen_state.check(states, source, config).values()), (k, v)
    copy_attack = [dict(s, name="k_copy") if s["name"] == "v" else s for s in _good()]
    assert qwen_state.check(copy_attack, source, config)["k_copy"]
    assert qwen_state.missing(copy_attack, source, config)
    ambiguous = [dict(s, name="past_key_values") if s["name"] == "v" else s for s in _good()]
    assert qwen_state.check(ambiguous, source, config)["past_key_values"]


FLOW = """\
class Block:
    def forward(self, x):
        q = self.q(x)
        v = self.v(x)  # value
        k = self.k(x)
        out = attend(q, k, v)
        out = out + 1
        return out
"""


def test_dataflow_requires_direct_inputs_and_ignores_noise():
    d = draft(
        node("q", "query", 3, 3),
        node("v", "value", 4, 4),
        node("k", "key", 5, 5),
        node("a", "attend (calls attend)", 6, 7, ["q", "k"]),
    )
    found = qwen_correct.findings(d, FLOW, CONFIG)
    assert any("a: L6 reads `v` assigned at L4 (cited by v)" in x for x in found)
    assert not any("reads `out`" in x for x in found)  # assigned earlier inside the same node
    d["nodes"][3]["inputs"].append("v")
    assert not any("reads `v`" in x for x in qwen_correct.findings(d, FLOW, CONFIG))


def test_dataflow_skips_comments_keyword_names_and_metadata():
    src = "class C:\n    def f(self, x):\n        cos = g(x)\n        k = h(x)\n        y = r(x, cos=1)  # cos\n        z = y.to(k.dtype)\n"
    d = draft(node("c", "cos", 3, 3), node("k", "key", 4, 4), node("y", "use", 5, 6))
    assert not any("reads" in x for x in qwen_correct.findings(d, src, CONFIG))


def test_detector_accepts_named_callees_summaries_and_stated_bases():
    d = draft(node("r", "doubles via helper; renorm flag divides by the sum (3 layers 0..2) layers a, a then b", 7, 9))
    assert not any("calls `helper`" in x or "0- or 1-based" in x for x in qwen_correct.findings(d, SOURCE, CONFIG))
    d = draft(node("r", "route (layer 2, 1-based)", 7, 9))
    assert not any("0- or 1-based" in x for x in qwen_correct.findings(d, SOURCE, CONFIG))
    summary = draft(node("s", "summarise everything", 1, 30))  # wide citation: no line-level coverage findings
    assert not any("is cited but" in x for x in qwen_correct.findings(summary, SOURCE * 3, CONFIG))


def test_layer_link_is_satisfied_by_a_stated_connection():
    d = draft(node("a", "mix (all 3 layers 0..2)", 1, 1), node("b", "combine (all 3 layers 0..2)", 2, 2, ["a"]))
    assert any("one layer's output" in x for x in qwen_correct.findings(d, SOURCE, CONFIG))
    d["nodes"][1]["operation"] += "; output feeds the next layer"
    assert not any("one layer's output" in x for x in qwen_correct.findings(d, SOURCE, CONFIG))
