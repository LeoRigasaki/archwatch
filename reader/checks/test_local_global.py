"""Sliding/global sandwich decoders (Gemma 4, Gemma 4 unified, Gemma 3): every qualification checkpoint end to end,
and each mechanism's rules caught by a mutant.

Positive tests are parameterized over the pinned qualification checkpoints; their expectations come from the raw
config and header inventory through the independent oracle (gemma_family_oracle), never from the generated YAML.
Negative tests are grouped by mechanism (k_eq_v attention, parallel MoE, KV reuse, per-layer inputs, double-wide FFN,
query-scalar attention) on one representative checkpoint each. Every checkpoint stays in qualification mode.
"""

import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path[:0] = [str(ROOT), str(ROOT / "checks"), str(REPO / "src")]
import yaml  # noqa: E402
from gemma_family_oracle import compare, layer_dims, text_config  # noqa: E402
from qualification_inputs import raw as pinned_raw  # noqa: E402
from qualification_inputs import rc  # noqa: E402
from qualification_inputs import record as pinned_record  # noqa: E402

from admission import compile_record, resolve_record  # noqa: E402
from archwatch.publication import render_values  # noqa: E402
from catalog import load_catalog, stack  # noqa: E402
from graph import GraphError, compile_graph, load_library  # noqa: E402
from graph_evidence import select  # noqa: E402
from semantics import SemanticError, cache_bytes, layer_view, validate  # noqa: E402
from specgen import dump, generate  # noqa: E402

MODELS = list(rc.QUALIFICATION)
HELD = {"gemma4"}  # model types under a publication hold (config/publication.yaml); the others are not held
_BUILT = {}


def load_record(mid):
    return copy.deepcopy(pinned_record(mid))


def build(mid, lib=None, record=None):
    """Spec from the pinned record, compiled like catalog.py does (inputs fail, never skip, when missing)."""
    if lib is None and record is None and mid in _BUILT:
        return _BUILT[mid]
    spec = generate(record or load_record(mid), qualification=True)
    entry = spec["models"][0]
    p = stack(copy.deepcopy(entry["architecture"]))
    p.setdefault("config_file", "config.json")
    concepts = {
        **yaml.safe_load((ROOT / "catalog" / "archwatch.yaml").read_text())["concepts"],
        **(spec.get("concepts") or {}),
    }
    lib = lib or load_library()
    g, derived = compile_graph(entry["graph"], p, concepts=concepts, library=lib, model_id=mid)
    out = dict(mid=mid, spec=spec, entry=entry, g=g, p=p, facts=select(mid, entry["revision"], p)["facts"],
               derived=derived, cache=derived["cache"], lib=lib, oracle=compare(*pinned_raw(mid)))  # fmt: skip
    if record is None and lib is _BUILT.get("_lib"):
        _BUILT[mid] = out
    return out


@pytest.fixture(scope="module", autouse=True)
def shared_library(request):
    _BUILT["_lib"] = load_library()
    for mid in MODELS:
        if request.config.getoption("--public-reader") and mid.startswith("google/gemma-3-"):
            continue
        _BUILT[mid] = build(mid, lib=_BUILT["_lib"])
    yield
    _BUILT.clear()


def check(b, g=None, p=None, facts=None, cache=None, template=None):
    validate(b["mid"], g or b["g"], p or b["p"], b["facts"] if facts is None else facts, cache or b["cache"],
             template or b["lib"]["layers"][b["g"]["layer"]])  # fmt: skip


def caught(b, text, **kw):
    with pytest.raises(SemanticError) as e:
        check(b, **kw)
    assert text in str(e.value), str(e.value)


def mutated(b, edit):
    g = copy.deepcopy(b["g"])
    edit(g)
    return g


def sec_of(g, layer, slot=0):
    """The compiled section drawn for 1-based `layer` in branch `slot` (0 attention, 1 FFN, 2 per-layer)."""
    return g["sections"][g["layers"][layer - 1][slot]]


def node(sec, nid):
    return next(n for n in sec["nodes"] if n["id"] == nid)


def section_layers(g, key):
    return [i for i, row in enumerate(g["layers"]) if key in row]


# ---------------------------------------------------------------- every checkpoint, against the oracle
@pytest.mark.parametrize("mid", MODELS)
def test_compiles_and_validates(mid):
    check(_BUILT[mid])


@pytest.mark.parametrize("mid", MODELS)
def test_schedule_is_the_implementation_schedule(mid):
    b = _BUILT[mid]
    drawn = [b["g"]["sections"][row[0]]["layer_type"] for row in b["g"]["layers"]]
    assert drawn == b["oracle"]["layer_types"]  # for the Gemma 3 27B: the 6-layer default pattern, ending sliding


@pytest.mark.parametrize("mid", MODELS)
def test_cache_matches_the_oracle_recount(mid):
    b = _BUILT[mid]
    r = b["cache"]["runtimes"][0]
    assert {k: r[k] for k in ("grow", "window", "windowed")} == b["oracle"]["cache"]
    assert cache_bytes(b["p"], window_rule="sliding_window_minus_one")["kv"] == b["oracle"]["cache"]


@pytest.mark.parametrize("mid", MODELS)
def test_kv_producers_and_consumers_match_the_oracle(mid):
    b = _BUILT[mid]
    modes = b["oracle"]["sharing_modes"]
    types = b["oracle"]["layer_types"]
    for i, mode in enumerate(modes):
        sec = sec_of(b["g"], i + 1)
        reuse = "kv_reuse" in sec["features"]
        assert reuse is (mode == "reuse"), (i, mode)
        if reuse:  # the exact producer: the last earlier non-reusing layer of the same type
            want = max(j for j in range(modes.index("reuse")) if types[j] == types[i])
            assert sec["kv_source"] == want + 1 and node(sec, "shared")["attrs"]["source_layer"] == want + 1, i
            assert not sec["caches"] and not any(n["id"] in ("k", "v", "cache") for n in sec["nodes"])
        assert ("kv_store" in sec["features"]) is (mode == "store"), (i, mode)


@pytest.mark.parametrize("mid", MODELS)
def test_attention_widths_per_layer(mid):
    b = _BUILT[mid]
    t = text_config(pinned_raw(mid)[0])
    for i in range(len(b["oracle"]["layer_types"])):
        d, kv, k_eq_v = layer_dims(t, i)
        at = node(sec_of(b["g"], i + 1), "attend")["attrs"]
        assert (at["qk"], at["heads"], at["kv_heads"]) == (d, t["num_attention_heads"], kv), i
        sec = sec_of(b["g"], i + 1)
        assert ("v" in {n["id"] for n in sec["nodes"]}) is (not k_eq_v and "kv_reuse" not in sec["features"]), i


@pytest.mark.parametrize("mid", MODELS)
def test_ffn_widths_per_layer_match_the_headers(mid):
    b = _BUILT[mid]
    _, headers = pinned_raw(mid)
    pre = (
        "language_model.model."
        if mid == "google/gemma-3-27b-it"
        else ("model." if "gemma-3" in mid else "model.language_model.")
    )
    for i in range(len(b["g"]["layers"])):
        sec = sec_of(b["g"], i + 1, 1)
        gate = next(n for n in sec["nodes"] if n.get("tensor") == "mlp.gate_proj.weight")
        assert gate["shape"][-1] == headers[f"{pre}layers.{i}.mlp.gate_proj.weight"]["shape"][0], i


@pytest.mark.parametrize("mid", MODELS)
def test_stored_tensor_accounting_matches_the_oracle(mid):
    b = _BUILT[mid]
    split = b["oracle"]["split"]
    assert sum((b["g"].get("buffers") or {}).values()) == split["buffers"]
    assert sum((b["g"].get("discarded") or {}).values()) == split["stored_unused_by_implementation"]


@pytest.mark.parametrize("mid", MODELS)
def test_parameter_categories_match_the_oracle(mid, tmp_path):
    """Stored elements, learned (− buffers), runtime-used (− discarded), text decoder; active for MoE."""
    b = _BUILT[mid]
    spec = tmp_path / "spec.yaml"
    spec.write_text(dump(b["spec"]))
    data, _ = load_catalog(extra=[str(spec)], qualification=True)
    view = next(m for m in data["models"] if m["id"] == mid)
    split = b["oracle"]["split"]
    learned = split["stored_total"] - split["buffers"]
    used = learned - split["stored_unused_by_implementation"]
    assert view["params"]["total"] == split["stored_total"]
    note = view.get("spec_note") or ""
    if not (split["buffers"] or split["stored_unused_by_implementation"] or split["non_text"]):
        assert note == ""  # every stored element is a learned, used text-decoder parameter: nothing to separate
        return
    assert f"Learned parameters: {learned:,}; used at runtime: {used:,}" in note, note
    if split["non_text"]:
        assert f"({split['text_learned_used']:,} in the text decoder)." in note, note
    if "text_active_per_token" in split:  # the record's active count includes the buffers of the active layers
        assert f"{split['text_active_per_token'] + split['buffers']:,}" in note
    with pytest.raises(ValueError, match="qualification preview of a held model type"):
        load_catalog(extra=[str(spec)])  # a normal build refuses every qualification specification


@pytest.mark.parametrize("mid", MODELS)
def test_publication_hold_is_kept(mid):
    rec = resolve_record(load_record(mid))
    model_type = rec["published"]["model_type"]
    if model_type in HELD:
        with pytest.raises(Exception, match="not qualified"):
            render_values(rec)
    assert render_values(rec, qualification=True)["model_type"] == model_type


@pytest.mark.parametrize("mid", [m for m in MODELS if m != "google/gemma-3-270m"])
def test_diagram_is_labelled_text_decoder_only(mid):
    inp = _BUILT[mid]["g"]["sections"][_BUILT[mid]["g"]["input"]]
    assert inp["label"] == "Text tokens · text decoder only" and "draws the text decoder only" in inp["nodes"][0]["d"]


def test_pinned_inputs_verify():
    from qualification_inputs import check_all

    assert check_all() == []


def test_changed_record_is_refused(tmp_path, monkeypatch):
    import qualification_inputs as qi

    copy_dir = tmp_path / "qualification"
    copy_dir.mkdir()
    for f in qi.FOLDER.iterdir():
        (copy_dir / f.name).write_bytes(f.read_bytes())
    target = copy_dir / qi.record_path(MODELS[0]).name
    target.write_bytes(target.read_bytes().replace(b'"num_layers"', b'"num_layers" ', 1))
    monkeypatch.setattr(qi, "FOLDER", copy_dir)
    with pytest.raises(qi.PinError, match="sha256"):
        qi.record(MODELS[0])


def test_global_kv_heads_need_k_eq_v():
    """configuration_gemma4.py L211–216: without attention_k_eq_v, global layers keep num_key_value_heads."""
    p = {"head_dim": 256, "global_head_dim": 512, "num_kv_heads": 2, "num_global_kv_heads": 4}
    assert layer_view({**p, "attention_k_eq_v": True}, "full_attention")["num_kv_heads"] == 4
    assert layer_view({**p, "attention_k_eq_v": False}, "full_attention")["num_kv_heads"] == 2


# ---------------------------------------------------------------- k_eq_v sliding/global attention (31B)
K = "google/gemma-4-31B-it"


def test_wrong_window_is_caught():
    caught(
        _BUILT[K],
        "sliding window 1023",
        g=mutated(_BUILT[K], lambda g: node(sec_of(g, 1), "attend")["attrs"].update(window=1023)),
    )


def test_sliding_drawn_causal_is_caught():
    caught(
        _BUILT[K],
        "masks sliding",
        g=mutated(_BUILT[K], lambda g: node(sec_of(g, 1), "attend")["attrs"].update(mask="causal")),
    )


def test_global_drawn_with_window_is_caught():
    caught(
        _BUILT[K],
        "masks causal",
        g=mutated(_BUILT[K], lambda g: node(sec_of(g, 6), "attend")["attrs"].update(mask="sliding", window=1024)),
    )


def test_wrong_kv_heads_per_layer_type_is_caught():
    caught(_BUILT[K], "32 query heads over 16 KV heads, configuration 32 over 4",
           g=mutated(_BUILT[K], lambda g: node(sec_of(g, 6), "attend")["attrs"].update(kv_heads=16)))  # fmt: skip


def test_values_from_value_projection_on_global_is_caught():
    def edit(g):
        v = copy.deepcopy(node(sec_of(g, 1), "v"))
        sec_of(g, 6)["nodes"].append(v)
        node(sec_of(g, 6), "v_norm")["from"] = [{"n": v["n"]}]

    caught(_BUILT[K], "reuses the key projection", g=mutated(_BUILT[K], edit))


def test_values_from_keys_on_sliding_is_caught():
    def edit(g):
        node(sec_of(g, 1), "v_norm")["from"] = [{"n": node(sec_of(g, 1), "k")["n"]}]

    caught(_BUILT[K], "values come from their own projection", g=mutated(_BUILT[K], edit))


def test_missing_value_norm_is_caught():
    def edit(g):
        sec = sec_of(g, 6)
        vn, cache = node(sec, "v_norm"), node(sec, "cache")
        cache["from"] = [e if e["n"] != vn["n"] else {"n": node(sec, "k")["n"]} for e in cache["from"]]
        sec["nodes"].remove(vn)

    caught(_BUILT[K], "value norm drawn=False", g=mutated(_BUILT[K], edit))


def test_missing_softmax_scale_is_caught():
    caught(
        _BUILT[K],
        "softmax scale None",
        g=mutated(_BUILT[K], lambda g: node(sec_of(g, 1), "attend")["attrs"].pop("scale")),
    )


def test_wrong_rotary_width_is_caught():
    caught(
        _BUILT[K],
        "configuration rotary width 128",
        g=mutated(_BUILT[K], lambda g: node(sec_of(g, 6), "q_rope")["attrs"].update(rotated=512)),
    )


def test_layer_template_must_match_the_configuration():
    b = _BUILT[K]
    caught(b, "expected", template=b["lib"]["layers"]["pre_norm_residual"])
    caught(b, "expected", template=b["lib"]["layers"]["sandwich_residual_ple"])  # a per-layer branch the config lacks


def test_wrong_cache_window_is_caught():
    cache = copy.deepcopy(_BUILT[K]["cache"])
    cache["runtimes"][0]["window"] = 1024
    caught(_BUILT[K], "cache: kv draws", cache=cache)


def test_cache_window_needs_implementation_fact():
    facts = {k: v for k, v in _BUILT[K]["facts"].items() if k != "kv_cache_window"}
    caught(_BUILT[K], "how many positions they keep", facts=facts)


def test_missing_softcap_is_caught():
    def edit(g):
        out = g["sections"][g["output"]]
        cap = node(out, "softcap")
        for n in out["nodes"]:
            n["from"] = [e if e["n"] != cap["n"] else {"n": cap["from"][0]["n"]} for e in n.get("from", [])]
        out["nodes"].remove(cap)

    caught(_BUILT[K], "0 logit soft-cap(s) drawn", g=mutated(_BUILT[K], edit))


def test_silu_instead_of_gelu_tanh_is_caught():
    def edit(g):
        next(n for n in sec_of(g, 1, 1)["nodes"] if n.get("op") == "gelu_tanh")["op"] = "silu"

    caught(_BUILT[K], "the configured activation 'gelu_pytorch_tanh' is gelu_tanh", g=mutated(_BUILT[K], edit))


# ---------------------------------------------------------------- parallel dense MLP ‖ routed experts (26B)
M = "google/gemma-4-26B-A4B-it"


def moe(g):
    return sec_of(g, 1, 1)


def rewire(nid, sources):
    def edit(g):
        node(moe(g), nid)["from"] = [{"n": s} for s in sources]

    return edit


def test_parallel_block_reads_the_pre_norm_residual():
    sec = moe(_BUILT[M]["g"])
    assert sec["inputs"]["residual"]["source"] == "pre_norm_residual"
    assert [e["n"] for e in node(sec, "rnorm")["from"]] == ["in:residual"]  # router input (L1386–1387)
    assert [e["n"] for e in node(sec, "enorm")["from"]] == ["in:residual"]  # expert input (L1388)
    assert {e["n"] for e in node(sec, "gate")["from"]} == {"in"}  # dense MLP on the pre-FFN-normalized state
    assert sorted(e["n"] for e in node(sec, "combine")["from"]) == sorted(
        [node(sec, "dnorm")["n"], node(sec, "enorm2")["n"]]
    )


def test_router_reading_the_normalized_input_is_caught():
    caught(_BUILT[M], "the router reads only the residual", g=mutated(_BUILT[M], rewire("rnorm", ["in"])))


def test_experts_reading_the_normalized_input_is_caught():
    caught(_BUILT[M], "experts' norm reads the residual", g=mutated(_BUILT[M], rewire("enorm", ["in"])))


def test_dense_mlp_reading_the_residual_is_caught():
    caught(
        _BUILT[M],
        "the dense MLP reads only the pre-FFN-normalized input",
        g=mutated(_BUILT[M], rewire("gate", ["in:residual"])),
    )


def test_missing_router_input_is_caught():
    caught(_BUILT[M], "rmsnorm takes 1–1 input(s), has 0", g=mutated(_BUILT[M], rewire("rnorm", [])))


def test_sum_of_one_branch_is_caught():
    def edit(g):
        sec = moe(g)
        node(sec, "combine")["from"] = [{"n": node(sec, "dnorm")["n"]}, {"n": node(sec, "down")["n"]}]

    caught(_BUILT[M], "sums two post-normalized branches", g=mutated(_BUILT[M], edit))


def test_residual_from_after_the_norm_is_caught():
    caught(_BUILT[M], "must come from before the pre-norm",
           g=mutated(_BUILT[M], lambda g: moe(g)["inputs"]["residual"].update(source="per_layer_input")))  # fmt: skip


# ---------------------------------------------------------------- KV reuse, per-layer inputs, double-wide FFN
E2, E4 = "google/gemma-4-E2B-it", "google/gemma-4-E4B-it"


def first_reuse(b):
    return b["oracle"]["reuse_layers"][0] + 1


def test_wrong_kv_source_layer_is_caught():
    b = _BUILT[E4]
    layer = first_reuse(b)
    caught(
        b,
        "the configuration's producer is layer",
        g=mutated(b, lambda g: node(sec_of(g, layer), "shared")["attrs"].update(source_layer=layer - 1)),
    )


def test_reuse_layer_with_a_cache_is_caught():
    b = _BUILT[E4]
    layer = first_reuse(b)

    def edit(g):
        own = copy.deepcopy(node(sec_of(g, 1), "cache"))
        sec_of(g, layer)["nodes"].append(own)

    caught(b, "owns no cache", g=mutated(b, edit))


def test_reuse_reading_its_own_projection_is_caught():
    b = _BUILT[E4]
    layer = first_reuse(b)
    caught(b, "must come from the kv_producer input",
           g=mutated(b, lambda g: node(sec_of(g, layer), "shared").update(**{"from": [{"n": "in"}]})))  # fmt: skip


def test_discarded_tensors_must_be_accounted_for():
    """Without the `discarded` declaration the stored, unused k/v weights of reuse layers are undescribed."""
    lib = copy.deepcopy(_BUILT["_lib"])
    lib["mechanisms"]["gemma4_attention"]["features"]["kv_reuse"].pop("discarded")
    with pytest.raises(GraphError, match="tensors not described"):
        build(E2, lib=lib)


def test_per_layer_branch_without_its_input_is_caught():
    b = _BUILT[E2]

    def edit(g):
        mul = node(sec_of(g, 1, 2), "mul")
        mul["from"] = [e if e["n"] != "in:per_layer" else {"n": "in"} for e in mul["from"]]

    caught(b, "multiply joins the activated gate and the per-layer input", g=mutated(b, edit))


def test_per_layer_branch_without_configuration_is_caught():
    b = _BUILT[E2]
    caught(b, "no per-layer inputs", p={**b["p"], "per_layer_input_size": 0})


def test_double_wide_width_on_a_non_reuse_layer_is_caught():
    b = _BUILT[E2]

    def edit(g):
        gate = next(n for n in sec_of(g, 1, 1)["nodes"] if n.get("tensor") == "mlp.gate_proj.weight")
        gate["shape"] = gate["shape"][:-1] + [gate["shape"][-1] * 2]

    caught(b, "configuration gives", g=mutated(b, edit))


def test_e2b_ffn_widths_double_only_on_reuse_layers():
    b = _BUILT[E2]
    modes = b["oracle"]["sharing_modes"]
    t = text_config(pinned_raw(E2)[0])
    for i, mode in enumerate(modes):
        gate = next(n for n in sec_of(b["g"], i + 1, 1)["nodes"] if n.get("tensor") == "mlp.gate_proj.weight")
        assert gate["shape"][-1] == t["intermediate_size"] * (2 if mode == "reuse" else 1), i


# ---------------------------------------------------------------- query-scalar attention, linear RoPE (Gemma 3)
G3 = "google/gemma-3-27b-it"


def test_gemma3_scale_and_rope_follow_the_configuration():
    b = _BUILT[G3]
    t = text_config(pinned_raw(G3)[0])
    at = node(sec_of(b["g"], 1), "attend")["attrs"]
    assert abs(at["scale"] - t["query_pre_attn_scalar"] ** -0.5) < 1e-12
    glob = sec_of(b["g"], b["oracle"]["layer_types"].index("full_attention") + 1)
    assert node(glob, "q_rope")["attrs"]["linear_factor"] == t["rope_scaling"]["factor"]
    assert "linear_factor" not in node(sec_of(b["g"], 1), "q_rope")["attrs"]  # sliding layers do not scale
    assert "v_norm" not in {n["id"] for n in sec_of(b["g"], 1)["nodes"]}


def test_gemma3_wrong_scale_is_caught():
    caught(
        _BUILT[G3],
        "softmax scale",
        g=mutated(_BUILT[G3], lambda g: node(sec_of(g, 1), "attend")["attrs"].update(scale=128**-0.5)),
    )


def test_gemma3_missing_linear_scaling_is_caught():
    b = _BUILT[G3]
    layer = b["oracle"]["layer_types"].index("full_attention") + 1
    caught(
        b,
        "linear RoPE factor None",
        g=mutated(b, lambda g: node(sec_of(g, layer), "q_rope")["attrs"].pop("linear_factor")),
    )


def test_gemma3_value_norm_is_caught():
    def edit(g):
        sec = sec_of(g, 1)
        v, cache = node(sec, "v"), node(sec, "cache")
        vn = {
            "id": "v_norm",
            "op": "rmsnorm",
            "n": "Value norm",
            "shape": v["shape"],
            "attrs": {"learned_scale": False},
            "from": [{"n": v["n"]}],
            "ic": "norm",
            "tags": [],
        }
        sec["nodes"].append(vn)
        cache["from"] = [e if e["n"] != v["n"] else {"n": "Value norm"} for e in cache["from"]]

    caught(_BUILT[G3], "value norm drawn=True", g=mutated(_BUILT[G3], edit))


# ---------------------------------------------------------------- essential facts missing: admission refuses
def consistent(rec, field, value):
    for c in rec["checks"]:
        if c["field"] == field:
            c["value"] = value
            for cand in c["candidates"]:
                cand["value"] = value
    if field in rec["facts"]:
        rec["facts"][field]["value"] = value
    if value is None:
        rec["published"].pop(field, None)
    else:
        rec["published"][field] = value
    return rec


@pytest.mark.parametrize(
    "mid,field,value,message",
    [
        (
            M,
            "moe_expert_intermediate",
            None,
            "Parallel MoE block without|Required published inputs are unavailable: moe_expert_intermediate",
        ),
        (E2, "per_layer_vocab_size", None, "Per-layer inputs without the per-layer vocabulary"),
        (E2, "kv_shared_layer_count", 35, "KV sharing without a producer"),
        (K, "num_global_kv_heads", None, "k_eq_v without a global key-value head count"),
        (G3, "query_pre_attn_scalar", None, "Global-layer head layout|Unrecognized configuration keys"),
    ],
)
def test_missing_essential_facts_stop_admission(mid, field, value, message):
    rec = consistent(load_record(mid), field, value)
    with pytest.raises(Exception, match=message):
        compile_record(rec, None, qualification=True)


def test_unknown_configuration_key_stops_admission():
    rec = load_record(K)
    rec["config_coverage"]["unconsumed"].append("text_config.some_new_mechanism")
    with pytest.raises(Exception, match="Unrecognized configuration keys"):
        compile_record(rec, None, qualification=True)


def test_publisher_effective_count_is_never_derived():
    """The E-series cards state an 'effective' count without a definition: quoted with its line in the checkpoint
    evidence, never computed or stated in the generated specification."""
    for mid in (E2, E4):
        assert "effective" not in dump(_BUILT[mid]["spec"]).lower()
        evidence = (ROOT / "evidence" / "checkpoints" / f"{mid.replace('/', '__')}.yaml").read_text()
        assert "effective" in evidence and "not reproduced" in evidence
