"""Configured vocabulary against the stored embedding: match passes, extra rows hold, missing rows block.

Extra rows are never subtracted or assumed to be padding, and the tokenizer is never consulted: tokenizer padding
is not parameter padding. The check runs in both 6B manifest builders, in validate() on the manifest's own shapes,
and the compile paths require an exact replay of pinned evidence, so an edited manifest cannot bypass it.
"""

import copy
import csv
import inspect
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "reader"), str(ROOT / "tools")]

import candidate_import as ci  # noqa: E402
from archwatch import extract, weights  # noqa: E402

V, H = 1000, 64
HOLD, BLOCK = ci.VOCABULARY_HOLD, ci.AdmissionBlocked


def bf16(*shape):
    return dict(dtype="BF16", shape=list(shape))


def check(tensors, vocab=V, hidden=H, tied=None, num_layers=2):
    inputs, heads, biases = weights.vocabulary_matrices(tensors, num_layers=num_layers)
    return ci.vocabulary_hold(vocab, hidden, tensors, inputs, heads, tied, biases)


def model(**extra):
    return {"model.embed_tokens.weight": bf16(V, H), "model.layers.0.mlp.up_proj.weight": bf16(H, H), **extra}


# ---------------------------------------------------------------- policy


def test_matching_rows_pass_tied_and_untied():
    assert check(model(), tied=True) is None
    assert check(model(**{"lm_head.weight": bf16(V, H)}), tied=False) is None
    assert check(model(**{"lm_head.weight": bf16(V, H), "lm_head.bias": dict(dtype="BF16", shape=[V])})) is None


def test_extra_rows_hold_and_are_never_subtracted():
    t = model(**{"model.embed_tokens.weight": bf16(V + 24, H)})
    reason = check(t, tied=True)
    assert reason.startswith(HOLD) and "24 more rows" in reason and "not treated as padding" in reason
    counted = weights.count(copy.deepcopy(t), None, num_layers=2)["by_component"]["embedding"]
    assert counted == (V + 24) * H  # the count keeps every stored row


def test_fewer_rows_block_in_the_embedding_head_or_bias():
    with pytest.raises(BLOCK, match="999 rows"):
        check(model(**{"model.embed_tokens.weight": bf16(V - 1, H)}))
    with pytest.raises(BLOCK, match="lm_head.weight has 900 rows"):
        check(model(**{"lm_head.weight": bf16(900, H)}), tied=False)
    with pytest.raises(BLOCK, match="lm_head.bias has 10 entries"):
        check(model(**{"lm_head.weight": bf16(V, H), "lm_head.bias": dict(dtype="BF16", shape=[10])}))
    with pytest.raises(BLOCK):  # a block wins over any hold found alongside it
        check(model(**{"model.embed_tokens.weight": bf16(V - 1, H), "lm_head.weight": bf16(V + 5, H)}))


def test_head_mismatches_hold():
    assert "more rows" in check(model(**{"lm_head.weight": bf16(V + 8, H)}), tied=False)
    assert "more entries" in check(model(**{"lm_head.weight": bf16(V, H), "lm_head.bias": bf16(V + 1)}))
    assert "ties the embeddings" in check(model(**{"lm_head.weight": bf16(V, H)}), tied=True)
    assert "no output head" in check(model(), tied=False)
    assert "bias stored without" in check(model(**{"lm_head.bias": bf16(V)}))
    assert "2 candidate output heads" in check(model(**{"lm_head.weight": bf16(V, H), "output.weight": bf16(V, H)}))


@pytest.mark.parametrize("vocab", [None, 0, -5, True, "1000", 1000.0])
def test_missing_or_malformed_configured_vocabulary_holds(vocab):
    assert "not inferred from tensors" in check(model(), vocab=vocab)


@pytest.mark.parametrize("hidden", [None, 0, -1, False])
def test_missing_hidden_size_holds(hidden):
    assert "hidden_size missing" in check(model(), hidden=hidden)


@pytest.mark.parametrize("shape", [[V], [V, H, 1], [0, H], [-V, H], [V, 0], ["1000", H], None])
def test_malformed_embedding_shapes_hold(shape):
    assert "malformed shape" in check(model(**{"model.embed_tokens.weight": dict(dtype="BF16", shape=shape)}))


def test_transposed_and_other_widths_hold():
    assert "transposed" in check(model(**{"model.embed_tokens.weight": bf16(H, V)}))
    assert "of another width" in check(model(**{"model.embed_tokens.weight": bf16(V, H // 2)}))


@pytest.mark.parametrize(
    "entry",
    [dict(dtype="U8", shape=[V, H // 2]), dict(dtype="I8", shape=[V, H]), dict(dtype="F8_E4M3", shape=[V, H])]
    + [dict(dtype="BF16", shape=[V, H], tp_parts=2), dict(dtype="U8", shape=[V, H], fp4_packed=True)],
)
def test_quantized_packed_or_sharded_embeddings_hold(entry):
    assert "packed, quantized or sharded" in check(model(**{"model.embed_tokens.weight": entry}))


def test_missing_or_multiple_input_embeddings_hold():
    t = model()
    del t["model.embed_tokens.weight"]
    assert "0 candidate input embeddings" in check(t)
    two = model(**{"tok_embeddings.weight": bf16(V, H)})
    assert "2 candidate input embeddings" in check(two)


def test_only_the_decoder_input_embedding_is_compared():
    t = model(
        **{
            "model.layers.2.embed_tokens.weight": bf16(V + 7, H),  # MTP layer stored after num_layers
            "mtp.embed_tokens.weight": bf16(V + 7, H),
            "model.embed_tokens_per_layer.weight": bf16(V, 2 * H),  # per-layer lookup table
            "model.vision_tower.embeddings.patch_embedding.weight": bf16(H, 3),
            "model.embed_audio.embedding_projection.weight": bf16(H, 9),
            "model.layers.0.mlp.down_proj.weight_scale_inv": dict(dtype="F32", shape=[1, 1]),
        }
    )
    assert weights.vocabulary_matrices(t, num_layers=2) == (["model.embed_tokens.weight"], [], [])
    assert check(t, tied=True) is None


def test_nested_multimodal_names_and_text_config_vocabulary():
    t = {
        "model.language_model.embed_tokens.weight": bf16(V, H),
        "model.language_model.layers.0.mlp.up_proj.weight": bf16(H, H),
        "lm_head.weight": bf16(V, H),
    }
    assert weights.vocabulary_matrices(t, num_layers=1) == (
        ["model.language_model.embed_tokens.weight"],
        ["lm_head.weight"],
        [],
    )
    config = dict(model_type="multimodal", text_config=dict(vocab_size=V, hidden_size=H, num_hidden_layers=1))
    facts = extract.extract(config)
    assert facts["vocab_size"][0] == V and facts["vocab_size"][1].startswith("config:")
    assert check(t, vocab=facts["vocab_size"][0], tied=False) is None


def test_no_tokenizer_input_and_no_inference_from_tensors():
    params = inspect.signature(ci.vocabulary_hold).parameters
    assert not any("token" in p for p in params)
    src = inspect.getsource(ci.vocabulary_hold)
    assert "vocab_size =" not in src and "-=" not in src  # never rewrites the vocabulary or subtracts rows


# ---------------------------------------------------------------- the 46 released checkpoints


MATRIX = {r["model"]: r for r in csv.DictReader((ROOT / "docs/architecture-coverage-46.csv").open())}


@pytest.mark.parametrize("mid", sorted(MATRIX))
def test_every_released_checkpoint_passes_from_independent_config(mid):
    import coverage_audit as ca

    row = MATRIX[mid]
    _, _, c, h, _, _ = ca.inputs(mid, row["revision"], mid.replace("/", "__"), row["yaml"] == "hybrid")
    if not c:
        pytest.skip(f"{mid}: pinned config not available locally")
    native = "n_layers" in c and "dim" in c
    f = {k: v[0] for k, v in (extract.extract_mistral_params(c)[0] if native else extract.extract(c)).items()}
    assert f["vocab_size"] == int(row["vocab_size"])
    inputs, heads, biases = weights.vocabulary_matrices(h, num_layers=int(row["layers"]))
    assert (
        ci.vocabulary_hold(f["vocab_size"], f["hidden_size"], h, inputs, heads, f.get("tied_embeddings"), biases)
        is None
    )


# ---------------------------------------------------------------- enforcement on the admission paths

QWEN = "Qwen/Qwen3-30B-A3B"


@pytest.fixture(scope="module")
def adapters():
    import replay_adapters

    return replay_adapters


@pytest.fixture(scope="module")
def qwen(adapters):
    return adapters.import_candidate(QWEN)


def embedding_op(candidate):
    return next(c for c in candidate["components"] if c["role"] == "embedding")["operations"][0]


def test_edited_manifests_cannot_bypass(adapters, qwen):
    def edited(rows=None, vocab=None):
        m = copy.deepcopy(qwen)
        op = embedding_op(m)
        name = next(iter(op["tensors"]))
        if rows is not None:
            op["tensors"][name][0] = rows
        if vocab is not None:
            op["dimensions"]["vocab_size"] = vocab
        return m

    v = embedding_op(qwen)["dimensions"]["vocab_size"]
    with pytest.raises(ValueError, match="ready candidate has unresolved findings"):
        adapters.compile_replay(yaml.safe_dump(edited(rows=v + 64)))
    with pytest.raises(BLOCK):
        adapters.compile_replay(yaml.safe_dump(edited(rows=v - 1)))
    # Changing shape and vocabulary together satisfies the manifest check, but not the pinned evidence.
    with pytest.raises(ci.EvidenceMismatch):
        adapters.compile_replay(yaml.safe_dump(edited(rows=v + 64, vocab=v + 64)))
    held = edited(rows=v + 64)
    held["review"] = dict(status="held", holds=["Some other hold"])
    with pytest.raises(ValueError, match="require a recorded vocabulary hold"):
        adapters.compile_replay(yaml.safe_dump(held))
    no_embedding = copy.deepcopy(qwen)
    embedding_op(no_embedding)["tensors"] = {}
    with pytest.raises(ValueError, match="0 recorded input embedding"):
        adapters.compile_replay(yaml.safe_dump(no_embedding))


def test_pinned_evidence_disagreement_holds_or_blocks_the_builder(adapters, monkeypatch):
    real = adapters.audit.inputs

    def with_vocab(vocab):
        def inputs(*args):
            cs, hs, c, h, ch, hh = real(*args)
            c = copy.deepcopy(c)
            c.get("text_config", c)["vocab_size"] = vocab
            return cs, hs, c, h, ch, hh

        return inputs

    v = int(MATRIX[QWEN]["vocab_size"])
    monkeypatch.setattr(adapters.audit, "inputs", with_vocab(v - 100))  # 100 more stored rows than configured
    held = adapters.import_candidate(QWEN)
    assert held["review"]["status"] == "held"
    assert any(h.startswith(HOLD) and "100 more rows" in h for h in held["review"]["holds"])
    assert held["counts"]["total"] == int(MATRIX[QWEN]["params"])  # nothing subtracted
    with pytest.raises(ValueError, match="not ready"):
        ci.validate(held, {})
    monkeypatch.setattr(adapters.audit, "inputs", with_vocab(v + 1))  # fewer stored rows than configured
    with pytest.raises(BLOCK):
        adapters.import_candidate(QWEN)


def test_the_llama_pilot_enforces_the_same_rule():
    import llama_import

    try:
        candidate = llama_import.import_candidate()
    except FileNotFoundError as error:  # gated config: public CI has no access; trusted runs fetch it
        if "must be fetched first" not in str(error):
            raise
        pytest.skip("Llama pilot config requires gated evidence")
    assert candidate["review"] == dict(status="ready_for_review", holds=[])
    token = next(c for c in candidate["components"] if c["role"] == "embedding")["operations"][0]
    padded = copy.deepcopy(candidate)
    tok = next(c for c in padded["components"] if c["role"] == "embedding")["operations"][0]
    tok["tensors"][next(iter(tok["tensors"]))][0] = token["dimensions"]["vocab"] + 256
    with pytest.raises(ValueError, match="ready candidate has unresolved findings"):
        ci.compile_candidate(yaml.safe_dump(padded, sort_keys=False))
    short = copy.deepcopy(candidate)
    out = next(c for c in short["components"] if c["role"] == "head")["operations"][0]
    out["tensors"]["lm_head.weight"][0] -= 1
    with pytest.raises(BLOCK):
        ci.compile_candidate(yaml.safe_dump(short, sort_keys=False))


@pytest.mark.evidence
def test_nemotron_embedding_is_recorded_as_the_embedding(adapters):
    m = adapters.import_candidate("nvidia/Nemotron-H-8B-Base-8K")
    roles = {c["role"]: c["operations"][0]["tensors"] for c in m["components"] if c["role"] in ("embedding", "head")}
    assert list(roles["embedding"]) == ["embeddings.weight"] and "embeddings.weight" not in roles["head"]


# ---------------------------------------------------------------- independent review findings (7A.3)


@pytest.mark.parametrize(
    "extra,tied,hidden",
    [
        ({"lm_head.weight": bf16(V, H)}, True, H),  # contradictory tie flag
        ({"lm_head.weight": bf16(V, H), "output.weight": bf16(V, H)}, None, H),  # two candidate heads
        ({"lm_head.weight": dict(dtype="I8", shape=[V, H])}, False, H),  # unsupported head layout
        ({}, "false", H),  # malformed tie flag
        ({}, None, None),  # missing hidden_size: rows are still comparable
        ({"lm_head.bias": bf16(V)}, None, H),  # bias without a head
    ],
)
def test_missing_rows_block_even_when_other_findings_would_hold(extra, tied, hidden):
    t = model(**{"model.embed_tokens.weight": bf16(V - 1, H), **extra})
    with pytest.raises(BLOCK, match="999 rows"):
        check(t, tied=tied, hidden=hidden)


@pytest.mark.parametrize(
    "bias",
    [dict(dtype="I8", shape=[V]), dict(dtype="U8", shape=[V]), dict(dtype="BF16", shape=[V], tp_parts=2)]
    + [dict(dtype="F8_E4M3", shape=[V]), dict(dtype="BF16", shape=[V, 1])],
)
def test_output_bias_layout_is_validated_like_the_matrices(bias):
    reason = check(model(**{"lm_head.weight": bf16(V, H), "lm_head.bias": bias}), tied=False)
    assert reason and reason.startswith(HOLD)


@pytest.mark.parametrize("value", ["false", "true", "0", "1", 0, 1, [], {}])
def test_a_malformed_tie_flag_is_recorded_never_coerced_and_holds(value):
    facts = extract.extract(dict(vocab_size=V, hidden_size=H, num_hidden_layers=2, tie_word_embeddings=value))
    assert "tied_embeddings" not in facts and facts["tied_embeddings_invalid"][0] == repr(value)
    assert "malformed" in check(model(), tied=value)
    for real in (True, False):
        facts = extract.extract(dict(vocab_size=V, hidden_size=H, num_hidden_layers=2, tie_word_embeddings=real))
        assert facts["tied_embeddings"][0] is real and "tied_embeddings_invalid" not in facts
    assert "tied_embeddings" not in extract.extract(dict(vocab_size=V, hidden_size=H, num_hidden_layers=2))


def test_a_malformed_tie_flag_holds_the_replay_builder(adapters, monkeypatch):
    real = adapters.audit.inputs

    def inputs(*args):
        cs, hs, c, h, ch, hh = real(*args)
        c = copy.deepcopy(c)
        c["tie_word_embeddings"] = "false"
        return cs, hs, c, h, ch, hh

    monkeypatch.setattr(adapters.audit, "inputs", inputs)
    held = adapters.import_candidate(QWEN)
    assert held["review"]["status"] == "held"
    assert any("tie_word_embeddings is malformed" in h for h in held["review"]["holds"])
