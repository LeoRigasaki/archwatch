"""Pinned Llama 3 shadow adapter. Rebuild the decoder from config and all BF16 tensor headers."""

import gzip
import hashlib
import json
import math

import yaml

from archwatch import weights
from candidate_import import ROOT, EvidenceMismatch, canonical, vocabulary_hold

ADAPTER = "llama-dense-gqa-v1"
MID = "meta-llama/Meta-Llama-3-8B-Instruct"
REV = "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2"
SLUG = MID.replace("/", "__")
RECORD = ROOT / "reader/checks/fixtures/popular" / (SLUG + ".json")
FOLDER = ROOT / "tests/fixtures/real" / (SLUG + "@" + REV)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"Evidence hash mismatch: {path.name}")
    return data


def load_record():
    return json.loads(checked(RECORD, "977d6ad0f7e5427297404da13a7d9d69916a74cba2d9533b6108e8899d2e556e"))


def operation(name, kind, inputs, dims, tensors, state=(), **attributes):
    return dict(
        id=name,
        mechanism=kind,
        inputs=inputs,
        dimensions=dims,
        tensors=tensors,
        state=list(state),
        attributes=attributes,
        evidence=["config", "headers", "mapping"],
    )


def component(name, role, ops, layers=0):
    schedule = [dict(repeat=layers, pattern=[[op["id"] for op in ops]])] if layers else []
    return dict(id=name, role=role, scope="drawn", layers=layers, schedule=schedule, operations=ops)


def import_candidate():
    import reader_candidate as rc

    manifest = json.loads(
        checked(FOLDER / "MANIFEST.json", "889b1c8698bcb4fb36beaa47fb4dcb6806e30ccf0a14cf04cba06a5329f36cc7")
    )
    if manifest["checkpoint"] != MID + "@" + REV:
        raise ValueError("Wrong evidence checkpoint")
    files = manifest["files"]
    checked(FOLDER / "sources.json", files["sources.json"])
    config = rc.read_file(MID, REV, "config.json", offline=True)
    cfg = json.loads(config)
    packed = checked(FOLDER / "tensors.json.gz", files["tensors.json.gz"])
    inventory = json.loads(gzip.decompress(packed))
    n, h, d, q, k, v = (
        cfg[key]
        for key in (
            "num_hidden_layers",
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "vocab_size",
        )
    )
    if (
        cfg["model_type"] != "llama"
        or cfg["hidden_act"] != "silu"
        or cfg["attention_bias"]
        or cfg["tie_word_embeddings"]
        or cfg["rope_scaling"] is not None
        or h % q
        or q % k
        or q <= k
    ):
        raise ValueError("Unsupported Llama layout")
    width = h // q
    kv = k * width
    embed = {"model.embed_tokens.weight": [v, h]}
    head = {"model.norm.weight": [h], "lm_head.weight": [v, h]}
    attn = {
        "input_layernorm.weight": [h],
        "self_attn.q_proj.weight": [h, h],
        "self_attn.k_proj.weight": [kv, h],
        "self_attn.v_proj.weight": [kv, h],
        "self_attn.o_proj.weight": [h, h],
    }
    ffn = {
        "post_attention_layernorm.weight": [h],
        "mlp.gate_proj.weight": [d, h],
        "mlp.up_proj.weight": [d, h],
        "mlp.down_proj.weight": [h, d],
    }
    shapes = {**embed, **head}
    for layer in range(n):
        shapes.update({f"model.layers.{layer}.{name}": shape for name, shape in (attn | ffn).items()})
    if inventory != {name: dict(dtype="BF16", shape=shape) for name, shape in shapes.items()}:
        raise ValueError("Tensor inventory differs from decoder layout")
    inputs, heads, biases = weights.vocabulary_matrices(inventory, num_layers=n)
    vocab = vocabulary_hold(v, h, inventory, inputs, heads, cfg["tie_word_embeddings"], biases)
    total = sum(math.prod(s) for s in shapes.values())
    token = operation("tokens", "embedding", [], dict(vocab=v, hidden=h), embed)
    attention = operation(
        "attn",
        "gqa",
        ["input"],
        dict(
            hidden=h,
            heads=q,
            kv_heads=k,
            head_dim=width,
            context=cfg["max_position_embeddings"],
            cache_bytes_per_token=2 * 2 * kv,
        ),
        attn,
        ["key", "value"],
        rope_theta=cfg["rope_theta"],
        norm_eps=cfg["rms_norm_eps"],
        pre_norm=True,
        residual=True,
    )
    dense = operation(
        "ffn",
        "swiglu",
        ["attn"],
        dict(hidden=h, intermediate=d),
        ffn,
        activation=cfg["hidden_act"],
        norm_eps=cfg["rms_norm_eps"],
        pre_norm=True,
        residual=True,
    )
    output = operation(
        "logits", "untied_head", ["decoder.ffn"], dict(hidden=h, vocab=v), head, norm_eps=cfg["rms_norm_eps"]
    )
    mapping = ROOT / "reader/evidence/implementations.yaml"
    key = "transformers-llama@c23aa74"
    url = yaml.safe_load(mapping.read_bytes())["implementations"][key]["url"]
    return dict(
        version=1,
        adapter=ADAPTER,
        checkpoint=dict(repo=MID, revision=REV),
        components=[
            component("embedding", "embedding", [token]),
            component("decoder", "decoder", [attention, dense], n),
            component("head", "head", [output]),
        ],
        counts=dict(policy=2, total=total, embedding=h * v, active=total - h * v, mtp=0, evidence=["headers"]),
        evidence=[
            dict(
                id="config",
                kind="config",
                source=MID,
                revision=REV,
                sha256=digest(config),
                locator="config.json",
                claims=["/components"],
            ),
            dict(
                id="headers",
                kind="inventory",
                source=MID,
                revision=REV,
                sha256=digest(packed),
                locator="tensors.json.gz",
                claims=["/components", "/counts"],
            ),
            dict(
                id="mapping",
                kind="legacy",
                source=str(mapping.relative_to(ROOT)),
                revision=url.split("/blob/")[1].split("/")[0],
                sha256=digest(mapping.read_bytes()),
                locator=key,
                claims=["/components"],
            ),
        ],
        review=dict(status="held", holds=[vocab]) if vocab else dict(status="ready_for_review", holds=[]),
    )


def to_record(candidate):
    # This pilot allows only an exact replay of the independently derived evidence.
    expected = import_candidate()
    for key in expected:
        if canonical(candidate[key]) != canonical(expected[key]):
            raise EvidenceMismatch(f"Candidate {key} differs from pinned evidence")
    record = load_record()
    token, decoder, output = candidate["components"]
    globals_ = token["operations"][0]["tensors"] | output["operations"][0]["tensors"]
    attention, ffn = decoder["operations"]
    a = attention["dimensions"]
    n = decoder["layers"]
    mixer = attention["tensors"] | {
        "post_attention_layernorm.weight": ffn["tensors"]["post_attention_layernorm.weight"]
    }
    mlp = {k: v for k, v in ffn["tensors"].items() if k.startswith("mlp.")}
    fields = dict(
        block_shapes=dict(
            globals={k.removeprefix("model."): v for k, v in globals_.items()},
            mixers={"full_attention": dict(layers=n, tensors=mixer)},
            ffns=[dict(layer_ranges=[[0, n - 1]], tensors=mlp)],
        ),
        layer_type_counts={"full_attention": n},
        num_layers=n,
        hidden_size=a["hidden"],
        num_attention_heads=a["heads"],
        num_kv_heads=a["kv_heads"],
        head_dim=a["head_dim"],
        context_length=a["context"],
        vocab_size=token["operations"][0]["dimensions"]["vocab"],
        layer_types=["full_attention"] * n,
        ffn_intermediate=ffn["dimensions"]["intermediate"],
        activation=ffn["attributes"]["activation"],
        rope=dict(rope_theta=attention["attributes"]["rope_theta"]),
        params_total=candidate["counts"]["total"],
    )
    for key, value in fields.items():
        if record["published"][key] != value:
            raise ValueError(f"Legacy record disagreement: {key}")
    if record["cache"]["grows_per_token_bytes"] != n * a["cache_bytes_per_token"]:
        raise ValueError("KV cache disagreement")
    # Pinned records use sorted JSON keys, including nested tensor maps.
    record["published"].update(json.loads(canonical(fields)))
    return record
