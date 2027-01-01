"""Generator independence, static analysis on synthetic sources, labels and determinism (tools/arch_*.py)."""

import ast
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "reader", ROOT / "src", ROOT / "tools"):
    sys.path.insert(0, str(p))

import arch_ir as ir  # noqa: E402
import arch_lower as lo  # noqa: E402
import arch_trace as tr  # noqa: E402

GENERATOR = [
    ROOT / "tools" / f
    for f in (
        "research_guard.py",
        "arch_ir.py",
        "arch_visits.py",
        "arch_account.py",
        "arch_flow.py",
        "arch_trace.py",
        "arch_lower.py",
        "arch_generate.py",
        "arch_mtp.py",
        "arch_semantics.py",
        "arch_stack.py",
        "arch_draft.py",
    )
]
PACKETS = {p: ROOT / "build/6d6/packets" / f"{p}.yaml" for p in ("qwen4-35b-a3b", "deepseek-v3.2")}


def strings(path):
    return [
        n.value
        for n in ast.walk(ast.parse(path.read_text()))
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    ]


def test_generator_never_reads_references_or_evaluation_packs():
    for path in GENERATOR:
        text = path.read_text()
        for fragment in ("6d6/reference", "6d6/evaluation", "reference/", "evaluation/", "arch_score"):
            assert fragment not in text, (path.name, fragment)
        imports = {
            a.name for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names
        } | {n.module for n in ast.walk(ast.parse(text)) if isinstance(n, ast.ImportFrom)}
        assert "arch_score" not in imports and "lab_sections" not in imports


def test_generator_names_no_model_or_family():
    families = ("qwen", "deepseek", "gemma", "llama", "kimi", "mistral", "glm", "phi", "lfm", "nemotron", "gpt")
    for path in GENERATOR:
        for s in strings(path):
            low = s.lower()
            assert not any(f in low for f in families), (path.name, s)


SOURCE = """
import torch
from torch import nn

world = 2


class Config:
    hidden = 8
    heads = 2
    experts = 4
    top = 2
    layers = 3
    dense_until = 1


class Router(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(c.experts, c.hidden))
        self.top = c.top

    def forward(self, x):
        scores = torch.matmul(x, self.weight.t()).sigmoid()
        mask = scores.new_ones(scores.shape).scatter_(1, scores.topk(1)[1], False)
        scores = scores.masked_fill(mask, 0.0)
        idx = scores.topk(self.top, dim=-1)[1]
        weights = scores.gather(1, idx)
        weights *= 2.5
        return weights, idx


class Block(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        self.norm = nn.LayerNorm(c.hidden)
        self.proj = nn.Linear(c.hidden, c.hidden * 2, bias=i % 2 == 0)
        self.out = nn.Linear(c.hidden * 2 // world, c.hidden)
        self.router = Router(c) if i >= c.dense_until else None

    def forward(self, x):
        h = self.proj(self.norm(x))
        if self.router is not None and True or False:
            w, idx = self.router(x)
        return x + self.out(h)


class Model(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed = nn.Embedding(16, c.hidden)
        self.blocks = nn.ModuleList([Block(c, i) for i in range(c.layers)])

    def forward(self, ids: torch.Tensor):
        x = self.embed(ids)
        for b in self.blocks:
            x = b(x)
        return x
"""


@pytest.fixture()
def built():
    src = ir.Source({"m.py": SOURCE})
    cfg = ir.make_config(src, {}, "Config") if hasattr(ir, "make_config") else None
    if cfg is None:
        pytest.skip("make_config unavailable")
    b = ir.Builder(src, cfg)
    inst = b.instantiate("Model", [cfg], {}, "")
    return src, b, inst


def test_constructor_shapes_globals_and_bias_rule(built):
    _, _, inst = built
    h = 8
    # Embeddings, norms (affine), projections (+ bias on even layers), outputs (input width halved by the module
    # global), routers on layers 1 and 2 only.
    count = 16 * h
    for i in range(3):
        count += 2 * h + h * 2 * h + (2 * h if i % 2 == 0 else 0) + (2 * h // 2) * h + h
        count += 4 * h if i >= 1 else 0
    assert ir.params(inst) == count


def test_mask_join_and_scalar_steps_are_kept(built):
    _, b, inst = built
    t = tr.Tracer(b)
    t.root(inst)
    stack = max(t.stacks, key=lambda s: len(s.templates))
    nodes = [n for tpl in stack.templates.values() for n in tpl["nodes"]]
    ops = {n.op for n in nodes}
    assert "mask" in ops, "a mask computed elsewhere must stay a node, not a pass-through"
    scaled = [n for n in nodes if n.op == "multiply" and n.attrs.get("expr")]
    assert any("2.5" in n.attrs["expr"] or "*=" in n.attrs["expr"] for n in scaled)
    kept, _ = lo.simplify(nodes)
    hosts = [n for n in kept if n.attrs.get("post")]
    assert hosts and all(n.attrs.get("post_lines") for n in hosts), "folded steps keep their source lines"


def test_layer_variants_follow_config_conditionals(built):
    _, b, inst = built
    t = tr.Tracer(b)
    t.root(inst)
    stack = next(s for s in t.stacks if len(s.variants) == 3)
    assert len(stack.templates) >= 2  # dense first layer, routed layers after it
    assert stack.variants[0] != stack.variants[1]


def test_labels_use_source_spelling_and_abbreviations():
    lo.learn_acronyms(["# MoE routing with QKV and NOT a word", "IDs of tokens"])
    assert lo.human("in_proj_qkv") == "In proj QKV"
    assert lo.human("ffn_norm") == "FFN norm"
    assert lo.human("causal_conv1d_fn") == "Causal conv1d FN"
    assert lo.human("not_used") == "Not used"  # an English word written in caps is not an acronym
    assert lo.human("token_ids") == "Token IDs"
    assert lo.human("sqrt") == "SQRT"  # vowel-less tokens read as abbreviations; ops get words via OP_WORDS
    assert lo.OP_WORDS["sqrt"] == "Square root"


def test_layout_places_late_values_next_to_their_consumer():
    order = ["a", "b", "c", "d", "gate", "e"]
    inputs = {"a": [], "b": ["a"], "c": ["b"], "d": ["c"], "gate": ["a"], "e": ["d", "gate"]}
    at = lo.layout(order, inputs)
    assert at["gate"][1] == at["e"][1] - 1
    assert max(col for _, col in at.values()) < lo.MAX_COLS


@pytest.mark.parametrize("name", sorted(PACKETS))
def test_generation_is_deterministic(name, tmp_path):
    packet = PACKETS[name]
    if not packet.exists():
        pytest.skip("evidence packet not present in this checkout")
    import arch_generate as gen

    try:
        a = gen.main(packet, tmp_path / "a.yaml")
    except FileNotFoundError:
        pytest.skip("pinned evidence not present in this checkout")
    gen.main(packet, tmp_path / "b.yaml")
    assert (tmp_path / "a.yaml").read_bytes() == (tmp_path / "b.yaml").read_bytes()
    entry = a["models"][0]
    assert entry["qualification"] is True
    assert (
        json.loads((tmp_path / "a.provenance.json").read_text())["params_from_constructors"]
        == entry["reader"]["params"]["total"]
    )


@pytest.mark.parametrize("key", sorted(PACKETS))
def test_serialized_gate(key, tmp_path, monkeypatch):
    """Mutate the candidate, never the rubric. Check rejection even with untouched evaluation sources."""
    import copy

    import arch_generate
    import arch_mtp
    import arch_score
    import yaml

    packet = PACKETS[key]
    if not packet.exists() or "mtp_sources" not in yaml.safe_load(packet.read_text()):
        pytest.skip("local draft packet required")
    path = tmp_path / "candidate.yaml"
    arch_generate.main(packet, path)
    qwen = key.startswith("qwen")
    score = arch_score.score_qwen if qwen else arch_score.score_deepseek
    assert not score(path)["blocking_not_passed"]
    original = arch_score.generated(path)[0]
    modified = copy.deepcopy(original["models"][0])
    modified["reader"]["cache"]["grow"] = 0
    raw = path.read_bytes()
    path.write_text(yaml.safe_dump({"version": 2, "models": [modified]}))
    assert "grow" in score(path)["blocking_not_passed"]
    path.write_bytes(raw)

    def reject(change, reason):
        doc = copy.deepcopy(original)
        model = doc["models"][0]
        change(model, model["graph"]["hybrid"]["sections"], doc["generated"])
        monkeypatch.setattr(arch_score, "generated", lambda _: (doc, model, model["graph"]["hybrid"]))
        assert reason in score(path)["blocking_not_passed"]

    reject(lambda m, s, p: m["reader"]["cache"].update(grow=0), "grow")
    reject(lambda m, s, p: m["reader"]["params"].update(mtp=0), "mtp")
    reject(lambda m, s, p: s["output"]["nodes"][-1]["from"].clear(), "draft edges")
    reject(lambda m, s, p: s["output"]["nodes"][-1]["cite"].update(url="wrong"), "citation")
    reject(lambda m, s, p: p["mtp"].update(shared_head=not qwen), "draft weights")
    if qwen:

        def corrupt(m, s, p):
            for n in s["full_attention"]["nodes"]:
                n["d"] = "Select zero complete groups. Discard the tail."

        reject(corrupt, "SPARSE-03")
        reject(lambda m, s, p: p["cache"]["rows"][0].update(bytes=1), "CACHE-01")
        reject(lambda m, s, p: m["architecture"].update(head_dim=0), "architecture dimensions")
    packet_data, _, _, _, _, cfg, tensors, _ = arch_generate.load(packet)
    prefix = original["generated"]["mtp"]["source"]
    tensors.pop(next(k for k in tensors if k.startswith(prefix) and "scale" not in k))
    with pytest.raises(ValueError, match="MTP"):
        arch_mtp.build(
            packet_data,
            arch_generate.read,
            cfg,
            tensors,
            {},
            original["generated"]["mtp"]["params"],
            arch_generate.header_counts,
        )
