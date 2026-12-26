"""Browser oracle for the grouped-query-attention checkpoints (popular-models wave 2).

  python reader/checks/gqa_browser.py <candidate.html> <screenshot-dir>

Expectations are independent of the YAML under test:
  - wiring: written here from the pinned Transformers forward passes (c23aa74), cited per flow;
  - dimensions: from the pinned configs and raw header inventories (tests/fixtures/real);
  - routing: a Python port of Qwen3MoeTopKRouter applied to the shared 4-expert miniature;
  - cache bytes: 2 bytes × (keys + values) × kv_heads × head_dim × layers, from the config;
  - context rows: the configured maximum from the config, the advertised wording from the card line.
"""

import math
import sys
from pathlib import Path

from candidate_browser import edges, numbers
from offline_browser import offline
from phase44_browser import VISION
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import reader_candidate as rc  # noqa: E402

# modeling_llama.py L244–270, modeling_mistral.py L151–178: q/k/v from the normalized state, RoPE on q and k, the
# cache holds rotated k and v, attention reads q and the cache, o_proj.
GQA = {"in→Queries", "in→Keys", "in→Values", "Queries→Query RoPE", "Keys→Key RoPE", "Key RoPE→KV cache",
       "Values→KV cache", "Query RoPE→Causal attention", "KV cache→Causal attention",
       "Causal attention→Project back", "Project back→out"}  # fmt: skip
# modeling_qwen3_moe.py L163–168: per-head q_norm / k_norm between the projections and RoPE.
QK_NORM = (GQA - {"Queries→Query RoPE", "Keys→Key RoPE"}) | {"Queries→Query norm", "Query norm→Query RoPE",
                                                            "Keys→Key norm", "Key norm→Key RoPE"}  # fmt: skip
# modeling_phi3.py L219–223: one qkv_proj sliced into queries, keys, values.
FUSED = (GQA - {"in→Queries", "in→Keys", "in→Values"}) | {"in→QKV proj", "QKV proj→Queries", "QKV proj→Keys",
                                                         "QKV proj→Values"}  # fmt: skip
# modeling_llama.py L164: down(act(gate(x)) * up(x)).
SWIGLU = {"in→Gate proj", "in→Up proj", "Gate proj→SiLU", "SiLU→Multiply", "Up proj→Multiply", "Multiply→Down proj",
          "Down proj→out"}  # fmt: skip
# modeling_phi3.py L59–64: gate_up_proj, chunk into gate then up, up * act(gate), down.
FUSED_FFN = {"in→Gate-up proj", "Gate-up proj→Gate half", "Gate-up proj→Feature half", "Gate half→SiLU",
             "SiLU→Multiply", "Feature half→Multiply", "Multiply→Down proj", "Down proj→out"}  # fmt: skip


def moe_flow(k):
    # modeling_qwen3_moe.py L262–266 (router), L241–245 (experts, weighted accumulation); no shared expert.
    t = f"Top-{k}"
    return {"in→Router", "Router→Softmax", f"Softmax→{t}", f"{t}→Normalize", "Softmax→Normalize", "in→Experts",
            "Normalize→Experts", "Experts→Weighted sum", "Normalize→Weighted sum", "Weighted sum→out"}  # fmt: skip


def route_qwen3_moe(logits, k, norm):
    """Qwen3MoeTopKRouter.forward: softmax over all experts, top-k, renormalize iff norm_topk_prob."""
    z = [math.exp(v) for v in logits]
    s = [v / sum(z) for v in z]
    top = sorted(range(len(s)), key=lambda j: (-s[j], j))[:k]
    w = [s[j] for j in top]
    if norm:
        w = [x / sum(w) for x in w]
    return top, w, s


MODELS = {  # checkpoint: (attention flow, ffn flow kind, advertised context wording)
    "meta-llama/Meta-Llama-3-8B-Instruct": (GQA, "swiglu", "8k (model card L245)"),
    "Qwen/Qwen3-30B-A3B": (QK_NORM, "moe", "32,768 natively and 131,072 tokens with YaRN (model card L36)"),
    "Qwen/Qwen3-235B-A22B": (QK_NORM, "moe", "32,768 natively and 131,072 tokens with YaRN (model card L34)"),
    "Qwen/Qwen3-Coder-30B-A3B-Instruct": (QK_NORM, "moe", "262,144 natively (model card L33)"),
    "microsoft/phi-4": (FUSED, "fused", "16K tokens (model card L36)"),
    "mistralai/Mistral-Small-3.1-24B-Instruct-2503": (GQA, "swiglu", "128k (model card L66)"),
}


def main(html: Path, shots: Path):
    shots.mkdir(parents=True, exist_ok=True)
    problems = []
    with sync_playwright() as pw:
        page = offline(pw.chromium.launch(channel="chrome").new_context(), problems).new_page()
        page.on("pageerror", lambda e: problems.append(f"pageerror: {e}"))
        page.on("console", lambda m: problems.append(m.text) if m.type in ("error", "warning") else None)
        page.set_default_timeout(5000)
        page.goto(html.resolve().as_uri())
        find = page.locator
        shadow = lambda: page.evaluate("()=>document.querySelector('#diagram').shadowRoot.textContent")  # noqa: E731
        demo = lambda: find(".demo output").first.inner_text()  # noqa: E731

        def slide(value):
            find(".demo input[type=range]").first.evaluate(
                "(el,v)=>{el.value=v;el.dispatchEvent(new Event('input',{bubbles:true}))}", value
            )
            return demo()

        def inspect(label):
            find(f'#stage [aria-label="Inspect {label}"]').first.click()
            return shadow()

        def drawn():
            return {e for e, _ in edges(page)}

        order = page.evaluate("M.map(m=>m.id)")
        for mid, (att_flow, ffn_kind, wording) in MODELS.items():
            full = rc.config(mid, rc.POPULAR[mid])
            c = full.get("text_config", full)
            hd = rc.headers(mid, rc.POPULAR[mid])
            pre = "language_model.model." if "text_config" in full else "model."
            shape = lambda name: hd[pre + name]["shape"]  # noqa: E731
            h, nh, nkv, n = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["num_hidden_layers"]
            d = c.get("head_dim") or h // nh
            index = order.index(mid)
            slug = mid.split("/")[1].lower()
            for width in (1440, 390):
                page.set_viewport_size({"width": width, "height": 1100})
                page.evaluate("i=>openModel(i,'Architecture')", index)
                find("#layers").select_option("0")
                find('#stage [aria-label="Expand GQA · L1"]').first.click()
                page.evaluate("k=>document.querySelector('#diagram').api.fitRegion(k)", "op0-1")
                assert drawn() == att_flow, (mid, "attention", sorted(drawn() ^ att_flow))
                if att_flow is FUSED:
                    assert shape("layers.0.self_attn.qkv_proj.weight") == [nh * d + 2 * nkv * d, h]
                    assert f"{h:,} → {nh * d + 2 * nkv * d:,}" in inspect("QKV proj")
                else:
                    assert shape("layers.0.self_attn.k_proj.weight") == [nkv * d, h]
                    assert f"{h:,} → {nkv} × {d}" in inspect("Keys")
                assert f"{nh} heads · {nkv} KV heads · 1/√{d}" in inspect("Causal attention"), mid
                assert f"{2 * nkv * d:,} per token" in inspect("KV cache"), mid
                page.screenshot(path=shots / f"{slug}-gqa-{width}.png")
                find("#reset").first.click()
                find("#layers").select_option("0")
                label = "MoE" if ffn_kind == "moe" else "SwiGLU FFN"
                find(f'#stage [aria-label="Expand {label} · L1"]').first.click()
                page.evaluate("k=>document.querySelector('#diagram').api.fitRegion(k)", "op0-4")
                if ffn_kind == "moe":
                    k, E, ei = c["num_experts_per_tok"], c["num_experts"], c["moe_intermediate_size"]
                    want = moe_flow(k)
                    assert drawn() == want, (mid, "moe", sorted(drawn() ^ want))
                    assert shape("layers.0.mlp.gate.weight") == [E, h] and f"{E} logits" in inspect("Router")
                    assert shape("layers.0.mlp.experts.0.gate_proj.weight") == [ei, h]
                    assert f"{k} of {E} · SwiGLU {ei:,}" in inspect("Experts")
                    for x in (-3, -1, 0, 1, 2.5, 4):
                        top, w, s = route_qwen3_moe([x, 1, 0.5, -1], 2, c["norm_topk_prob"])
                        inspect("Softmax")
                        assert all(abs(a - b) < 1.5e-3 for a, b in zip(numbers(slide(x)), s)), (mid, "softmax", x)
                        inspect(f"Top-{k}")
                        assert slide(x).startswith("Choose " + " + ".join("ABCD"[j] for j in top)), (mid, x, demo())
                        inspect("Weighted sum")
                        assert abs(numbers(slide(x))[-1] - sum(wi * [3, 1, 5, 2][j] for wi, j in zip(w, top))) < 1.5e-3
                    assert "Shared expert" not in shadow()
                elif ffn_kind == "fused":
                    f = c["intermediate_size"]
                    assert drawn() == FUSED_FFN, (mid, "ffn", sorted(drawn() ^ FUSED_FFN))
                    assert shape("layers.0.mlp.gate_up_proj.weight") == [2 * f, h]
                    assert f"{h:,} → 2 × {f:,}" in inspect("Gate-up proj")
                else:
                    f = c["intermediate_size"]
                    assert drawn() == SWIGLU, (mid, "ffn", sorted(drawn() ^ SWIGLU))
                    assert shape("layers.0.mlp.gate_proj.weight") == [f, h] and f"{h:,} → {f:,}" in inspect("Gate proj")
                page.screenshot(path=shots / f"{slug}-ffn-{width}.png")
                find("#reset").first.click()
                if "vision_config" in full:
                    find('#stage [data-id="slot-input"]').first.click()
                    page.evaluate("()=>document.querySelector('#diagram').api.fitRegion('slot-input')")
                    assert drawn() == VISION, (mid, "vision", sorted(drawn() ^ VISION))
                    glyph = find('#stage [aria-label="Inspect Replace image tokens"] .glyph').first.inner_html()
                    assert 'data-glyph="replace"' in glyph, "replacement glyph"
                    find("#reset").first.click()
            # Context rows and cache bytes in the memory calculator.
            page.set_viewport_size({"width": 1440, "height": 950})
            page.evaluate("i=>openModel(i,'Architecture')", index)
            page.evaluate("document.querySelectorAll('#details details').forEach(d=>d.open=true)")
            table = find("#details table").inner_text()
            assert f"Configured maximum context\t{c['max_position_embeddings']:,} positions" in table, (mid, table)
            assert f"Publisher-advertised context\t{wording}" in table, (mid, table)
            find("#details button", has_text="Estimate memory").first.click()
            grow = 2 * 2 * nkv * d * n
            assert f"{grow:,} bytes per token" in find("#demo").inner_text(), (mid, grow)
            print(mid, "passed", flush=True)
    assert not problems, problems[:10]


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
