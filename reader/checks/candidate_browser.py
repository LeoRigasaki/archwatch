"""Browser checks for a candidate Reader built through the admission pathway (existing models + admitted records).

  python reader/checks/candidate_browser.py <candidate.html> <screenshot-dir>

Every model: opens, draws one diagram, fits the viewport, no undefined/NaN, Layer 1 navigation, at 1440/390/320 px.
GLM-4.7-Flash (glm4_moe_lite), at 1440 and 390 px:
  - the overview separates the dense layer from the MoE layers;
  - the wires drawn for MLA, MoE, the dense layer and MTP equal the data flow of the pinned reference implementation,
    and MTP wires alone are drawn as optional;
  - part dimensions equal the safetensors header shapes (test fixture);
  - every MoE worked example agrees with a Python port of the reference router over several inputs;
  - the memory calculator offers both runtime cache representations with the right totals.
"""

import gzip
import json
import math
import re
import sys
from pathlib import Path

from offline_browser import offline
from playwright.sync_api import sync_playwright

GLM = "zai-org/GLM-4.7-Flash"
ROOT = Path(__file__).resolve().parents[2]
HEADERS = ROOT / "tests/fixtures/real/zai-org__GLM-4.7-Flash@7dd20894a642a0aa287e9827cb1a1f7f91386b67/tensors.json.gz"

# Data flow expected from the pinned reference (transformers 76732b4, modeling_glm4_moe_lite.py).
# MLA, L296–345: q = q_b(q_a_norm(q_a(h))); [kv_latent, k_rot] = kv_a(h); k, v = kv_b(kv_a_norm(kv_latent));
# RoPE on q_rot and the shared k_rot; attention(q, [k, k_rot], v); o_proj. The cache sits after the latent norm
# and key rotation in MLA-aware runtimes (drawn), after expansion in the reference (stated in the text).
MLA_FLOW = {
    "in→Query latent",
    "Query latent→Query norm",
    "Query norm→Query heads",
    "Query heads→Query RoPE",
    "in→Latent KV",
    "Latent KV→KV norm",
    "Latent KV→Key RoPE",
    "KV norm→KV cache",
    "Key RoPE→KV cache",
    "KV cache→Expand K, V",
    "Query RoPE→Causal attention",
    "Expand K, V→Causal attention",
    "KV cache→Causal attention",
    "Causal attention→Project back",
    "Project back→out",
}
# MoE, L469–503: sigmoid(gate(h)); choose top-k of sigmoid + bias; weights = unbiased scores of the chosen,
# normalized, × scale; routed experts weighted and summed; shared expert(h) added.
MOE_FLOW = {
    "in→Router",
    "Router→Sigmoid",
    "Sigmoid→+ Bias",
    "+ Bias→Top-4",
    "Top-4→Normalize",
    "Sigmoid→Normalize",
    "Normalize→× 1.8",
    "in→Experts",
    "Normalize→Experts",
    "Experts→Weighted sum",
    "× 1.8→Weighted sum",
    "in→Shared expert",
    "Weighted sum→Add",
    "Shared expert→Add",
    "Add→out",
}
# Dense SwiGLU, L365: down(act(gate(x)) * up(x)).
DENSE_FLOW = {
    "in→Gate proj",
    "Gate proj→SiLU",
    "in→Up proj",
    "SiLU→Multiply",
    "Up proj→Multiply",
    "Multiply→Down proj",
    "Down proj→out",
}
# Decoding and MTP: header tensors of model.layers.47 (enorm, hnorm, eh_proj, embed_tokens, shared_head). The main
# path is final norm → output head → next token; the MTP hidden state is the final-norm output (vLLM
# glm4_moe_lite.py L316, glm4_moe_lite_mtp.py L150), never the logits.
NORMAL = {
    "in→Final norm",
    "Final norm→Output projection",
    "Output projection→Next token",
    "Next token→Append",
    "Append→out",
}
OPTIONAL = {
    "Next token→Embed t+1", "Embed t+1→enorm", "Final norm→hnorm", "hnorm→Concat", "enorm→Concat", "Concat→Project",
    "Project→MTP layer", "MTP layer→MTP head", "MTP head→Verify", "Verify→out",
}  # fmt: skip


# MTP input order, pinned independently of the YAML: vLLM 2a092f0 deepseek_mtp.py L119–123 and glm4_moe_lite_mtp.py
# L149–153 run eh_proj(cat([enorm(inputs_embeds), hnorm(previous_hidden_states)])), i.e. [e, h]. The DeepSeek-V3
# report's Eq. 21 writes [h; e]; the diagram follows the serving runtime (the registry records both).
RUNTIME_MTP_ORDER = ("e", "h")


def check_mtp_order(inspect, slide, shadow, wide):
    """The drawn order (numbered input wires, details, worked example) equals the pinned runtime order."""
    first, second = RUNTIME_MTP_ORDER
    text = inspect("Concat")
    assert f"order {first}, {second}" in text, ("Concat order", text[-300:])
    if wide:  # wire labels are drawn when there is room for them
        canvas = shadow()
        assert f"1 · {first}" in canvas and f"2 · {second}" in canvas, "numbered Concat inputs"
    parts = {"e": "[2, −1]", "h": "[1.5, 1]"}
    out = slide(1.5)
    assert out.startswith(parts[first] + " + " + parts[second]), ("Concat worked example", out)


def route_reference(logits, bias, k, routing):
    """Port of Glm4MoeLiteMoE.route_tokens_to_experts (L469–491) for one token, in plain Python."""
    n = len(logits)
    s = [1 / (1 + math.exp(-x)) for x in logits]
    choice = [a + b for a, b in zip(s, bias)]
    size = n // routing["n_group"]
    groups = [sorted(choice[g * size : (g + 1) * size], reverse=True)[:2] for g in range(routing["n_group"])]
    kept = sorted(range(routing["n_group"]), key=lambda g: -sum(groups[g]))[: routing["topk_group"]]
    masked = [c if j // size in kept else 0.0 for j, c in enumerate(choice)]
    top = sorted(range(n), key=lambda j: (-masked[j], j))[:k]
    w = [s[j] for j in top]
    if routing["norm_topk_prob"]:
        total = sum(w) + 1e-20
        w = [x / total for x in w]
    return top, [x * routing["routed_scaling_factor"] for x in w], s, choice


def numbers(text):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text.replace("−", "-"))]


def diagram_controls(page, find, demo, shadow):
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

    return slide, inspect, drawn


def edges(page):
    return page.evaluate(
        "()=>[...document.querySelector('#diagram').shadowRoot.querySelectorAll('[data-edge]')]"
        ".map(e=>[e.dataset.edge,e.getAttribute('stroke-dasharray')||''])"
    )


def check_glm(page, find, record, p, shots):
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

    def section(layer, name, flow, shot=None):
        find("#layers").select_option(layer)
        find(f'#stage [aria-label="Expand {name}"]').first.click()
        page.evaluate(
            "k=>document.querySelector('#diagram').api.fitRegion(k)", f"op{layer}-{1 if 'MLA' in name else 4}"
        )
        drawn = {e for e, _ in edges(page)}
        assert drawn == flow, (name, sorted(drawn ^ flow))
        if shot:
            page.wait_for_timeout(250)
            page.screenshot(path=shot)

    mla = p["block_shapes"]["mixers"]["full_attention_mla"]["tensors"]
    moe = next(f for f in p["block_shapes"]["ffns"] if f["layer_ranges"] == [[1, p["num_layers"] - 1]])["tensors"]
    dense = next(f for f in p["block_shapes"]["ffns"] if f["layer_ranges"] == [[0, 0]])["tensors"]
    heads = json.loads(gzip.decompress(HEADERS.read_bytes()))
    shape = lambda name: heads[name]["shape"]  # noqa: E731
    f = lambda n: f"{n:,}"  # noqa: E731
    routing, h = p["moe_routing"], p["num_attention_heads"]
    nope, rope, v = p["head_dim"] - p["mla_qk_rope_head_dim"], p["mla_qk_rope_head_dim"], p["v_head_dim"]
    for width in (1440, 390):
        page.set_viewport_size({"width": width, "height": 1100})
        page.evaluate("i=>openModel(i,'Architecture')", ORDER.index(GLM))
        # 1. Overview: one dense layer, 46 MoE layers.
        assert find('#stage [aria-label="Expand 1× L1 · Dense FFN"]').count() == 1
        assert find('#stage [aria-label="Expand 46× L2–47 · MoE"]').count() == 1
        key = find("#key").inner_text()
        assert "MLA × 47" in key and "Dense FFN × 1" in key and "MoE × 46" in key, key
        options = find("#layers option").all_inner_texts()
        assert len(options) == 48 and options[1].endswith("Dense FFN") and all(o.endswith("MoE") for o in options[2:])
        page.screenshot(path=shots / f"glm-overview-{width}.png")
        # Layer order: the MLA and MoE blocks each read a normalized state and feed a residual add.
        find("#layers").select_option("1")
        ops = find("#stage [aria-label^='Expand ']").evaluate_all("es=>es.map(e=>e.getAttribute('aria-label'))")
        layer_ops = [o for o in ops if o.endswith("· L2") or o.endswith("L2 pre") or o.endswith("L2 post")]
        assert [o.split(" · ")[0].replace("Expand ", "") for o in layer_ops] == [
            "RMSNorm",
            "MLA",
            "Add",
            "RMSNorm",
            "MoE",
            "Add",
        ], layer_ops
        find("#reset").first.click()
        # 2. MLA: two branches from the normalized state, separate norms, rotary parts, cache, convergence.
        section("1", "MLA · L2", MLA_FLOW, shots / f"glm-mla-layer2-{width}.png")
        text = {
            n: inspect(n)
            for n in (
                "Query latent",
                "Query norm",
                "Query heads",
                "Query RoPE",
                "Latent KV",
                "KV norm",
                "Key RoPE",
                "KV cache",
                "Expand K, V",
                "Causal attention",
                "Project back",
            )
        }
        q_a, q_b, kv_a, kv_b, o = (
            shape(f"model.layers.1.self_attn.{t}.weight")
            for t in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj")
        )
        assert [q_a, q_b, kv_a, kv_b, o] == [
            mla[f"self_attn.{t}.weight"] for t in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj")
        ]
        assert f"{f(q_a[1])} → {f(q_a[0])}" in text["Query latent"]
        assert f"{f(q_b[1])} → {h} × {q_b[0] // h}" in text["Query heads"] and q_b[0] // h == p["head_dim"]
        assert (
            f"{f(kv_a[1])} → {kv_a[0] - rope} + {rope}" in text["Latent KV"]
            and kv_a[0] == p["mla_cached_width_per_token"]
        )
        assert f"{f(kv_b[1])} → {h} × ({nope} + {v})" in text["Expand K, V"] and kv_b[0] == h * (nope + v)
        assert f"{f(o[1])} → {f(o[0])}" in text["Project back"] and o[1] == h * v
        assert f"{mla['self_attn.q_a_layernorm.weight'][0]} · RMSNorm" in text["Query norm"]
        assert f"{mla['self_attn.kv_a_layernorm.weight'][0]} · RMSNorm" in text["KV norm"]
        assert "1/√256" in text["Causal attention"] and f"{rope} of 256 per head" in text["Query RoPE"]
        assert "576 per token · MLA-aware" in text["KV cache"] and "20 × (256 + 256) = 10,240" in text["KV cache"]
        inspect("KV cache")
        got = numbers(slide(32))
        assert got[-2:] == [round(32768 * 54144 / 2**30, 3), round(32768 * 962560 / 2**30, 3)], got
        inspect("Latent KV")
        assert slide(1.5) == "latent [2.5, -1.5] · rotary key 3"
        find("#reset").first.click()
        # 3–4. MoE: parallel routed and shared paths; every worked example uses the reference routing.
        section("1", "MoE · L2", MOE_FLOW, shots / f"glm-moe-layer2-{width}.png")
        assert (
            moe["mlp.gate.weight"]
            == shape("model.layers.1.mlp.gate.weight")
            == [p["moe_num_experts"], p["hidden_size"]]
        )
        assert (
            shape("model.layers.1.mlp.gate.e_score_correction_bias") == [64]
            and heads["model.layers.1.mlp.gate.e_score_correction_bias"]["dtype"] == "F32"
        )
        assert shape("model.layers.1.mlp.experts.0.gate_proj.weight") == [
            p["moe_expert_intermediate"],
            p["hidden_size"],
        ]
        assert moe["mlp.shared_experts.gate_proj.weight"] == [p["moe_shared_expert_intermediate"], p["hidden_size"]]
        text = {n: inspect(n) for n in ("Router", "Experts", "Shared expert")}
        assert (
            "gate.weight (64 × 2,048)" in text["Router"]
            and "4 of 64 · SwiGLU 1,536" in text["Experts"]
            and "1 · SwiGLU 1,536" in text["Shared expert"]
        )
        for x in (-3, -1, 0, 1, 2.5, 4):
            logits, bias, E = [x, 1, 0.5, -1], [0, 0, 0.5, -0.4], [3, 1, 5, 2]
            top, w, s, choice = route_reference(logits, bias, 2, routing)
            routed = sum(wi * E[j] for wi, j in zip(w, top))
            names = " + ".join("ABCD"[j] for j in top)
            close = lambda a, b: all(abs(i - j) < 1.5e-3 for i, j in zip(a, b)) and len(a) == len(b)  # noqa: E731
            inspect("Sigmoid")
            assert close(numbers(slide(x)), s), ("Sigmoid", x)
            inspect("+ Bias")
            assert close(numbers(slide(x)), choice), ("Bias", x)
            inspect("Top-4")
            assert slide(x) == f"Choose {names} by biased score", (x, demo())
            inspect("Normalize")
            assert close(numbers(slide(x))[2::3], [wi / routing["routed_scaling_factor"] for wi in w]), ("Normalize", x)
            inspect("× 1.8")
            assert close(numbers(slide(x))[2::3], w), ("Scale", x)
            inspect("Weighted sum")
            assert abs(numbers(slide(x))[-1] - routed) < 1.5e-3, ("Weighted sum", x)
            for part in ("Shared expert", "Add"):
                inspect(part)
                out = slide(x)
                assert abs(numbers(out)[-1] - (routed + 2)) < 1.5e-3 and out.endswith("route " + names), (part, x, out)
        assert "softmax" not in inspect("Shared expert").split("WORKED EXAMPLE")[-1].lower()
        find("#reset").first.click()
        # Dense layer 1: gate and up projections in parallel.
        section("0", "SwiGLU FFN · L1", DENSE_FLOW, shots / f"glm-dense-layer1-{width}.png")
        assert dense["mlp.gate_proj.weight"] == shape("model.layers.0.mlp.gate_proj.weight") == [10240, 2048]
        assert "2,048 → 10,240" in inspect("Up proj")
        find("#reset").first.click()
        # 5. MTP: inputs, norms, concatenation, projection, layer, head; normal vs optional speculative path.
        find('#stage [aria-label="Expand Next + MTP"]').first.click()
        page.evaluate("()=>document.querySelector('#diagram').api.fitRegion('slot-out')")
        drawn = dict(edges(page))
        assert set(drawn) == NORMAL | OPTIONAL, sorted(set(drawn) ^ (NORMAL | OPTIONAL))
        assert all(drawn[e] == "" for e in NORMAL) and all(drawn[e] for e in OPTIONAL), drawn
        n = p["num_layers"]
        eh, emb, head = (shape(f"model.layers.{n}.{t}.weight") for t in ("eh_proj", "embed_tokens", "shared_head.head"))
        assert f"{f(eh[1])} → {f(eh[0])}" in inspect("Project") and eh == [2048, 4096]
        assert f"{f(emb[0])} × {f(emb[1])}" in inspect("Embed t+1")
        assert f"norm + {f(head[1])} → {f(head[0])}" in inspect("MTP head")
        assert all(shape(f"model.layers.{n}.{t}.weight") == [2048] for t in ("enorm", "hnorm"))
        assert "1,278,094,656" in inspect("MTP layer")
        shadow = lambda: page.evaluate("()=>document.querySelector('#diagram').shadowRoot.textContent")  # noqa: E731
        check_mtp_order(inspect, slide, shadow, width >= 1000)
        inspect("Verify")
        assert slide(0.5).startswith("Reject") and slide(2).startswith("Accept")
        page.wait_for_timeout(250)
        page.screenshot(path=shots / f"glm-mtp-{width}.png")
        find("#reset").first.click()
        find("#conceptBtn").first.click()
        find("#concepts button", has_text="MTP").first.click()
        assert "1 module" in find("#tagline").inner_text(), "MTP concept count"
        find("#conceptBtn").first.click()
        find("#reset").first.click()
    # 6. Memory: explicit runtime cache choice.
    page.set_viewport_size({"width": 1440, "height": 950})
    page.evaluate("i=>openModel(i,'Architecture')", ORDER.index(GLM))
    page.evaluate("document.querySelectorAll('#details details').forEach(d=>d.open=true)")
    table = find("#details table").inner_text()
    assert "Main model parameters\t29,943,393,920" in table, table
    assert "31,221,488,576 (main model + MTP)" in table and "1,278,094,656" in table, table
    find("#details button", has_text="Estimate memory").first.click()
    runtime = find("#demo select").nth(1)
    assert runtime.evaluate("s=>[...s.options].map(o=>o.text)") == [r["name"] for r in record["cache"]["runtimes"]]
    weights = 29_943_393_920 * 4 / 8
    for index, grow in enumerate((54_144, 962_560)):
        find("#demo select").nth(1).select_option(str(index))
        text = find("#demo").inner_text()
        assert f"{round((weights + grow * 4096) / 2**30, 2)} GiB" in text and f"{grow:,} bytes per token" in text, text
        assert "the 1,278,094,656-parameter MTP module is not included" in text, text
        page.screenshot(path=shots / f"glm-memory-{['mla', 'expanded'][index]}-1440.png")
    assert record["cache"]["grow"] == 54_144 and p["mla_cached_width_per_token"] == 576


ORDER = []


def main(html: Path, shots: Path, count: int = 26):
    shots.mkdir(parents=True, exist_ok=True)
    problems = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")  # installed Chrome, as checks/browser.py
        page = offline(browser.new_context(), problems).new_page()
        page.on("pageerror", lambda e: problems.append(f"pageerror: {e}"))
        page.on(
            "console",
            lambda m: problems.append(f"console {m.type}: {m.text}") if m.type in ("error", "warning") else None,
        )
        page.on("request", lambda r: problems.append(f"network: {r.url[:100]}") if r.url.startswith("http") else None)
        page.set_default_timeout(4000)
        page.goto(html.resolve().as_uri())
        find = page.locator
        order = page.evaluate("M.map(m=>m.id)")
        ORDER[:] = order
        assert len(order) == count and GLM in order, order

        def trail():
            return find("#trail").inner_text().replace("\n", " ")

        def fits():
            assert page.evaluate("document.body.scrollWidth<=innerWidth"), page.viewport_size
            assert find("#canvas").evaluate("n => n.scrollWidth<=n.clientWidth+1"), page.viewport_size

        for width in (1440, 390, 320):
            page.set_viewport_size({"width": width, "height": 950})
            for index, mid in enumerate(order):
                page.evaluate("i=>openModel(i,'Architecture')", index)
                assert find("#diagram").get_attribute("data-model") == mid, mid
                text = find("#canvas").inner_text()
                assert "undefined" not in text and "NaN" not in text, mid
                fits()
                find("#layers").select_option("0")
                assert re.search(r"(Layer 1|L1)\b", trail()), (mid, trail())
                fits()
                find("#reset").first.click()
            print(width, len(order), "models passed", flush=True)

        glm = order.index(GLM)
        record = page.evaluate("i=>M[i]", glm)
        p = page.evaluate("i=>M[i].diagram.p", glm)
        check_glm(page, find, record, p, shots)
        browser.close()
    assert not problems, problems[:10]
    print(json.dumps({"candidate": str(html), "models": count, "glm": "passed", "screenshots": str(shots)}))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), *(int(x) for x in sys.argv[3:4]))
