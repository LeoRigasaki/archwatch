"""Browser checks for the Phase 4.4 candidate: Kimi-K2-Base, DeepSeek-V3-Base, DeepSeek-V2-Lite, Mistral-Small-4.

  python reader/checks/phase44_browser.py <candidate.html> <screenshot-dir>

Expectations are independent of the YAML under test:
  - operation flows: written here from each pinned implementation's forward pass (cited per flow);
  - dimensions: read from the pinned evidence fixtures (tests/fixtures/real/, plus checksum-pinned files fetched by
    `tools/reader_candidate.py fetch-sources`), never from the ArchWatch model cache;
  - routing: independent Python ports of each implementation's router, applied to the shared 4-expert miniature;
  - YaRN softmax multipliers, the Llama-4 query scale and cache bytes: recomputed here from the configs.
"""

import json
import math
import re
import sys
from pathlib import Path

from candidate_browser import DENSE_FLOW, MLA_FLOW, check_mtp_order, edges, numbers
from offline_browser import offline
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import reader_candidate as rc  # noqa: E402  (pinned evidence fixtures)

MODELS = {
    "moonshotai/Kimi-K2-Base": "ce72df012259dcc55d945e890f815fe7ef69159c",
    "deepseek-ai/DeepSeek-V3-Base": "afb92e1fa402c2be2a9eb085312bb02e0384d6c7",
    "deepseek-ai/DeepSeek-V2-Lite": "604d5664dddd88a0433dbae533b7fe9472482de0",
    "mistralai/Mistral-Small-4-119B-2603": "a11f36bebf709121056b1dbcc943d1c6afbe494d",
}
# Popular-models wave 1: their shipped modeling code is byte-identical to the reviewed file of the family named here
# (sha256 checked in checks/test_popular.py), so the same independent router port applies.
POPULAR = {
    "deepseek-ai/DeepSeek-R1": "56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad",
    "deepseek-ai/DeepSeek-V3": "e815299b0bcbac849fa540c768ef21845365c9eb",
    "moonshotai/Kimi-K2-Instruct": "fd1984e2b7a3350dbf7305fe73a4ede25c14de50",
}
# Which reviewed implementation each checkpoint runs (never inferred from a name at check time).
FAMILY = {
    "moonshotai/Kimi-K2-Base": "kimi",
    "moonshotai/Kimi-K2-Instruct": "kimi",
    "deepseek-ai/DeepSeek-V3-Base": "v3",
    "deepseek-ai/DeepSeek-V3": "v3",
    "deepseek-ai/DeepSeek-R1": "v3",
    "deepseek-ai/DeepSeek-V2-Lite": "v2",
    "mistralai/Mistral-Small-4-119B-2603": "mistral",
}
REVISIONS = {**MODELS, **POPULAR}


def config(mid):
    c = rc.config(mid, REVISIONS[mid])
    return c.get("text_config", c), c


def headers(mid):
    return rc.headers(mid, REVISIONS[mid])


# ---------------------------------------------------------------- flows from the pinned forward passes
# DeepSeek shipped modeling (V3 L767–851, Kimi L768–852): q_b(q_norm(q_a(h))); kv_a → norm, rope; kv_b; attention; o.
MLA_LORA = MLA_FLOW
# DeepSeek-V2-Lite shipped modeling L823–907: q = q_proj(h) (no query latent).
MLA_DIRECT = (MLA_FLOW - {"in→Query latent", "Query latent→Query norm", "Query norm→Query heads"}) | {"in→Query heads"}
# Transformers mistral4 L440–490: rotated query scaled by get_llama_4_attn_scale before attention.
MLA_LLAMA4 = (MLA_FLOW - {"Query RoPE→Causal attention"}) | {"Query RoPE→Query scale", "Query scale→Causal attention"}


def moe_flow(k, scale, *, scoring, bias, groups, gather, shared="Shared expert"):
    """Router flow from the implementations: logits → scores (→ bias) (→ group top-k) → top-k; gates from the
    (unbiased) scores of the chosen experts, normalized or gathered, scaled; routed and shared paths added."""
    s, top, w, x = (
        ("Sigmoid" if scoring == "sigmoid" else "Softmax"),
        f"Top-{k}",
        ("Gather" if gather else "Normalize"),
        f"× {scale}",
    )
    pre = s
    flow = {"in→Router", f"Router→{s}"}
    if bias:
        flow |= {f"{s}→+ Bias"}
        pre = "+ Bias"
    if groups:
        flow |= {f"{pre}→Top-{groups} groups", f"Top-{groups} groups→{top}"}
    else:
        flow |= {f"{pre}→{top}"}
    flow |= {f"{top}→{w}", f"{s}→{w}", f"{w}→{x}", "in→Experts", f"{w}→Experts", "Experts→Weighted sum", f"{x}→Weighted sum",
             f"in→{shared}", "Weighted sum→Add", f"{shared}→Add", "Add→out"}  # fmt: skip
    return flow


DECODE = {"in→Logits", "Logits→Next token", "Next token→Append", "Append→out"}
# vLLM deepseek_v2.py L1550–1553, deepseek_mtp.py L119–123: the MTP hidden state is the final-norm output.
MAIN = {
    "in→Final norm",
    "Final norm→Output projection",
    "Output projection→Next token",
    "Next token→Append",
    "Append→out",
}
MTP = MAIN | {"Next token→Embed t+1", "Embed t+1→enorm", "Final norm→hnorm", "hnorm→Concat", "enorm→Concat", "Concat→Project",
              "Project→MTP layer", "MTP layer→MTP head", "MTP head→Verify", "Verify→out"}  # fmt: skip
# Transformers mistral3 L127–132 and L233–291, pixtral L404–426.
VISION = {"in→Token IDs", "Token IDs→Lookup", "Lookup→Replace image tokens", "in→Image", "Image→Patch embed",
          "Patch embed→Vision encoder", "Vision encoder→Norm", "Norm→Patch merge", "Patch merge→Projector",
          "Projector→Replace image tokens", "Replace image tokens→out"}  # fmt: skip
# Transformers pixtral c23aa74 PixtralAttentionLayer L280–297, PixtralAttention L185–218, PixtralMLP L232–237.
VISION_LAYER = {"in→Attention norm", "Attention norm→Queries", "Attention norm→Keys", "Attention norm→Values",
                "Queries→2D RoPE", "Keys→2D RoPE", "2D RoPE→Image attention", "Values→Image attention",
                "Image attention→Project back", "Project back→Add attention", "in→Add attention", "Add attention→FFN norm",
                "FFN norm→Gate proj", "FFN norm→Up proj", "Gate proj→SiLU", "SiLU→Multiply", "Up proj→Multiply",
                "Multiply→Down proj", "Down proj→Add FFN", "Add attention→Add FFN", "Add FFN→out"}  # fmt: skip


# ---------------------------------------------------------------- independent router ports (one per implementation)
def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def route_deepseek_v3(logits, bias, k, n_group, topk_group, norm, scale, mask_value):
    """modeling_deepseek.py (V3 L422–471, Kimi L423–472): sigmoid; biased choice; group top-2 sums; top-k."""
    s = [sigmoid(v) for v in logits]
    choice = [a + b for a, b in zip(s, bias)]
    size = len(s) // n_group
    gs = [sum(sorted(choice[g * size : (g + 1) * size], reverse=True)[:2]) for g in range(n_group)]
    keep = sorted(range(n_group), key=lambda g: (-gs[g], g))[:topk_group]
    tmp = [c if j // size in keep else mask_value for j, c in enumerate(choice)]
    top = sorted(range(len(s)), key=lambda j: (-tmp[j], j))[:k]
    w = [s[j] for j in top]
    if k > 1 and norm:
        w = [x / (sum(w) + 1e-20) for x in w]
    return top, [x * scale for x in w], s, choice, keep, gs


def route_deepseek_v2(logits, k, norm, scale):
    """modeling_deepseek.py (V2-Lite L420–467): softmax; greedy top-k; normalize only if norm_topk_prob, else × scale."""
    z = [math.exp(v) for v in logits]
    s = [v / sum(z) for v in z]
    top = sorted(range(len(s)), key=lambda j: (-s[j], j))[:k]
    w = [s[j] for j in top]
    w = [x / (sum(w) + 1e-20) for x in w] if k > 1 and norm else [x * scale for x in w]
    return top, w, s


def route_mistral4(logits, k, norm, scale):
    """Transformers mistral4 L145–167: softmax; one group; top-k; normalize; × scale."""
    z = [math.exp(v) for v in logits]
    s = [v / sum(z) for v in z]
    top = sorted(range(len(s)), key=lambda j: (-s[j], j))[:k]
    w = [s[j] for j in top]
    if norm:
        w = [x / (sum(w) + 1e-20) for x in w]
    return top, [x * scale for x in w], s


def yarn_mult(factor, m):
    return round((0.1 * m * math.log(factor) + 1.0) ** 2, 4)


def expect(mid):
    c, full = config(mid)
    rs = c.get("rope_scaling") or c.get("rope_parameters")
    n, k, E = c["num_hidden_layers"], c["num_experts_per_tok"], c["n_routed_experts"]
    scale = c["routed_scaling_factor"]
    scale_label = str(int(scale)) + ".0" if float(scale).is_integer() else str(scale)
    dense = c["first_k_dense_replace"]
    heads, qk, v, kv, rope = (
        c["num_attention_heads"],
        c["qk_nope_head_dim"] + c["qk_rope_head_dim"],
        c["v_head_dim"],
        c["kv_lora_rank"],
        c["qk_rope_head_dim"],
    )
    e = dict(c=c, full=full, n=n, dense=dense, k=k, E=E, scale=scale, mult=yarn_mult(rs["factor"], rs["mscale_all_dim"]),
             cache=[2 * (kv + rope) * n, 2 * heads * (qk + v) * n, 2 * heads * (qk + qk) * n])  # fmt: skip
    family = FAMILY[mid]
    if family == "kimi":
        e.update(mla=MLA_LORA, moe=moe_flow(k, scale_label, scoring="sigmoid", bias=True, groups=None, gather=False), out=DECODE, runtimes=3,
                 router=lambda x: route_deepseek_v3([x, 1, 0.5, -1], [0, 0, 0.5, -0.4], 2, 1, 1, True, scale, 0.0))  # fmt: skip
    elif family == "v3":
        e.update(mla=MLA_LORA, moe=moe_flow(k, scale_label, scoring="sigmoid", bias=True, groups=c["topk_group"], gather=False), out=MTP, runtimes=3,
                 router=lambda x: route_deepseek_v3([x, 1, 0.5, -1], [0, 0, 0.5, -0.4], 2, 2, 1, True, scale, float("-inf")))  # fmt: skip
    elif family == "v2":
        e.update(mla=MLA_DIRECT, moe=moe_flow(k, scale_label, scoring="softmax", bias=False, groups=None, gather=True, shared="Shared experts"), out=DECODE, runtimes=3,
                 router=lambda x: route_deepseek_v2([x, 1, 0.5, -1], 2, c["norm_topk_prob"], scale))  # fmt: skip
    else:
        e.update(mla=MLA_LLAMA4, moe=moe_flow(k, scale_label, scoring="softmax", bias=False, groups=None, gather=False), out=DECODE, runtimes=1, vision=VISION,
                 router=lambda x: route_mistral4([x, 1, 0.5, -1], 2, c["norm_topk_prob"], scale), l4=(rs["llama_4_scaling_beta"], rs["original_max_position_embeddings"]))  # fmt: skip
    return e


def main(html: Path, shots: Path, models=None):
    models = models or list(MODELS)
    shots.mkdir(parents=True, exist_ok=True)
    problems, report = [], {}
    with sync_playwright() as pw:
        page = offline(pw.chromium.launch(channel="chrome").new_context(), problems).new_page()
        page.on("pageerror", lambda e: problems.append(f"pageerror: {e}"))
        page.on("console", lambda m: problems.append(m.text) if m.type in ("error", "warning") else None)
        page.on("request", lambda r: problems.append(f"network: {r.url[:100]}") if r.url.startswith("http") else None)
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

        for mid in models:
            e, c = expect(mid), None
            c, heads_ = e["c"], headers(mid)
            slug = mid.split("/")[1].lower()
            index = page.evaluate("id=>M.findIndex(m=>m.id===id)", mid)
            assert index >= 0, mid
            n, dense = e["n"], e["dense"]
            moe_layer = dense  # first MoE layer index (0-based)
            prefix = "language_model." if FAMILY[mid] == "mistral" else ""
            shape = lambda name: heads_[prefix + name]["shape"]  # noqa: E731
            for width in (1440, 390):
                page.set_viewport_size({"width": width, "height": 1100})
                page.evaluate("i=>openModel(i,'Architecture')", index)
                # Overview: dense prefix and MoE layers as the config states them.
                if dense:
                    assert (
                        find(
                            f'#stage [aria-label="Expand {dense}× L1{"–" + str(dense) if dense > 1 else ""} · Dense FFN"]'
                        ).count()
                        == 1
                    ), (mid, "dense")
                moe_lbl = f"{n - dense}× L{dense + 1}–{n} · MoE"
                assert find(f'#stage [aria-label="Expand {moe_lbl}"]').count() == 1, (mid, moe_lbl)
                page.screenshot(path=shots / f"{slug}-overview-{width}.png")
                # MLA
                find("#layers").select_option(str(moe_layer))
                find(f'#stage [aria-label="Expand MLA · L{moe_layer + 1}"]').first.click()
                page.evaluate("k=>document.querySelector('#diagram').api.fitRegion(k)", f"op{moe_layer}-1")
                assert drawn() == e["mla"], (mid, "MLA", sorted(drawn() ^ e["mla"]))
                page.wait_for_timeout(200)
                page.screenshot(path=shots / f"{slug}-mla-{width}.png")
                h, heads, qk, v, kv, rope = (
                    c["hidden_size"],
                    c["num_attention_heads"],
                    c["qk_nope_head_dim"] + c["qk_rope_head_dim"],
                    c["v_head_dim"],
                    c["kv_lora_rank"],
                    c["qk_rope_head_dim"],
                )
                L = f"model.layers.{moe_layer}.self_attn."
                if c.get("q_lora_rank"):
                    assert shape(L + "q_a_proj.weight") == [
                        c["q_lora_rank"],
                        h,
                    ] and f"{h:,} → {c['q_lora_rank']:,}" in inspect("Query latent")
                    assert shape(L + "q_b_proj.weight") == [heads * qk, c["q_lora_rank"]]
                else:
                    assert shape(L + "q_proj.weight") == [heads * qk, h] and f"{h:,} → {heads} × {qk}" in inspect(
                        "Query heads"
                    )
                assert shape(L + "kv_a_proj_with_mqa.weight") == [kv + rope, h] and f"{h:,} → {kv} + {rope}" in inspect(
                    "Latent KV"
                )
                assert shape(L + "kv_b_proj.weight") == [
                    heads * (qk - rope + v),
                    kv,
                ] and f"{kv} → {heads} × ({qk - rope} + {v})" in inspect("Expand K, V")
                assert shape(L + "o_proj.weight") == [h, heads * v] and f"{heads * v:,} → {h:,}" in inspect(
                    "Project back"
                )
                attend = inspect("Causal attention")
                assert f"{e['mult']}/√{qk}" in attend, (mid, e["mult"], attend[-400:])
                if "l4" in e:
                    beta, orig = e["l4"]
                    inspect("Query scale")
                    for pos in (0, 8192, 65536, 1048576):
                        assert abs(numbers(slide(pos))[-1] - round(1 + beta * math.log(1 + pos // orig), 4)) < 1e-4, (
                            mid,
                            pos,
                        )
                inspect("KV cache")
                got = [float(x) for x in re.findall(r"([\d.]+) GiB", slide(32))]
                want = [round(32768 * b / 2**30, 3) for b in e["cache"]][: e["runtimes"]]
                assert all(abs(g - w_) < 1.5e-3 for g, w_ in zip(got[-len(want) :], want)), (mid, got, want)
                find("#reset").first.click()
                # MoE
                find("#layers").select_option(str(moe_layer))
                find(f'#stage [aria-label="Expand MoE · L{moe_layer + 1}"]').first.click()
                page.evaluate("k=>document.querySelector('#diagram').api.fitRegion(k)", f"op{moe_layer}-4")
                assert drawn() == e["moe"], (mid, "MoE", sorted(drawn() ^ e["moe"]))
                page.wait_for_timeout(200)
                page.screenshot(path=shots / f"{slug}-moe-{width}.png")
                F = f"model.layers.{moe_layer}.mlp."
                assert shape(F + "gate.weight") == [e["E"], h] and f"{e['E']} logits" in inspect("Router")
                assert (F + "gate.e_score_correction_bias" in {x.removeprefix(prefix) for x in heads_}) == (
                    c.get("topk_method") == "noaux_tc"
                )
                shared_w = c["moe_intermediate_size"] * c["n_shared_experts"]
                assert shape(F + "shared_experts.gate_proj.weight") == [shared_w, h]
                assert f"{c['n_shared_experts']} · SwiGLU {shared_w:,}" in inspect(
                    "Shared experts" if c["n_shared_experts"] > 1 else "Shared expert"
                )
                score = "Sigmoid" if "Sigmoid" in str(e["moe"]) else "Softmax"
                top_label, weight_label = f"Top-{e['k']}", ("Gather" if "Gather" in str(e["moe"]) else "Normalize")
                for x in (-3, -1, 0, 1, 2.5, 4):
                    r = e["router"](x)
                    top, w, s = r[0], r[1], r[2]
                    inspect(score)
                    assert all(abs(a - b) < 1.5e-3 for a, b in zip(numbers(slide(x)), s)), (mid, score, x)
                    inspect(top_label)
                    assert slide(x).startswith("Choose " + " + ".join("ABCD"[j] for j in top)), (mid, x, demo())
                    if len(r) > 4:  # grouped: the kept group comes first
                        keep, gs = r[4], r[5]
                        if "groups" in str(e["moe"]):
                            inspect(f"Top-{c['topk_group']} groups")
                            out = slide(x)
                            assert f"keep group {keep[0] + 1}" in out and all(
                                abs(a - b) < 1.5e-3 for a, b in zip(numbers(out)[:2], gs)
                            ), (mid, x, out)
                    inspect(f"× {e['scale'] if not float(e['scale']).is_integer() else str(int(e['scale'])) + '.0'}")
                    assert all(abs(a - b) < 1.5e-3 for a, b in zip(numbers(slide(x))[2::3], w)), (
                        mid,
                        "scale",
                        x,
                        demo(),
                    )
                    inspect("Weighted sum")
                    assert abs(numbers(slide(x))[-1] - sum(wi * [3, 1, 5, 2][j] for wi, j in zip(w, top))) < 1.5e-3, (
                        mid,
                        "wsum",
                        x,
                    )
                inspect(weight_label)
                find("#reset").first.click()
                # Dense prefix
                if dense:
                    find("#layers").select_option("0")
                    find('#stage [aria-label="Expand SwiGLU FFN · L1"]').first.click()
                    page.evaluate("k=>document.querySelector('#diagram').api.fitRegion(k)", "op0-4")
                    assert drawn() == DENSE_FLOW, (mid, "dense")
                    assert shape("model.layers.0.mlp.gate_proj.weight") == [
                        c["intermediate_size"],
                        h,
                    ] and f"{h:,} → {c['intermediate_size']:,}" in inspect("Gate proj")
                    page.wait_for_timeout(200)
                    page.screenshot(path=shots / f"{slug}-dense-{width}.png")
                    find("#reset").first.click()
                # Output stage
                find('#stage [data-id="slot-out"]').first.click()
                page.evaluate("()=>document.querySelector('#diagram').api.fitRegion('slot-out')")
                got = dict(edges(page))
                assert set(got) == e["out"], (mid, "out", sorted(set(got) ^ e["out"]))
                if e["out"] is MTP:
                    hd = headers(mid)
                    assert hd[f"model.layers.{n}.eh_proj.weight"]["shape"] == [
                        h,
                        2 * h,
                    ] and f"{2 * h:,} → {h:,}" in inspect("Project")
                    assert all(got[x] for x in MTP - MAIN) and not any(got[x] for x in MAIN)
                    check_mtp_order(inspect, slide, shadow, width >= 1000)
                page.wait_for_timeout(200)
                page.screenshot(path=shots / f"{slug}-output-{width}.png")
                find("#reset").first.click()
                # Vision input
                if "vision" in e:
                    vc = e["full"]["vision_config"]
                    find('#stage [data-id="slot-input"]').first.click()
                    page.evaluate("()=>document.querySelector('#diagram').api.fitRegion('slot-input')")
                    assert drawn() == e["vision"], (mid, "vision", sorted(drawn() ^ e["vision"]))
                    # masked_scatter (Transformers mistral3 c23aa74 L233–237): the rendered glyph must be the
                    # replacement glyph, never the addition glyph (circle with a plus).
                    glyph = find('#stage [aria-label="Inspect Replace image tokens"] .glyph').first.inner_html()
                    assert 'data-glyph="replace"' in glyph and "M-7 0H7M0 -7V7" not in glyph, (
                        "replacement glyph",
                        glyph[:200],
                    )
                    hv = heads_
                    assert hv["vision_tower.patch_conv.weight"]["shape"] == [
                        vc["hidden_size"],
                        vc["num_channels"],
                        vc["patch_size"],
                        vc["patch_size"],
                    ]
                    assert f"{vc['patch_size']}² × {vc['num_channels']} → {vc['hidden_size']:,}" in inspect(
                        "Patch embed"
                    )
                    m = e["full"]["spatial_merge_size"]
                    assert hv["multi_modal_projector.patch_merger.merging_layer.weight"]["shape"] == [
                        vc["hidden_size"],
                        vc["hidden_size"] * m * m,
                    ]
                    assert f"{m} × {m} · {vc['hidden_size'] * m * m:,} → {vc['hidden_size']:,}" in inspect(
                        "Patch merge"
                    )
                    assert hv["multi_modal_projector.linear_1.weight"]["shape"] == [
                        h,
                        vc["hidden_size"],
                    ] and f"{vc['hidden_size']:,} → {h:,} → {h:,}" in inspect("Projector")
                    # The encoder expands in place into one reusable encoder layer, wired as the implementation runs it.
                    enc = f"Vision encoder · each of {vc['num_hidden_layers']} layers"
                    find(f'#stage [aria-label="Expand {enc}"]').first.click()
                    assert f"{vc['num_hidden_layers']} layers · {vc['hidden_size']:,} wide" in shadow()
                    assert drawn() == e["vision"] | VISION_LAYER, (
                        mid,
                        "vision layer",
                        sorted(drawn() ^ (e["vision"] | VISION_LAYER)),
                    )
                    L = "vision_tower.transformer.layers.0."
                    nh, hd = vc["num_attention_heads"], vc["head_dim"]
                    assert hv[L + "attention.q_proj.weight"]["shape"] == [nh * hd, vc["hidden_size"]]
                    assert f"{vc['hidden_size']:,} → {nh} × {hd}" in inspect("Queries")
                    assert hv[L + "feed_forward.gate_proj.weight"]["shape"] == [
                        vc["intermediate_size"],
                        vc["hidden_size"],
                    ]
                    assert f"{vc['hidden_size']:,} → {vc['intermediate_size']:,}" in inspect("Gate proj")
                    inspect("Image attention")
                    inner = find(".demo").last  # the expanded layer's own worked example
                    for q, sees in ((1, "A, B, C"), (3, "A, B, C"), (4, "D")):
                        inner.locator("input[type=range]").evaluate(
                            "(el,v)=>{el.value=v;el.dispatchEvent(new Event('input',{bubbles:true}))}", q
                        )
                        out = inner.locator("output").inner_text()
                        assert out.endswith("attends to " + sees), (q, out)
                    page.wait_for_timeout(200)
                    page.screenshot(path=shots / f"{slug}-vision-layer-{width}.png")
                    find(f'#stage [aria-label="Collapse {enc}"]').first.click()
                    assert "Add attention" not in shadow()
                    inspect("Projector")
                    assert abs(numbers(slide(1))[-1] - round(0.5 * (1 + math.erf(1 / math.sqrt(2))), 4)) < 1e-4
                    page.wait_for_timeout(200)
                    page.screenshot(path=shots / f"{slug}-vision-{width}.png")
                    find("#reset").first.click()
            # Memory calculator: the runtime representations, independent byte counts.
            page.set_viewport_size({"width": 1440, "height": 950})
            page.evaluate("i=>openModel(i,'Architecture')", index)
            page.evaluate("document.querySelectorAll('#details details').forEach(d=>d.open=true)")
            find("#details button", has_text="Estimate memory").first.click()
            opts = find("#demo select").nth(1).evaluate("s=>[...s.options].map(o=>o.text)")
            assert len(opts) == e["runtimes"], (mid, opts)
            for i_, grow in enumerate(e["cache"][: e["runtimes"]]):
                find("#demo select").nth(1).select_option(str(i_))
                assert f"{grow:,} bytes per token" in find("#demo").inner_text(), (mid, grow)
            page.screenshot(path=shots / f"{slug}-memory-1440.png")
            report[mid] = {"flows": "reference", "routing": "6 inputs", "runtimes": opts}
            print(mid, "passed", flush=True)
    assert not problems, problems[:10]
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    # Optional: --popular checks the popular-models wave instead of the Phase 4.4 checkpoints.
    main(Path(sys.argv[1]), Path(sys.argv[2]), list(POPULAR) if "--popular" in sys.argv[3:] else None)
