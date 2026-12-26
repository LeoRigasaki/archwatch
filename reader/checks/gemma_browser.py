"""Browser oracle for the sliding/global sandwich decoders (popular-models wave 3 qualification): every Gemma
qualification checkpoint, including the connections this wave adds (pre-norm residual into a parallel block, a third
per-layer-input branch, shared K/V from an explicit earlier layer).

  python reader/checks/gemma_browser.py <reader.html> <screenshot-dir> [model ...]

Expectations are independent of the YAML under test:
  - wiring: written here from the pinned Transformers forward passes (c23aa74), per mechanism;
  - schedule, head widths, KV producers and consumers, FFN widths, cache bytes and the split of the stored total:
    from each checkpoint's raw config and header inventory through gemma_family_oracle.
"""

import sys
from pathlib import Path

from candidate_browser import edges
from gemma_family_oracle import compare, layer_dims, text_config
from offline_browser import offline
from playwright.sync_api import sync_playwright
from qualification_inputs import raw, rc

GROUP = list(rc.QUALIFICATION)


def attention_flow(att, values, reuse):
    """modeling_gemma4.py L1196–1241 / modeling_gemma3.py L330–360: q → q_norm → RoPE; k → k_norm → RoPE; values
    from v_proj (Gemma 4: → v_norm; k_eq_v: the key projection → v_norm); cache; attention; o_proj. A reusing layer
    (L1204–1205) reads the K and V another layer produced."""
    q = {
        "in→Queries",
        "Queries→Query norm",
        "Query norm→Query RoPE",
        f"Query RoPE→{att}",
        f"{att}→Project back",
        "Project back→out",
    }
    if reuse:
        return q | {"in:kv→Shared K, V", f"Shared K, V→{att}"}
    k = {"in→Keys", "Keys→Key norm", "Key norm→Key RoPE", "Key RoPE→KV cache", f"KV cache→{att}"}
    v = {
        "keys": {"Keys→Value norm", "Value norm→KV cache"},
        "norm": {"in→Values", "Values→Value norm", "Value norm→KV cache"},
        "plain": {"in→Values", "Values→KV cache"},
    }[values]
    return q | k | v


# Gemma4TextMLP / Gemma3MLP: down(gelu_tanh(gate(x)) * up(x)).
GEGLU = {"in→Gate proj", "in→Up proj", "Gate proj→GELU (tanh)", "GELU (tanh)→Multiply", "Up proj→Multiply",
         "Multiply→Down proj", "Down proj→out"}  # fmt: skip
# Gemma4TextDecoderLayer L1378–1394, Gemma4TextRouter L1298–1318, Gemma4TextExperts L1258–1282.
PARALLEL = {"in→Gate proj", "in→Up proj", "Gate proj→GELU (tanh)", "GELU (tanh)→Multiply", "Up proj→Multiply",
            "Multiply→Down proj", "Down proj→MLP post-norm", "MLP post-norm→Sum",
            "in:residual→Router norm", "Router norm→Router", "Router→Softmax", "Softmax→Top-8", "Top-8→Normalize",
            "Softmax→Normalize", "Normalize→Expert scale", "in:residual→Expert pre-norm", "Expert pre-norm→Experts",
            "Expert scale→Experts", "Experts→Weighted sum", "Expert scale→Weighted sum", "Weighted sum→Experts post-norm",
            "Experts post-norm→Sum", "Sum→out"}  # fmt: skip
# L1399–1406: gate(h) → act → × per-layer input → projection (then the template's norm and add).
PER_LAYER = {"in→Input gate", "Input gate→GELU (tanh)", "GELU (tanh)→Multiply", "in:per_layer→Multiply",
             "Multiply→Projection", "Projection→out"}  # fmt: skip


def representative_layers(o):
    """1-based layers covering every drawn variant and KV role of this checkpoint."""
    types = o["layer_types"]
    picks = {types.index("sliding_attention"), types.index("full_attention"), *o["store_layers"]}
    for kind in ("sliding_attention", "full_attention"):
        reusers = [i for i in o["reuse_layers"] if types[i] == kind]
        if reusers:
            picks.add(reusers[0])
    return sorted(i + 1 for i in picks)


def main(html: Path, shots: Path, models=GROUP):
    shots.mkdir(parents=True, exist_ok=True)
    problems = []
    with sync_playwright() as pw:
        page = offline(pw.chromium.launch(channel="chrome").new_context(), problems).new_page()
        page.on("pageerror", lambda e: problems.append(f"pageerror: {e}"))
        page.on("console", lambda m: problems.append(m.text) if m.type in ("error", "warning") else None)
        page.set_default_timeout(5000)
        page.goto(html.resolve().as_uri())
        for mid in models:
            check_model(page, mid, shots)
    assert not problems, problems[:10]


def check_model(page, mid, shots):
    config, headers = raw(mid)  # pinned fixtures (qualification_inputs), never cache/
    o = compare(config, headers)
    assert o["matches"], o
    t = text_config(config)
    gemma4 = "global_head_dim" in t
    pre = "model.language_model." if gemma4 else ("language_model.model." if "text_config" in config else "model.")
    h, nh, types, modes = t["hidden_size"], t["num_attention_heads"], o["layer_types"], o["sharing_modes"]
    ple, moe = t.get("hidden_size_per_layer_input") or 0, bool(t.get("enable_moe_block"))
    scalar = None if gemma4 else t.get("query_pre_attn_scalar")
    slug, find = mid.split("/")[1].lower(), page.locator
    shadow = lambda: page.evaluate("()=>document.querySelector('#diagram').shadowRoot.textContent")  # noqa: E731
    labels = lambda: page.evaluate(  # noqa: E731
        "()=>[...document.querySelector('#diagram').shadowRoot.querySelectorAll('[aria-label]')].map(e=>e.getAttribute('aria-label'))"
    )
    taps = lambda: page.evaluate(  # noqa: E731
        "()=>[...document.querySelector('#diagram').shadowRoot.querySelectorAll('[data-tap]')].map(e=>e.dataset.tap)"
    )

    def click(label, nth=0):
        find(f'#stage [aria-label="{label}"]').nth(nth).click()

    def inspect(label):
        click(f"Inspect {label}")
        return shadow()

    index = page.evaluate("M.map(m=>m.id)").index(mid)
    for width in (1440, 390):
        page.set_viewport_size({"width": width, "height": 1100})
        chosen = representative_layers(o)
        for i in chosen if width == 1440 else chosen[:1]:
            page.evaluate("i=>openModel(i,'Architecture')", index)
            find("#layers").select_option(str(i - 1))
            kind, mode = types[i - 1], modes[i - 1]
            full, reuse = kind == "full_attention", mode == "reuse"
            d, kv, k_eq_v = layer_dims(t, i - 1)
            family = "MQA" if t["num_key_value_heads"] == 1 else "GQA"  # the Reader's naming, from num_kv_heads
            att, att_label = (family, "Causal attention") if full else (f"SWA · {family}", "Sliding attention")
            width_i = headers[f"{pre}layers.{i - 1}.mlp.gate_proj.weight"]["shape"][0]
            ffn = (
                "MLP ‖ MoE" if moe else "GeGLU FFN · 2× wide" if width_i == 2 * t["intermediate_size"] else "GeGLU FFN"
            )
            # Branch order (Gemma4TextDecoderLayer L1365–1408, Gemma3DecoderLayer L389–406).
            want = [f"RMSNorm · L{i} pre", f"{att} · L{i}", f"RMSNorm · L{i} post", f"Add · L{i}",
                    f"RMSNorm · L{i} pre", f"{ffn} · L{i}", f"RMSNorm · L{i} post", f"Add · L{i}"]  # fmt: skip
            if ple:
                want += [f"Per-layer input · L{i}", f"RMSNorm · L{i} post", f"Add · L{i}"]
            order = [x[len("Expand ") :] for x in labels() if x.startswith("Expand ") and x[len("Expand ") :] in want]
            assert order == want, (mid, i, order, want)
            # The parallel block's second input: a wire from before the pre-FFN norm (L1386–1388).
            assert (ffn in taps()) is moe, (mid, i, taps())
            # Attention wiring, dimensions from the headers, KV producer for reusing layers.
            click(f"Expand {att} · L{i}")
            values = "keys" if k_eq_v else ("norm" if gemma4 else "plain")
            want_flow = attention_flow(att_label, values, reuse)
            flow = {e for e, _ in edges(page)}
            assert flow == want_flow, (mid, i, sorted(flow ^ want_flow))
            assert f"{h:,} → {nh} × {d}" in inspect("Queries"), (mid, i)
            if reuse:
                src = max(j for j in range(modes.index("reuse")) if types[j] == kind) + 1
                text = inspect("Shared K, V")
                assert (
                    f"from layer {src}" in text and f"K, V of layer {src}" in text and f"{kv} heads of {d}" in text
                ), (mid, i)
                assert f"{pre}layers.{i - 1}.self_attn.k_proj.weight" in headers  # stored, discarded on load
            else:
                k = headers[f"{pre}layers.{i - 1}.self_attn.k_proj.weight"]["shape"]
                assert k == [kv * d, h] and f"{h:,} → {kv} × {d}" in inspect("Keys"), (mid, i)
                text = inspect("KV cache")
                assert f"{2 * kv * d:,} per token" in text, (mid, i)
                if mode == "store":
                    readers = [j for j, m in enumerate(modes) if m == "reuse" and types[j] == kind]
                    assert f"read by {len(readers)} later" in text, (mid, i)
            text = inspect(att_label)
            assert f"{nh} heads · {kv} KV heads" in text, (mid, i)
            assert (f"×1/√{scalar}" in text) if scalar else ("scale 1" in text), (mid, i)
            example_scale = f"1/√{scalar} from" if scalar else "1 (no head-width scaling)"
            assert f"Score multiplier is {example_scale}" in text, (mid, i, example_scale)
            page.screenshot(path=shots / f"{slug}-layer{i}-{width}.png")
            click(f"Collapse {att} · L{i}")
            # Feed-forward branch: wiring and the width this layer stores.
            click(f"Expand {ffn} · L{i}")
            want_ffn = PARALLEL if moe else GEGLU
            assert {e for e, _ in edges(page)} == want_ffn, (mid, i, sorted({e for e, _ in edges(page)} ^ want_ffn))
            assert f"{h:,} → {width_i:,}" in inspect("Gate proj"), (mid, i)
            if moe:
                assert f"{t['top_k_experts']} of {t['num_experts']} · GeGLU {t['moe_intermediate_size']}" in inspect(
                    "Experts"
                )
                page.screenshot(path=shots / f"{slug}-moe-{width}.png")
            click(f"Collapse {ffn} · L{i}")
            if ple:  # the third residual branch with its per-layer input
                click(f"Expand Per-layer input · L{i}")
                assert {e for e, _ in edges(page)} == PER_LAYER, (
                    mid,
                    i,
                    sorted({e for e, _ in edges(page)} ^ PER_LAYER),
                )
                assert f"{h:,} → {ple}" in inspect("Input gate"), (mid, i)
                page.screenshot(path=shots / f"{slug}-per-layer-{width}.png")
                click(f"Collapse Per-layer input · L{i}")
            if gemma4:  # the layer scalar on the last add: a buffer, not a learned weight
                adds = [x for x in labels() if x == f"Expand Add · L{i}"]
                click(f"Expand Add · L{i}", len(adds) - 1)
                assert "buffers saved with the weights, not learned parameters" in inspect("Layer scalar"), (mid, i)
            find("#reset").first.click()
        # Endpoints: text-only label, logit soft-cap exactly when configured.
        page.evaluate("i=>openModel(i,'Architecture')", index)
        if o["split"]["non_text"]:
            click("Expand Text tokens · text decoder only")
            assert "This diagram draws the text decoder only" in inspect("Text"), mid
            find("#reset").first.click()
        click("Expand Next token")
        flow = {e for e, _ in edges(page)}
        assert ("Logits→Soft cap" in flow) is bool(t.get("final_logit_softcapping")), (mid, flow)
        find("#reset").first.click()
    # Cache arithmetic and the parameter categories, from the oracle.
    page.set_viewport_size({"width": 1440, "height": 950})
    page.evaluate("i=>openModel(i,'Architecture')", index)
    c = o["cache"]
    x = page.evaluate("i=>M[i].cache", index)
    assert (x["grow"], x["window"], x["window_full"]) == (c["grow"], c["window"], c["windowed"] * c["window"]), (mid, x)
    page.evaluate("document.querySelectorAll('#details details').forEach(d=>d.open=true)")
    details = find("#details").inner_text()
    split = o["split"]
    learned = split["stored_total"] - split["buffers"]
    used = learned - split["stored_unused_by_implementation"]
    if split["buffers"] or split["stored_unused_by_implementation"] or split["non_text"]:
        assert f"Learned parameters: {learned:,}; used at runtime: {used:,}" in details, (mid, details)
    if split["stored_unused_by_implementation"]:
        assert f"{split['stored_unused_by_implementation']:,} are stored for layers that reuse" in details, mid
    find("#details button", has_text="Estimate memory").first.click()
    demo = find("#demo").inner_text()
    kv_bytes = c["grow"] * 4096 + c["windowed"] * min(4096, c["window"])
    assert f"{page.evaluate('b=>gib(b)', kv_bytes)} of 16-bit cache at 4,096 tokens" in demo, (mid, kv_bytes, demo)
    page.screenshot(path=shots / f"{slug}-memory.png")
    print(mid, "passed", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or GROUP)
