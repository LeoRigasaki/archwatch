"""Offline Chrome regression checks against the delivered file, including shadow DOM controls.

The Architecture section is one native, bottom-up isometric diagram (Reader V4). These checks drive its own
controls: in-place expansion, Go to layer, Concepts, Trace, zoom, Fit all, full screen and the decoder/vision
switch. They also assert that the rejected split interface (Architecture map / Layer explorer tabs) is gone.
"""

import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build import build  # noqa: E402
from catalog import CATALOG, load_catalog, reorder_models  # noqa: E402

OUT = ROOT / "build"
OUT.mkdir(exist_ok=True)
SPLIT_UI = ["#atlas", "#mapTab", "#deepTab", "#mapGrid", "#dims", "#contextN", "#topics", ".strip"]


def cache_bytes(c, n):
    """Python twin of components.js cacheBytes: fixed + per-token growth + a sliding window that fills once."""
    return c["fixed"] + c["grow"] * n + (c["window_full"] * min(1, n / c["window"]) if c.get("window") else 0)


def kib(b):
    return f"{b / 1024:,.0f} KiB" if b % 1024 == 0 else f"{b / 1024:,} KiB"


def expected_rows(model, drawing):
    """Python twin of architecture.js SPEC: the derived rows each model asks for, from YAML fields only."""
    p, v, c, f = drawing["p"], drawing.get("vision", {}).get("p", {}), model["cache"], "{:,}".format
    rows = {
        "local-global": lambda: (
            "Local / global",
            f"{p['layer_type_counts']['sliding_attention']} / {p['layer_type_counts']['full_attention']}",
        ),
        "per-head": lambda: ("Per head", f"{f(p['head_dim'])} values"),
        "attention-gate": lambda: ("Attention gate", f"{f(p['num_attention_heads'] * p['head_dim'])} coordinates"),
        "ffn": lambda: ("Feed-forward width", f(p["ffn_intermediate"])),
        "vision-encoder": lambda: ("Vision encoder", f"{v['num_layers']} layers of width {f(v['hidden_size'])}"),
        "vision-schedule": lambda: (
            "Vision windows / full",
            f"{v['layer_type_counts']['window_attention']} / {v['layer_type_counts']['full_attention']}",
        ),
        "vision-adapter": lambda: ("Vision adapter", " → ".join(map(f, v["adapter_widths"]))),
        "vocabulary": lambda: (
            "Vocabulary",
            f"{f(p['vocab_size'])} entries, {'tied' if p['tied_embeddings'] else 'untied'}",
        ),
        "embedding": lambda: (
            "Embedding and output",
            f(p["vocab_size"]) + (" tied rows" if p["tied_embeddings"] else " rows, untied"),
        ),
        "cache": lambda: (
            "Cache at 16 bits",
            f"{kib(c['grow'] + c['window_full'] // c['window'])} per token until {f(c['window'])}, then {kib(c['grow'])} per additional token",
        ),
        "text-params": lambda: ("Language model parameters", f(model["params"]["total"] - p["params_vision"])),
        "vision-params": lambda: ("Vision encoder parameters", f(p["params_vision"])),
        "mtp-params": lambda: ("Auxiliary MTP parameters", f(model["params"]["mtp"]) + ", not in the total above"),
        "stored-params": lambda: ("Complete stored checkpoint", f(p["params_stored"]) + " (main model + MTP)"),
    }
    return [rows[k]() for k in model.get("spec", [])]


with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome")
    page = browser.new_page(offline=True)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e) + " " + e.stack[:190]))
    page.on("request", lambda req: errors.append(req.url[:125]) if req.url.startswith("http") else None)
    page.set_default_timeout(2600)
    page.goto((ROOT / "index.html").as_uri())
    find = page.locator

    def click(selector):
        find(selector).first.click()
        assert not errors, errors

    def trail():
        return find("#trail").inner_text().replace("\n", " ")

    def fits():
        assert page.evaluate("document.body.scrollWidth<=innerWidth"), page.viewport_size
        assert find("#canvas").evaluate("n => n.scrollWidth<=n.clientWidth+1"), page.viewport_size

    def single_diagram():
        for selector in SPLIT_UI:
            assert find(selector).count() == 0, f"split interface element {selector} is back"
        assert find("#canvas").is_visible() and find("#stage").count() == 1

    try:
        profiles, _ = load_catalog()
        models = profiles["models"]
        source = (ROOT / "diagram" / "components.js").read_text()
        for model in models:  # the memory estimate, checked on its own against the YAML cache terms
            c = model["cache"]
            for n in (1, 2048, 4096, model["context"]):
                got = page.evaluate("([s,c,n])=>{eval(s);return cacheBytes(c,n)}", [source, c, n])
                assert abs(got - cache_bytes(c, n)) < 1e-6 * max(1, got), (model["id"], n, got)
        muse = next(m for m in models if m["id"] == "meta-models/Muse-Glimmer-1.5-30B")
        assert f"{cache_bytes(muse['cache'], 131072) / 2**30:.2f}" == "1.70"

        for width in [1440, 390, 320]:
            page.set_viewport_size({"width": width, "height": 980})
            page.evaluate("window.scrollTo(0,0)")
            page.evaluate("document.fonts.ready")
            single_diagram()
            fits()
            page.screenshot(path=OUT / f"Muse-{width}.png")
            assert find("#layers option").count() == 53  # "Go to layer" + 52 decoder layers
            assert trail() == "Select + to explore"
            click("#stage [aria-expanded='false']")  # expand a component in place
            assert find("#stage [aria-expanded='true']").count() == 1
            find("#layers").select_option("3")  # Layer 4: the first global layer of the repeat
            # narrow screens abbreviate the branch: "13× − R1 − L4"
            assert re.match(r"13× − (Repeat 1|R1) − (Layer 4|L4)\b", trail()), trail()
            if width == 1440:
                page.screenshot(path=OUT / "Muse-layer-1440.png")
            fits()
            click("#reset")
            assert trail() == "Select + to explore" and find("#stage [aria-expanded='true']").count() == 0
            click("#conceptBtn")
            assert find("#conceptBtn").get_attribute("aria-expanded") == "true"
            find("#concepts button", has_text="NoPE").first.click()
            assert find("#layers").input_value() == "3" and re.search(r"(Layer 4|L4)\b", trail()), trail()
            click("#conceptBtn")
            click("#reset")
            zoom = lambda: int(find("#percent").inner_text().rstrip("%"))  # noqa: E731
            before = zoom()  # 100% on wide screens; narrow screens start fitted
            click("#plus")
            assert zoom() > before, (before, zoom())
            click("#minus")
            click("#fit")
            click("#wide")
            assert find("#wide").get_attribute("aria-pressed") == "true"
            assert page.evaluate("document.body.classList.contains('fullDiagram')")
            click("#wide")
            assert not page.evaluate("document.body.classList.contains('fullDiagram')")
            click("#run")
            assert find("#timeline").is_visible()
            click("#run")
            assert not find("#timeline").is_visible()
            page.get_by_role("button", name="Vision").first.click()
            assert find("#layers option").count() == 51 and "Window MHA × 37" in find("#key").inner_text()
            if width == 1440:
                page.screenshot(path=OUT / "Muse-vision-1440.png")
            page.get_by_role("button", name="Decoder").first.click()
            assert find("#layers option").count() == 53
            click("#reset")
            print(width, "passed", flush=True)

        for width in [1440, 390]:
            page.set_viewport_size({"width": width, "height": 950})
            for index, model in enumerate(models):
                page.evaluate("i=>openModel(i,'Architecture')", index)
                assert find("#diagram").get_attribute("data-model") == model["id"], model["id"]
                single_diagram()
                assert find("#layers option").count() == len(model["layers"]) + 1, model["id"]
                text = find("#canvas").inner_text()
                assert "undefined" not in text and "NaN" not in text, model["id"]
                fits()
                find("#layers").select_option("0")
                assert re.search(r"(Layer 1|L1)\b", trail()), (model["id"], trail())
                fits()
                click("#reset")
            print(width, len(models), "models passed", flush=True)

        if len(sys.argv) > 1:
            page.goto(Path(sys.argv[1]).resolve().as_uri() + "#model=Qwen/Qwen3-0.6B-Base&view=architecture")
            assert find("#diagram").get_attribute("data-model") == "Qwen/Qwen3-0.6B-Base"
            single_diagram()
            assert find("#layers option").count() == 29
            find("#layers").select_option("0")
            assert re.search(r"(Layer 1|L1)\b", trail()), trail()
            print("Qwen3 replay passed")
        # Order independence: the same checks on a build whose YAML model entries are reversed.
        reversed_yaml = OUT / "reordered.yaml"
        reversed_yaml.write_text(reorder_models(CATALOG.read_text()))
        reordered = OUT / "reordered.html"
        build(reordered, catalog=reversed_yaml)
        drawings = {d["id"]: d for d in load_catalog()[1]["models"]}
        page.set_viewport_size({"width": 1440, "height": 950})
        for target in (ROOT / "index.html", reordered):
            page.goto(target.as_uri())
            assert find("#diagram").get_attribute("data-model") == "meta-models/Muse-Glimmer-1.5-30B", target.name
            order = page.evaluate("M.map(m=>m.id)")
            for model in models:
                index = order.index(model["id"])
                page.evaluate("i=>openModel(i,'Architecture')", index)
                router = find("#details button", has_text="Follow the router").count()
                assert router == (model["id"] == "openai/gpt-oss-20b"), (target.name, model["id"])
                page.evaluate("document.querySelectorAll('#details details').forEach(d=>d.open=true)")
                cells = find("#details table tr").evaluate_all("rs=>rs.map(r=>[...r.cells].map(c=>c.innerText.trim()))")
                rows = [tuple(c) for c in cells if len(c) == 2 and tuple(c) != ("Field", "Value")][6:]  # past base rows
                assert rows == expected_rows(model, drawings[model["id"]]), (target.name, model["id"], rows)
                page.evaluate("i=>openModel(i,'Overview')", index)
                harmony = "Harmony chat format" in find("#main").inner_text()
                assert harmony == (model["id"] == "openai/gpt-oss-20b"), (target.name, model["id"])
            gemma = order.index("google/gemma-4-12B")
            page.evaluate("i=>openModel(i,'Architecture')", gemma)
            find("#layers").select_option("5")  # layer 6: the first global (MQA) layer
            # g12.groups() is derived from the YAML schedule: 48 layers in 8 groups of 6.
            assert re.match(r"8× − (Repeat 1|R1) − (Layer 6|L6)\b", trail()), (target.name, trail())
            text = find("#stage").inner_text()
            assert "8× · Layers 1–48" in text and "L43–48" in text and "Layer 6 · MQA" in text, target.name
            click("#reset")
            # Canvas text derived from YAML in core.js: inspect the sub-steps that carry the derived numbers.
            derived = {
                ("Qwen/Qwen3.5-0.8B-Base", "0", "DeltaNet · L1"): [
                    "4 taps · 6,144 channels",
                    "16 × 128 × 128",
                    "2,048 → 1,024",
                ],
                ("Qwen/Qwen3.5-0.8B-Base", "3", "Gated GQA · L4"): [
                    "8 Q / 2 KV · width 256",
                    "64 of 256 · θ 10,000,000",
                ],
                ("google/gemma-4-12B", "5", "MQA · L6"): ["25% · θ 1,000,000", "Rotate 128 of 512 coordinates"],
            }
            for (mid, layer, section), strings in derived.items():
                page.evaluate("i=>openModel(i,'Architecture')", order.index(mid))
                find("#layers").select_option(layer)
                find(f'#stage [aria-label="Expand {section}"]').first.click()
                seen = ""
                for label in find("#stage [aria-label^='Inspect ']").evaluate_all(
                    "es=>es.map(e=>e.getAttribute('aria-label'))"
                ):
                    find(f'#stage [aria-label="{label}"]').first.click()
                    seen += page.evaluate("()=>document.querySelector('#diagram').shadowRoot.textContent")
                for want in strings:
                    assert want in seen, (target.name, mid, want)
                click("#reset")
            click("#reset")
            # Counting convention 2: Qwen3.5's main total, and memory that names the excluded MTP module.
            qwen = order.index("Qwen/Qwen3.5-0.8B-Base")
            page.evaluate("i=>openModel(i,'Architecture')", qwen)
            page.evaluate("document.querySelectorAll('#details details').forEach(d=>d.open=true)")
            table = find("#details table").inner_text()
            assert "Main model parameters\t852,985,920" in table and "873,438,784 (main model + MTP)" in table, table
            find("#details button", has_text="Estimate memory").first.click()
            assert "the 20,452,864-parameter MTP module is not included" in find("#demo").inner_text()
            # LFM3 groups come from its schedule: 2 single layers, 5 repeats of 4 from layer 3, then 2 layers.
            page.evaluate("i=>openModel(i,'Architecture')", order.index("LiquidAI/LFM3-1.7B-Base"))
            find("#layers").select_option("2")
            assert re.match(r"5× − (Repeat 1|R1) − (Layer 3|L3)\b", trail()), trail()
            find("#layers").select_option("22")
            assert re.match(r"1× − (Layer 23|L23)\b", trail()), trail()
            click("#reset")
            page.evaluate("i=>openModel(i,'Architecture')", order.index("meta-models/Muse-Glimmer-1.5-30B"))
            note = find("#details .note").last.inner_text()
            assert "across 12 files. The model card estimates 29.6B." in note, note
            # Configuration links name the file each checkpoint ships, at the diagram's pinned revision.
            for mid, name in (
                ("mistralai/Mistral-Large-3-675B-Base-2512", "params.json"),
                ("Qwen/Qwen3-0.6B-Base", "config.json"),
            ):
                page.evaluate("i=>openModel(i,'Architecture')", order.index(mid))
                sha = drawings[mid]["sha"]
                href = find("#source a", has_text="Config").get_attribute("href")
                assert href == f"https://huggingface.co/{mid}/blob/{sha}/{name}", (target.name, href)
                find("#layers").select_option("0")
                source = page.evaluate("id=>document.querySelector('#diagram').api.describeSelection(id).source", mid)
                assert source == f"https://huggingface.co/{mid}/blob/{sha}/{name}", (target.name, source)
                click("#reset")
            print(target.name, "order-independent controls and derived rows passed", flush=True)
        assert not errors, errors
    finally:
        if errors:
            print(errors[:5])
        browser.close()
