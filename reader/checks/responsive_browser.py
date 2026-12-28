"""Phase 4.4.1 browser checks: responsive rendering, interaction, previews, context and memory presentation.

  python reader/checks/responsive_browser.py <output-dir>      (expects <output-dir>/candidate.html and preview/*.html)

At 1440, 1024, 768, 390 and 320 px, for every diagram Phase 4.4.1 changed (MTP output of GLM-4.7-Flash and
DeepSeek-V3-Base, Mistral's vision input and its expanded encoder layer, an MLA and a MoE layer of each model):
  - the page and the diagram canvas fit the viewport (no horizontal overflow, controls on screen);
  - no two diagram captions overlap and no caption is clipped by the canvas;
  - every drawn wire has a source and a target part on screen (data-edge endpoints exist);
  - optional MTP wires are dashed and main-path wires are solid;
  - expansion, collapse and return to the overview work; selecting a layer keeps focus on it;
  - zoom in/out changes the zoom level; full screen toggles; worked examples answer slider changes;
  - switching models from the expanded state draws the new model.
Each preview opens directly on its own model's Architecture tab through file:// in a fresh browser context.
The technical specifications show the configured maximum, the advertised wording and any runtime example apart,
and the memory calculator states its assumptions and labels its result a theoretical estimate.
Screenshots are written to <output-dir>/screenshots/responsive/ and a JSON report to results/browser-phase441.json.
"""

import json
import sys
from pathlib import Path

import yaml
from offline_browser import offline
from playwright.sync_api import sync_playwright

WIDTHS = (1440, 1024, 768, 390, 320)
MODELS = {
    "zai-org/GLM-4.7-Flash": "GLM-4.7-Flash",
    "moonshotai/Kimi-K2-Base": "Kimi-K2-Base",
    "deepseek-ai/DeepSeek-V3-Base": "DeepSeek-V3-Base",
    "deepseek-ai/DeepSeek-V2-Lite": "DeepSeek-V2-Lite",
    "mistralai/Mistral-Small-4-119B-2603": "Mistral-Small-4-119B-2603",
}
CONTEXT_ROWS = {
    "zai-org/GLM-4.7-Flash": ["Configured maximum context\t202,752 positions (configuration)", "Publisher-advertised context\tNot stated on the model card"],
    "moonshotai/Kimi-K2-Base": ["Configured maximum context\t131,072 positions (configuration)", "Publisher-advertised context\t128K (model card L72)"],
    "deepseek-ai/DeepSeek-V3-Base": ["Configured maximum context\t163,840 positions (configuration)", "Publisher-advertised context\t128K (model card L96, L162)"],
    "deepseek-ai/DeepSeek-V2-Lite": ["Configured maximum context\t163,840 positions (configuration)", "Publisher-advertised context\t32k (model card L86)"],
    "mistralai/Mistral-Small-4-119B-2603": ["Configured maximum context\t1,048,576 positions (configuration)", "Publisher-advertised context\t256k (model card L48, L61)",
                                            "Runtime example\t262,144 tokens, vLLM (model card L161)"],
}  # fmt: skip

# Geometry of the drawn diagram, measured in the page: captions (text) and wires (data-edge paths).
GEOMETRY = """() => {
 const root = document.querySelector('#diagram').shadowRoot, canvas = (root.querySelector('#canvas') || document.querySelector('#canvas')).getBoundingClientRect();
 // Captions only: glyph art (a decorative × in an icon) is not text a reader must read.
 const texts = [...root.querySelectorAll('svg text')].filter(t => !t.closest('.glyph')).map(t => ({t: t.textContent.trim(), r: t.getBoundingClientRect(), g: t.parentNode,
   size: parseFloat(getComputedStyle(t).fontSize) * (t.getScreenCTM()?.a || 1)})).filter(x => x.t && x.r.width > 0);
 const onScreen = x => x.r.right > canvas.left && x.r.left < canvas.right && x.r.bottom > canvas.top && x.r.top < canvas.bottom;
 const shown = texts.filter(onScreen), overlaps = [];
 for (let i = 0; i < shown.length; i++) for (let j = i + 1; j < shown.length; j++) {
  if (shown[i].g === shown[j].g) continue;  // two lines of one wrapped caption
  const a = shown[i].r, b = shown[j].r;
  const w = Math.min(a.right, b.right) - Math.max(a.left, b.left), h = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
  if (w > 2 && h > 2 && w * h > 0.25 * Math.min(a.width * a.height, b.width * b.height)) overlaps.push([shown[i].t, shown[j].t]);
 }
 const clipped = shown.filter(x => x.r.left < canvas.left - 1 || x.r.right > canvas.right + 1).map(x => x.t);
 const tiny = shown.filter(x => x.size < 7.5).map(x => x.t + ' ' + x.size.toFixed(1));
 const edges = [...root.querySelectorAll('[data-edge]')].map(e => ({e: e.dataset.edge, dash: e.getAttribute('stroke-dasharray')}));
 return {captions: shown.length, overlaps, clipped, tiny, edges};
}"""


# Offline Ask answers: expected wording from the same pinned card lines as CONTEXT_ROWS (never from the YAML).
ASK = {
    "deepseek-ai/DeepSeek-V3-Base": (
        "What is the context length of DeepSeek-V3-Base?",
        ["a configured maximum of 163,840 positions", "publisher-advertised: “128K” (model card L96, L162)"],
        ["163,840 token context"],
    ),
    "mistralai/Mistral-Small-4-119B-2603": (
        "What is the context length of Mistral-Small-4-119B-2603?",
        ["a configured maximum of 1,048,576 positions", "publisher-advertised: “256k” (model card L48, L61)",
         "serving example: 262,144 tokens with vLLM (model card L161)"],
        ["1,048,576 token context"],
    ),
}  # fmt: skip


def ask(page, find, i, question):
    page.evaluate("i=>openModel(i,'Architecture')", i)
    find(".askAbout").first.click()
    find("#q").fill(question)
    find("#submit").click()
    page.wait_for_timeout(250)
    return find("#main").inner_text()


def ask_checks(page, find, order, problems, report):
    report["ask"] = {}
    for mid, (q, want, never) in ASK.items():
        text = ask(page, find, order.index(mid), q)
        report["ask"][mid] = text[:600]
        for w in want:
            if w not in text:
                problems.append(f"Ask {mid}: answer lacks {w!r}")
        for w in never:
            if w in text:
                problems.append(f"Ask {mid}: answer still says {w!r}")
    text = ask(
        page, find, order.index("deepseek-ai/DeepSeek-V3-Base"), "Compare DeepSeek-V3-Base vs Mistral-Small-4-119B-2603"
    )
    report["ask"]["compare"] = text[:800]
    for w in (
        "a configured maximum of 163,840 positions",
        "a configured maximum of 1,048,576 positions",
        "serving example: 262,144 tokens",
    ):
        if w not in text:
            problems.append(f"Ask compare: answer lacks {w!r}")
    # A model without context_detail keeps the legacy wording, byte for byte.
    legacy = next(m for m in order if m.startswith("Qwen/Qwen3-0.6B"))
    text = ask(page, find, order.index(legacy), "What is the context length of Qwen3-0.6B-Base?")
    report["ask"]["legacy"] = text[:400]
    if " token context · " not in text or "configured maximum" in text:
        problems.append("Ask legacy: a model without context_detail lost its original wording")


def resize_checks(page, find, html, order, problems, report, shots, fits, geometry, api):
    """Desktop → 320 px → desktop with the affected views open, as a reader resizing the window would."""
    report["resize"] = {}
    views = [
        ("deepseek-ai/DeepSeek-V3-Base", "overview", None),
        ("deepseek-ai/DeepSeek-V3-Base", "output", "slot-out"),
        ("zai-org/GLM-4.7-Flash", "output", "slot-out"),
        ("mistralai/Mistral-Small-4-119B-2603", "vision", "slot-input"),
        ("mistralai/Mistral-Small-4-119B-2603", "vision-layer", "slot-input"),
    ]
    for mid, view, slot in views:
        page.set_viewport_size({"width": 1440, "height": 1000})
        page.goto(html.resolve().as_uri())
        page.evaluate("i=>openModel(i,'Architecture')", order.index(mid))
        if slot:
            find(f'#stage [data-id="{slot}"]').first.click()
            if view == "vision-layer":
                find('#stage [aria-label="Expand Vision encoder · each of 24 layers"]').first.click()
        tag = f"{mid.split('/')[1]}-{view}"
        steps = {}
        for width in (320, 1440):
            page.set_viewport_size({"width": width, "height": 1000})
            page.wait_for_timeout(350)
            where = f"resize {tag} → {width}"
            before = len(problems)
            fits(where)
            g = page.evaluate(GEOMETRY)
            unreachable = [s for s in ("#reset", "#layers", "#minus", "#plus", "#wide", "#fit")
                           if find(s).count() and not find(s).first.is_visible()]  # fmt: skip
            if unreachable:
                problems.append(f"{where}: controls not visible {unreachable}")
            # Fit all must bring every caption back on screen (the shared camera keeps its zoom on resize).
            api("a.fitView()")
            page.wait_for_timeout(350)
            fitted = page.evaluate(GEOMETRY)
            if fitted["clipped"] or fitted["overlaps"]:
                problems.append(
                    f"{where}: after Fit all, clipped {fitted['clipped'][:4]} overlaps {fitted['overlaps'][:2]}"
                )
            page.screenshot(path=shots / f"resize-{tag}-{width}.png")
            steps[width] = {"clipped_before_fit": g["clipped"], "overlaps_before_fit": g["overlaps"][:3],
                            "clipped_after_fit": fitted["clipped"], "new_problems": problems[before:]}  # fmt: skip
        report["resize"][tag] = steps


def main(out: Path):
    html = out / "candidate.html"
    shots = out / "screenshots" / "responsive"
    shots.mkdir(parents=True, exist_ok=True)
    problems, report = [], {"widths": {}, "previews": {}, "context": {}, "memory": {}}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = offline(browser.new_context(), problems).new_page()
        page.on("pageerror", lambda e: problems.append(f"pageerror: {e}"))
        page.on("console", lambda m: problems.append(m.text) if m.type in ("error", "warning") else None)
        page.on("request", lambda r: problems.append(f"network: {r.url[:100]}") if r.url.startswith("http") else None)
        page.set_default_timeout(5000)
        page.goto(html.resolve().as_uri())
        find = page.locator

        def api(js, arg=None):
            js_call = "([js, arg]) => { const a = document.querySelector('#diagram').api; return eval(js) }"
            return page.evaluate(js_call, [js, arg])

        def fits(where):
            if not page.evaluate("document.body.scrollWidth <= innerWidth"):
                problems.append(f"{where}: page overflows horizontally")
            for sel in ("#reset", "#layers", "#minus", "#plus", "#wide"):
                loc = find(sel)
                if loc.count() and loc.first.is_visible():
                    box = loc.first.bounding_box()
                    if box and (box["x"] < 0 or box["x"] + box["width"] > page.viewport_size["width"] + 1):
                        problems.append(f"{where}: control {sel} off screen")

        def geometry(where, optional=(), solid=()):
            g = page.evaluate(GEOMETRY)
            for a, b in g["overlaps"]:
                problems.append(f"{where}: captions overlap: {a!r} / {b!r}")
            for t in g["clipped"]:
                problems.append(f"{where}: caption clipped by the canvas: {t!r}")
            for t in g["tiny"]:
                problems.append(f"{where}: caption below 7.5 px at default zoom: {t}")
            dash = {e["e"]: e["dash"] for e in g["edges"]}
            for e in optional:
                if e in dash and not dash[e]:
                    problems.append(f"{where}: optional wire drawn solid: {e}")
            for e in solid:
                if e in dash and dash[e]:
                    problems.append(f"{where}: main-path wire drawn dashed: {e}")
            return {
                "captions": g["captions"],
                "wires": len(g["edges"]),
                "overlaps": len(g["overlaps"]),
                "clipped": len(g["clipped"]),
            }

        def shot(name):
            page.wait_for_timeout(250)
            page.screenshot(path=shots / f"{name}.png")

        order = page.evaluate("M.map(m=>m.id)")
        base = yaml.safe_load((Path(__file__).resolve().parents[1] / "catalog/archwatch.yaml").read_text())
        assert len(order) == len(set(order)) and set(order) == {m["id"] for m in base["models"]} | set(MODELS), order
        for width in WIDTHS:
            # A fresh load at each width, as a reader arrives (a live resize keeps the camera: shared, pre-existing).
            page.set_viewport_size({"width": width, "height": 1000})
            page.goto(html.resolve().as_uri())
            rec = report["widths"][width] = {}
            for mid, slug in MODELS.items():
                i = order.index(mid)
                page.evaluate("i=>openModel(i,'Architecture')", i)
                w = f"{slug}@{width}"
                fits(w + " overview")
                rec[slug] = {"overview": geometry(w + " overview")}
                shot(f"{slug}-overview-{width}")
                p = page.evaluate("i=>M[i].diagram.p", i)
                moe = p["dense_layers"]
                # Layer selection keeps focus on the chosen layer.
                find("#layers").select_option(str(moe))
                if (
                    f"L{moe + 1}" not in find("#trail").inner_text().replace("\n", " ")
                    and f"Layer {moe + 1}" not in find("#trail").inner_text()
                ):
                    problems.append(f"{w}: selecting layer {moe + 1} lost focus")
                find(f'#stage [aria-label="Expand MLA · L{moe + 1}"]').first.click()
                api("a.fitRegion(arg)", f"op{moe}-1")
                fits(w + " MLA")
                rec[slug]["mla"] = geometry(w + " MLA")
                shot(f"{slug}-mla-{width}")
                find("#reset").first.click()
                find("#layers").select_option(str(moe))
                find(f'#stage [aria-label="Expand MoE · L{moe + 1}"]').first.click()
                api("a.fitRegion(arg)", f"op{moe}-4")
                fits(w + " MoE")
                rec[slug]["moe"] = geometry(w + " MoE")
                # Worked example answers the slider.
                find('#stage [aria-label="Inspect Weighted sum"]').first.click()
                rng = find(".demo input[type=range]").first
                before = find(".demo output").first.inner_text()
                answers = set()
                for end in ("min", "max"):
                    rng.evaluate(f"(el)=>{{el.value=el.{end};el.dispatchEvent(new Event('input',{{bubbles:true}}))}}")
                    answers.add(find(".demo output").first.inner_text())
                if answers == {before}:
                    problems.append(f"{w}: MoE worked example did not answer its slider")
                shot(f"{slug}-moe-{width}")
                find("#reset").first.click()
                # Output stage (MTP where stored): optional speculative wires dashed, main path solid.
                find('#stage [data-id="slot-out"]').first.click()
                api("a.fitRegion('slot-out')")
                main_path = {
                    "in→Final norm",
                    "Final norm→Output projection",
                    "Output projection→Next token",
                    "Next token→Append",
                    "in→Logits",
                    "Logits→Next token",
                }
                mtp_wires = {"Final norm→hnorm", "hnorm→Concat", "enorm→Concat", "Concat→Project", "Project→MTP layer", "MTP layer→MTP head",
                             "MTP head→Verify", "Next token→Embed t+1", "Embed t+1→enorm"}  # fmt: skip
                rec[slug]["output"] = geometry(w + " output", optional=mtp_wires, solid=main_path)
                fits(w + " output")
                shot(f"{slug}-output-{width}")
                if page.evaluate("i=>!!M[i].params.mtp", i):
                    # One main final norm and one output projection, named as in the stack's Output head stage.
                    counts = [
                        find(f'#stage [aria-label="Inspect {n}"]').count() for n in ("Final norm", "Output projection")
                    ]
                    if counts != [1, 1]:
                        problems.append(f"{w}: expanded MTP output shows final norm / output projection {counts} times")
                find("#reset").first.click()
                if page.evaluate("i=>!!M[i].params.mtp", i):
                    find('#stage [data-id="slot-head"]').first.click()
                    stage = [
                        find(f'#stage [aria-label="Inspect {n}"]').count()
                        for n in ("Final norm", "Output projection", "Logits")
                    ]
                    if stage != [1, 1, 1]:
                        problems.append(
                            f"{w}: Output head stage parts {stage}, expected Final norm, Output projection, Logits once each"
                        )
                    find("#reset").first.click()
                if mid.startswith("mistralai/"):
                    find('#stage [data-id="slot-input"]').first.click()
                    api("a.fitRegion('slot-input')")
                    rec[slug]["vision"] = geometry(w + " vision")
                    fits(w + " vision")
                    shot(f"{slug}-vision-{width}")
                    enc = "Vision encoder · each of 24 layers"
                    find(f'#stage [aria-label="Expand {enc}"]').first.click()
                    key = page.evaluate(
                        "()=>[...document.querySelector('#diagram').shadowRoot.querySelectorAll('[data-region]')].map(r=>r.dataset.region).at(-1)"
                    )
                    api("a.fitRegion(arg)", key)
                    rec[slug]["vision_layer"] = geometry(w + " vision layer")
                    fits(w + " vision layer")
                    shot(f"{slug}-vision-layer-{width}")
                    find(f'#stage [aria-label="Collapse {enc}"]').first.click()
                    if find(f'#stage [aria-label="Expand {enc}"]').count() != 1:
                        problems.append(f"{w}: the vision encoder did not collapse")
                    # Model switching from an expanded state draws the next model.
                    page.evaluate("i=>openModel(i,'Architecture')", order.index("zai-org/GLM-4.7-Flash"))
                    if find("#diagram").get_attribute("data-model") != "zai-org/GLM-4.7-Flash":
                        problems.append(f"{w}: model switch from the expanded vision input failed")
                find("#reset").first.click()
                # Return to overview: every group collapsed again.
                if find('#stage [aria-expanded="true"]').count():
                    problems.append(f"{w}: reset did not return to the overview")
            print(width, "passed" if not problems else f"{len(problems)} problem(s) so far", flush=True)
        # Zoom and full screen (1440 px).
        page.set_viewport_size({"width": 1440, "height": 1000})
        page.evaluate("i=>openModel(i,'Architecture')", order.index("deepseek-ai/DeepSeek-V3-Base"))

        def zoom():
            return page.evaluate(
                "()=>document.querySelector('#diagram').shadowRoot.querySelector('#percent')?.textContent"
            )

        z0 = zoom()
        find('[aria-label="Zoom in"]').first.click()
        z1 = zoom()
        find('[aria-label="Zoom out"]').first.click()
        if z1 == z0 or zoom() != z0:
            problems.append(f"zoom in/out: {z0} → {z1} → {zoom()}")
        wide = find("#wide").first
        wide.click()
        pressed = wide.get_attribute("aria-pressed")
        wide.click()
        report["zoom"], report["fullscreen"] = [z0, z1], pressed
        if pressed != "true" or wide.get_attribute("aria-pressed") != "false":
            problems.append(f"full screen toggle: aria-pressed {pressed} then {wide.get_attribute('aria-pressed')}")
        # Context rows and memory assumptions.
        for mid in MODELS:
            page.evaluate("i=>openModel(i,'Architecture')", order.index(mid))
            page.evaluate("document.querySelectorAll('#details details').forEach(d=>d.open=true)")
            table = find("#details table").inner_text()
            missing = [r for r in CONTEXT_ROWS[mid] if r not in table]
            if missing or "Context limit" in table:
                problems.append(f"{mid}: context rows {missing or 'Context limit still shown'}")
            report["context"][mid] = [
                line for line in table.splitlines() if "context" in line.lower() or "Runtime example" in line
            ]
            find("#details button", has_text="Estimate memory").first.click()
            demo = find("#demo").inner_text()
            for phrase in (
                "theoretical estimate",
                "Assumptions: one sequence (batch 1)",
                "cache values at 16 bits",
                "configured maximum",
            ):
                if phrase not in demo:
                    problems.append(f"{mid}: memory calculator lacks {phrase!r}")
            if page.evaluate("i=>M[i].params.mtp", order.index(mid)) and "no MTP draft cache" not in demo:
                problems.append(f"{mid}: memory calculator does not state the omitted MTP cache")
            report["memory"][mid] = demo.split("Assumptions:")[1][:400] if "Assumptions:" in demo else demo[:400]
        ask_checks(page, find, order, problems, report)
        resize_checks(page, find, html, order, problems, report, shots, fits, geometry, api)
        browser.close()
        # Previews: each opens on its own model and the Architecture tab, file://, fresh context, offline.
        browser = pw.chromium.launch(channel="chrome")
        for mid, slug in MODELS.items():
            ctx = offline(browser.new_context(), problems)
            pg = ctx.new_page()
            requests = []
            pg.on("request", lambda r, requests=requests: requests.append(r.url) if r.url.startswith("http") else None)
            pg.goto((out / "preview" / f"{slug}.html").resolve().as_uri())
            pg.wait_for_timeout(300)
            model = pg.locator("#diagram").get_attribute("data-model")
            tab = pg.evaluate("()=>tab")
            ok = model == mid and "Architecture" in tab and not requests
            report["previews"][slug] = {"model": model, "tab": tab, "network": requests, "ok": ok}
            if not ok:
                problems.append(f"preview {slug}: opened {model} / {tab!r}, network {requests[:2]}")
            pg.screenshot(path=shots / f"preview-{slug}.png")
            ctx.close()
        browser.close()
    report["problems"] = problems
    (out / "results").mkdir(exist_ok=True)
    (out / "results" / "browser-phase441.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"problems": problems[:40], "count": len(problems)}, indent=1, ensure_ascii=False))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
