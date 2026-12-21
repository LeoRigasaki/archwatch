"""Offline Chrome regression checks against the delivered file, including shadow DOM controls."""

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build"
OUT.mkdir(exist_ok=True)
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

    def fits():
        assert page.evaluate("document.body.scrollWidth<=innerWidth"), page.viewport_size
        assert find("#atlas").evaluate("n => n.scrollWidth<=n.clientWidth"), page.viewport_size

    try:
        for width in [1440, 390, 320]:
            page.set_viewport_size({"width": width, "height": 980})
            page.evaluate("window.scrollTo(0,0)")
            page.evaluate("document.fonts.ready")
            fits()
            page.screenshot(path=OUT / f"Muse-{width}.png")
            click("#dims")
            assert "19,968" in find("#mapGrid").inner_text()
            assert "K & V 6,656 → 256" in find("#mapGrid").inner_text()
            if width == 1440:
                find("#mapGrid").screenshot(path=OUT / "Dimensions.png")
            fits()
            click("#dims")
            find("#contextN").press("End")
            assert find("#reach-full_attention").inner_text() == "1,048,576 positions"
            assert find("#reach-sliding_attention").inner_text() == "2,048 positions"
            find("#contextN").press("Home")
            assert find("#reach-sliding_attention").inner_text().startswith("1 ")
            find("#contextN").evaluate("e=>{e.value=17;e.dispatchEvent(new Event('input'))}")
            assert find("#cacheRead").inner_text() == "1.70 GiB"
            click("#topics")
            click('#conceptList [data-open="mg-nope"]')
            assert find("#layers").input_value() == "3"
            click("#mapTab")
            click("#topics")
            for dest in ["vision", "merge", "embed", "head", "out", "0", "3", "51", "mg-ff", "stack"]:
                click(f'#mapGrid [data-open="{dest}"]')
                assert find("#canvas").is_visible()
                if dest in ("vision", "merge"):
                    assert find("#layers option").count() == 51
                if dest.isdigit():
                    assert find("#layers").input_value() == dest
                click("#mapTab")
            click("#deepTab")
            click("#run")
            assert find("#timeline").is_visible()
            click("#run")
            click("#mapTab")
            print(width, "passed", flush=True)
        models = json.loads((ROOT / "catalog/profiles.json").read_bytes())["models"]
        for width in [1440, 390]:
            page.set_viewport_size({"width": width, "height": 950})
            for index, model in enumerate(models):
                page.evaluate("i=>openModel(i,'Architecture')", index)
                assert find("#diagram").get_attribute("data-model") == model["id"], model["id"]
                assert find(".strip button").count() == len(model["layers"])
                assert "undefined" not in find("#mapGrid").inner_text(), model["id"]
                fits()
                click("#dims")
                fits()
                click(".strip button")
                assert find("#layers").input_value() == "0", model["id"]
                click("#mapTab")
            print(width, len(models), "models passed", flush=True)
        if len(sys.argv) > 1:
            page.goto(Path(sys.argv[1]).resolve().as_uri() + "#model=Qwen/Qwen3-0.6B-Base&view=architecture")
            assert find("#diagram").get_attribute("data-model") == "Qwen/Qwen3-0.6B-Base"
            click("#dims")
            assert "2,048" in find("#mapGrid").inner_text()
            click(".strip button")
            assert find("#layers").input_value() == "0"
            print("Qwen3 replay passed")
        assert not errors, errors
    finally:
        if errors:
            print(errors[:5])
        browser.close()
