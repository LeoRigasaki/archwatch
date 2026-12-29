"""Check the actual release over loopback, including browser-only fragment migration."""

import json
import threading
import xml.etree.ElementTree as ET
from functools import partial
from http.server import ThreadingHTTPServer
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright
from preview import ROOT, Preview

SITE = ROOT / "site"


class Quiet(Preview):
    def log_message(self, *args):
        pass


def check(page, base):
    urls = [urlsplit(n.text).path for n in ET.parse(SITE / "sitemap.xml").iterfind(".//{*}loc")]
    ids = json.loads((ROOT / "reader/release.json").read_text())["models"]
    paths = {"/models/" + mid.lower(): mid for mid in ids}
    assert len(set(urls)) == len(urls)
    assert set(paths) == {u for u in urls if u.startswith("/models/")}
    for path in urls:
        assert page.goto(base + path).ok, path
        if path in paths:
            assert page.locator("#diagram").get_attribute("data-model") == paths[path], path
        if path == "/models":
            assert set(page.evaluate("models.map(m=>m.id)")) == set(ids)
    for file in (SITE / "models").glob("*.html"):
        page.goto(base + "/models/" + file.name)
        page.wait_for_url(base + "/models/" + file.stem.replace("__", "/").lower())
    for width in (1440, 390, 320):
        page.set_viewport_size({"width": width, "height": 900})
        page.goto(base + "/")
        for _ in range(6):
            assert page.evaluate("document.body.scrollWidth") <= width
            page.click("#next")
        page.fill("input", "Kimi")
        page.click("form button")
        page.wait_for_selector(".check")
        assert page.input_value("#q") == "Kimi"
        page.click("#reset")
        page.locator(".check").first.click()
        page.locator(".check").nth(1).click()
        assert page.evaluate("document.body.scrollWidth") <= width
        expected = page.evaluate("selected.map(i=>models[i].id)")
        page.click("#pair a")
        page.wait_for_selector(".slot")
        assert page.evaluate("[A.id,B.id]") == expected
        page.reload()
        assert page.evaluate("[A.id,B.id]") == expected
    page.goto(base + "/index.html#model=deepseek-ai%2FDeepSeek-R1&view=architecture")
    page.wait_for_url(base + "/models/deepseek-ai/deepseek-r1")
    page.goto(base + "/compare.html#a=deepseek-ai%2FDeepSeek-R1&b=moonshotai%2FKimi-K2-Base&tab=memory&diff=1")
    page.reload()
    assert page.evaluate("[A.id,B.id,tab,onlyDiff]") == [
        "deepseek-ai/DeepSeek-R1",
        "moonshotai/Kimi-K2-Base",
        "memory",
        True,
    ]
    print(len(urls), "routes checked")


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(SITE))) as server, sync_playwright() as pw:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page()
        page.set_default_timeout(4000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("response", lambda r: errors.append(r.url) if r.status >= 400 else None)
        check(page, "http://127.0.0.1:" + str(server.server_port))
        assert not errors, errors
        browser.close()
        server.shutdown()
