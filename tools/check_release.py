import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ms = json.loads(Path("site/index.html").read_text().split("const D=", 1)[1].splitlines()[0].rstrip(";"))["models"]
url = Path("site").resolve().as_uri() + "/"
errors = []
with sync_playwright() as pw:
    b = pw.chromium.launch(channel="chrome")
    p = b.new_page()
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.set_default_timeout(1800)
    p.goto(url + "index.html")
    for w in [1440, 390, 320]:
        p.set_viewport_size(dict(width=w, height=900))
        for i, m in enumerate(ms):
            try:
                data = p.evaluate(
                    """i=>{openModel(i,'Architecture');let d=document.querySelector('#diagram'),s=d.shadowRoot;return [d.dataset.model,JSON.parse(d.dataset.groups),s.querySelector('#world').textContent]}""",
                    i,
                )
                assert data[0] == m["id"]
                rows = m["diagram"].get("graph", {}).get("layers") or m["layers"]
                assert [j for g in data[1] for j in range(g["start"], g["end"])] == list(range(m["pub"]["num_layers"]))
                for g in data[1]:
                    a, z, k, n = [g[x] for x in ("start", "end", "period", "n")]
                    assert rows[a:z] == rows[a : a + k] * n
                if w == 1440:
                    assert p.evaluate(
                        """n=>{const d=document.querySelector("#diagram");d.api.jump(0);d.api.jump(n-1);return !!d.shadowRoot.querySelector("[data-id=layer"+(n-1)+"]")}""",
                        len(rows),
                    )
                for k in ["hidden_size", "vocab_size"]:
                    assert f"{m['pub'][k]:,}" in data[2], data[2][:120]
            except Exception as e:
                raise AssertionError((w, m["id"])) from e
        print("done", w, flush=True)
    p.goto(url + "compare.html#a=deepseek-ai%2FDeepSeek-R1&b=moonshotai%2FKimi-K2-Base")
    assert p.locator(".slot").count() == 2
    for i in range(52):
        try:
            p.evaluate(
                """i=>{solo=null;A=MS[i];B=MS[(i+1)%52];for(tab of ['overview','architecture','memory','customize'])render()}""",
                i,
            )
        except Exception as e:
            raise AssertionError(i) from e

    # Cold navigation must initialize Compare state without the test setting any globals.
    for width in (1440, 390):
        p.set_viewport_size(dict(width=width, height=900))
        p.goto("about:blank")
        p.goto(url + "compare.html#model=deepseek-ai%2FDeepSeek-R1")
        assert "DeepSeek" in p.locator(".ov-h h1").inner_text()
        p.locator(".bsec").first.click()
        assert p.locator(".bsec[aria-expanded=true]").count()
        assert "mech=" in p.url
        p.reload()
        assert p.locator(".bsec[aria-expanded=true]").count()
    assert not errors, errors
