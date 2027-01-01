"""Browser checks for selected models in a local preview (build/previews/<name>/site), at 1440, 390 and 320 px.

For each model and width: Overview, Architecture and Limitations open without page errors or horizontal overflow;
the diagram draws, expands (api.toggle on every group) and enlarges; node details open with examples; every source
link in the model data is pinned to a commit; the memory estimate renders; Compare opens the model against another
with its Memory view; Finder search finds it. Offline: the site is served on loopback from disk.

Usage: python tools/check_preview_models.py build/previews/<name>/site MODEL_ID [MODEL_ID ...]
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

WIDTHS = (1440, 390, 320)
PINNED = re.compile(r"/(blob|tree|resolve)/[0-9a-f]{7,40}/")


def serve(site):
    import functools
    import http.server
    import threading

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(Path(site).resolve()))
    handler.log_message = lambda *a: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def check(site, ids):
    server = serve(site)
    base = f"http://127.0.0.1:{server.server_address[1]}/"
    models = json.loads(Path(site, "reader.html").read_text().split("const D=", 1)[1].splitlines()[0].rstrip(";"))
    all_ids = [m["id"] for m in models["models"]]
    results, failures = {}, []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        for width in WIDTHS:
            for mid in ids:
                page = browser.new_page(viewport=dict(width=width, height=900))
                errors = []
                page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
                page.on("console", lambda m, errors=errors: m.type == "error" and "favicon" not in (m.location or {}).get("url", "")
                        and errors.append(m.text))  # fmt: skip
                page.goto(base + "reader.html")
                r = dict(index=all_ids.index(mid))
                for tab in ("Overview", "Limitations", "Architecture"):
                    r[tab] = page.evaluate(
                        """([i,t])=>{openModel(i,t);return {overflow:document.documentElement.scrollWidth-innerWidth,
                        text:document.body.innerText.length}}""",
                        [r["index"], tab],
                    )  # fmt: skip
                r["diagram"] = page.evaluate(
                    """()=>{const d=document.querySelector('#diagram'),s=d.shadowRoot,api=d.api;
                    const count=()=>s.querySelectorAll('[role=button]').length;const before=count();let expanded=0;
                    for(let round=0;round<6;round++){const closed=[...s.querySelectorAll('[aria-expanded=false]')]
                    .map(x=>x.dataset.id||x.id).filter(Boolean);if(!closed.length)break;for(const id of closed){try{
                    api.toggle(id.replace(/^slot-/,''));expanded++}catch(e){}}}const after=count();
                    const leaf=[...new Set([...s.querySelectorAll('[role=button]')].map(x=>x.dataset.id||x.id).filter(Boolean))];
                    let demos=0,details=false,slider=false;for(const id of leaf.slice(0,400)){try{api.activate(id)}catch(e)
                    {continue}const demo=s.querySelector('.demo');if(demo){demos++;const b=demo.querySelector('button[aria-expanded]');
                    if(b&&!details){api.detailsFor(b);details=demo.classList.contains('reading')}if(demo.querySelector(
                    'input[type=range]'))slider=true}}let enlarged=true;try{api.enlarge();api.enlarge()}catch(e){enlarged=String(e)}
                    return {before,after,expanded,leaves:leaf.length,demos,details,slider,enlarged,
                    overflow:document.documentElement.scrollWidth-innerWidth}}"""
                )  # fmt: skip
                model = next(m for m in models["models"] if m["id"] == mid)
                links = re.findall(r"https://[^\"' ]+#L\d+(?:-L\d+)?", json.dumps(model))
                r["source_links"] = dict(count=len(links), unpinned=[u for u in links if not PINNED.search(u)][:5])
                r["memory"] = page.evaluate(
                    """()=>{const b=[...document.querySelectorAll('button')].find(x=>x.textContent.trim()===
                    'Estimate memory');if(!b)return 'no button';b.click();return /GiB|GB|MiB/.test(document.body.innerText)}"""
                )  # fmt: skip
                other = next(x for x in all_ids if x != mid)
                cmp = browser.new_page(viewport=dict(width=width, height=900))
                cerr = []
                cmp.on("pageerror", lambda e, cerr=cerr: cerr.append(str(e)))
                cmp.goto(base + f"compare.html#a={mid.replace('/', '%2F')}&b={other.replace('/', '%2F')}")
                cmp.wait_for_timeout(300)
                r["compare"] = cmp.evaluate(
                    """(t)=>{const slots=document.querySelectorAll('.slot').length;const m=[...document.querySelectorAll(
                    'button,[role=tab],a')].find(x=>x.textContent.trim()==='Memory');if(m)m.click();return {slots,
                    named:document.body.innerText.includes(t),memory:!!m&&/GiB|GB|MiB/.test(document.body.innerText),
                    overflow:document.documentElement.scrollWidth-innerWidth}}""",
                    mid.split("/")[1],
                )  # fmt: skip
                cmp.close()
                r["errors"] = errors + cerr
                page.close()
                problems = [
                    k for k in ("Overview", "Limitations", "Architecture") if r[k]["overflow"] > 1 or not r[k]["text"]
                ]
                dg = r["diagram"]
                problems += ["diagram"] if dg["before"] == 0 or dg["enlarged"] is not True else []
                problems += ["expand"] if not dg["expanded"] or dg["after"] <= dg["before"] else []
                problems += ["diagram overflow"] if dg["overflow"] > 1 else []
                problems += ["examples"] if not dg["demos"] or not dg["details"] else []
                problems += ["source links"] if not r["source_links"]["count"] or r["source_links"]["unpinned"] else []
                problems += ["memory"] if r["memory"] is not True else []
                c = r["compare"]
                problems += (
                    ["compare"] if c["slots"] != 2 or not c["named"] or not c["memory"] or c["overflow"] > 1 else []
                )
                problems += ["errors"] if r["errors"] else []
                r["problems"] = problems
                results[f"{width} {mid}"] = r
                failures += [f"{width} {mid}: {p}" for p in problems]
        finder = browser.new_page(viewport=dict(width=390, height=900))
        finder.goto(base + "models.html")
        results["finder"] = {}
        for mid in ids:
            name = mid.split("/")[1]
            found = finder.evaluate(
                """(q)=>{const i=document.querySelector('#q');i.value=q;i.dispatchEvent(new Event('input',
                {bubbles:true}));return document.body.innerText.includes(q)}""",
                name,
            )  # fmt: skip
            results["finder"][mid] = found
            if not found:
                failures.append(f"finder {mid}")
        browser.close()
    server.shutdown()
    return results, failures


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    results, failures = check(args[0], args[1:])
    print(json.dumps(dict(results=results, failures=failures), indent=1))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
