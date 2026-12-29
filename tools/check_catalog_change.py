"""Check a catalog membership change in Chrome: lists, rankings and links, against a saved baseline site.

Only the named removals may differ. Run after check_diagram_parity.py, which compares every retained model's
diagrams and Compare states.

    python tools/check_catalog_change.py BASELINE_SITE CANDIDATE_SITE --removed ID [ID ...]
"""

import argparse
import json
from pathlib import Path
from urllib.parse import quote

from playwright.sync_api import sync_playwright

READER_LISTS = """()=>{
 const out={};
 indexDialog();listMatches('');
 out.search=[...document.querySelectorAll('#dialog .item, #dialog button')].map(e=>e.textContent.trim()).filter(Boolean);
 out.placeholder=document.querySelector('#search')?.placeholder;
 document.getElementById('dialog').close();
 out.rank=[];for(const mode of [0,1]){rankPage(mode);if(document.getElementById('board')){shown=1e6;board()}
  out.rank.push(...[...document.querySelectorAll('#main tr')].map(e=>mode+':'+e.textContent.trim()))}
 return out}"""
COMPARE_LISTS = """()=>{
 const out={};choose('a');filterModels('','a');
 out.picker=[...document.querySelectorAll('#matches .item')].map(e=>e.textContent.trim());
 document.getElementById('dlg').close();
 A=null;B=null;solo=null;render();out.empty=document.getElementById('app').innerText;
 return out}"""


def load(browser, url, width):
    page = browser.new_page(viewport={"width": width, "height": 900})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    page.evaluate("document.fonts.ready")
    return page, errors


def without(rows, titles):
    return [r for r in rows if not any(t in r for t in titles)]


def reader_url(folder):
    page = folder / "reader.html"
    return (page if page.exists() else folder / "index.html").as_uri()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sites", type=Path, nargs=2)
    parser.add_argument("--removed", nargs="+", required=True)
    args = parser.parse_args()
    base, cand = (s.resolve() for s in args.sites)
    report = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        for width in (1440, 390):
            pb, eb = load(browser, reader_url(base), width)
            pc, ec = load(browser, reader_url(cand), width)
            ids_b, ids_c = (p.evaluate("M.map(m=>m.id)") for p in (pb, pc))
            assert set(ids_b) - set(ids_c) == set(args.removed) and set(ids_c) <= set(ids_b)
            titles = [pb.evaluate("i=>M.find(m=>m.id===i).title", r) for r in args.removed]
            lb, lc = pb.evaluate(READER_LISTS), pc.evaluate(READER_LISTS)
            assert lc["search"] == without(lb["search"], titles), "search list differs beyond the removals"
            assert lc["rank"] == without(lb["rank"], titles), "rankings differ beyond the removals"
            assert lb["placeholder"].replace(str(len(ids_b)), str(len(ids_c))) == lc["placeholder"]
            # Cold deep links: every retained model opens identically; a removed one is named, not impersonated.
            for mid in ids_c:
                for view in ("", "&view=architecture"):
                    url = "#model=" + quote(mid, safe="") + view
                    pages = []
                    for p, site in ((pb, base), (pc, cand)):
                        p.goto("about:blank")
                        p.goto(reader_url(site) + url)
                        pages.append(p.evaluate("[document.title, main.innerHTML]"))
                    assert pages[0] == pages[1], ("reader link", width, mid, view)
            for mid in args.removed:
                pc.goto("about:blank")
                pc.goto(reader_url(cand) + "#model=" + quote(mid, safe=""))
                notice = pc.locator(".missing").inner_text()
                assert mid in notice and "not in the ArchWatch catalog" in notice
                assert pc.evaluate("M.every(m=>m.id!==%s)" % json.dumps(mid))
                heading = pc.locator("#main h1").first.inner_text()
                assert mid.split("/")[1] not in heading, ("removed model impersonated", heading)
            cb, ebc = load(browser, (base / "compare.html").as_uri(), width)
            cc, ecc = load(browser, (cand / "compare.html").as_uri(), width)
            xb, xc = cb.evaluate(COMPARE_LISTS), cc.evaluate(COMPARE_LISTS)
            assert xc["picker"] == without(xb["picker"], titles), "Compare picker differs beyond the removals"
            assert xb["empty"].replace(str(len(ids_b)), str(len(ids_c))) == xc["empty"]
            pairs = list(zip(ids_c, ids_c[1:] + ids_c[:1]))
            for a, b in pairs:
                for extra in ("", "&tab=architecture", "&tab=memory&diff=1"):
                    url = "compare.html#a=" + quote(a, safe="") + "&b=" + quote(b, safe="") + extra
                    got = []
                    for p, site in ((cb, base), (cc, cand)):
                        p.goto("about:blank")
                        p.goto(site.as_uri() + "/" + url)
                        got.append(p.evaluate("document.getElementById('app').innerHTML"))
                    assert got[0] == got[1], ("compare link", width, a, b, extra)
            for mid in args.removed:
                cc.goto("about:blank")
                cc.goto(cand.as_uri() + "/compare.html#a=" + quote(mid, safe="") + "&b=" + quote(ids_c[0], safe=""))
                text = cc.locator("#app").inner_text()
                assert mid in text and "not in the ArchWatch catalog" in text
                assert cc.evaluate("A&&A.id") == ids_c[0] and cc.evaluate("B") is None
            errors = eb + ec + ebc + ecc
            assert not errors, errors
            report[width] = dict(
                retained=len(ids_c),
                removed=len(args.removed),
                search_rows=len(lc["search"]),
                rank_rows=len(lc["rank"]),
                picker_rows=len(xc["picker"]),
                reader_links=len(ids_c) * 2,
                compare_links=len(pairs) * 3,
            )
            print(width, report[width], flush=True)
        browser.close()


if __name__ == "__main__":
    main()
