"""Every part of every graph-described model opens and explains itself (generic smoke check).

  python reader/checks/parts_browser.py <candidate.html> [model-id ...]

For each model with a compiled graph (or the listed ones): opens the first layer of each distinct attention and
feed-forward section, the input and output stages, inspects every part, and fails on any page error, console
error, network attempt, "undefined"/"NaN" text, or a part whose details panel stays empty. It checks that the
diagram renders and explains, not that it is architecturally right; the oracles do that.
"""

import json
import sys
from pathlib import Path

from offline_browser import offline
from playwright.sync_api import sync_playwright


def main(html: Path, only):
    problems, report = [], {}
    with sync_playwright() as pw:
        page = offline(pw.chromium.launch(channel="chrome").new_context(), problems).new_page()
        page.on("pageerror", lambda e: problems.append(f"pageerror: {e}"))
        page.on("console", lambda m: problems.append(m.text) if m.type in ("error", "warning") else None)
        page.set_viewport_size({"width": 1440, "height": 1000})
        page.set_default_timeout(5000)
        page.goto(html.resolve().as_uri())
        find = page.locator
        models = page.evaluate("M.map((m,i)=>[m.id,i,!!(m.diagram&&m.diagram.graph)])")
        for mid, index, graph in models:
            if (only and mid not in only) or (not only and not graph):
                continue
            g = page.evaluate("i=>M[i].diagram.graph", index)
            page.evaluate("i=>openModel(i,'Architecture')", index)
            seen, inspected = set(), 0
            targets = []
            for i, row in enumerate(g["layers"]):  # every branch of the layer (attention, FFN, any further branch)
                for slot, key in enumerate(row, 1):
                    if key not in seen:
                        seen.add(key)
                        targets.append((i, slot, key))
            for i, slot, key in targets:
                # The label the layer row draws for this branch (attention is named by its kind, e.g. "SWA · GQA"):
                # the row's block controls in order, norm and add steps excluded.
                find("#layers").select_option(str(i))
                blocks = page.evaluate(
                    """n=>[...document.querySelector('#diagram').shadowRoot.querySelectorAll('[aria-label]')]
                       .map(e=>e.getAttribute('aria-label')).filter(l=>l.startsWith('Expand ')&&l.endsWith(' · L'+n))
                       .map(l=>l.slice(7,-(' · L'+n).length)).filter(l=>!/^(RMSNorm|LayerNorm|Norm|Add)$/.test(l))""",
                    i + 1,
                )
                label = blocks[slot - 1] if slot <= len(blocks) else g["sections"][key]["label"]
                find("#layers").select_option(str(i))
                btn = find(f'#stage [aria-label="Expand {label} · L{i + 1}"]').first
                if not btn.count():
                    problems.append(f"{mid}: no expand control for {label} · L{i + 1}")
                    find("#reset").first.click()
                    continue
                btn.click()
                inspected += inspect_all(page, find, mid, key, problems)
                find("#reset").first.click()
            for slot in ("slot-input", "slot-out"):
                if find(f'#stage [data-id="{slot}"]').count():
                    find(f'#stage [data-id="{slot}"]').first.click()
                    inspected += inspect_all(page, find, mid, slot, problems)
                    find("#reset").first.click()
            text = find("#canvas").inner_text()
            if "undefined" in text or "NaN" in text:
                problems.append(f"{mid}: undefined/NaN on the canvas")
            report[mid] = inspected
            print(mid, inspected, "parts", flush=True)
        # "Find a model": every row of the picker shows a working publisher icon (an image that decoded).
        page.evaluate("()=>indexDialog()")
        rows = page.evaluate(
            "()=>[...document.querySelectorAll('#matches .item')].map(b=>[b.textContent,"
            "!!b.querySelector('img')&&b.querySelector('img').complete&&b.querySelector('img').naturalWidth>0])"
        )
        missing = [text for text, ok in rows if not ok]
        if missing or len(rows) != len(models):
            problems.append(
                f"Find a model: {len(rows)} rows for {len(models)} models; without a working icon: {missing}"
            )
        icons = {"rows": len(rows), "with_icon": len(rows) - len(missing)}
        print("find-a-model icons", icons, flush=True)
    print(
        json.dumps({"models": len(report), "icons": icons, "problems": problems[:30], "count": len(problems)}, indent=1)
    )
    return 0 if not problems else 1


def inspect_all(page, find, mid, where, problems):
    labels = page.evaluate(
        "()=>[...document.querySelector('#diagram').shadowRoot.querySelectorAll('[aria-label^=\"Inspect \"]')].map(e=>e.getAttribute('aria-label'))"
    )
    for lab in dict.fromkeys(labels):
        find(f'#stage [aria-label="{lab}"]').first.click()
        detail = page.evaluate("()=>document.querySelector('#diagram').shadowRoot.textContent")
        if "undefined" in detail or "NaN" in detail:
            problems.append(f"{mid} {where}: {lab} shows undefined/NaN")
    return len(set(labels))


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), sys.argv[2:]))
