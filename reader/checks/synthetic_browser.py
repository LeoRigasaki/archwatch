"""Reusability check: the SYNTHETIC fixture renders through the same mechanisms and renderer as GLM-4.7-Flash.

  python reader/checks/synthetic_browser.py <reusability-demo.html> <screenshot-dir>

The demo Reader contains the approved models, GLM-4.7-Flash and synthetic/mla-moe-test (not a real model). The
wires must equal the same reference flows as GLM (candidate_browser.py), and the labels must show the synthetic
dimensions, which differ from GLM's everywhere.
"""

import sys
from pathlib import Path

from candidate_browser import DENSE_FLOW, MLA_FLOW, MOE_FLOW, NORMAL, OPTIONAL, edges
from playwright.sync_api import sync_playwright

SYN = "synthetic/mla-moe-test"


def main(html: Path, shots: Path):
    shots.mkdir(parents=True, exist_ok=True)
    problems = []
    with sync_playwright() as pw:
        page = pw.chromium.launch(channel="chrome").new_page()
        page.on("pageerror", lambda e: problems.append(str(e)))
        page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
        page.set_default_timeout(4000)
        page.goto(html.resolve().as_uri())
        find = page.locator
        index = page.evaluate("id=>M.findIndex(m=>m.id===id)", SYN)
        assert index >= 0
        shadow = lambda: page.evaluate("()=>document.querySelector('#diagram').shadowRoot.textContent")  # noqa: E731
        for width in (1440, 390):
            page.set_viewport_size({"width": width, "height": 1100})
            page.evaluate("i=>openModel(i,'Architecture')", index)
            assert find('#stage [aria-label="Expand 2× L1–2 · Dense FFN"]').count() == 1
            assert find('#stage [aria-label="Expand 10× L3–12 · MoE"]').count() == 1
            page.screenshot(path=shots / f"synthetic-overview-{width}.png")
            for layer, name, flow, op, want in (
                (
                    "2",
                    "MLA · L3",
                    MLA_FLOW,
                    "op2-1",
                    {"Query latent": "1,024 → 384", "Expand K, V": "256 → 16 × (96 + 128)"},
                ),
                (
                    "2",
                    "MoE · L3",
                    {e.replace("Top-4", "Top-2") for e in MOE_FLOW},
                    "op2-4",
                    {"Router": "32 logits", "Top-2": "2 of 32 · 1 group", "Experts": "SwiGLU 512"},
                ),
                ("0", "SwiGLU FFN · L1", DENSE_FLOW, "op0-4", {"Gate proj": "1,024 → 4,096"}),
            ):
                find("#layers").select_option(layer)
                find(f'#stage [aria-label="Expand {name}"]').first.click()
                page.evaluate("k=>document.querySelector('#diagram').api.fitRegion(k)", op)
                drawn = {e for e, _ in edges(page)}
                assert drawn == flow, (name, sorted(drawn ^ flow))
                for label, text in want.items():
                    find(f'#stage [aria-label="Inspect {label}"]').first.click()
                    assert text in shadow(), (label, text)
                page.wait_for_timeout(250)
                page.screenshot(
                    path=shots / f"synthetic-{name.split(' ')[0].lower().replace('swiglu', 'dense')}-{width}.png"
                )
                find("#reset").first.click()
            find('#stage [aria-label="Expand Next + MTP"]').first.click()
            drawn = dict(edges(page))
            assert set(drawn) == NORMAL | OPTIONAL and all(drawn[e] for e in OPTIONAL)
            find('#stage [aria-label="Inspect Project"]').first.click()
            assert "2,048 → 1,024" in shadow()
            find("#reset").first.click()
    assert not problems, problems[:5]
    print({"synthetic": "passed", "screenshots": str(shots)})


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
