"""Browser regression checks for both local, generated previews."""

from playwright.sync_api import sync_playwright


def check(page, base, mid, sections):
    page.set_default_timeout(4000)
    errors = []
    page.on("pageerror", lambda e: errors.append(e.stack))
    for w in (1440, 390, 320):
        page.set_viewport_size(dict(width=w, height=920))
        total = 0
        for i, label in sections:
            page.goto(base + "/models/" + mid.lower())
            if i:
                page.locator("#layers").select_option(index=i)
                label += f" · L{i}"
            page.locator(f'[aria-label="Expand {label}"]').first.dispatch_event("click")
            page.wait_for_timeout(120)
            labels = page.locator('[aria-label^="Inspect "]').evaluate_all("ns=>ns.map(n=>n.ariaLabel)")
            assert labels, (mid, label, errors)
            if i == 0 and "MTP" in label:
                assert "Inspect Draft logits" in labels, labels
            for key in set(labels):
                page.locator(f'[aria-label="{key}"]').first.dispatch_event("click")
                assert not errors, (mid, key, errors[:1])
                total += 1
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), label
        page.goto(base + "/models")
        page.fill("#q", mid.split("/")[1])
        page.locator('a[href*="' + mid.lower().split("/")[1] + '"]').first.wait_for(state="attached")
        page.goto(base + "/compare#a=" + mid + "&b=deepseek-ai/DeepSeek-V3")
        for tab in ("Architecture", "Memory"):
            page.get_by_text(tab, exact=True).first.click()
            assert mid.split("/")[1] in page.locator("body").inner_text()
        assert not errors, errors
        print(mid, w, total, flush=True)


if __name__ == "__main__":
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome")
        check(
            b.new_page(),
            "http://127.0.0.1:8791",
            "Qwen/Qwen4-35B-A3B",
            [
                (0, "Output + MTP"),
                (0, "Input"),
                (4, "GR Write"),
                (4, "Qwen Sparse Attention"),
                (2, "PLE Layer + Gated DeltaNet"),
                (1, "Gated DeltaNet"),
                (4, "Routed experts"),
            ],
        )
        check(
            b.new_page(),
            "http://127.0.0.1:8792",
            "deepseek-ai/DeepSeek-V3.2",
            [(0, "Output + MTP"), (4, "DSA"), (4, "Routed experts"), (1, "Dense feed-forward")],
        )
