"""Offline browser contexts for the Reader browser checks.

`offline(context, problems)` switches the Playwright context to offline emulation and routes every http(s) request
to an abort that is recorded in `problems`, so an attempted network request fails the check instead of silently
loading. file:// pages and inline resources are unaffected. This covers the browser; Python processes are covered
separately by the verification guard (tools/reader_verify.py). Neither is OS-level isolation.
"""

import re

HTTP = re.compile(r"^https?://")


def offline(context, problems):
    context.set_offline(True)

    def block(route):
        problems.append(f"network attempt blocked: {route.request.url[:120]}")
        route.abort()

    context.route(HTTP, block)
    return context
