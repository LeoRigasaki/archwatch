"""Content safety for untrusted research text (Phase 6E.0).

Research replies are data. The Reader renders descriptions as text, so this is a second, independent boundary:
markup that could become active if a future renderer inserted it as HTML is refused, while ordinary technical
prose stays usable, including comparisons (``a < b``, ``x<=y``), shapes (``[B, <S>, 128]``) and names of special
tokens (``<pad>``, ``<think>``). Each string is parsed as markup rather than matched by one broad expression, and a
refusal names the field and the reason.
"""

from __future__ import annotations

import html
import re
from html.parser import HTMLParser

# Elements that execute code, load external resources or change the document when inserted as HTML.
ACTIVE = {
    "script", "style", "iframe", "frame", "frameset", "object", "embed", "applet", "svg", "math", "link", "meta",
    "base", "form", "input", "button", "textarea", "select", "img", "image", "video", "audio", "source", "track",
    "picture", "portal", "template", "noscript", "marquee", "xml",
}  # fmt: skip
URL_ATTRS = {"href", "src", "action", "formaction", "xlink:href", "data", "poster", "background", "srcset"}
UNSAFE_SCHEME = re.compile(r"^\s*(?:javascript|vbscript|livescript|data\s*:\s*text/html|data\s*:\s*image/svg)", re.I)
BARE_SCHEME = re.compile(r"(?<![a-z0-9])(?:javascript|vbscript|livescript)\s*:", re.I)


class ContentError(ValueError):
    def __init__(self, path, reason):
        super().__init__(f"unsafe content at {path}: {reason}")
        self.path, self.reason = path, reason


class _Scanner(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.problem = None

    def _tag(self, tag, attrs):
        if self.problem:
            return
        name = tag.lower()
        if name in ACTIVE:
            self.problem = f"active element <{name}>"
            return
        for key, value in attrs:
            key = (key or "").lower()
            if key.startswith("on"):
                self.problem = f"event handler attribute '{key}'"
            elif key == "style":
                self.problem = "inline style attribute"
            elif key in URL_ATTRS and value and UNSAFE_SCHEME.match(html.unescape(value)):
                self.problem = f"unsafe URL scheme in '{key}'"
            if self.problem:
                return

    def handle_starttag(self, tag, attrs):
        self._tag(tag, attrs)

    def handle_startendtag(self, tag, attrs):
        self._tag(tag, attrs)


def check_text(text, path="$"):
    """Raise ContentError when one string carries active markup or an executable URL scheme."""
    if not isinstance(text, str):
        return
    if "\x00" in text:
        raise ContentError(path, "NUL character")
    decoded = html.unescape(text)
    if BARE_SCHEME.search(decoded):
        raise ContentError(path, "executable URL scheme")
    if "<" not in decoded:
        return
    for candidate in {text, decoded}:
        scanner = _Scanner()
        try:
            scanner.feed(candidate)
            scanner.close()
        except (AssertionError, ValueError):
            raise ContentError(path, "unparseable markup") from None
        if scanner.problem:
            raise ContentError(path, scanner.problem)


def check(data, path="$"):
    """Walk a decoded JSON value and check every string (keys included)."""
    if isinstance(data, str):
        check_text(data, path)
    elif isinstance(data, dict):
        for key, value in data.items():
            check_text(key, f"{path}.<key>")
            check(value, f"{path}.{key}")
    elif isinstance(data, list):
        for i, value in enumerate(data):
            check(value, f"{path}[{i}]")
