"""Serve the static release on loopback with the project's clean URL rewrites."""

import json
import re
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
RULES = json.loads((ROOT / "vercel.json").read_text())["rewrites"]


def rewrite(path):
    for rule in RULES:
        pattern = re.sub(r":(\w+)", r"(?P<\1>[^/]+)", rule["source"])
        match = re.fullmatch(pattern, path)
        if match:
            return re.sub(r":(\w+)", lambda m: match[m[1]], rule["destination"])
    return path


class Preview(SimpleHTTPRequestHandler):
    def translate_path(self, path):
        url = urlsplit(path).path
        if not (ROOT / "site" / url.lstrip("/")).is_file():
            path = rewrite(url)
        return super().translate_path(path)


if __name__ == "__main__":
    from functools import partial

    ThreadingHTTPServer(
        ("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8765), partial(Preview, directory=str(ROOT / "site"))
    ).serve_forever()
