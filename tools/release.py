"""Build only the exact reviewed Reader release. No network or credentials required."""

import hashlib
import json
import shutil
import sys
from types import SimpleNamespace

import wave4

from release_policy import POLICY

ROOT = wave4.ROOT
sys.path.insert(0, str(ROOT))


def verify(site):
    for line in (ROOT / "reader/integrated/checksums.sha256").read_text().splitlines():
        digest, name = line.split()
        if hashlib.sha256((site / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unreviewed release output: {name}")
    data = json.loads((site / "index.html").read_text().split("const D=", 1)[1].splitlines()[0].rstrip(";"))
    if sorted(m["id"] for m in data["models"]) != json.loads(POLICY.read_text())["models"]:
        raise ValueError("Reader membership changed")


if __name__ == "__main__":
    import reference_pages

    out = ROOT / "build/production"
    site = ROOT / "site"
    wave4.generate(SimpleNamespace(out=out, hybrids_only=False), production=True)
    verify(out / "site")
    if site.exists():
        shutil.rmtree(site)
    reference_pages.main()
    for name in ("index.html", "compare.html"):
        shutil.copyfile(out / "site" / name, site / name)
    verify(site)
