"""Build only the exact reviewed Reader release. No network or credentials required."""

import hashlib
import json
import shutil
import sys
from types import SimpleNamespace

import wave4

from release_policy import check_membership

ROOT = wave4.ROOT
sys.path.insert(0, str(ROOT))


def verify(site):
    for line in (ROOT / "reader/integrated/checksums.sha256").read_text().splitlines():
        digest, name = line.split()
        if hashlib.sha256((site / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unreviewed release output: {name}")
    data = json.loads((site / "index.html").read_text().split("const D=", 1)[1].splitlines()[0].rstrip(";"))
    check_membership(m["id"] for m in data["models"])
    compare = json.JSONDecoder().raw_decode((site / "compare.html").read_text().split("const D=", 1)[1])[0]
    check_membership(m["id"] for m in compare["models"])

    return data["models"]


if __name__ == "__main__":
    import reference_pages

    from archwatch.registry import registry

    out = ROOT / "build/production"
    site = ROOT / "site"
    extra = wave4.generate(SimpleNamespace(out=out, hybrids_only=False), production=True)
    models = verify(out / "site")
    index = registry(ROOT / "reader/catalog/archwatch.yaml", extra, models)
    (out / "architecture-index.json").write_text(json.dumps(index, sort_keys=True, indent=2) + "\n")
    if site.exists():
        shutil.rmtree(site)
    reference_pages.main()
    for name in ("index.html", "compare.html"):
        shutil.copyfile(out / "site" / name, site / name)
    verify(site)
