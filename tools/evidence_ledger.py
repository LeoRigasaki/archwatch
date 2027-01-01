"""Evidence ledgers: the pinned files collected for one owner-selected checkpoint (Phase 6E.0).

A ledger is trusted input to ``tools/packet_builder.py``. It records, for each file, where it came from (a URL pinned
to a full commit), which repository and revision that is, its upstream path, its SHA-256 and where the verified bytes
are stored locally. Files we derive ourselves (for example a tensor inventory read from safetensors headers) name
the pinned URLs they were derived from. Model output (research drafts) never appears in a ledger.

    {"version": 1, "checkpoint": "org/name@<40 hex>",
     "files": [{"url": ..., "origin": "huggingface"|"github", "repository": "org/repo", "revision": "<40 hex>",
                "path": "upstream/path.py", "sha256": ..., "local": "build/...", "derived_from": [urls]?}]}

Usage:
    python tools/evidence_ledger.py record --checkpoint ORG/NAME@REV --out LEDGER.json LOCAL=URL [LOCAL=URL ...]
    python tools/evidence_ledger.py from-collector tests/fixtures/candidates/<id@rev> --out LEDGER.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
AUTHORIZED = ("build", "cache", "tests/fixtures")  # local evidence may only live under these repository folders
SHA = re.compile(r"[0-9a-f]{40}")
CHECKPOINT = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+@[0-9a-f]{40}")


class LedgerError(ValueError):
    pass


def parse_url(url):
    """(origin, repository, revision, path) for a URL pinned to a full commit, else LedgerError."""
    u = urlparse(url)
    parts = [unquote(p) for p in u.path.split("/") if p]
    if u.scheme != "https":
        raise LedgerError(f"not an https URL: {url}")
    if u.netloc == "huggingface.co" and len(parts) >= 5 and parts[2] in ("blob", "resolve", "raw"):
        origin, repo, rev, path = "huggingface", "/".join(parts[:2]), parts[3], parts[4:]
    elif u.netloc == "github.com" and len(parts) >= 5 and parts[2] in ("blob", "raw"):
        origin, repo, rev, path = "github", "/".join(parts[:2]), parts[3], parts[4:]
    elif u.netloc == "raw.githubusercontent.com" and len(parts) >= 4:
        origin, repo, rev, path = "github", "/".join(parts[:2]), parts[2], parts[3:]
    else:
        raise LedgerError(f"unrecognised evidence URL: {url}")
    if not SHA.fullmatch(rev):
        raise LedgerError(f"unpinned revision {rev!r} in {url}")
    if any(p in ("..", ".") for p in path):
        raise LedgerError(f"path traversal in {url}")
    return origin, repo, rev, "/".join(path)


def authorized(local, root=ROOT):
    """Resolve a ledger ``local`` path, refusing absolute paths, traversal and anything outside AUTHORIZED."""
    if not isinstance(local, str) or not local or Path(local).is_absolute() or "\\" in local:
        raise LedgerError(f"local path must be relative to the repository: {local!r}")
    if any(part == ".." for part in Path(local).parts):
        raise LedgerError(f"path traversal in {local!r}")
    path = (root / local).resolve()
    if not any(path.is_relative_to((root / a).resolve()) for a in AUTHORIZED):
        raise LedgerError(f"{local} is outside the authorized evidence roots {AUTHORIZED}")
    return path


def entry(local, url=None, *, derived_from=None, root=ROOT):
    """A pinned upstream file (``url``), or a file we derived from pinned upstream files (``derived_from``).

    A derived file has no upstream URL of its own: origin ``derived``, the repository and revision of its sources,
    and ``path`` naming the derivation. It is never presented as a publisher file."""
    path = authorized(local, root)
    data = path.read_bytes()
    if derived_from:
        sources = [parse_url(u) for u in derived_from]
        if len({(o, r, v) for o, r, v, _ in sources}) != 1:
            raise LedgerError(f"{local}: derived from more than one repository revision")
        _, repo, rev, _ = sources[0]
        row = dict(url=None, origin="derived", repository=repo, revision=rev, path=f"derived/{Path(local).name}",
                   derived_from=sorted(derived_from))  # fmt: skip
    else:
        origin, repo, rev, upstream = parse_url(url)
        row = dict(url=url, origin=origin, repository=repo, revision=rev, path=upstream)
    return row | dict(sha256=hashlib.sha256(data).hexdigest(), local=local)


def write(ledger, out):
    ledger["files"] = sorted(ledger["files"], key=lambda f: (f["repository"], f["path"], f["url"] or ""))
    Path(out).write_text(json.dumps(ledger, indent=1, sort_keys=True) + "\n")


def from_collector(folder, root=ROOT):
    """Convert a collector fixture (evidence.json, MANIFEST.json) into a ledger. Blobs are looked up in the fixture
    folder and in cache/test-fixtures/<id@rev>/evidence/<sha256>; a pinned file with no local copy is listed with
    ``local: null`` so the builder can report it as missing rather than silently dropping it."""
    folder = Path(folder)
    evidence = json.loads((folder / "evidence.json").read_text())
    manifest = json.loads((folder / "MANIFEST.json").read_text())
    checkpoint = evidence["checkpoint"]
    mid, rev = checkpoint.split("@")
    rel = folder.resolve().relative_to(root.resolve())
    blobs = Path("cache/test-fixtures") / folder.name / "evidence"
    files = []
    for s in evidence["sources"]:
        if s.get("status") != "pinned":
            continue
        url = s["url"]
        if s.get("stored"):
            local = str(rel / s["stored"])
        elif (root / blobs / s["sha256"]).exists():
            local = str(blobs / s["sha256"])
        else:
            local = None
        if local is None:
            origin, repo, r, upstream = parse_url(url)
            files.append(dict(url=url, origin=origin, repository=repo, revision=r, path=upstream,
                              sha256=s["sha256"], local=None))  # fmt: skip
        else:
            row = entry(local, url, root=root)
            if row["sha256"] != s["sha256"]:
                raise LedgerError(f"{local} does not match the collector digest")
            files.append(row)
    base = f"https://huggingface.co/{mid}/blob/{rev}"
    for name, upstream in (("config.json", "config.json"), ("README.md", "README.md")):
        if name in manifest["files"] and not any(f["repository"] == mid and f["path"] == upstream for f in files):
            files.append(entry(str(rel / name), f"{base}/{upstream}", root=root))
    if "tensors.json.gz" in manifest["files"]:
        index = f"{base}/model.safetensors.index.json"
        files.append(entry(str(rel / "tensors.json.gz"), derived_from=[index], root=root))
    return dict(version=1, checkpoint=checkpoint, files=files)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--checkpoint", required=True)
    rec.add_argument("--out", required=True, type=Path)
    rec.add_argument("--derived", action="append", default=[],
                     help="LOCAL<SOURCE_URL[,SOURCE_URL] for a file derived from pinned sources")  # fmt: skip
    rec.add_argument("--extend", type=Path, help="start from an existing ledger for the same checkpoint")
    rec.add_argument("files", nargs="*", help="LOCAL=URL")
    col = sub.add_parser("from-collector")
    col.add_argument("folder", type=Path)
    col.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "from-collector":
        write(from_collector(args.folder), args.out)
        return
    if not CHECKPOINT.fullmatch(args.checkpoint):
        parser.error("checkpoint must be org/name@<40 hex>")
    ledger = (
        json.loads(args.extend.read_text()) if args.extend else dict(version=1, checkpoint=args.checkpoint, files=[])
    )
    if ledger["checkpoint"] != args.checkpoint:
        parser.error("extended ledger is for another checkpoint")
    for item in args.files:
        local, url = item.split("=", 1)
        ledger["files"].append(entry(local, url))
    for item in args.derived:
        local, sources = item.split("<", 1)
        ledger["files"].append(entry(local, derived_from=sources.split(",")))
    write(ledger, args.out)


if __name__ == "__main__":
    main()
