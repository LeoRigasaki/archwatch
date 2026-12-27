"""Re-extract the qualification records (reader/checks/fixtures/qualification) offline from their pinned inputs.

  .venv/bin/python tools/qualification_reextract.py [--pin]

Runs src/archwatch pipeline.analyze with each checkpoint's pinned repo_info snapshot under a socket guard, so every
file and header is read from the local store, after checking that store byte for byte against the pinned fixtures
(config, card, header inventory). Writes the records to build/research/popular/wave3/reextract/; with --pin, copies
them into the qualification fixtures and rewrites MANIFEST.json with their sha256.
"""

from __future__ import annotations

import hashlib
import json
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools"), str(ROOT / "reader" / "checks")]
OUT = ROOT / "build" / "research" / "popular" / "wave3" / "reextract"


def offline():
    connect = socket.socket.connect

    def refuse(self, address, *args, **kwargs):
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            raise OSError(f"offline re-extraction: refused {address}")
        return connect(self, address, *args, **kwargs)

    socket.socket.connect = refuse


def main(pin=False):
    offline()
    import qualification_inputs as qi
    import reader_candidate as rc

    from archwatch import pipeline

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = qi.manifest()
    for mid, rev in rc.QUALIFICATION.items():
        store = ROOT / "cache" / mid.replace("/", "__")
        info = json.loads((store / "_repo_info.json").read_text())
        if info["sha"] != rev:
            raise SystemExit(f"{mid}: local snapshot is {info['sha']}, pinned {rev}")
        for name in ("config.json", "README.md"):
            if (store / rev / name).read_bytes() != rc.read_file(mid, rev, name):
                raise SystemExit(f"{mid}: local {name} differs from the pinned fixture")
        local = json.loads((store / rev / "_tensors.json").read_text())
        if {k: (v["dtype"], list(v["shape"])) for k, v in local.items()} != {
            k: (v["dtype"], list(v["shape"])) for k, v in rc.headers(mid, rev).items()
        }:
            raise SystemExit(f"{mid}: local header inventory differs from the pinned fixture")
        record = pipeline.analyze(mid, info=info)
        data = json.dumps(record, indent=1, sort_keys=True).encode()
        (OUT / qi.record_path(mid).name).write_bytes(data)
        print(mid, "review:", [q.get("field") for q in record.get("review_queue") or []])
        if pin:
            qi.record_path(mid).write_bytes(data)
            entry = manifest[qi.record_path(mid).name]
            entry.update(sha256=hashlib.sha256(data).hexdigest(),
                         extracted_by="src/archwatch pipeline.analyze (tools/qualification_reextract.py), offline from pinned inputs")  # fmt: skip
    if pin:
        (qi.FOLDER / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main(pin="--pin" in sys.argv[1:])
