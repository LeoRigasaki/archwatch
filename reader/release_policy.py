"""Only exact, reviewed graph snapshots may move from qualification to production."""

import hashlib
import json
from pathlib import Path

POLICY = Path(__file__).with_name("release.json")


def fingerprint(entry):
    return hashlib.sha256(json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def approved(entry):
    pin = json.loads(POLICY.read_text())["exceptions"].get(entry["id"])
    return bool(pin and pin["revision"] == entry["revision"] and pin["sha256"] == fingerprint(entry))
