"""Only exact, reviewed graph snapshots may move from qualification to production."""

import hashlib
import json
from pathlib import Path

POLICY = Path(__file__).with_name("release.json")


def fingerprint(entry):
    return hashlib.sha256(json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def release():
    return json.loads(POLICY.read_text())


def excluded():
    """Exact model IDs removed from the catalog by review decision, with the reason for each."""
    return release().get("excluded", {})


def refuse_excluded(ids, where):
    """Fail closed: an excluded ID may not enter any catalog, candidate or release, whatever its revision."""
    if found := sorted(set(ids) & set(excluded())):
        raise ValueError(f"{where}: excluded by catalog policy (reader/release.json): {', '.join(found)}")


def check_membership(ids):
    """The production release holds exactly the reviewed list: nothing missing, added, repeated or excluded."""
    ids = list(ids)
    refuse_excluded(ids, "Release")
    if len(ids) != len(set(ids)) or sorted(ids) != release()["models"]:
        raise ValueError("Reader membership changed")


def approved(entry):
    pin = json.loads(POLICY.read_text())["exceptions"].get(entry["id"])
    return bool(pin and pin["revision"] == entry["revision"] and pin["sha256"] == fingerprint(entry))
