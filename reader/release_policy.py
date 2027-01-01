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
    # Hub repository IDs are case-insensitive, so "org/Name" and "org/name" are the same excluded checkpoint.
    blocked = {mid.casefold() for mid in excluded()}
    if found := sorted({mid for mid in ids if mid.casefold() in blocked}):
        raise ValueError(f"{where}: excluded by catalog policy (reader/release.json): {', '.join(found)}")


def check_membership(ids):
    """The production release holds exactly the reviewed list: nothing missing, added, repeated or excluded."""
    ids = list(ids)
    refuse_excluded(ids, "Release")
    if len(ids) != len(set(ids)) or sorted(ids) != release()["models"]:
        raise ValueError("Reader membership changed")


def approved_records():
    """Individually reviewed inputs beyond the frozen 6B replay cohort."""
    return [json.loads(p.read_bytes()) for p in sorted((POLICY.parent / "approved").glob("*.json"))]


def snapshots():
    import yaml

    result = {}
    for name, digest in release()["snapshots"].items():
        path = POLICY.parent / "snapshots" / name
        doc = yaml.load(path.read_bytes(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
        (entry,) = doc["models"]
        if fingerprint(doc) != digest or not approved(entry):
            raise ValueError(f"Unreviewed graph snapshot {name}")
        result[path] = entry
    return result


def check_replay_membership(ids):
    check_membership([*ids, *(r["id"] for r in snapshots().values()), *(r["id"] for r in approved_records())])


def approved(entry):
    pin = json.loads(POLICY.read_text())["exceptions"].get(entry["id"])
    return bool(pin and pin["revision"] == entry["revision"] and pin["sha256"] == fingerprint(entry))
