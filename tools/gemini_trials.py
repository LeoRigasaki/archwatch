"""Opt-in, free-tier research experiment. Never invoked by builds or discovery."""

import argparse
import hashlib
import json
import os
import time
from http.client import HTTPException, HTTPSConnection
from pathlib import Path

from gemini_packet import ROOT, packet, qwen_packet

MODELS = ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen")


# Owner dashboard limits. A full pinned packet measured ~30K input tokens.
# Serialize calls per model with a conservative 125K token allowance per attempt.
LIMITS = {MODELS[0]: (15, 500), MODELS[1]: (5, 20), MODELS[2]: (5, 20)}


def reserve(root, model, digest, dashboard, now):
    """Persist before sending, even if the process subsequently crashes."""
    import sqlite3
    from contextlib import closing

    rpm, daily = LIMITS[model]
    if type(dashboard) is not int or dashboard < 0:
        raise ValueError("supply current dashboard RPD usage")
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / "quota.sqlite")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS attempts(model TEXT, digest TEXT, ts REAL, used INTEGER)")
        rows = db.execute(
            "SELECT digest,ts,used FROM attempts WHERE model=? AND ts>=?", (model, now - 90000)
        ).fetchall()
        from datetime import datetime
        from zoneinfo import ZoneInfo

        midnight = (
            datetime.fromtimestamp(now, ZoneInfo("America/Los_Angeles"))
            .replace(hour=0, minute=0, second=0, microsecond=0)
            .timestamp()
        )
        used = max([dashboard] + [r[2] for r in rows if r[1] >= midnight])
        if used >= daily - (5 if daily == 20 else 0):
            raise ValueError("daily reserve reached")
        if sum(d == digest for d, t, _ in rows if t > now - 86400) >= 2:
            raise ValueError("experiment limit reached")
        minute = sum(t > now - 60 for _, t, _ in rows)
        if minute >= rpm or (minute + 1) * 125000 > 250000:
            raise ValueError("minute budget reached")
        db.execute("INSERT INTO attempts VALUES(?,?,?,?)", (model, digest, now, used + 1))


def cached(root, model, digest):
    for path in sorted(root.glob("*/*.meta"), reverse=True):
        meta = json.loads(path.read_text())
        provider = meta.get("model") or (MODELS[0] if path.parent.name.startswith("lite-") else None)
        if (
            provider == model
            and meta.get("request_sha256") == digest
            and meta.get("finish") == "STOP"
            and path.with_suffix(".json").is_file()
        ):
            return path.with_suffix(".json")
    return None


def _send(body, key, model=MODELS[0], timeout=300):
    if model not in MODELS:
        raise ValueError("unknown model")
    start = time.monotonic()
    meta = {"request_sha256": hashlib.sha256(body).hexdigest(), "model": model}
    connection = HTTPSConnection("generativelanguage.googleapis.com", timeout=timeout)
    try:
        connection.request(
            "POST",
            f"/v1beta/models/{model}:generateContent",
            body=body,
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        )
        response = connection.getresponse()
        meta["status"] = response.status
        if response.status != 200:
            meta["error"] = "quota" if response.status == 429 else "http"
            return meta, None
        data = json.loads(response.read())
        candidate = data["candidates"][0]
        meta["finish"] = candidate["finishReason"]
        if meta["finish"] == "STOP":
            text = "".join(part.get("text", "") for part in candidate["content"]["parts"] if not part.get("thought"))
            if text.strip():
                return meta, text
        meta["error"] = "incomplete"
    except TimeoutError:
        meta["error"] = "timeout"
    except (HTTPException, OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        meta["error"] = "unavailable"
    finally:
        connection.close()
        meta["seconds"] = round(time.monotonic() - start, 1)
    return meta, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", type=Path, help="Pinned paper or --qwen source directory")
    parser.add_argument("--qwen", action="store_true")
    parser.add_argument("--send", action="store_true")
    parser.add_argument("--confirm-free-tier", action="store_true")
    parser.add_argument("--used-today", type=int)
    parser.add_argument("--fresh", action="store_true", help="explicit independent replication")
    parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    parser.add_argument("--medium", action="store_true", help="Use medium thinking and a 40K response budget")
    parser.add_argument("--runs", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    payload = qwen_packet(args.paper) if args.qwen else packet(args.paper)
    if args.medium:
        payload["generationConfig"].update(thinkingConfig={"thinkingLevel": "MEDIUM"}, maxOutputTokens=40000)
    schema = payload["generationConfig"]["responseJsonSchema"]["properties"]
    schema["version"] = {"type": "string", "enum": ["research-v1"]}
    schema["checkpoint"] = {
        "type": "string",
        "enum": [payload["contents"][0]["parts"][-1]["text"].split("Research checkpoint ")[1].split()[0]],
    }
    body = json.dumps(payload).encode()
    root = ROOT / "build/lab66"
    digest = hashlib.sha256(body).hexdigest()
    hit = cached(root, args.model, digest)
    if hit and not args.fresh:
        print(hit)
        raise SystemExit
    if not args.send or not args.confirm_free_tier or args.used_today is None:
        parser.error("offline cache miss or fresh trial: sending requires --send --confirm-free-tier --used-today N")
    if args.runs == 2 and not args.fresh:
        parser.error("replications require --fresh")
    if not os.environ.get("GEMINI_API_KEY"):
        parser.error("missing GEMINI_API_KEY")
    key = os.environ["GEMINI_API_KEY"]
    folder = root / f"{args.model}-{time.time_ns()}"
    folder.mkdir(parents=True)
    (folder / "settings.txt").write_text("medium-40000" if args.medium or args.qwen else "high-24000")
    for i in range(args.runs):
        if i:
            time.sleep(61)
        reserve(root, args.model, digest, args.used_today, time.time())
        meta, text = _send(body, key, args.model)
        print(folder.name, i, meta, flush=True)
        (folder / f"{i}.meta").write_text(json.dumps(meta))
        if text is None:
            break
        (folder / f"{i}.json").write_text(text)


if __name__ == "__main__":
    main()
