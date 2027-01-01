"""Opt-in, free-tier research experiment. Never invoked by builds or discovery."""

import argparse
import hashlib
import json
import os
import sqlite3
import time
from contextlib import closing
from email.utils import parsedate_to_datetime
from http.client import HTTPException, HTTPSConnection
from pathlib import Path

import research_guard as guard
from gemini_packet import ROOT, packet, qwen_packet

MODELS = ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen")


# Owner dashboard limits. A full pinned packet measured ~30K input tokens.
# Serialize calls per model with a conservative 125K token allowance per attempt.
LIMITS = {MODELS[0]: (15, 500), MODELS[1]: (5, 20), MODELS[2]: (5, 20)}


def reserve(root, model, digest, dashboard, now):
    """Persist before sending, even if the process subsequently crashes."""

    rpm, daily = LIMITS[model]
    if type(dashboard) is not int or dashboard < 0:
        raise ValueError("supply current dashboard RPD usage")
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / "quota.sqlite")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS attempts(model TEXT, digest TEXT, ts REAL, used INTEGER)")
        db.execute("CREATE TABLE IF NOT EXISTS cooldown(model TEXT PRIMARY KEY, until REAL)")
        if db.execute("SELECT 1 FROM cooldown WHERE model=? AND until>?", (model, now)).fetchone():
            raise ValueError("provider quota cooldown")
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


def cached(root, model, digest, validate):
    """Treat historical unsealed replies as offline review material only."""
    for path in sorted(root.glob("*/*.meta"), reverse=True):
        try:
            meta = guard.strict(guard.bounded(path))
            if not isinstance(meta, dict) or meta.get("model") != model or meta.get("request_sha256") != digest:
                continue
            if meta.get("finish") != "STOP" or meta.get("status") != 200 or "error" in meta:
                continue
            reply = path.with_suffix(".json")
            raw = guard.bounded(reply)
            if guard.sha(raw) != meta.get("response_sha256"):
                continue
            validate(raw)
            return reply
        except (ValueError, OSError, RecursionError):
            continue
    return None


def attempt(root, body, key, model, validate, *, used, timeout=300):
    """One reserved request. No retries or raw response logging on any failure."""
    if model not in MODELS or not key.strip() or type(timeout) is not int or timeout <= 0:
        raise ValueError("invalid request settings")
    reserve(root, model, guard.sha(body), used, time.time())
    meta, text = _send(body, key, model, timeout=timeout)
    if meta.get("status") == 429 or meta.get("retry_after"):
        until = time.time() + max(60, meta.get("retry_after", 0))
        with closing(sqlite3.connect(root / "quota.sqlite")) as db, db:
            db.execute(
                "INSERT INTO cooldown VALUES(?,?) ON CONFLICT(model) DO UPDATE SET until=max(until,excluded.until)",
                (model, until),
            )
    if text is None:
        return meta, None
    try:
        raw = text.encode()
        validate(raw)
    except (ValueError, RecursionError):
        meta["error"] = "invalid_draft"
        return meta, None
    meta["response_sha256"] = guard.sha(raw)
    meta["scope"] = "research_only"
    return meta, raw


def save(folder, index, meta, raw):
    if raw is not None:
        with (folder / f"{index}.json").open("xb") as stream:
            stream.write(raw)
    with (folder / f"{index}.meta").open("x") as stream:
        json.dump(meta, stream)


def retry_delay(value):
    if not isinstance(value, str):
        return 0
    value = value.strip()
    if value.isascii() and value.isdigit() and len(value) <= 10:
        return int(value)
    try:
        date = parsedate_to_datetime(value)
        return max(0, int(date.timestamp() - time.time()) + 1) if date.tzinfo else 0
    except (ValueError, OverflowError, OSError, TypeError):
        return 0


def _send(body, key, model=MODELS[0], timeout=300):
    if not key.strip() or timeout <= 0:
        raise ValueError("missing credential or invalid timeout")
    if model not in MODELS:
        raise ValueError("unknown model")
    start = time.monotonic()
    meta = {"request_sha256": hashlib.sha256(body).hexdigest(), "model": model}
    connection = None
    try:
        connection = HTTPSConnection("generativelanguage.googleapis.com", timeout=timeout)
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
            if delay := retry_delay(response.getheader("Retry-After")):
                meta["retry_after"] = delay
            return meta, None
        data = guard.strict(response.read(guard.MAX_REPLY + 1))
        if "error" in data or len(data["candidates"]) != 1 or data.get("promptFeedback", {}).get("blockReason"):
            raise ValueError("blocked or ambiguous")

        candidate = data["candidates"][0]
        finish = candidate["finishReason"]
        meta["finish"] = finish if finish in ("STOP", "MAX_TOKENS", "SAFETY", "RECITATION") else "OTHER"
        if meta["finish"] == "STOP":
            parts = candidate["content"]["parts"]
            if not isinstance(parts, list) or any(
                not isinstance(part, dict)
                or not isinstance(part.get("text"), str)
                or type(part.get("thought", False)) is not bool
                or set(part) - {"text", "thought", "thoughtSignature"}
                for part in parts
            ):
                raise ValueError("unexpected provider part")
            text = "".join(part["text"] for part in parts if not part.get("thought"))
            if text.strip():
                return meta, text
        meta["error"] = "incomplete"
    except TimeoutError:
        meta["error"] = "timeout"
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError):
        meta["error"] = "malformed"
    except (HTTPException, OSError):
        meta["error"] = "unavailable"
    finally:
        if connection is not None:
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
    payload, evidence = (qwen_packet if args.qwen else packet)(args.paper, with_evidence=True)

    def validate(raw):
        guard.validate(raw, *evidence)

    if args.medium:
        payload["generationConfig"].update(thinkingConfig={"thinkingLevel": "MEDIUM"}, maxOutputTokens=40000)
    schema = payload["generationConfig"]["responseJsonSchema"]["properties"]
    schema["version"] = {"type": "string", "enum": ["research-v1"]}
    schema["checkpoint"] = {
        "type": "string",
        "enum": [evidence[0]],
    }
    body = json.dumps(payload).encode()
    root = ROOT / "build/lab66"
    digest = hashlib.sha256(body).hexdigest()
    hit = cached(root, args.model, digest, validate)
    if hit and not args.fresh:
        print(hit)
        raise SystemExit
    if not args.send or not args.confirm_free_tier or args.used_today is None:
        parser.error("offline cache miss or fresh trial: sending requires --send --confirm-free-tier --used-today N")
    if args.runs == 2 and not args.fresh:
        parser.error("replications require --fresh")
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        parser.error("missing GEMINI_API_KEY")
    key = os.environ["GEMINI_API_KEY"]
    folder = root / f"{args.model}-{time.time_ns()}"
    folder.mkdir(parents=True)
    (folder / "settings.txt").write_text("medium-40000" if args.medium or args.qwen else "high-24000")
    for i in range(args.runs):
        if i:
            time.sleep(61)
        meta, text = attempt(root, body, key, args.model, validate, used=args.used_today)
        print(folder.name, i, meta, flush=True)
        save(folder, i, meta, text)
        if text is None:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
