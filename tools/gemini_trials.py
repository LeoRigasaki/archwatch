"""Opt-in, free-tier research experiment. Never invoked by builds or discovery."""

import argparse
import hashlib
import json
import os
import time
from http.client import HTTPException, HTTPSConnection
from pathlib import Path

import quota
import research_guard as guard
import research_runner as runner
from gemini_packet import ROOT, packet, qwen_packet

MODELS = ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen")


def cached(root, model, digest, validate, *, key=None, require_seal=False):
    """Find an earlier valid reply to exactly this request.

    Historical ``<n>.meta``/``<n>.json`` captures and attempt records written by ``research_runner`` are both read.
    The SHA-256 beside a reply only detects accidental change. When ``require_seal`` is set (shared or automated
    runs) a reply is accepted only with a valid HMAC under ``key``; unsealed historical captures are then ignored.
    A cache hit is research input only and never authorizes anything.
    """
    if require_seal and not key:
        raise ValueError("a shared cache needs ARCHWATCH_CACHE_KEY")
    candidates = []
    for path in root.glob("*/*.meta"):
        candidates.append((path, path.with_suffix(".json")))
    for path in root.glob("*/attempts/*.json"):
        candidates.append((path, path.parent.parent / f"response-{path.stem}.json"))
    for path, reply in sorted(candidates, reverse=True):
        try:
            meta = guard.strict(guard.bounded(path))
            if not isinstance(meta, dict) or meta.get("model") != model or meta.get("request_sha256") != digest:
                continue
            if "attempt" in meta:
                if meta.get("status") != "succeeded":
                    continue
            elif meta.get("finish") != "STOP" or meta.get("status") != 200 or "error" in meta:
                continue
            raw = guard.bounded(reply)
            if guard.sha(raw) != meta.get("response_sha256"):
                continue
            if require_seal and not guard.sealed_exchange(meta, raw, meta.get("response_hmac"), key):
                continue
            validate(raw)
            return reply
        except (ValueError, OSError, RecursionError):
            continue
    return None


def attempt(folder, body, key, model, validate, *, mode="manual", declared_free_tier=False, timeout=300,
            policy=None, ledger=None, env=None, transport=None):  # fmt: skip
    """One reserved request through the shared attempt state machine. No retries, no raw response logging."""
    if model not in MODELS:
        raise ValueError("unknown model")
    env = os.environ if env is None else env
    policy = quota.load_policy() if policy is None else policy
    ledger = quota.open_ledger(mode, env) if ledger is None else ledger
    return runner.run(folder, body, key, model, validate, mode=mode, policy=policy, ledger=ledger,
                      transport=transport or _send, declared_free_tier=declared_free_tier, timeout=timeout, env=env)  # fmt: skip


def save(folder, index, meta, raw):
    if raw is not None:
        with (folder / f"{index}.json").open("xb") as stream:
            stream.write(raw)
    with (folder / f"{index}.meta").open("x") as stream:
        json.dump(meta, stream)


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
        meta["date"] = response.getheader("Date")
        if response.status != 200:
            meta["error"] = "quota" if response.status == 429 else "http"
            meta["retry_after_raw"] = response.getheader("Retry-After")
            return meta, None
        data = guard.parse(response.read(guard.MAX_REPLY + 1))  # envelope: structure only, content checked later
        usage = data.get("usageMetadata") if isinstance(data, dict) else None
        if isinstance(usage, dict) and type(usage.get("totalTokenCount")) is int:
            meta["tokens"] = usage["totalTokenCount"]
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
    parser.add_argument("--confirm-free-tier", action="store_true",
                        help="operator declaration for manual runs; recorded as unverified, never proof of billing")  # fmt: skip
    parser.add_argument("--used-today", type=int, help="optional current dashboard usage; refuses at the ceiling")
    parser.add_argument("--fresh", action="store_true", help="explicit independent replication")
    parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    parser.add_argument("--medium", action="store_true", help="Use medium thinking and a 40K response budget")
    parser.add_argument("--runs", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    payload, evidence = (qwen_packet if args.qwen else packet)(args.paper, with_evidence=True)

    def replay(raw):
        guard.validate(raw, *evidence, policy=guard.CitationPolicy.historical())

    def validate(raw):
        guard.validate(raw, *evidence, policy=guard.CitationPolicy.new())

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
    shared = bool(os.environ.get("ARCHWATCH_QUOTA_DSN"))
    hit = cached(root, args.model, digest, replay, key=os.environ.get("ARCHWATCH_CACHE_KEY"), require_seal=shared)
    if hit and not args.fresh:
        print(hit)
        raise SystemExit
    if not args.send:
        parser.error("offline cache miss or fresh trial: sending requires --send")
    if args.runs == 2 and not args.fresh:
        parser.error("replications require --fresh")
    policy = quota.load_policy()
    if args.used_today is not None:
        _, m = quota.provider(policy, "gemini", args.model)
        if args.used_today < 0 or args.used_today >= m["rpd"] - m["reserve_rpd"]:
            parser.error("dashboard usage is at or above the configured daily ceiling")
    key = os.environ.get("GEMINI_API_KEY", "")
    stamp = time.time_ns()
    for i in range(args.runs):
        if i:
            time.sleep(61)
        folder = root / f"{args.model}-{stamp}-{i}"
        folder.mkdir(parents=True)
        (folder / "settings.txt").write_text("medium-40000" if args.medium or args.qwen else "high-24000")
        try:
            record, raw = attempt(folder, body, key, args.model, validate, policy=policy,
                                  declared_free_tier=args.confirm_free_tier)  # fmt: skip
        except quota.Refused as refusal:
            parser.exit(2, f"refused: {refusal}\n")
        print(folder.name, i, {k: record.get(k) for k in ("status", "http_status", "error", "tokens")}, flush=True)
        if raw is None:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
