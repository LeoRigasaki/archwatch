"""One research attempt, with an accurate status and audit trail (Phase 6E.0).

Every runner (gemini_trials, qwen_correct, inkling_correction) sends through ``run``:

    authorize -> reserve -> mark sent -> send -> validate -> finish

Each attempt writes ``attempts/<attempt>.json`` in its folder and moves through explicit states:

    refused      authorization or reservation refused; nothing was sent; the folder stays usable
    reserved     quota held, not yet sent (a crash here leaves an expired reservation that still counts)
    sent         request handed to the transport
    succeeded    valid reply saved as response-<attempt>.json; the record and reply are then read-only
    failed       provider answered with an error or an invalid reply
    uncertain    timeout or connection failure after sending; counted as consumed
    interrupted  a previous process stopped while reserved or sent; found and recorded by the next run

A folder holding a succeeded attempt, or any historical frozen exchange (FREEZE.sha256, response.json or
result.json), refuses new attempts. A folder lock (exclusive create, stale owners reclaimed by PID) keeps concurrent
runs from overwriting one another. Records never contain credentials or request bodies.
"""

from __future__ import annotations

import json
import os
import socket
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import quota
import research_guard as guard

FROZEN = ("FREEZE.sha256", "response.json", "result.json")


class AttemptRefused(quota.Refused):
    pass


def _write(path, record):
    tmp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@contextmanager
def folder_lock(folder):
    lock = folder / ".attempt.lock"
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            break
        except FileExistsError:
            try:
                owner = json.loads(lock.read_text())
            except (OSError, ValueError):
                owner = {}
            if owner.get("host") == socket.gethostname() and not _alive(int(owner.get("pid", 0))):
                lock.unlink(missing_ok=True)  # the owner died: reclaim
                continue
            raise AttemptRefused("attempt_in_progress", f"{folder} is locked by {owner.get('pid')}") from None
    else:
        raise AttemptRefused("attempt_in_progress", str(folder))
    try:
        os.write(fd, json.dumps({"pid": os.getpid(), "host": socket.gethostname()}).encode())
        os.close(fd)
        yield
    finally:
        lock.unlink(missing_ok=True)


def history(folder):
    out = []
    for path in sorted((folder / "attempts").glob("*.json")):
        try:
            out.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            out.append({"attempt": path.stem, "status": "unreadable"})
    return out


def recover(folder, now=None):
    """Mark attempts left reserved or sent by a stopped process as interrupted. Their reservations stay counted."""
    now = time.time() if now is None else now
    for path in sorted((folder / "attempts").glob("*.json")):
        record = json.loads(path.read_text())
        if record.get("status") in ("reserved", "sent"):
            record.update(status="interrupted", interrupted_at=now)
            _write(path, record)


def run(folder, body, key, model, validate, *, mode, policy, ledger, transport, provider="gemini",
        declared_free_tier=False, timeout=300, env=None, now=time.time):  # fmt: skip
    """Send one request under the quota ledger. Returns (record, raw reply or None)."""
    folder = Path(folder)
    if any((folder / name).exists() for name in FROZEN):
        raise AttemptRefused("frozen_exchange", f"{folder} holds a historical exchange")
    if type(timeout) is not int or timeout <= 0:
        raise AttemptRefused("invalid_timeout")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "attempts").mkdir(exist_ok=True)
    with folder_lock(folder):
        recover(folder)
        if any(r.get("status") == "succeeded" for r in history(folder)):
            raise AttemptRefused("completed", f"{folder} already holds a succeeded attempt")
        attempt = uuid.uuid4().hex[:16]
        path = folder / "attempts" / f"{attempt}.json"
        digest = guard.sha(body)
        record = dict(attempt=attempt, model=model, provider=provider, request_sha256=digest, mode=mode,
                      body_bytes=len(body), created=now(), status="new", ledger="shared" if ledger.shared else "local")  # fmt: skip
        try:
            basis = quota.authorize(policy, provider, model, mode, ledger, env=env,
                                    declared_free_tier=declared_free_tier, credential=key)  # fmt: skip
            rid = ledger.reserve(policy, provider, model, digest, body_size=len(body), runner=attempt, basis=basis)
        except quota.Refused as refusal:
            record.update(status="refused", reason=refusal.reason, detail=str(refusal)[:200])
            _write(path, record)
            raise
        record.update(status="reserved", reservation=rid, basis=basis)
        _write(path, record)
        p, _ = quota.provider(policy, provider, model)
        ledger.mark_sent(rid)
        record.update(status="sent", sent=now())
        _write(path, record)
        try:
            meta, text = transport(body, key, model, timeout=timeout)
        except Exception as error:  # noqa: BLE001 - any transport fault after sending is an uncertain outcome
            meta, text = {"error": "transport_exception", "exception": type(error).__name__}, None
        status = meta.get("status")
        tokens = meta.get("tokens") if type(meta.get("tokens")) is int else None
        seconds, action = quota.retry_schedule(p, status, meta.get("retry_after_raw"), meta.get("date"), now())
        scope = f"{provider}:{p['project']}:{model}"
        if action == "suspend":
            ledger.cooldown(scope, seconds, f"http {status}")
            ledger.suspend(f"provider asked to wait beyond {p['retry_after']['max_seconds']} s (http {status})")
        elif action == "cooldown":
            ledger.cooldown(scope, seconds, f"http {status}")
        raw = None
        if text is not None:
            try:
                raw = text.encode() if isinstance(text, str) else text
                validate(raw)
            except (ValueError, RecursionError) as error:
                meta["error"] = "invalid_draft"
                meta["invalid"] = str(error)[:200]
                raw = None
        if raw is not None:
            final = "succeeded"
        elif status is None or meta.get("error") in ("timeout", "unavailable", "transport_exception"):
            final = "uncertain"
        else:
            final = "failed"
        ledger.finish(rid, final, tokens_used=tokens, outcome=meta.get("error") or "ok")
        record.update(status=final, finished=now(), http_status=status, error=meta.get("error"),
                      invalid=meta.get("invalid"), tokens=tokens, cooldown_seconds=seconds, cooldown_action=action)  # fmt: skip
        if raw is not None:
            reply = folder / f"response-{attempt}.json"
            with reply.open("xb") as out:
                out.write(raw)
            record["response_sha256"] = guard.sha(raw)
            if env is not None and env.get("ARCHWATCH_CACHE_KEY"):
                record["response_hmac"] = guard.seal_exchange(record, raw, env["ARCHWATCH_CACHE_KEY"])
            reply.chmod(0o444)
        _write(path, record)
        if final == "succeeded":
            path.chmod(0o444)
        return record, raw
