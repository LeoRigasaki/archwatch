"""Opt-in, free-tier research experiment. Never invoked by builds or discovery."""

import argparse
import hashlib
import json
import os
import time
from http.client import HTTPException, HTTPSConnection
from pathlib import Path

from gemini_packet import ROOT, packet


def trial(body, key):
    start = time.monotonic()
    meta = {"request_sha256": hashlib.sha256(body).hexdigest(), "model": "gemini-3.5-flash-lite"}
    connection = HTTPSConnection("generativelanguage.googleapis.com", timeout=180)
    try:
        connection.request(
            "POST",
            "/v1beta/models/gemini-3.5-flash-lite:generateContent",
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", type=Path)
    parser.add_argument("--send", required=True, action="store_true")
    args = parser.parse_args()
    key = os.environ["GEMINI_API_KEY"]
    payload = packet(args.paper)
    schema = payload["generationConfig"]["responseJsonSchema"]["properties"]
    schema["version"] = {"type": "string", "enum": ["research-v1"]}
    schema["checkpoint"] = {
        "type": "string",
        "enum": [payload["contents"][0]["parts"][-1]["text"].split("Research checkpoint ")[1].split()[0]],
    }
    body = json.dumps(payload).encode()
    folder = ROOT / "build/lab66" / f"lite-{time.time_ns()}"
    folder.mkdir(parents=True)
    for i in range(3):
        if i:
            time.sleep(5)
        meta, text = trial(body, key)
        print(folder.name, i, meta, flush=True)
        (folder / f"{i}.meta").write_text(json.dumps(meta))
        if text is None:
            break
        (folder / f"{i}.json").write_text(text)
