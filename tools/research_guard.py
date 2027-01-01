"""Data-only boundary between provider replies, local research and rendering.

Four independent checks, in order:

1. ``parse``: bounded size, strict JSON (no duplicate keys, finite numbers, encodable text).
2. Schema: the closed research-v1 JSON Schema.
3. ``research_content.check``: no active markup or executable URL schemes in any string (field and reason reported).
4. Semantics against pinned evidence: checkpoint, integer configuration claims, topological dependencies, stages and
   citations under a ``CitationPolicy``.

New research uses ``CitationPolicy.new()`` (narrow spans on code lines). Frozen historical captures are replayed with
``CitationPolicy.historical()`` (line bounds only) and are never rewritten to satisfy newer rules.

Cache integrity. A plain SHA-256 stored beside a reply only detects accidental change: anyone who can write both files
can recompute it. Replies are untrusted research input in every case and never authorize publication, approval or
evidence substitution. A shared cache additionally requires ``seal_exchange``/``sealed_exchange``, an HMAC-SHA256 over the
request identity (provider, model, request digest, attempt) and the reply digest, with a key supplied by
the environment (``ARCHWATCH_CACHE_KEY``); without the key a shared cache entry is refused.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from dataclasses import dataclass
from pathlib import Path

import research_content
from gemini_draft import SCHEMA, unique
from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match

MAX_REPLY = 2**20


def parse(data):
    """Strict JSON for provider envelopes and research replies. No content judgement here."""
    if len(data) > MAX_REPLY:
        raise ValueError("oversized reply")
    if (data[:3] == b"\xef\xbb\xbf") if isinstance(data, bytes) else data[:1] == "\ufeff":
        raise ValueError("byte-order mark before JSON")  # not canonical provider output

    def number(value):
        n = float(value)
        if not math.isfinite(n):
            raise ValueError("non-finite number")
        return n

    result = json.loads(data, object_pairs_hook=unique, parse_constant=number, parse_float=number)
    json.dumps(result, ensure_ascii=False).encode()  # rejects lone surrogates before persistence
    return result


def strict(data):
    """Parse and refuse active content anywhere in the value (research data and frozen captures)."""
    result = parse(data)
    research_content.check(result)
    return result


@dataclass(frozen=True)
class CitationPolicy:
    max_span: int | None  # None: line bounds only
    code_lines: bool  # a cited span must contain at least one non-blank, non-comment line

    @classmethod
    def new(cls, max_span=60):
        return cls(max_span=max_span, code_lines=True)

    @classmethod
    def historical(cls):
        return cls(max_span=None, code_lines=False)


def check_citation(a, b, lines, policy, where):
    if type(a) is not int or type(b) is not int or not 1 <= a <= b <= len(lines):
        raise ValueError(f"invalid citation at {where}: {a}-{b} outside 1-{len(lines)}")
    if policy.max_span is not None and b - a + 1 > policy.max_span:
        raise ValueError(f"citation too broad at {where}: {b - a + 1} lines (limit {policy.max_span})")
    if policy.code_lines and not any(line.strip() and not line.strip().startswith("#") for line in lines[a - 1 : b]):
        raise ValueError(f"citation at {where} covers no code")


def validate(data, checkpoint, config, source, policy=None):
    policy = policy or CitationPolicy.historical()
    draft = parse(data)
    error = best_match(Draft202012Validator(SCHEMA).iter_errors(draft))
    if error is not None:
        raise ValueError(f"invalid research schema at {error.json_path}: {error.validator}")
    research_content.check(draft)
    if draft["checkpoint"] != checkpoint:
        raise ValueError("checkpoint mismatch")
    for category, key in (("configuration", "key"), ("state", "name"), ("nodes", "id")):
        if len({row[key] for row in draft[category]}) != len(draft[category]):
            raise ValueError("duplicate " + key)
    for claim in draft["configuration"]:
        value = config
        for key in claim["key"].split("."):
            value = value.get(key) if isinstance(value, dict) else None
        if type(value) is not int or type(claim["value"]) is not int or value != claim["value"]:
            raise ValueError(f"unsupported configuration {claim['key']}")
    lines = source.splitlines()
    seen = set()
    for i, node in enumerate(draft["nodes"]):
        refs = node["inputs"]
        if len(set(refs)) != len(refs) or not set(refs) <= seen:
            raise ValueError(f"invalid dependency at nodes[{i}]")
        seen.add(node["id"])
        stages = node["stages"]
        if len(set(stages)) != len(stages) or ("unknown" in stages and len(stages) > 1):
            raise ValueError(f"ambiguous stage at nodes[{i}]")
        check_citation(node["start_line"], node["end_line"], lines, policy, f"nodes[{i}]")
    for i, state in enumerate(draft["state"]):
        check_citation(state["source_line"], state["source_line"], lines,
                       CitationPolicy(max_span=policy.max_span, code_lines=policy.code_lines), f"state[{i}]")  # fmt: skip
    return draft


def sha(data):
    return hashlib.sha256(data).hexdigest()


def seal(data, key):
    """HMAC-SHA256 over a reply, for caches shared between machines. ``key`` comes from the environment."""
    if not key:
        raise ValueError("a shared cache needs ARCHWATCH_CACHE_KEY")
    return hmac.new(key.encode(), data, hashlib.sha256).hexdigest()


def sealed(data, tag, key):
    return bool(key) and isinstance(tag, str) and hmac.compare_digest(seal(data, key), tag)


EXCHANGE_FIELDS = ("provider", "model", "request_sha256", "attempt")


def exchange_bytes(meta, raw):
    """What a shared-cache seal covers: the request identity and the exact reply. Moving a sealed reply to another
    model, request or attempt record, or pairing it with other bytes, invalidates the seal."""
    fields = {k: meta.get(k) for k in EXCHANGE_FIELDS}
    if any(not isinstance(v, str) or not v for v in fields.values()):
        raise ValueError("exchange metadata incomplete for sealing")
    fields["response_sha256"] = sha(raw)
    return json.dumps(dict(fields, scope="archwatch-research-cache-v1"), sort_keys=True).encode()


def seal_exchange(meta, raw, key):
    return seal(exchange_bytes(meta, raw), key)


def sealed_exchange(meta, raw, tag, key):
    try:
        return sealed(exchange_bytes(meta, raw), tag, key)
    except ValueError:
        return False


def bounded(path):
    with Path(path).open("rb") as f:
        data = f.read(MAX_REPLY + 1)
    if len(data) > MAX_REPLY:
        raise ValueError("oversized cache entry")
    return data
