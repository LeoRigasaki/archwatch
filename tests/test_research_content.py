"""L1/L4: context-aware content validation of untrusted research text, separate from schema validation."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import research_content as content
import research_guard as guard

SAFE = [
    "attention scores where a < b and c > d",
    "x<=y and y>=z; mask[i] = j<i",
    "shape [B, <S>, 128] then softmax",
    "pad with <pad> and stop at </s>; reasoning inside <think> ... </think>",
    "compare <b and c> or a<b>c",
    "Top-k gate -> experts (k=8) => weighted sum",
    'see https://huggingface.co/org/model and <a href="https://example.org">paper</a>',
    "tokens: <|im_start|> and <|endoftext|>",
    "the javascript_runtime flag and vbscript_mode are names, not schemes",
    "a &lt; b is written with an entity",
    "",
]

UNSAFE = [
    ("<script>alert(1)</script>", "active element <script>"),
    ("<SCRIPT SRC=//x></SCRIPT>", "active element <script>"),
    ("<img src=x onerror=alert(1)>", "active element <img>"),
    ('<div onclick="x()">hi</div>', "event handler"),
    ("<p/onmouseover=x()>", "event handler"),
    ('<a href="javascript:alert(1)">x</a>', "executable URL scheme"),
    ('<a href="jav&#x61;script:alert(1)">x</a>', "executable URL scheme"),
    ('<a href="data:text/html;base64,AAAA">x</a>', "unsafe URL scheme"),
    ("click javascript:void(0)", "executable URL scheme"),
    ("&lt;script&gt;alert(1)&lt;/script&gt;", "active element <script>"),  # entity-encoded markup
    ("<svg><circle/></svg>", "active element <svg>"),
    ("<iframe src=https://x>", "active element <iframe>"),
    ('<span style="background:url(x)">', "inline style"),
    ("<math><mi>x</mi></math>", "active element <math>"),
    ("nul\x00byte", "NUL"),
]


@pytest.mark.parametrize("text", SAFE)
def test_technical_text_is_allowed(text):
    content.check_text(text)


@pytest.mark.parametrize("text, reason", UNSAFE)
def test_active_content_is_refused_with_reason(text, reason):
    with pytest.raises(content.ContentError) as error:
        content.check({"nodes": [{"operation": "ok"}, {"operation": text}]})
    assert error.value.path == "$.nodes[1].operation" and reason in error.value.reason


def test_keys_are_checked():
    with pytest.raises(content.ContentError, match=r"\$\.<key>"):
        content.check({"<script>": 1})


def test_envelope_parse_does_not_judge_content():
    """Provider envelopes may quote anything; only the extracted research reply is content-checked."""
    envelope = json.dumps({"candidates": [{"content": {"parts": [{"text": "<script>x</script>"}]}}]}).encode()
    assert guard.parse(envelope)
    with pytest.raises(content.ContentError):
        guard.strict(envelope)


@pytest.mark.parametrize("data", [b"\xef\xbb\xbf{}", "\ufeff{}"])
def test_byte_order_mark_is_refused(data):
    with pytest.raises(ValueError, match="byte-order mark"):
        guard.parse(data)


def test_schema_and_content_errors_are_distinct():
    base = dict(version="research-v1", checkpoint="m@r", configuration=[dict(key="w", value=3)], state=[], unknowns=[],
                nodes=[dict(id="n", component="c", operation="op", inputs=[], output_shape="B", stages=["decode"],
                            start_line=1, end_line=1)])  # fmt: skip
    guard.validate(json.dumps(base).encode(), "m@r", {"w": 3}, "x = 1")
    with pytest.raises(ValueError, match=r"invalid research schema at \$: additionalProperties"):
        guard.validate(json.dumps(dict(base, extra=1)).encode(), "m@r", {"w": 3}, "x = 1")
    bad = json.loads(json.dumps(base))
    bad["nodes"][0]["operation"] = "<img src=x onerror=y>"
    with pytest.raises(content.ContentError, match=r"nodes\[0\]\.operation"):
        guard.validate(json.dumps(bad).encode(), "m@r", {"w": 3}, "x = 1")


def test_citation_policies():
    source = "\n".join(["# comment"] * 3 + [f"x{i} = {i}" for i in range(100)])
    lines = source.splitlines()
    new, old = guard.CitationPolicy.new(), guard.CitationPolicy.historical()
    guard.check_citation(1, 103, lines, old, "n")  # historical: bounds only
    with pytest.raises(ValueError, match="too broad"):
        guard.check_citation(1, 103, lines, new, "n")
    with pytest.raises(ValueError, match="covers no code"):
        guard.check_citation(1, 3, lines, new, "n")
    guard.check_citation(1, 3, lines, old, "n")
    with pytest.raises(ValueError, match="outside"):
        guard.check_citation(0, 3, lines, old, "n")
    guard.check_citation(4, 20, lines, new, "n")


def test_hmac_seal():
    tag = guard.seal(b"reply", "key")
    assert guard.sealed(b"reply", tag, "key")
    assert not guard.sealed(b"reply!", tag, "key")
    assert not guard.sealed(b"reply", tag, "other")
    assert not guard.sealed(b"reply", tag, "")
    assert not guard.sealed(b"reply", guard.sha(b"reply"), "key")  # an unkeyed digest is not a seal
    with pytest.raises(ValueError):
        guard.seal(b"reply", "")
