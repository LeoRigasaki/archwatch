"""Bounded primary-source discovery and reading for Model Selection V2 (experimental).

Remote content is untrusted research data. Only credential-free HTTPS URLs on allowlisted
hosts are fetched; every redirect hop is re-validated; literal-IP and private-address targets
are refused; size, type and time are capped; no Hub token or cookie is ever sent. Document
text is never executed or obeyed. Only titles, versions, section headings, anchors, pages,
matched concept terms and hashes are kept; no excerpts are stored or redistributed.

A paper link is not evidence that a model implements what the paper describes: every report
is classified as the exact release, its family, or a different model / cited reference.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

ARXIV_ID = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")
ARXIV_LINK = re.compile(r"(?:arxiv\.org/(?:abs|pdf|html)|huggingface\.co/papers)/(\d{4}\.\d{4,5})(v\d+)?", re.I)
URL = re.compile(r"https://[^\s)\]>\"'`<]+")
USER_AGENT = "archwatch-selection-experiment/1 (offline research tool)"


class FetchRefused(Exception):
    pass


def check_url(url: str, hosts: list[str]) -> urllib.parse.ParseResult:
    parts = urllib.parse.urlparse(url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        raise FetchRefused("only credential-free https URLs are fetched")
    host = parts.hostname.lower().rstrip(".")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        raise FetchRefused("literal IP hosts are refused")
    if not any(host == h or host.endswith("." + h) for h in hosts):
        raise FetchRefused(f"host {host} is not allowlisted")
    if parts.port not in (None, 443):
        raise FetchRefused("non-default port")
    return parts


def _public(host: str) -> None:
    for info in socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP):
        addr = ipaddress.ip_address(info[4][0])
        if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved or addr.is_multicast:
            raise FetchRefused("host resolves to a non-public address")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Fetcher:
    """Cached, bounded GET with a request/byte/refusal log. Offline mode serves only the cache."""

    def __init__(self, cache: Path, policy: dict, offline: bool = False):
        self.cache, self.policy, self.offline = cache, policy, offline
        self.hosts = list(policy["allowed_hosts"]) + list(policy.get("official_hosts", []))
        self.cache.mkdir(parents=True, exist_ok=True)
        self.log = {"requests": 0, "bytes": 0, "cache_hits": 0, "refused": [], "failed": []}
        self.opener = urllib.request.build_opener(_NoRedirect())
        self._last = 0.0

    def _key(self, url):
        return self.cache / hashlib.sha256(url.encode()).hexdigest()

    def get(self, url: str) -> dict | None:
        meta_path = self._key(url).with_suffix(".json")
        if meta_path.exists():
            self.log["cache_hits"] += 1
            meta = json.loads(meta_path.read_text())
            if meta.get("status") != 200:
                return None
            return {**meta, "body": self._key(url).with_suffix(".bin").read_bytes()}
        if self.offline:
            self.log["failed"].append({"url": url, "why": "offline replay and not cached"})
            return None
        current = url
        for _hop in range(self.policy["max_redirects"] + 1):
            try:
                parts = check_url(current, self.hosts)
                _public(parts.hostname)
            except (FetchRefused, OSError) as error:
                self.log["refused"].append({"url": current, "why": str(error)})
                return None
            wait = self.policy.get("polite_delay_seconds", 0) - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.log["requests"] += 1
            request = urllib.request.Request(current, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
            try:
                response = self.opener.open(request, timeout=self.policy["timeout_seconds"])
            except urllib.error.HTTPError as error:
                if error.code in (301, 302, 303, 307, 308) and error.headers.get("Location"):
                    current = urllib.parse.urljoin(current, error.headers["Location"])
                    continue
                meta_path.write_text(json.dumps({"url": url, "final_url": current, "status": error.code}))
                self.log["failed"].append({"url": url, "why": f"HTTP {error.code}"})
                return None
            except (urllib.error.URLError, OSError) as error:
                self.log["failed"].append({"url": url, "why": type(error).__name__})
                return None
            ctype = (response.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype not in self.policy["allowed_types"]:
                self.log["refused"].append({"url": current, "why": f"content type {ctype}"})
                return None
            chunks, size = [], 0
            while chunk := response.read(65536):
                size += len(chunk)
                if size > self.policy["max_bytes"]:
                    self.log["refused"].append({"url": current, "why": "size cap"})
                    return None
                chunks.append(chunk)
            body = b"".join(chunks)
            self.log["bytes"] += size
            meta = {
                "url": url,
                "final_url": current,
                "status": 200,
                "content_type": ctype,
                "sha256": hashlib.sha256(body).hexdigest(),
                "bytes": size,
                "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            self._key(url).with_suffix(".bin").write_bytes(body)
            meta_path.write_text(json.dumps(meta, sort_keys=True))
            return {**meta, "body": body}
        self.log["refused"].append({"url": url, "why": "too many redirects"})
        return None


# ---------------------------------------------------------------- link discovery


def card_links(info: dict, readme: str, official_hosts: list[str]) -> dict:
    """Primary-source leads from Hub tags and the model card, grouped by kind. Nothing is fetched here."""
    papers, seen = [], set()
    for tag in info.get("tags") or []:
        m = ARXIV_ID.fullmatch(tag[6:].strip()) if tag.startswith("arxiv:") else None
        if m and m[1] not in seen:
            seen.add(m[1])
            papers.append({"arxiv": m[1], "found_by": "Hub arxiv tag (derived from card links; may be a citation)"})
    designated = set()
    for line in (readme or "").splitlines():
        # The publisher's own label ("Paper:", "Technical report:") next to a link designates that document.
        if re.search(r"(?i)\b(?:paper|technical report|tech(?:nical)? report|report)\b\W{0,4}(?:\*\*)?\s*[:\]|]", line):
            designated |= {m[1] for m in ARXIV_LINK.finditer(line)}
    for m in ARXIV_LINK.finditer(readme or ""):
        if m[1] not in seen:
            seen.add(m[1])
            papers.append({"arxiv": m[1], "found_by": "model card link"})
    for paper in papers:
        if paper["arxiv"] in designated:
            paper["designated"] = True
            paper["found_by"] += "; labelled as the model's paper/report in the card"
    urls = sorted({u.rstrip(".,;") for u in URL.findall(readme or "")})
    github = [u for u in urls if re.match(r"https://github\.com/[\w.-]+/[\w.-]+/?$", u)]
    official = [u for u in urls if any(urllib.parse.urlparse(u).hostname == h for h in official_hosts)]
    pdfs = [u for u in urls if u.lower().endswith(".pdf") and "arxiv.org" not in u]
    return {"papers": papers, "github": github[:4], "official": official[:4], "pdfs": pdfs[:3]}


# ---------------------------------------------------------------- parsing


class _Meta(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.meta = {}

    def handle_starttag(self, tag, attrs):
        if tag == "meta":
            a = dict(attrs)
            name = a.get("name") or a.get("property")
            if name and a.get("content") is not None:
                self.meta.setdefault(name, []).append(a["content"])


class _Sections(HTMLParser):
    """Headings (h1-h4) with their nearest anchor, figure/table captions, and per-section text."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.sections, self.captions = [], []
        self.heading = self.caption = self.anchor = None
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("script", "style", "noscript"):
            self.skip += 1
        if a.get("id") and tag in ("section", "div", "h1", "h2", "h3", "h4", "article"):
            self.anchor = a["id"]
        if tag in ("h1", "h2", "h3", "h4"):
            self.heading = {"anchor": self.anchor, "title": "", "text": []}
        if tag == "figcaption":
            self.caption = {"anchor": self.anchor, "text": ""}

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self.skip:
            self.skip -= 1
        if tag in ("h1", "h2", "h3", "h4") and self.heading is not None:
            self.heading["title"] = re.sub(r"\s+", " ", self.heading["title"]).strip()
            self.sections.append(self.heading)
            self.heading = None
        if tag == "figcaption" and self.caption is not None:
            self.caption["text"] = re.sub(r"\s+", " ", self.caption["text"]).strip()
            self.captions.append(self.caption)
            self.caption = None

    def handle_data(self, data):
        if self.skip:
            return
        if self.heading is not None:
            self.heading["title"] += data
        elif self.sections:
            self.sections[-1]["text"].append(data)
        if self.caption is not None:
            self.caption["text"] += data


def abs_metadata(body: bytes) -> dict:
    parser = _Meta()
    parser.feed(body.decode("utf-8", "replace"))
    m = parser.meta
    versions = re.findall(rb"\[v(\d+)\]", body)
    return {
        "title": (m.get("citation_title") or m.get("og:title") or [None])[0],
        "authors": m.get("citation_author", [])[:8],
        "authors_total": len(m.get("citation_author", [])),
        "date": (m.get("citation_date") or m.get("citation_online_date") or [None])[0],
        "abstract": (m.get("citation_abstract") or m.get("og:description") or [""])[0],
        "version": f"v{max(int(v) for v in versions)}" if versions else None,
    }


def html_sections(body: bytes) -> tuple[list[dict], list[dict]]:
    parser = _Sections()
    parser.feed(body.decode("utf-8", "replace"))
    sections = [
        {"anchor": s["anchor"], "title": s["title"][:160], "text": " ".join(s["text"])}
        for s in parser.sections
        if s["title"]
    ]
    captions = [
        {
            "anchor": c["anchor"],
            "label": (re.match(r"^((?:Figure|Table|Fig\.)\s*\d+)", c["text"]) or [None])[0],
            "text": c["text"],
        }
        for c in parser.captions
    ]
    return sections, captions


def pdf_sections(body: bytes) -> list[dict]:
    """pdftotext with form feeds between pages; numbered headings become sections with their page."""
    exe = shutil.which("pdftotext")
    if not exe:
        return []
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "doc.pdf"
        src.write_bytes(body)
        try:
            out = subprocess.run(
                [exe, "-layout", "-enc", "UTF-8", str(src), "-"], capture_output=True, timeout=90, check=False
            )
        except subprocess.TimeoutExpired:
            return []
    text = out.stdout.decode("utf-8", "replace")
    sections, current = [], {"title": "(front matter)", "page": 1, "text": []}
    for page_no, page in enumerate(text.split("\f"), 1):
        for line in page.splitlines():
            m = re.match(r"^\s{0,6}(\d+(?:\.\d+){0,2})\s{1,4}([A-Z][A-Za-z0-9 ,:\-–()/&]{2,80})\s*$", line)
            if m and len(m[2].split()) <= 10:
                sections.append(current)
                current = {"title": f"{m[1]} {m[2].strip()}", "page": page_no, "text": []}
            else:
                current["text"].append(line)
    sections.append(current)
    first = next((ln.strip() for ln in text.splitlines() if len(ln.strip()) > 8), None)
    out = [{"title": s["title"], "page": s["page"], "text": " ".join(s["text"])} for s in sections]
    if out and first:
        out[0]["first_line"] = re.sub(r"\s{2,}", " ", first)[:160]
    return out


def concept_terms(registry: dict) -> dict[str, list[str]]:
    out = {}
    for key, item in registry.items():
        terms = [item.get("title", ""), *(item.get("aliases") or [])]
        if item.get("short") and len(item["short"]) >= 3:
            terms.append(item["short"])
        # Total order (case-insensitive, then exact): set iteration order must never leak into results.
        out[key] = sorted({t.strip() for t in terms if t and len(t.strip()) >= 3}, key=lambda t: (t.lower(), t))
    return out


SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
REPLACED = re.compile(
    r"(?i)\b(replac(?:e|ed|es|ing)|instead of|rather than|remov(?:e|ed|es)|drop(?:s|ped)?|swap(?:ped)?|no longer|without)\b"
)
COMPARISON = re.compile(
    r"(?i)\b(compar(?:e|ed|es|ing|ison)|versus|vs\.?|unlike|than|baseline|prior work|previous(?:ly)?|other (?:open|models|architectures)|excludes?)\b"
)
CITATION = re.compile(
    r"(?:et al\.|\(\s*[A-Z][A-Za-z-]+(?: et al\.)?,? \d{4}[a-z]?\s*\)|\[\d+(?:[,–-]\s*\d+)*\]|arXiv:\d{4}\.\d{4,5})"
)
AFFIRM = re.compile(
    r"(?i)\b(we (?:use|adopt|employ|introduce|propose|apply|replace|interleave|add|build|design|train)|our (?:model|architecture)|"
    r"(?:uses|employs|adopts|consists of|is composed of|interleaves?|alternates?|combines|features|built on|based on|layout|layers? (?:are|is)))\b"
)


def statement_polarity(text: str, term: str) -> str:
    """How the sentence that mentions `term` uses it: affirmative (this model uses it), replaced (it was taken
    out or swapped), comparison (other models or baselines), citation, or unclear. A heuristic lead, not proof."""
    pattern = re.compile(r"(?<![A-Za-z])" + re.escape(term) + r"(?![A-Za-z])", re.I)
    sentences = [x for x in SENTENCE.split(re.sub(r"\s+", " ", text or "")) if pattern.search(x)]
    if not sentences:
        return "unclear"
    labels = []
    for sentence in sentences[:6]:
        if REPLACED.search(sentence):
            labels.append("replaced")
        elif COMPARISON.search(sentence):
            labels.append("comparison")
        elif CITATION.search(sentence) and not AFFIRM.search(sentence):
            labels.append("citation")
        elif AFFIRM.search(sentence):
            labels.append("affirmative")
        else:
            labels.append("unclear")
    for label in ("affirmative", "replaced", "comparison", "citation"):
        if label in labels:
            return label
    return "unclear"


def match_concepts(sections: list[dict], captions: list[dict], terms: dict[str, list[str]], wanted) -> list[dict]:
    """Per concept: the section with most whole-term hits (titles weigh 3x), its statement polarity, and a
    caption hit if any. Research leads for a reviewer, never verified mappings by themselves."""
    out = []
    for key in sorted(wanted):
        patterns = {t: re.compile(r"(?<![A-Za-z])" + re.escape(t) + r"(?![A-Za-z])", re.I) for t in terms.get(key, [])}
        if not patterns:
            continue
        best = None
        for s in sections:
            hits = {t: len(p.findall(s["text"])) + 3 * len(p.findall(s["title"])) for t, p in patterns.items()}
            total = sum(hits.values())
            if total and (best is None or total > best[0]):
                best = (total, s, max(sorted(hits), key=hits.get))
        if not best:
            continue
        # Polarity across every section that mentions the concept: affirmative anywhere wins, so a mechanism the
        # model uses is not lost because its best-scoring section is a comparison or ablation.
        polarities = {
            statement_polarity(s["text"], t) for s in sections for t, p in patterns.items() if p.search(s["text"])
        }
        polarity = next(
            (x for x in ("affirmative", "replaced", "comparison", "citation") if x in polarities), "unclear"
        )
        cap = next((c for c in captions if c["label"] and any(p.search(c["text"]) for p in patterns.values())), None)
        out.append(
            {
                "concept": key,
                "section": best[1]["title"],
                "anchor": best[1].get("anchor"),
                "page": best[1].get("page"),
                "matched_term": best[2],
                "hits": best[0],
                "polarity": polarity,
                "best_section_polarity": statement_polarity(best[1]["text"], best[2]),
                "figure_or_table": cap["label"] if cap else None,
                "status": "research lead (automated term match; not reviewed)",
            }
        )
    return out


def _norm(v: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (v or "").lower())


VARIANT_SUFFIX = re.compile(
    r"[-_.](?:base|instruct|it|chat|thinking|reasoning|preview|bf16|fp8|nvfp4|mxfp8|hf|\d+k|v\d+(?:\.\d+)*"
    r"|\d+(?:\.\d+)?[bm](?:-a\d+(?:\.\d+)?b)?)$",
    re.I,
)


def model_stem(repo: str) -> str:
    """Release name without packaging/size suffixes: 'Qwen3-4B-Base' -> 'Qwen3'."""
    name = repo.split("/", 1)[1]
    prev = None
    while prev != name:
        prev, name = name, VARIANT_SUFFIX.sub("", name)
    return name


def relationship(repo: str, family_name: str, title: str | None, abstract: str | None, designated: bool = False) -> str:
    """How a document relates to this release.

    exact release: the release name is in the title, or the official card labels the document as its paper.
    family: the family root followed by a version number is in the title ("Qwen3 ...", "Llama 3 ...").
    mentions release: the name appears only in the abstract (could be a comparison or citation).
    Otherwise a different model or a cited reference. Unread documents are unresolved.
    """
    if not title:
        return "unresolved (document not read)"
    raw_stem = model_stem(repo)
    parts = raw_stem.split("-")
    stems = {_norm(raw_stem)} | ({_norm("-".join(parts[1:]))} if len(parts) > 2 else set())
    stems = {x for x in stems if len(x) >= 5}
    if any(x in _norm(title) for x in stems):
        return "exact release (release name in the title)"
    if designated:
        return "exact release (labelled as the model's paper by the official card; title does not name the release)"
    root = re.split(r"[:\d]", family_name, maxsplit=1)[0].strip("-_. ")
    # A bare family word ("Purple Llama", "NVIDIA Nemotron AI Models") is not a family report: the root must be
    # followed by a version, as in "Qwen3", "Llama 3", "Nemotron-H", "GLM-5".
    if len(root) >= 3 and re.search(rf"(?i)(?<![a-z]){re.escape(root)}[\s-]?(?:\d|[a-z]\b|v\d)", title):
        return "family (versioned family name in the title; may not cover this exact release)"
    if any(x in _norm(abstract) for x in stems):
        return "mentions release (name only in the abstract; comparison or citation possible)"
    return "different model or cited reference (relationship unverified)"


def card_mechanisms(readme: str, terms: dict[str, list[str]], own_family: str) -> list[dict]:
    """Mechanisms the publisher's card states for this model, sentence by sentence, with polarity.

    Reference lists and sentences about other models are comparison/citation, not this model's mechanisms."""
    text = readme or ""
    body = re.split(r"(?im)^#+\s*(?:references|citation|bibliography)\b", text, maxsplit=1)[0]
    heads = [(m.start(), m.group(1).strip()) for m in re.finditer(r"(?m)^#{1,4}\s+(.+)$", body)]
    out = {}
    for key, ts in terms.items():
        for t in ts:
            for m in re.finditer(r"(?<![A-Za-z])" + re.escape(t) + r"(?![A-Za-z])", body, re.I):
                line_start = body.rfind("\n", 0, m.start()) + 1
                line_end = body.find("\n", m.end())
                line = body[line_start : line_end if line_end != -1 else len(body)]
                polarity = statement_polarity(line, t)
                if polarity == "unclear" and re.match(r"\s*(?:[-*|]|\d+\.)", line):
                    polarity = "affirmative"  # spec bullets and table rows describe the model itself
                heading = next((h for pos, h in reversed(heads) if pos <= m.start()), "(top)")
                prev = out.get(key)
                if prev is None or (polarity == "affirmative" and prev["polarity"] != "affirmative"):
                    out[key] = {
                        "concept": key,
                        "term": t,
                        "polarity": polarity,
                        "where": f"card section '{heading[:60]}'",
                    }
    return sorted(out.values(), key=lambda x: x["concept"])


def canonical_source(readme: str) -> dict | None:
    """'based on the <X> architecture' style statements in the card: the model follows another model's design."""
    m = re.search(
        r"(?i)\b(?:based on|follows|built on|uses)\s+(?:the\s+)?([A-Z][\w.+\- ]{2,60}?)\s+architecture\b", readme or ""
    )
    if not m:
        return None
    return {"name": m.group(1).strip(), "where": "model card statement"}


def comparable_capability(rows: list[dict], repo: str, min_rows: int = 3, min_comparators: int = 2) -> dict:
    """Capability significance only from one publisher table that compares this model with named comparators on
    the same rows (same stated setup). Higher-is-better is assumed and stated; mixed-direction metrics are skipped."""
    stem = _norm(model_stem(repo))
    tables = {}
    for r in rows:
        tables.setdefault(tuple(r["columns"]), []).append(r)
    best = None
    for columns, table in tables.items():
        names = [c for c in columns[1:]]
        ours = next((i for i, c in enumerate(names) if stem and (stem[:6] in _norm(c) or _norm(c) in stem)), None)
        if ours is None or len(names) - 1 < min_comparators:
            continue
        lead, counted = 0, 0
        for r in table:
            if re.search(r"(?i)latency|time|cost|price|error|loss|perplexity|wer", r["benchmark"]):
                continue
            nums = [
                float(x) if re.fullmatch(r"-?\d+(?:\.\d+)?", x.strip().rstrip("%")) else None
                for x in (v.strip().rstrip("%") for v in r["values"])
            ]
            if ours >= len(nums) or nums[ours] is None or sum(n is not None for n in nums) < min_comparators + 1:
                continue
            counted += 1
            lead += nums[ours] >= max(n for n in nums if n is not None)
        if counted >= min_rows and (best is None or lead / counted > best[0]):
            best = (lead / counted, lead, counted, len(names) - 1, columns)
    if not best:
        return {
            "significant": False,
            "summary": "no publisher table comparing this model with named comparators on enough rows",
        }
    share, lead, counted, k, columns = best
    summary = f"leads {lead} of {counted} rows against {k} named comparators in one publisher table (columns: {', '.join(columns[1:6])}); publisher-reported, higher-is-better assumed"
    return {"significant": share >= 0.5, "summary": summary, "lead": lead, "rows": counted, "comparators": k}


def read_arxiv(fetcher: Fetcher, arxiv_id: str, terms: dict, wanted) -> dict:
    doc = {"id": f"arXiv:{arxiv_id}", "arxiv": arxiv_id, "url": f"https://arxiv.org/abs/{arxiv_id}"}
    page = fetcher.get(doc["url"])
    if not page:
        doc["error"] = "abstract page unavailable"
        return doc
    meta = abs_metadata(page["body"])
    doc.update({k: v for k, v in meta.items() if k != "abstract"})
    doc["abstract_sha256"] = hashlib.sha256((meta["abstract"] or "").encode()).hexdigest()
    doc["_abstract"] = meta["abstract"]  # used for classification only; stripped before output
    doc["abs_sha256"], doc["retrieved_at"] = page["sha256"], page["retrieved_at"]
    html = fetcher.get(f"https://arxiv.org/html/{arxiv_id}")
    if html and html["content_type"] in ("text/html", "application/xhtml+xml"):
        sections, captions = html_sections(html["body"])
        if len(sections) > 2:
            doc.update(format="arXiv HTML", full_text_url=html["final_url"], sha256=html["sha256"])
            doc["sections"] = [{"title": s["title"], "anchor": s["anchor"]} for s in sections][:100]
            doc["concepts"] = match_concepts(sections, captions, terms, wanted)
            return doc
    pdf = fetcher.get(f"https://arxiv.org/pdf/{arxiv_id}")
    if pdf and pdf["content_type"] == "application/pdf":
        sections = pdf_sections(pdf["body"])
        doc.update(format="PDF via pdftotext", full_text_url=pdf["final_url"], sha256=pdf["sha256"])
        doc["sections"] = [{"title": s["title"], "page": s["page"]} for s in sections][:100]
        doc["concepts"] = match_concepts(sections, [], terms, wanted)
        return doc
    doc["error"] = "no readable full text (HTML or PDF)"
    return doc


def read_page(fetcher: Fetcher, url: str, terms: dict, wanted, kind: str) -> dict:
    """An official page, GitHub repository README or public PDF: title, headings, concept locators."""
    doc = {"id": url, "url": url, "kind": kind}
    target = url
    gh = re.match(r"https://github\.com/([\w.-]+)/([\w.-]+)/?$", url)
    if gh:
        target = f"https://raw.githubusercontent.com/{gh[1]}/{gh[2]}/HEAD/README.md"
    page = fetcher.get(target)
    if not page:
        doc["error"] = "not retrievable (refused, missing or not allowlisted)"
        return doc
    doc.update(sha256=page["sha256"], retrieved_at=page["retrieved_at"], content_type=page["content_type"])
    if page["content_type"] == "application/pdf":
        sections = pdf_sections(page["body"])
        doc.update(title=(sections[0].get("first_line") if sections else None), format="PDF via pdftotext")
        doc["_abstract"] = sections[0]["text"][:1500] if sections else ""
        doc["sections"] = [{"title": s["title"], "page": s["page"]} for s in sections][:60]
        doc["concepts"] = match_concepts(sections, [], terms, wanted)
    elif gh or page["content_type"] in ("text/plain", "text/markdown"):
        text = page["body"].decode("utf-8", "replace")
        heads = [(m.start(), m[2].strip()) for m in re.finditer(r"^(#{1,4})\s+(.+)$", text, re.M)]
        sections = [
            {"title": h[:160], "anchor": None, "text": text[s : (heads[i + 1][0] if i + 1 < len(heads) else len(text))]}
            for i, (s, h) in enumerate(heads)
        ]
        doc.update(title=heads[0][1][:160] if heads else gh and f"{gh[1]}/{gh[2]}", format="README (Markdown)")
        doc["sections"] = [{"title": s["title"]} for s in sections][:60]
        doc["concepts"] = match_concepts(sections, [], terms, wanted)
    else:
        meta = _Meta()
        meta.feed(page["body"].decode("utf-8", "replace"))
        sections, captions = html_sections(page["body"])
        doc.update(title=(meta.meta.get("og:title") or [sections[0]["title"] if sections else None])[0], format="HTML")
        doc["_abstract"] = (meta.meta.get("og:description") or meta.meta.get("description") or [""])[0]
        doc["sections"] = [{"title": s["title"], "anchor": s["anchor"]} for s in sections][:60]
        doc["concepts"] = match_concepts(sections, captions, terms, wanted)
    return doc


def card_evaluations(readme: str, benchmark_terms: list[str]) -> list[dict]:
    """Publisher-reported evaluation rows from card tables: benchmark (with version text), columns, setup hints.

    Values are kept as the card's strings. Nothing here compares models; setups differ by table.
    """
    rows, header = [], None
    bench = re.compile(r"(?<![A-Za-z])(" + "|".join(re.escape(t) for t in benchmark_terms) + r")(?![A-Za-z])", re.I)
    setup = re.compile(
        r"(\d+\s*-?\s*shot|zero-?shot|few-?shot|\bCoT\b|pass@\d+|maj@\d+|avg@\d+|\bthinking\b|non-thinking|\bv\d+(?:\.\d+)?\b|verified|\b20\d\d\b)",
        re.I,
    )
    for line in (readme or "").splitlines():
        if not line.strip().startswith("|"):
            header = None
            continue
        cells = [re.sub(r"[*_`]|<[^>]+>", "", c).strip() for c in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
            continue
        if header is None:
            header = cells
            continue
        if cells and bench.search(cells[0]):
            rows.append(
                {
                    "benchmark": cells[0][:70],
                    "columns": [h[:40] for h in header][:8],
                    "values": [c[:16] for c in cells[1:9]],
                    "setup_hints": sorted({m.lower() for m in setup.findall(" ".join([cells[0], *header]))}),
                    "source": "model card (publisher-reported)",
                }
            )
    return rows[:40]
