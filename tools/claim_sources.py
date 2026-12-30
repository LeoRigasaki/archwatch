"""Collect and read pinned architecture evidence for an owner-requested checkpoint (Phase 6D.3).

  .venv/bin/python tools/onboard.py collect <org/name@sha>     online, bounded: pin every source (needs `pin` first)
  .venv/bin/python tools/onboard.py evidence <org/name@sha>    offline: the per-claim ledger

Sources: the checkpoint's own configuration, card, implementation files at any depth (inference/model.py,
inference/kernel.py), JSON configs those files load, reports in the repository, reports and official GitHub
repositories linked from the README, and the Transformers implementation of its model type. Every source is
pinned to an exact revision (GitHub branches are resolved to a commit) and a sha256; one that cannot be pinned is
recorded as gated, missing, too large, rate limited or unavailable, never silently dropped.

Storage follows the 6C policy. Permissively licensed configs and cards are stored in the fixture folder. Code is
never stored, imported or executed: it is listed with its URL and checksum, cached under cache/test-fixtures/,
and read with `ast` only; the scan result (classes, fields, kernels, line numbers) is stored so the ledger
reproduces offline. PDFs are listed and cached. No weights are downloaded: tensor evidence is the pinned header
inventory written by `pin`.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import socket
import sys
import tempfile
import time
import urllib.error
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools"), str(ROOT / "reader")]

import reader_candidate as rc  # noqa: E402

from archwatch import claims as evidence  # noqa: E402
from archwatch import mechanisms, selection  # noqa: E402

INDEX = "evidence.json"
PREFIX = "evidence--"
MAX_GITHUB_FILES = 80
MAX_CONFIG_BYTES = 1024 * 1024  # an implementation config is small; anything larger is data, not configuration
MAX_TOTAL_BYTES = 160 * 1024 * 1024
TRANSFORMERS = ("huggingface", "transformers")
TRANSIENT = ("unavailable", "rate_limited")  # a retry may succeed: such a collection is never kept


class Unavailable(Exception):
    def __init__(self, status: str, reason: str):
        super().__init__(f"{status}: {reason}")
        self.status, self.reason = status, reason


def fetch(url: str, limit: int = rc.MAX_BYTES) -> bytes:
    """Bounded GET. A Hub token is sent to huggingface.co only (reader_candidate.get); nothing else is sent."""
    try:
        return rc.get(url, limit)
    except urllib.error.HTTPError as error:
        raise Unavailable(http_status(url, error.code, error.headers), f"HTTP {error.code} for {url}") from None
    except ValueError as error:
        if "larger than" in str(error):
            raise Unavailable("too_large", str(error)) from None
        raise
    except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as error:
        raise Unavailable("unavailable", f"{type(error).__name__} for {url}") from None


def http_status(url: str, code: int, headers) -> str:
    """What an HTTP refusal means. Only the Hub gates files: a 401 or 403 from GitHub is a rate limit (its
    unauthenticated API answers 403 once the hourly quota is spent) or another transient refusal, never `gated`."""
    host = urllib.parse.urlsplit(url).hostname or ""
    if code == 404:
        return "missing"
    if code == 429:
        return "rate_limited"
    if code in (401, 403):
        if host == "huggingface.co":
            return "gated"
        remaining = (headers or {}).get("X-RateLimit-Remaining") if headers is not None else None
        return (
            "rate_limited"
            if remaining == "0" or (headers is not None and headers.get("Retry-After"))
            else "unavailable"
        )
    return "unavailable"


def flat(path: str) -> str:
    return PREFIX + path.replace("/", "--")


def is_code(path: str) -> bool:
    return path.endswith(".py")


_GITHUB_MEMO: dict = {}


class Collector:
    def __init__(self, mid, rev, folder, *, get=fetch, transformers_ref="main", cache_name=None):
        self.mid, self.rev, self.folder, self.get = mid, rev, folder, get
        self.cache = rc.DOWNLOADS / (cache_name or folder.name) / "evidence"  # content-addressed by sha256
        self.transformers_ref = transformers_ref
        self.sources, self.links, self.total = [], [], 0
        info = json.loads((folder / "repo_info.json").read_text())
        if info.get("sha") != rev:
            raise ValueError(f"{folder.name}: repo_info.json is for {info.get('sha')}, not {rev}")
        self.info = info
        self.permissive = (info.get("license") or "").lower() in rc.PERMISSIVE

    # ------------------------------------------------------------ one source

    def add(self, *, role, origin, url, path, repo, revision, licence, permissive, store=True):
        entry = {"role": role, "origin": origin, "repo": repo, "revision": revision, "path": path, "url": url,
                 "licence": licence}  # fmt: skip
        try:
            if self.total > MAX_TOTAL_BYTES:
                raise Unavailable("too_large", f"collection budget of {MAX_TOTAL_BYTES} bytes reached")
            data = self.get(url, MAX_CONFIG_BYTES if role.endswith("implementation_config") else rc.MAX_BYTES)
        except Unavailable as error:
            if error.status in TRANSIENT:
                raise  # the whole collection is abandoned; the previous one stays in place
            self.sources.append({**entry, "status": error.status, "reason": error.reason})
            return None
        self.total += len(data)
        entry.update(status="pinned", sha256=evidence.sha256(data), bytes=len(data))
        keep = store and permissive and not is_code(path) and not path.endswith(".pdf")
        pinned = self.folder / rc.stored_name(path)
        if origin == "huggingface" and pinned.is_file() and rc.stored_name(path) == path:
            if evidence.sha256(pinned.read_bytes()) != entry["sha256"]:
                raise ValueError(f"{self.folder.name}: {path} differs from the file `pin` stored for this revision")
            entry["stored"] = path  # already pinned by `pin`; never stored twice
        elif keep:
            name = flat(f"{origin}/{repo}/{path}" if origin != "huggingface" else path)
            (self.folder / name).write_bytes(data)
            entry["stored"] = name
        else:  # code, PDFs and other licences: listed by checksum and cached outside the repository
            target = self.cache / entry["sha256"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            entry["cached"] = True
        if is_code(path):
            entry["scan"] = evidence.scan_code(path, data.decode("utf-8", "replace"))
        self.sources.append(entry)
        return data

    # ------------------------------------------------------------ the checkpoint repository

    def repository(self):
        roles = evidence.repository_roles(self.info["files"])
        licence = self.info.get("license")
        for role in ("config", "card", "implementation", "implementation_config", "report"):
            for path in roles[role]:
                url = f"https://huggingface.co/{self.mid}/resolve/{self.rev}/{path}"
                self.add(role=role, origin="huggingface", url=url, path=path, repo=self.mid, revision=self.rev,
                         licence=licence, permissive=self.permissive)  # fmt: skip

    # ------------------------------------------------------------ README links

    def official(self):
        policy = selection.load_policy(ROOT / "config" / "selection.yaml")
        org = self.mid.split("/")[0].casefold()
        publisher = selection.publisher_of(self.mid, policy)
        names = {n.casefold() for n in policy["publishers"].get(publisher, [])} if publisher else set()
        return names | {org}

    def readme(self):
        stored = next((s for s in self.sources if s["path"] == "README.md" and s["origin"] == "huggingface"), None)
        if not stored or stored["status"] != "pinned":
            return ""
        return self.read(stored).decode("utf-8", "replace")

    def read(self, entry):
        if entry.get("stored"):
            return (self.folder / entry["stored"]).read_bytes()
        return (self.cache / entry["sha256"]).read_bytes()

    def follow_links(self):
        official = self.official()
        for url in evidence.readme_links(self.readme()):
            kind = evidence.classify_link(url, self.mid, self.rev, official)
            if kind is None:
                continue
            self.links.append({"url": url, **kind})
            if kind["kind"] == "code_repository":
                self.github(kind["owner"], kind["name"], role="linked_implementation")

    # ------------------------------------------------------------ GitHub (commit-pinned)

    def github_json(self, path):
        url = f"https://api.github.com/{path}"
        if (url, self.get) not in _GITHUB_MEMO:  # one process asks GitHub once per URL (unauthenticated quota)
            _GITHUB_MEMO[(url, self.get)] = json.loads(self.get(url, rc.MAX_BYTES))
        return _GITHUB_MEMO[(url, self.get)]

    def github(self, owner, name, *, role, ref=None, under=None):
        repo = f"{owner}/{name}"
        try:
            meta = self.github_json(f"repos/{repo}")
            ref = ref or meta["default_branch"]
            sha = self.github_json(f"repos/{repo}/commits/{ref}")["sha"]
            tree = self.github_json(f"repos/{repo}/git/trees/{sha}?recursive=1")
        except Unavailable as error:
            if error.status in TRANSIENT:
                raise
            self.sources.append({"role": role, "origin": "github", "repo": repo, "revision": ref, "path": under or "",
                                 "status": error.status, "reason": error.reason})  # fmt: skip
            return None
        spdx = ((meta.get("license") or {}).get("spdx_id") or "").lower()
        paths = [t["path"] for t in tree.get("tree", []) if t.get("type") == "blob"]
        if under:
            paths = [p for p in paths if p.startswith(under)]
        roles = evidence.repository_roles(paths)
        wanted = [(r, p) for r in ("implementation", "implementation_config", "card", "report") for p in roles[r]]
        if len(wanted) > MAX_GITHUB_FILES:
            self.sources.append({"role": role, "origin": "github", "repo": repo, "revision": sha, "path": under or "",
                                 "status": "too_large",
                                 "reason": f"{len(wanted)} candidate files; the first {MAX_GITHUB_FILES} are pinned"})  # fmt: skip
            wanted = wanted[:MAX_GITHUB_FILES]
        for sub, path in wanted:
            url = f"https://raw.githubusercontent.com/{repo}/{sha}/{path}"
            self.add(role=f"{role}:{sub}", origin="github", url=url, path=path, repo=repo, revision=sha,
                     licence=spdx or None, permissive=spdx in rc.PERMISSIVE)  # fmt: skip
        return sha

    def transformers(self, model_type):
        """The Transformers implementation of the model type (and of its registry alias), commit-pinned."""
        owner, name = TRANSFORMERS
        for mt in dict.fromkeys([model_type, mechanisms.model_type(model_type)]):
            if not mt:
                continue
            under = f"src/transformers/models/{mt}/"
            before = len(self.sources)
            sha = self.github(owner, name, role="transformers", ref=self.transformers_ref, under=under)
            if sha and len(self.sources) == before:
                self.sources.append({"role": "transformers", "origin": "github", "repo": f"{owner}/{name}",
                                     "revision": sha, "path": under, "status": "missing",
                                     "reason": f"Transformers has no implementation for model_type {mt} at {sha}"})  # fmt: skip

    # ------------------------------------------------------------ everything

    def run(self):
        self.repository()
        self.follow_links()
        cfg = next((s for s in self.sources if s["path"] == "config.json" and s["status"] == "pinned"), None)
        model_type = json.loads(self.read(cfg)).get("model_type") if cfg else None
        if model_type:
            self.transformers(model_type)
        index = {
            "checkpoint": f"{self.mid}@{self.rev}",
            "sources": sorted(self.sources, key=lambda s: (s["origin"], s["repo"], s["path"], s["role"])),
            "links": self.links,
        }
        (self.folder / INDEX).write_text(json.dumps(index, indent=1, sort_keys=True) + "\n")
        manifest(self.folder)
        return index


def manifest(folder):
    files = {p.name: rc.sha256(p.read_bytes()) for p in sorted(folder.iterdir()) if p.name != "MANIFEST.json"}
    checkpoint = json.loads((folder / "MANIFEST.json").read_text())["checkpoint"]
    (folder / "MANIFEST.json").write_text(json.dumps({"checkpoint": checkpoint, "files": files}, indent=1,
                                                     sort_keys=True) + "\n")  # fmt: skip


def verify_manifest(folder):
    """Every file in the folder is listed in MANIFEST.json with its sha256, and nothing listed is absent."""
    manifest = json.loads((folder / "MANIFEST.json").read_text())
    actual = {p.name: rc.sha256(p.read_bytes()) for p in sorted(folder.iterdir()) if p.name != "MANIFEST.json"}
    if manifest["files"] != actual:
        changed = sorted(
            set(manifest["files"]) ^ set(actual) | {k for k in actual if manifest["files"].get(k) != actual[k]}
        )
        raise ValueError(f"{folder.name}: files differ from MANIFEST.json: {changed}")
    return manifest


def validate(mid, rev, folder, cache):
    """A complete collection: manifest, index, every stored and cached source and every scan check out."""
    verify_manifest(folder)
    index = load(mid, rev, folder)
    for s in index["sources"]:
        if s["status"] in TRANSIENT:
            raise ValueError(f"{folder.name}: {s['path']} is {s['status']}; collect again later")
        if s["status"] != "pinned":
            continue
        if not s.get("stored"):
            target = cache / s["sha256"]
            if not target.exists() or evidence.sha256(target.read_bytes()) != s["sha256"]:
                raise ValueError(f"{folder.name}: cached {s['path']} is absent or does not match its sha256")
        if is_code(s["path"]) and "scan" not in s:
            raise ValueError(f"{folder.name}: {s['path']} has no stored scan")
    config = next((s for s in index["sources"] if s["origin"] == "huggingface" and s["path"] == "config.json"), None)
    if config and config["status"] == "pinned":
        data = (
            (folder / config["stored"]).read_bytes()
            if config.get("stored")
            else (cache / config["sha256"]).read_bytes()
        )
        if not isinstance(json.loads(data), dict):
            raise ValueError(f"{folder.name}: config.json is not a JSON object")
    return index


def collect(mid, rev, folder, *, replace=False, **kwargs):
    """Collect into a staging copy, validate it completely, then swap it in. Until the swap, and whenever anything
    fails (network, checksum, invalid content, interruption), the previous collection is left exactly as it was."""
    if (folder / INDEX).exists() and not replace:
        raise ValueError(f"{folder.name}: evidence already collected; pass --replace to collect again")
    verify_manifest(folder)  # the pinned base evidence (repo_info, tensors, config) is intact before anything else
    staging = Path(tempfile.mkdtemp(prefix=f".collect-{os.getpid()}-", dir=folder.parent))
    try:
        for path in folder.iterdir():
            if path.name != INDEX and not path.name.startswith(PREFIX):
                shutil.copy2(path, staging / path.name)
        collector = Collector(mid, rev, staging, cache_name=folder.name, **kwargs)
        index = collector.run()
        validate(mid, rev, staging, collector.cache)
        swap(folder, staging)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return index


def swap(folder, staging):
    """Replace `folder` with the validated `staging` folder; on any failure the original is put back."""
    backup = folder.with_name(f".previous-{os.getpid()}-{time.monotonic_ns()}-{folder.name[:40]}")
    os.replace(folder, backup)
    try:
        os.replace(staging, folder)
    except BaseException:
        os.replace(backup, folder)
        raise
    shutil.rmtree(backup)


def rescan(mid, rev, folder):
    """Offline: re-parse every pinned code source from its checksum-verified cache with the current scanner, then
    swap the updated index in through the same staging and validation as a collection. No request is made."""
    verify_manifest(folder)
    index = load(mid, rev, folder)
    cache = rc.DOWNLOADS / folder.name / "evidence"
    for s in index["sources"]:
        if s["status"] == "pinned" and is_code(s["path"]):
            data = (cache / s["sha256"]).read_bytes() if (cache / s["sha256"]).exists() else None
            if data is None or evidence.sha256(data) != s["sha256"]:
                raise ValueError(f"{folder.name}: cached {s['path']} is absent or changed; collect again instead")
            s["scan"] = evidence.scan_code(s["path"], data.decode("utf-8", "replace"))
    staging = Path(tempfile.mkdtemp(prefix=f".collect-{os.getpid()}-", dir=folder.parent))
    try:
        for path in folder.iterdir():
            shutil.copy2(path, staging / path.name)
        (staging / INDEX).write_text(json.dumps(index, indent=1, sort_keys=True) + "\n")
        manifest(staging)
        validate(mid, rev, staging, cache)
        swap(folder, staging)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return index


# ---------------------------------------------------------------- offline: the ledger


def load(mid, rev, folder):
    """The pinned evidence index, checked: right checkpoint, every stored file matching its checksum."""
    path = folder / INDEX
    if not path.exists():
        raise FileNotFoundError(f"{folder.name}: no collected evidence (tools/onboard.py collect {mid}@{rev})")
    verify_manifest(folder)  # tensors.json.gz, repo_info.json and every stored file are exactly as pinned
    index = json.loads(path.read_text())
    if index["checkpoint"] != f"{mid}@{rev}":
        raise ValueError(f"{folder.name}: evidence index is for {index['checkpoint']}, not {mid}@{rev} (stale)")
    for s in index["sources"]:
        if s.get("stored") and evidence.sha256((folder / s["stored"]).read_bytes()) != s["sha256"]:
            raise ValueError(f"{folder.name}: {s['stored']} does not match its pinned sha256")
    return index


def cached_text(folder, entry):
    """Text of a pinned source: stored, or cached and checksum-verified; None when the cache is empty."""
    if entry.get("stored"):
        return (folder / entry["stored"]).read_text()
    target = rc.DOWNLOADS / folder.name / "evidence" / entry["sha256"]
    if not target.exists():
        return None
    data = target.read_bytes()
    if evidence.sha256(data) != entry["sha256"]:
        raise ValueError(f"{folder.name}: cached {entry['path']} does not match its pinned sha256")
    return data.decode("utf-8", "replace")


def build_ledger(mid, rev, folder, record):
    index = load(mid, rev, folder)
    pinned = [s for s in index["sources"] if s["status"] == "pinned"]
    unavailable = [{k: s.get(k) for k in ("role", "repo", "path", "status", "reason")}
                   for s in index["sources"] if s["status"] != "pinned"]  # fmt: skip
    config_entry = next((s for s in pinned if s["origin"] == "huggingface" and s["path"] == "config.json"), None)
    sources = {}
    if config_entry:
        sources["config"] = {"path": "config.json", "sha256": config_entry["sha256"],
                             "text": cached_text(folder, config_entry) or ""}  # fmt: skip
    configs = {}
    for s in pinned:
        if s["role"].endswith("implementation_config"):
            text = cached_text(folder, s)
            try:
                configs[(s["repo"], s["path"])] = (json.loads(text) if text else None, s, text)
            except json.JSONDecodeError:
                continue
    inventory = json.loads(gzip.decompress((folder / "tensors.json.gz").read_bytes()))
    facts = {k: v["value"] for k, v in record["facts"].items()}
    tensors, relations = evidence.tensor_measurements(inventory, facts)
    keys = evidence.config_keys(record)
    implementation, elsewhere = [], []
    for (repo, path), (cfg, entry, text) in sorted(configs.items()):
        same_repo = [x for x in pinned if x.get("scan") and x["repo"] == repo]
        for bound in evidence.bind_configs({path: cfg}, [x["scan"] for x in same_repo]):
            code = next(x["sha256"] for x in same_repo if x["path"] == bound["code"])
            item = {**bound, "repo": repo, "sha256": entry["sha256"], "code_sha256": code, "text": text,
                    "facts": evidence.implementation_facts(cfg, keys)}  # fmt: skip
            # A repository may ship configs for several models (DeepSeek-V3's own Hub repository has 16B, 236B,
            # 671B and V3.1 configs). A config is attributed to this checkpoint only when it agrees with every
            # tensor measurement it overlaps; the others are recorded as describing another model, not counted.
            disagree = evidence.disagreements(item["facts"], tensors)
            if disagree or not evidence.overlaps(item["facts"], tensors):
                elsewhere.append({"repo": repo, "path": path, "sha256": entry["sha256"],
                                  "reason": "; ".join(disagree) or "states no fact the tensors measure"})  # fmt: skip
            else:
                implementation.append(item)
    claims = evidence.ledger(record=record, sources=sources, tensors=tensors, implementation=implementation,
                             unavailable=unavailable)  # fmt: skip
    readers = evidence.config_readers([(s["repo"], s["scan"], s["sha256"]) for s in pinned if s.get("scan")])
    for field, claim in claims.items():
        for e in claim["evidence"]:
            for loc in e.get("location", []):
                leaf = str(loc["key"]).rsplit(".", 1)[-1]  # code reads the leaf: config.hidden_size
                if e["group"] == "config" and loc["line"] is not None and leaf in readers:
                    loc["read_by"] = readers[leaf]
    return {
        "checkpoint": index["checkpoint"],
        "summary": evidence.summary(claims),
        "claims": claims,
        "tensor_relations": relations,
        "tensor_issues": evidence.tensor_issues(relations),
        "implementation": {
            "files": sorted({(s["repo"], s["path"]) for s in pinned if s.get("scan")}),
            "kernels": [
                {"repo": s["repo"], "file": s["path"], "sha256": s["sha256"], **k}
                for s in pinned
                if s.get("scan")
                for k in s["scan"]["kernels"]
            ],  # fmt: skip
            "bound_configs": [{k: b[k] for k in ("repo", "path", "code", "class")} for b in implementation],
            "configs_for_other_models": elsewhere,
        },
        "reports": [s for s in index["links"] if s["kind"] == "report"]
        + [{"repo": s["repo"], "path": s["path"], "sha256": s["sha256"]} for s in pinned if s["role"] == "report"],
        "unavailable": unavailable,
    }
