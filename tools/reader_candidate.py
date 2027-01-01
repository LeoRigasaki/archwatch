"""ArchWatch Reader candidate: pinned evidence, offline verification and reproducibility, in one entry point.

  .venv/bin/python tools/reader_candidate.py refresh [--accept]          online: rebuild pinned evidence fixtures
  .venv/bin/python tools/reader_candidate.py fetch-sources               online: checksum-pinned files not stored
  .venv/bin/python tools/reader_candidate.py verify --offline --output build/research/phase-4.4.1
  .venv/bin/python tools/reader_candidate.py fresh-env --output build/research/phase-4.4.1/fresh-env

The suite is the five YAML-rendered MLA/MoE checkpoints (SUITE below). This tool orchestrates the existing Reader
code (specgen.py, catalog.py, graph.py, build.py, review.py and the checks); it is not a separate build system.

Evidence policy (tests/test_real_formats.py enforces it): for MIT/Apache-2.0 checkpoints the configuration, card and
shard index are stored in tests/fixtures/real/<repo>@<revision>/; for other licences only repo_info.json, the tensor
header inventory and sources.json (pinned URL + sha256) are stored, and `fetch-sources` downloads the listed files
into cache/test-fixtures/ after checking each checksum. Modeling code is never stored, imported or executed.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from evidence_status import MissingEvidence

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "real"
DOWNLOADS = ROOT / "cache" / "test-fixtures"
RECORDS = ROOT / "reader" / "checks" / "fixtures"
PERMISSIVE = {"mit", "apache-2.0"}
MAX_BYTES = 32 * 1024 * 1024  # bounded downloads: configs, cards, shard indexes and modeling code only
# A shard index is a tensor-name map, never weight data, but Kimi-K3's runs to tens of megabytes (93 layers of
# routed experts). Only *.index.json files get the larger bound.
MAX_INDEX_BYTES = 128 * 1024 * 1024
SUITE = {
    "zai-org/GLM-4.7-Flash": "7dd20894a642a0aa287e9827cb1a1f7f91386b67",
    "moonshotai/Kimi-K2-Base": "ce72df012259dcc55d945e890f815fe7ef69159c",
    "deepseek-ai/DeepSeek-V3-Base": "afb92e1fa402c2be2a9eb085312bb02e0384d6c7",
    "deepseek-ai/DeepSeek-V2-Lite": "604d5664dddd88a0433dbae533b7fe9472482de0",
    "mistralai/Mistral-Small-4-119B-2603": "a11f36bebf709121056b1dbcc943d1c6afbe494d",
}
# Popular-models waves (build/research/popular): further checkpoints with pinned fixtures, kept apart from SUITE so
# the reviewed 29-model candidate and its verification are unchanged.
POPULAR = {
    "deepseek-ai/DeepSeek-R1": "56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad",
    "deepseek-ai/DeepSeek-V3": "e815299b0bcbac849fa540c768ef21845365c9eb",
    "moonshotai/Kimi-K2-Instruct": "fd1984e2b7a3350dbf7305fe73a4ede25c14de50",
    "meta-llama/Meta-Llama-3-8B-Instruct": "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2",
    "Qwen/Qwen3-30B-A3B": "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39",
    "Qwen/Qwen3-235B-A22B": "8efa61729e24bd65b1d152b5ab5409052aa80e65",
    "Qwen/Qwen3-Coder-30B-A3B-Instruct": "b2cff646eb4bb1d68355c01b18ae02e7cf42d120",
    "microsoft/phi-4": "2db69c1c3e91a05d2c64a3185acfbaf36f744e25",
    "mistralai/Mistral-Small-3.1-24B-Instruct-2503": "6422280d08bb8453a133c022ef110d6fdef41559",
}
# Qualification checkpoints (build/research/popular/wave3): held or not yet admitted model types, pinned so their
# review-only qualification runs from fixtures alone. Never part of a candidate suite; never published from here.
QUALIFICATION = {
    "google/gemma-4-31B-it": "842da3794eaa0b77d5f08bae87a17459d91ff475",
    "google/gemma-4-26B-A4B-it": "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
    "google/gemma-4-E4B-it": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
    "google/gemma-4-E2B-it": "4adf15748de9e1a0097b6274cee9c15836c41c37",
    "google/gemma-4-12B-it": "43c9d014b231474fa7212dbb48a762566c2b255d",
    "google/gemma-3-27b-it": "005ad3404e59d6023443cb575daa05336842228a",
    "google/gemma-3-270m": "9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1",
}
PINNED = {**SUITE, **POPULAR, **QUALIFICATION}
# Phase 6A evidence recovery: catalog checkpoints whose tensor inventories were only available in a local cache, or
# not at all. Pinned at the exact diagram (and, for Kimi-K3.1-Pro, historical profile) revisions. Evidence only: not a suite.
RECOVERY = [
    ("LiquidAI/LFM3-1.7B-Base", "52affabf8b04f9e77dda82287582feff984472a0"),
    ("moonshotai/Kimi-K3", "0352df43ab9ad7b90c37b473adbcdda2d4a7a66b"),
    ("moonshotai/Kimi-K3.1-Pro", "c51ef0766d2cef8b78c972f97710245f9866c939"),
    ("moonshotai/Kimi-K3.1-Pro", "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"),
    # Catalog base models whose config and inventory were read only from a local cache: the same files and shard
    # headers, pinned at the catalog revision so the evidence is portable. Licensed files stay in sources.json.
    ("LiquidAI/LFM2.5-24B-A2B-Base", "9156f24f4a227a259b09011f4e0295aa8f57db01"),
    ("LiquidAI/LFM3-1.7B", "1da06bec6a819da10b54c67e5c90972b46d81871"),
    ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"),
    ("google/gemma-3-1b-pt", "fcf18a2a879aab110ca39f8bffbccd5d49d8eb29"),
    ("google/gemma-4-12B", "1a2c7729392586f5ecddae8807ee2ef741eabb9a"),
    ("meta-llama/Llama-3.1-8B", "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"),
    ("meta-models/Muse-Glimmer-1.5-30B", "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"),
    ("microsoft/Mage-VL", "d88b153285f1633a61b2f693c59c8576693af185"),
    ("microsoft/phi-2", "810d367871c1d460086d9f82db8696f2e0a0fcd0"),
    ("mistralai/Mistral-7B-v0.1", "27d67f1b5f57dc0953326b2601d68371d40ea8da"),
    ("mistralai/Mistral-Large-3-675B-Base-2512", "3123f82420d99a7fc9313b2d69f9a0ab6cb6ab4d"),
    ("nvidia/Nemotron-H-8B-Base-8K", "94ea861e008c2dfced3e8e1302094024077aa04e"),
    ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee"),
    ("zai-org/GLM-4-9B-0414", "645b8482494e31b6b752272bf7f7f273ef0f3caf"),
]


def pins():
    """Every pinned (model, revision) with a fixture folder: the suites, then evidence-only recovery pins."""
    yield from PINNED.items()
    yield from RECOVERY


# Files the ArchWatch pipeline reads for each checkpoint (recorded from pipeline.analyze), plus the native config.
FILES = {
    "zai-org/GLM-4.7-Flash": ["README.md", "config.json", "model.safetensors.index.json"],
    "moonshotai/Kimi-K2-Base": ["README.md", "config.json", "configuration_deepseek.py", "model.safetensors.index.json", "modeling_deepseek.py"],
    "deepseek-ai/DeepSeek-V3-Base": ["README.md", "config.json", "configuration_deepseek.py", "model.safetensors.index.json", "modeling_deepseek.py"],
    "deepseek-ai/DeepSeek-V2-Lite": ["README.md", "config.json", "configuration_deepseek.py", "model.safetensors.index.json", "modeling_deepseek.py"],
    "mistralai/Mistral-Small-4-119B-2603": ["README.md", "config.json", "params.json", "model.safetensors.index.json"],
    "deepseek-ai/DeepSeek-R1": ["README.md", "config.json", "configuration_deepseek.py", "model.safetensors.index.json", "modeling_deepseek.py"],
    "deepseek-ai/DeepSeek-V3": ["README.md", "config.json", "configuration_deepseek.py", "model.safetensors.index.json", "modeling_deepseek.py"],
    "moonshotai/Kimi-K2-Instruct": ["README.md", "config.json", "configuration_deepseek.py", "model.safetensors.index.json", "modeling_deepseek.py"],
    **{m: ["README.md", "config.json", "model.safetensors.index.json"] for m in (
        "meta-llama/Meta-Llama-3-8B-Instruct", "Qwen/Qwen3-30B-A3B", "Qwen/Qwen3-235B-A22B",
        "Qwen/Qwen3-Coder-30B-A3B-Instruct", "microsoft/phi-4", "mistralai/Mistral-Small-3.1-24B-Instruct-2503")},
    "google/gemma-4-31B-it": ["README.md", "config.json", "model.safetensors.index.json"],
    "google/gemma-4-26B-A4B-it": ["README.md", "config.json", "model.safetensors.index.json"],
    "google/gemma-4-E4B-it": ["README.md", "config.json"],
    "google/gemma-4-E2B-it": ["README.md", "config.json"],
    "google/gemma-4-12B-it": ["README.md", "config.json"],
    "google/gemma-3-27b-it": ["README.md", "config.json", "model.safetensors.index.json"],
    "google/gemma-3-270m": ["README.md", "config.json"],
    "LiquidAI/LFM3-1.7B-Base": ["README.md", "config.json", "configuration_lfm3.py", "lfm3_conv.py", "modeling_lfm3.py"],
    "moonshotai/Kimi-K3": ["README.md", "config.json", "configuration_kimi_k3.py", "model.safetensors.index.json", "modeling_kimi_k3.py", "modeling_kimi_linear.py"],
    "moonshotai/Kimi-K3.1-Pro": ["README.md", "config.json", "configuration_kimi_k3.py", "model.safetensors.index.json"],
    "LiquidAI/LFM2.5-24B-A2B-Base": ["README.md", "config.json", "model.safetensors.index.json"],
    "LiquidAI/LFM3-1.7B": ["README.md", "config.json", "configuration_lfm3.py", "modeling_lfm3.py"],
    "Qwen/Qwen3-0.6B-Base": ["README.md", "config.json"],
    "google/gemma-3-1b-pt": ["README.md", "config.json"],
    "google/gemma-4-12B": ["README.md", "config.json"],
    "meta-llama/Llama-3.1-8B": ["README.md", "config.json", "model.safetensors.index.json"],
    "meta-models/Muse-Glimmer-1.5-30B": ["README.md", "config.json", "model.safetensors.index.json"],
    "microsoft/Mage-VL": ["README.md", "config.json", "configuration_mage_vl.py", "model.safetensors.index.json", "modeling_mage_vl.py"],
    "microsoft/phi-2": ["README.md", "config.json", "model.safetensors.index.json"],
    "mistralai/Mistral-7B-v0.1": ["README.md", "config.json", "model.safetensors.index.json"],
    "mistralai/Mistral-Large-3-675B-Base-2512": ["README.md", "params.json"],
    "nvidia/Nemotron-H-8B-Base-8K": ["README.md", "config.json", "configuration_nemotron_h.py", "model.safetensors.index.json", "modeling_nemotron_h.py"],
    "openai/gpt-oss-20b": ["README.md", "config.json", "model.safetensors.index.json"],
    "zai-org/GLM-4-9B-0414": ["README.md", "config.json", "model.safetensors.index.json"],
}  # fmt: skip


def folder(mid, rev):
    return FIXTURES / f"{mid.replace('/', '__')}@{rev}"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def inventory_bytes(tensors: dict) -> bytes:
    """Deterministic, lossless serialization of a header inventory: {name: {dtype, shape}}, sorted."""
    clean = {k: {"dtype": v["dtype"], "shape": list(v["shape"])} for k, v in sorted(tensors.items())}
    return json.dumps(clean, sort_keys=True, separators=(",", ":")).encode()


def stored_name(name):
    return name + ".gz" if name.endswith(".index.json") else name


# ---------------------------------------------------------------- reading evidence (offline)


def read_file(mid, rev, name, *, offline=True):
    """A pinned evidence file: stored in the fixture folder, or listed in sources.json and fetched by checksum."""
    f = folder(mid, rev)
    plain, packed = f / name, f / (name + ".gz")
    if plain.exists():
        return plain.read_bytes()
    if packed.exists():
        return gzip.decompress(packed.read_bytes())
    sources = json.loads((f / "sources.json").read_text()) if (f / "sources.json").exists() else {}
    if name not in sources:
        raise FileNotFoundError(f"{mid}: {name} is neither stored nor listed in sources.json")
    target = DOWNLOADS / f.name / name
    if not target.exists():
        if offline:
            raise MissingEvidence(f"{mid}: {name} must be fetched first (tools/reader_candidate.py fetch-sources)")
        fetch_source(sources[name], target)
    data = target.read_bytes()
    if sha256(data) != sources[name]["sha256"]:
        raise ValueError(f"{mid}: {name} does not match its pinned sha256")
    return data


def config(mid, rev):
    return json.loads(read_file(mid, rev, "config.json"))


def headers(mid, rev):
    return json.loads(gzip.decompress((folder(mid, rev) / "tensors.json.gz").read_bytes()))


def fixture_manifest(mid, rev):
    """Checksums of every stored fixture file (the manifest the offline verification checks)."""
    f = folder(mid, rev)
    return {p.name: sha256(p.read_bytes()) for p in sorted(f.iterdir()) if p.name != "MANIFEST.json"}


# ---------------------------------------------------------------- refreshing evidence (online, explicit)


class _SameHostAuth(urllib.request.HTTPRedirectHandler):
    """Follow redirects, dropping credentials whenever the host changes (a Hub token never leaves huggingface.co)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).hostname != urllib.parse.urlsplit(req.full_url).hostname:
            new.headers.pop("Authorization", None)
            new.unredirected_hdrs.pop("Authorization", None)
        return new


def get(url, limit=MAX_BYTES):
    headers = {"User-Agent": "archwatch-reader-evidence"}
    if urllib.parse.urlsplit(url).hostname == "huggingface.co":
        # Gated repositories: the token huggingface_hub already holds locally, sent to huggingface.co only.
        from huggingface_hub import get_token  # noqa: PLC0415

        if token := get_token():
            headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.build_opener(_SameHostAuth).open(req, timeout=120) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{url}: larger than the {limit}-byte bound")
    return data


def fetch_source(entry, target):
    data = get(entry["url"], MAX_INDEX_BYTES if entry["url"].endswith(".index.json") else MAX_BYTES)
    if sha256(data) != entry["sha256"]:
        raise ValueError(f"{entry['url']}: downloaded bytes do not match the pinned sha256")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def refresh(accept: bool, staging: Path, only=None):
    """Rebuild every fixture from the Hub at its pinned revision into `staging`; report differences; write on --accept."""
    sys.path.insert(0, str(ROOT / "src"))
    from archwatch import hub  # noqa: PLC0415

    report = {}
    for mid, rev in pins():
        if only and mid not in only and f"{mid}@{rev}" not in only:
            continue
        # The file list of the pinned commit itself; repo_info refuses any other resolved sha (no substitution).
        info = hub.repo_info(mid, revision=rev)
        out = staging / folder(mid, rev).name
        out.mkdir(parents=True, exist_ok=True)
        permissive = (info.get("license") or "").lower() in PERMISSIVE
        sources = {}
        for name in FILES[mid]:
            url = f"https://huggingface.co/{mid}/resolve/{rev}/{name}"
            data = get(url, MAX_INDEX_BYTES if name.endswith(".index.json") else MAX_BYTES)
            if permissive and not name.endswith(".py"):
                (out / stored_name(name)).write_bytes(
                    gzip.compress(data, 9, mtime=0) if name.endswith(".index.json") else data
                )
            else:
                sources[name] = {"url": url, "sha256": sha256(data), "bytes": len(data)}
        if sources:
            (out / "sources.json").write_text(json.dumps(sources, indent=1, sort_keys=True) + "\n")
        tensors = hub.safetensors_headers(mid, info=info)  # range requests on each shard header, no weights
        (out / "tensors.json.gz").write_bytes(gzip.compress(inventory_bytes(tensors), 9, mtime=0))
        keep = {
            k: info[k]
            for k in (
                "sha",
                "created_at",
                "last_modified",
                "files",
                "license",
                "license_name",
                "pipeline_tag",
                "tags",
                "base_model",
                "base_model_relation",
            )
            if k in info
        }
        (out / "repo_info.json").write_text(json.dumps(keep, indent=1, sort_keys=True) + "\n")
        old = fixture_manifest(mid, rev) if folder(mid, rev).exists() else {}
        new = {p.name: sha256(p.read_bytes()) for p in sorted(out.iterdir())}
        diff = {
            k: ("added" if k not in old else "removed" if k not in new else "changed")
            for k in set(old) | set(new)
            if old.get(k) != new.get(k)
        }
        report[f"{mid}@{rev}"] = {
            "revision": rev,
            "license": info.get("license"),
            "differences": diff,
            "tensors": len(tensors),
        }
        if accept:
            dest = folder(mid, rev)
            dest.mkdir(parents=True, exist_ok=True)
            for p in out.iterdir():
                target = dest / p.name
                # Never overwrite a shared inventory when refreshing a single revision.
                if target.is_symlink():
                    if target.read_bytes() == p.read_bytes():
                        continue
                    target.unlink()
                shutil.copy2(p, target)
            (dest / "MANIFEST.json").write_text(
                json.dumps(
                    {"checkpoint": f"{mid}@{rev}", "files": fixture_manifest(mid, rev)}, indent=1, sort_keys=True
                )
                + "\n"
            )
    (staging / "evidence-diff.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report, indent=1, sort_keys=True))


def fetch_sources(*, public_only=False):
    for mid, rev in pins():
        if public_only and mid.startswith(("google/gemma-3-", "meta-llama/")):
            print(mid, "omitted from public CI")
            continue
        f = folder(mid, rev)
        if (f / "sources.json").exists():
            for name, entry in json.loads((f / "sources.json").read_text()).items():
                target = DOWNLOADS / f.name / name
                if not target.exists():
                    fetch_source(entry, target)
                # Success is reported only for bytes that match the pinned checksum, cached or just fetched.
                if sha256(target.read_bytes()) != entry["sha256"]:
                    raise SystemExit(
                        f"{mid}: cached {name} does not match its pinned sha256 ({target}); delete it and fetch again"
                    )
                print(mid, name, "ok (sha256 verified)")


def check_manifests():
    """Every stored fixture matches its reviewed manifest (a changed fixture checksum fails)."""
    problems = []
    for mid, rev in pins():
        m = json.loads((folder(mid, rev) / "MANIFEST.json").read_text())
        if m["files"] != fixture_manifest(mid, rev):
            problems.append(f"{mid}: fixture files differ from MANIFEST.json")
    return problems


# ---------------------------------------------------------------- verification and reproducibility (filled in below)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("refresh", help="online: rebuild pinned evidence fixtures and report differences")
    r.add_argument("--accept", action="store_true", help="replace the committed fixtures with the refreshed files")
    r.add_argument("--staging", type=Path, default=ROOT / "build" / "evidence-refresh")
    r.add_argument("--only", action="append", help="refresh only these checkpoints (repeatable)")
    fetch = sub.add_parser("fetch-sources", help="online: download checksum-pinned files listed in sources.json")
    fetch.add_argument("--public-only", action="store_true", help="omit gated checkpoints")
    v = sub.add_parser("verify", help="build and verify the candidate from pinned evidence")
    v.add_argument("--suite", default="mla-moe", choices=["mla-moe", "popular"])
    v.add_argument("--offline", action="store_true", help="block network access for the whole run")
    v.add_argument("--output", type=Path, required=True)
    v.add_argument("--skip-browser", action="store_true")
    v.add_argument("--repeat", type=int, default=2, help="build the YAML and HTML this many times and compare")
    v.add_argument("--reverse-order", action="store_true", help="feed the five specifications in reverse order")
    v.add_argument(
        "--partial",
        action="store_true",
        help="allow an intentional partial run (missing pinned sources): verdict 'partial', omitted checks listed",
    )
    v.add_argument("--baseline", type=Path, help="a reference results/verify.json; any checksum mismatch fails")
    fe = sub.add_parser("fresh-env", help="copy the source tree into an isolated directory and run verify there")
    fe.add_argument("--output", type=Path, required=True)
    fe.add_argument("--skip-browser", action="store_true")
    fe.add_argument("--no-fetch", action="store_true", help="do not fetch the checksum-pinned sources in the copies")
    fe.add_argument(
        "--reuse-env", action="store_true", help="use this interpreter instead of a fresh uv.lock environment"
    )
    fe.add_argument("--baseline", type=Path, help="a reference results/verify.json to compare both runs with")
    q = sub.add_parser("qualify", help="review only: qualify the held Gemma 4 representative from pinned inputs")
    q.add_argument("--output", type=Path, required=True)
    q.add_argument("--offline", action="store_true", help="block network access for the whole run")
    q.add_argument("--skip-browser", action="store_true")
    q.add_argument(
        "--fresh", action="store_true", help="run inside a clean copy of the source tree (no build/, cache/)"
    )
    args = ap.parse_args(argv)
    if args.command == "refresh":
        refresh(args.accept, args.staging, args.only)
    elif args.command == "fetch-sources":
        fetch_sources(public_only=args.public_only)
    elif args.command == "verify":
        from reader_verify import verify  # noqa: PLC0415  (tools/reader_verify.py)

        sys.exit(verify(args))
    elif args.command == "qualify":
        from reader_verify import qualify  # noqa: PLC0415

        sys.exit(qualify(args))
    elif args.command == "fresh-env":
        from reader_verify import fresh_env  # noqa: PLC0415

        sys.exit(fresh_env(args))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()

__all__ = [
    "SUITE",
    "POPULAR",
    "QUALIFICATION",
    "PINNED",
    "RECOVERY",
    "pins",
    "config",
    "headers",
    "read_file",
    "check_manifests",
    "os",
    "subprocess",
]
