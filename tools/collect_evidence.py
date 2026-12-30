"""Collect pinned metadata for existing checkpoints. Never execute downloaded files."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import sys
import tempfile
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import coverage_audit as audit
import reader_candidate as rc
import release
import wave4

import release_policy
from archwatch import extract, hub, weights
from archwatch.pipeline import native_expert_bits_of
from semantics import layer_view, reuse_map

ROOT = audit.ROOT
LOCK = ROOT / "docs/evidence-6c.json"
STORE = ROOT / "cache/evidence-6c"
REV = r"[0-9a-f]{40}"
INDEX = "model.safetensors.index.json"
SHARDS = "_shards.json"
GATE = "streammind_gate.safetensors"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unique(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError("Duplicate JSON key")
        obj[k] = v
    return obj


def parse(data):
    return json.loads(data, object_pairs_hook=unique)


def reviewed():
    with (ROOT / "docs/architecture-coverage-46.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    release_policy.check_replay_membership(r["model"] for r in rows)
    for row in rows:
        if not re.fullmatch(REV, row["revision"]):
            raise ValueError("Unpinned revision")
    return {(r["model"], r["revision"]): r for r in rows}


def plan(report, rows):
    """A discovery row is a request, never a source URL or publication decision."""
    seen = set()
    selected = []
    held = []
    for row in report["current"]["assessments"]:
        mid, rev = row["id"], row.get("revision")
        if not isinstance(mid, str) or not isinstance(rev, str) or not re.fullmatch(REV, rev):
            held.append(dict(reason="invalid identity"))
            continue
        key = mid, rev
        if key in seen:
            continue
        seen.add(key)
        if key in rows:
            selected.append(key)
        else:
            held.append(dict(id=mid, revision=rev, reason="unreviewed checkpoint"))
    return sorted(selected), held


def code_urls(row):
    urls = set()
    for source in row["implementation_urls"].split():
        url = source.partition("#")[0]
        mid, rev = row["model"], row["revision"]
        if re.fullmatch(
            r"https://github\.com/huggingface/transformers/blob/" + REV + r"/src/transformers/models/\w+/\w+\.py", url
        ):
            url = url.replace("github.com", "raw.githubusercontent.com").replace("/blob/", "/")
        elif re.fullmatch(re.escape(f"https://huggingface.co/{mid}/blob/{rev}/") + r"\w+\.py", url):
            url = url.replace("/blob/", "/resolve/")
        else:
            raise ValueError(f"Unexpected code source for {mid}")
        urls.add(url)
    return sorted(urls)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)


def code_bytes(row, url, fetch):
    local = audit.CACHE / row["model"].replace("/", "__") / row["revision"] / url.split("/")[-1]
    if url.startswith("https://huggingface.co/") and local.is_file():
        return local.read_bytes()
    if not fetch:
        raise FileNotFoundError(url)
    return rc.get(url)


def location(row):
    slug = row["model"].replace("/", "__")
    rev = row["revision"]
    return audit.CACHE / slug / rev, rc.folder(row["model"], rev), ROOT / "reader/checks/fixtures/hybrid" / slug


def fixture(row, name):
    _, folder, hybrid = location(row)
    if row["yaml"] == "hybrid":
        folder = hybrid
    if name == "_tensors.json" and row["yaml"] != "hybrid":
        name = "tensors.json"
    if (folder / name).is_file():
        return (folder / name).read_bytes()
    if (folder / (name + ".gz")).is_file():
        return gzip.decompress((folder / (name + ".gz")).read_bytes())


def shard_list(info):
    # An indexed HF export may also ship a redundant consolidated native export.
    shards = sorted(s for s in info["files"] if s.endswith(".safetensors") and "/" not in s)
    if INDEX in info["files"]:
        shards = [s for s in shards if not s.startswith("consolidated")]
    return json.dumps(shards).encode()


def metadata(row):
    if row["yaml"] == "hybrid":
        return None
    folder = location(row)[1]
    manifest = parse((folder / "MANIFEST.json").read_bytes())
    raw = (folder / "repo_info.json").read_bytes()
    if (
        manifest["checkpoint"] != row["model"] + "@" + row["revision"]
        or digest(raw) != manifest["files"]["repo_info.json"]
    ):
        raise ValueError("Stale repository metadata")
    info = parse(raw)
    if info["sha"] != row["revision"]:
        raise ValueError("Wrong revision")
    return info


def read_source(row, name, fetch):
    local, folder, _ = location(row)
    downloaded = rc.DOWNLOADS / folder.name / name
    if downloaded.is_file():
        return downloaded.read_bytes()
    if (local / name).is_file():
        return (local / name).read_bytes()
    if name == SHARDS:
        info = metadata(row)
        if info:
            return shard_list(info)
        if fetch:
            raw = parse(rc.get(f"https://huggingface.co/api/models/{row['model']}/revision/{row['revision']}"))
            if raw["sha"] != row["revision"]:
                raise ValueError("Wrong revision")
            return shard_list({"files": [f["rfilename"] for f in raw["siblings"]]})
    if fetch and name in ("config.json", "params.json", "README.md", INDEX):
        return rc.get(
            f"https://huggingface.co/{row['model']}/resolve/{row['revision']}/{name}",
            rc.MAX_INDEX_BYTES if name == INDEX else rc.MAX_BYTES,
        )
    raise FileNotFoundError(name)


def blob(sha):
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise ValueError("Invalid digest")
    return STORE / "blobs" / sha


def retrieve(row, key, fetch):
    if key == GATE:
        if not fetch:
            raise FileNotFoundError(GATE)
        header = hub._header(row["model"], GATE, row["revision"])
        return json.dumps(
            {k: {"dtype": v["dtype"], "shape": v["shape"]} for k, v in header.items()}, sort_keys=True
        ).encode()
    if key.startswith("https:"):
        return code_bytes(row, key, fetch)
    return read_source(row, key, fetch)


def replay_files(row, files, *, collect=False, fetch=False):
    keys = set(files)
    if len(keys & {"config.json", "params.json"}) != 1 or SHARDS not in keys:
        raise ValueError("Missing or ambiguous configuration or shard manifest")
    if row["model"] == "microsoft/Mage-VL":
        if GATE not in keys:
            raise ValueError("Missing separate gate header")
        keys.remove(GATE)
    if keys - {"config.json", "params.json", INDEX, SHARDS} != {"README.md", "_tensors.json", *code_urls(row)}:
        raise ValueError("Incomplete evidence lock")
    info = metadata(row)
    if (INDEX in files) != (info is None or INDEX in info["files"]):
        raise ValueError("Weight index required or unexpected")
    if info and digest(shard_list(info)) != files[SHARDS]:
        raise ValueError("Stale shard metadata")
    result = {}
    for key, sha in files.items():
        raw = None if key.startswith("https:") or key in (GATE, SHARDS) else fixture(row, key)
        target = blob(sha)
        if raw is None:
            if collect and not target.exists():
                raw = retrieve(row, key, fetch)
                if not raw or digest(raw) != sha:
                    raise ValueError(f"Stale source {key}")
                save(target, raw)
            else:
                raw = target.read_bytes()
        if not raw or digest(raw) != sha:
            raise ValueError(f"Corrupt artifact {key}")
        if key == "_tensors.json" and sha != row["headers_sha256"]:
            raise ValueError("Inventory checksum")
        if key in ("config.json", "params.json") and sha != row["config_sha256"]:
            raise ValueError("Config checksum")
        if key in (GATE, INDEX, SHARDS, "config.json", "params.json", "_tensors.json"):
            result[key] = parse(raw)
    return result


def check_index(data, headers):
    listed = data[SHARDS]
    shards = set(listed)
    if len(shards) != len(listed):
        raise ValueError("Repeated shard")
    if INDEX in data:
        mapping = data[INDEX]["weight_map"]
        gate = data.get(GATE, {})
        if gate.keys() & mapping.keys() or mapping.keys() | gate.keys() != headers.keys():
            raise ValueError("Index mismatch")
        if any(headers[k] != v for k, v in gate.items()):
            raise ValueError("Gate header mismatch")
        if set(mapping.values()) | ({GATE} if gate else set()) != shards:
            raise ValueError("Shard mismatch")
    elif GATE in data:
        raise ValueError("Missing main index")
    if not shards or any(not re.fullmatch(r"[\w.-]+\.safetensors", s) for s in shards):
        raise ValueError("Invalid shard list")
    return len(shards)


@lru_cache
def window_rules():
    records = audit.load(ROOT / "reader/evidence/implementations.yaml")["implementations"]
    return {
        r["url"]: r["facts"]["kv_cache_window"]["value"]
        for r in records.values()
        if "kv_cache_window" in r.get("facts", {})
    }


def cache_math(f, subtract_current):
    """Recompute the Reader's reference byte convention, separately from runtime claims."""
    kinds = f["layer_types"]
    shared = reuse_map(f)
    grow = fixed = local = 0
    for i, k in enumerate(kinds):
        if i in shared:
            continue
        if k in ("full_attention", "sliding_attention"):
            view = layer_view(f, k)
            amount = 4 * view["head_dim"] * view["num_kv_heads"]
            if k == "sliding_attention":
                local += amount
            else:
                grow += amount
        elif k in ("full_attention_mla", "gated_dsa_mla"):
            if f["model_type"] == "kimi_linear":
                grow += 2 * f["num_kv_heads"] * (f["head_dim"] + f["v_head_dim"])
            else:
                grow += 2 * (f["mla_kv_lora_rank"] + f["mla_qk_rope_head_dim"])
                if k == "gated_dsa_mla":
                    grow += 2 * f["dsa_index_head_dim"]
        elif k == "linear_attention":
            heads = f["linear_num_value_heads"]
            key, value = f["linear_key_head_dim"], f["linear_value_head_dim"]
            fixed += 4 * heads * key * value + 2 * f["linear_conv_kernel"] * (
                2 * f["linear_num_key_heads"] * key + heads * value
            )
        elif k == "kda_linear":
            heads, width = f["linear_attn_num_heads"], f["linear_attn_head_dim"]
            # Base K3 keeps only the prior samples. The hybrid Kimi-Linear profile pads to kernel length.
            history = f["linear_attn_conv_kernel"] - int(f["model_type"] != "kimi_linear")
            fixed += heads * width * (4 * width + 6 * history)
        elif k == "short_conv":
            fixed += 2 * f["hidden_size"] * f["short_conv_kernel"]
        elif k == "mamba2":
            width = f["mamba_num_heads"] * f["mamba_head_dim"]
            fixed += 4 * width * f["mamba_state_size"] + 2 * f["mamba_conv_kernel"] * (
                width + 2 * f["mamba_groups"] * f["mamba_state_size"]
            )
        elif k != "mlp":
            raise ValueError("Unsupported cache operation")
    window = f["sliding_window"] - int(subtract_current) if local else 0
    return dict(grow=grow, fixed=fixed, window=window, window_full=local * window)


def validate(row, data, page):
    if page["source_commit"] != row["revision"]:
        raise ValueError("Reader revision mismatch")
    c = data.get("config.json") or data["params.json"]
    h = data["_tensors.json"]
    shards = check_index(data, h)
    facts = extract.extract_mistral_params(c)[0] if "params.json" in data else extract.extract(c)
    f = {k: v[0] for k, v in facts.items()}
    for k in (
        "num_layers",
        "hidden_size",
        "head_dim",
        "num_attention_heads",
        "num_kv_heads",
        "vocab_size",
        "moe_num_experts",
        "moe_active_experts",
    ):
        val = row["layers" if k == "num_layers" else k]
        if val and int(val) != f[k]:
            raise ValueError("Dimension mismatch " + k)
    if page["id"] != row["model"] or f["layer_types"] != page["layers"] or len(page["layers"]) != f["num_layers"]:
        raise ValueError("Layer order")
    opts = dict(
        quant_bits=f.get("_quant_bits"), native_expert_bits=native_expert_bits_of(c), num_layers=f["num_layers"]
    )
    counts = weights.count(h, **opts)
    shape = weights.shape_facts(h, **opts)
    if (shape["hidden_size"], shape["vocab_rows"]) != (f["hidden_size"], f["vocab_size"]):
        raise ValueError("Embedding shape")
    active = weights.active_params(counts, f.get("moe_num_experts"), f.get("moe_active_experts"))
    params = page["params"]
    actual = (counts["total"], counts["headline_total"], counts["mtp_params"], active and active["active"])
    wanted = (int(row["stored"]), params["total"], params.get("mtp") or 0, params.get("active"))
    if params["total"] != int(row["params"]) or actual[2] != int(row["mtp"]):
        raise ValueError("Stale count baseline")
    if actual != wanted:
        raise ValueError(f"Parameters {actual} vs {wanted}")
    if active and row["yaml"] != "hybrid" and active["text_active_non_embedding"] != params["active_non_embedding"]:
        raise ValueError("Non-embedding active mismatch")
    rules = {window_rules()[u] for u in row["implementation_urls"].split() if u in window_rules()}
    if len(rules) > 1 or rules - {"sliding_window_minus_one", "sliding_window"}:
        raise ValueError("Conflicting window policy")
    expected = cache_math(f, "sliding_window_minus_one" in rules)
    observed = {k: page["cache"][k] for k in expected}
    if observed != expected:
        raise ValueError(f"Cache {expected} vs {observed}")
    for runtime in page["cache"].get("runtimes", []):
        representation = runtime["representation"]
        if representation in ("kv", "mla_latent"):
            growth = expected["grow"]
        elif representation in ("expanded_kv", "expanded_kv_padded"):
            value = f["head_dim"] if representation.endswith("padded") else f["v_head_dim"]
            growth = 2 * f["num_layers"] * f["num_attention_heads"] * (f["head_dim"] + value)
        else:
            raise ValueError("Unknown runtime")
        if runtime["grow"] != growth:
            raise ValueError("Runtime growth mismatch")
        if expected["window"] and (
            runtime["window"] != expected["window"]
            or runtime["windowed"] * runtime["window"] != expected["window_full"]
        ):
            raise ValueError("Runtime window mismatch")
    return dict(
        shards=shards,
        tensors=len(h),
        stored=actual[0],
        total=actual[1],
        mtp=actual[2],
        active=actual[-1],
        layers=f["num_layers"],
        cache=expected,
        fields={
            "dimensions": "config",
            "layer_order": "config",
            "parameters": "inventory",
            "cache": "reference convention",
        },
    )


def run(mode, report=None, fetch=False):
    rows = reviewed()
    lock = parse(LOCK.read_bytes())
    if set(lock) != {"@".join(k) for k in rows}:
        raise ValueError("Evidence lock membership mismatch")
    selected, held = plan(report, rows) if report is not None else (sorted(rows), [])
    if not selected:
        return dict(checkpoints={}, held=held)
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        with redirect_stdout(sys.stderr):
            wave4.generate(SimpleNamespace(out=out, hybrids_only=False), production=True)
        pages = {m["id"]: m for m in release.verify(out / "site")}
    results = {}
    for key in selected:
        mid, rev = key
        row = rows[key]
        identity = "@".join(key)
        try:
            data = replay_files(row, lock[identity], collect=mode == "collect", fetch=fetch)
            results[identity] = dict(**validate(row, data, pages[mid]), implementation=row["code"], revision=rev)
        except Exception as exc:
            exc.add_note(f"Evidence checkpoint {identity}")
            raise
        del data
    return dict(checkpoints=results, held=held)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["collect", "verify"])
    parser.add_argument(
        "--fetch", action="store_true", help="allow retrieval of missing locked metadata during collection"
    )
    parser.add_argument("--report", type=Path, help="filter to exact revisions in a discovery report")
    args = parser.parse_args()
    if args.fetch and args.mode != "collect":
        parser.error("verification is offline")
    if args.mode == "collect":
        STORE.mkdir(mode=0o700, parents=True, exist_ok=True)
        STORE.chmod(0o700)
    result = run(args.mode, parse(args.report.read_bytes()) if args.report else None, args.fetch)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
