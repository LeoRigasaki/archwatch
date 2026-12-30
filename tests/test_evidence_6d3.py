"""Phase 6D.3: pinned, per-claim architecture evidence. DeepSeek-V3.2 is the acceptance case."""

import gzip
import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "reader")]

import claim_sources as ce  # noqa: E402
import onboard  # noqa: E402
import reader_candidate as rc  # noqa: E402

from archwatch import claims as evidence  # noqa: E402
from archwatch import mechanisms  # noqa: E402

V32 = ("deepseek-ai/DeepSeek-V3.2", "a7e62ac04ecb2c0a54d736dc46601c5606cf10a6")
V3 = ("deepseek-ai/DeepSeek-V3", "e815299b0bcbac849fa540c768ef21845365c9eb")
QWEN = ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd")
REV = "1" * 40
SHA = "c" * 40


# ---------------------------------------------------------------- README links


@pytest.mark.parametrize("url,expected", [
    ("https://arxiv.org/abs/2412.19437v2", {"kind": "report", "id": "2412.19437"}),
    ("https://arxiv.org/pdf/2412.19437", {"kind": "report", "id": "2412.19437"}),
    ("https://huggingface.co/lab/Model/blob/main/assets/paper.pdf",
     {"kind": "repository_file", "path": "assets/paper.pdf", "revision": REV, "linked_revision": "main"}),
    ("https://huggingface.co/other/Model/blob/main/paper.pdf", None),  # another repository is not this evidence
    ("https://github.com/lab/Model-Code", {"kind": "code_repository", "owner": "lab", "name": "Model-Code"}),
    ("https://github.com/Lab/Model-Code.git", {"kind": "code_repository", "owner": "Lab", "name": "Model-Code"}),
    ("https://github.com/lab/Model/blob/main/figures/logo.svg?raw=true", None),
    ("https://github.com/lab/Model/issues", None),
    ("https://github.com/someone/fork", {"kind": "not_followed", "owner": "someone"}),
    ("https://discord.gg/abc", None),
    ("https://img.shields.io/badge/x", None),
])  # fmt: skip
def test_readme_links_are_classified_and_repinned(url, expected):
    got = evidence.classify_link(url, "lab/Model", REV, {"lab"})
    if expected is None:
        assert got is None
    else:
        assert {k: got[k] for k in expected} == expected


def test_readme_links_are_extracted_once_in_order():
    text = "See [paper](https://arxiv.org/abs/1.2) and https://github.com/lab/x. Again [x](https://github.com/lab/x)"
    assert evidence.readme_links(text) == ["https://arxiv.org/abs/1.2", "https://github.com/lab/x"]


def test_repository_files_get_evidence_roles():
    roles = evidence.repository_roles([
        "config.json", "README.md", "inference/model.py", "inference/kernel.py", "inference/config_671B.json",
        "encoding/test_encoding.py", "tests/test_model.py", "encoding/test_input.json", "tokenizer_config.json",
        "assets/olympiad_cases/submissions.json", "assets/paper.pdf", "model.safetensors.index.json",
        "modeling_x.py", "generation_config.json",
    ])  # fmt: skip
    assert roles["implementation"] == ["inference/kernel.py", "inference/model.py", "modeling_x.py"]
    assert roles["implementation_config"] == ["inference/config_671B.json"]
    assert roles["report"] == ["assets/paper.pdf"] and roles["config"] == ["config.json"]


# ---------------------------------------------------------------- code is read, never run

HOSTILE = """
import os
open(MARKER, "w").write("ran")
raise SystemExit("executed")

from dataclasses import dataclass

@dataclass
class ModelArgs:
    dim: int = 2048
    n_heads: int = 16
    index_topk: int = 2048

@tilelang.jit(out_idx=[-1])
def fp8_index(q, k):
    return q

class Indexer(nn.Module):
    def __init__(self, args):
        self.topk = args.index_topk
        self.heads = self.config.n_heads
"""


def test_code_is_parsed_never_executed(tmp_path):
    marker = tmp_path / "ran"
    scan = evidence.scan_code("inference/model.py", HOSTILE.replace("MARKER", repr(str(marker))))
    assert not marker.exists() and "inference.model" not in sys.modules
    assert scan["error"] is None
    line = {text.strip(): i for i, text in enumerate(HOSTILE.splitlines(), 1)}
    assert scan["fields"]["ModelArgs"]["index_topk"] == {"line": line["index_topk: int = 2048"], "default": 2048}
    assert [k["name"] for k in scan["kernels"]] == ["fp8_index"]
    assert scan["reads"] == {"index_topk": line["self.topk = args.index_topk"],
                             "n_heads": line["self.heads = self.config.n_heads"]}  # fmt: skip
    assert [c["name"] for c in scan["classes"]] == ["ModelArgs", "Indexer"]


def test_unparsable_code_is_reported_not_fatal():
    assert evidence.scan_code("x.py", "def (:\n")["error"].startswith("SyntaxError")


def test_the_generic_collector_names_no_model():
    for path in (ROOT / "src/archwatch/claims.py", ROOT / "tools/claim_sources.py"):
        code = "\n".join(line for line in path.read_text().splitlines() if not line.lstrip().startswith("#")).casefold()
        for word in ("deepseek-v3", "v3.2", "index_topk", "kv_lora_rank", "qwen3", "indexer."):
            assert word not in code.split('"""', 2)[-1], f"{path.name} hard-codes {word}"


# ---------------------------------------------------------------- collection with a fake network


class FakeHub:
    """Serves an in-memory checkpoint, GitHub and Transformers; anything else is missing."""

    def __init__(self, files, *, gated=(), large=(), github=None, transformers=None):
        self.files, self.gated, self.large, self.calls = files, set(gated), set(large), []
        self.github = github or {}
        self.transformers = transformers

    def __call__(self, url, limit):
        self.calls.append(url)
        if any(g in url for g in self.gated):
            raise ce.Unavailable("gated", f"HTTP 401 for {url}")
        if any(g in url for g in self.large):
            raise ce.Unavailable("too_large", f"{url}: larger than the {limit}-byte bound")
        prefix = f"https://huggingface.co/lab/Model/resolve/{REV}/"
        if url.startswith(prefix) and url[len(prefix) :] in self.files:
            data = self.files[url[len(prefix) :]]
        elif url.startswith("https://api.github.com/repos/"):
            data = json.dumps(self.api(url.removeprefix("https://api.github.com/repos/"))).encode()
        elif url.startswith("https://raw.githubusercontent.com/"):
            repo_sha, path = url.removeprefix("https://raw.githubusercontent.com/").split("/", 3)[:3], None
            owner, name, sha = repo_sha
            path = url.split(f"/{sha}/", 1)[1]
            data = self.repo(f"{owner}/{name}")["files"][path]
        else:
            raise ce.Unavailable("missing", f"HTTP 404 for {url}")
        if len(data) > limit:
            raise ce.Unavailable("too_large", f"{url}: larger than the {limit}-byte bound")
        return data

    def repo(self, name):
        if name == "huggingface/transformers" and self.transformers is not None:
            return self.transformers
        if name not in self.github:
            raise ce.Unavailable("missing", f"HTTP 404 for {name}")
        return self.github[name]

    def api(self, path):
        name = "/".join(path.split("/")[:2])
        repo = self.repo(name)
        rest = path[len(name) :]
        if not rest:
            return {"default_branch": "main", "license": {"spdx_id": repo.get("licence", "MIT")}}
        if rest.startswith("/commits/"):
            return {"sha": SHA}
        if rest.startswith(f"/git/trees/{SHA}"):
            return {"tree": [{"path": p, "type": "blob"} for p in repo["files"]]}
        raise ce.Unavailable("missing", path)


CONFIG = {"model_type": "toy_model", "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
          "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 100, "index_topk": 32}  # fmt: skip
CODE = "from dataclasses import dataclass\n@dataclass\nclass Args:\n    dim: int = 1\n    n_layers: int = 1\n" \
       "    n_heads: int = 1\n    vocab_size: int = 1\n    index_topk: int = 1\n"  # fmt: skip


def checkpoint(tmp_path, monkeypatch, *, licence="mit", extra=None, readme="# Toy\n"):
    monkeypatch.setattr(rc, "DOWNLOADS", tmp_path / "cache")
    folder = tmp_path / f"lab__Model@{REV}"
    folder.mkdir()
    files = {"config.json": json.dumps(CONFIG, indent=1).encode(), "README.md": readme.encode(),
             "inference/model.py": CODE.encode(),
             "inference/config_small.json": json.dumps({"dim": 64, "n_layers": 2, "n_heads": 4, "vocab_size": 100,
                                                        "index_topk": 32}).encode(), **(extra or {})}  # fmt: skip
    info = {"sha": REV, "files": sorted(files) + ["model.safetensors"], "license": licence}
    (folder / "repo_info.json").write_text(json.dumps(info))
    tensors = {"model.embed_tokens.weight": {"dtype": "BF16", "shape": [100, 64]},
               **{f"model.layers.{i}.self_attn.{p}_proj.weight": {"dtype": "BF16", "shape": [s, 64]}
                  for i in range(2) for p, s in (("q", 64), ("k", 32))}}  # fmt: skip
    (folder / "tensors.json.gz").write_bytes(gzip.compress(rc.inventory_bytes(tensors), mtime=0))
    (folder / "MANIFEST.json").write_text(json.dumps({"checkpoint": f"lab/Model@{REV}", "files": {}}))
    ce.manifest(folder)
    return folder, files


def test_collection_pins_every_source_and_never_stores_code(tmp_path, monkeypatch):
    readme = ("[code](https://github.com/lab/Model-Code) [private](https://github.com/lab/Private) "
              "[paper](https://arxiv.org/abs/2501.00001) [pdf](https://huggingface.co/lab/Model/blob/main/r.pdf)")  # fmt: skip
    folder, files = checkpoint(tmp_path, monkeypatch, readme=readme, extra={"r.pdf": b"%PDF-1.4"})
    hub = FakeHub(files, gated=["repos/lab/Private"],
                  github={"lab/Model-Code": {"files": {"README.md": b"# code", "src/layer.py": b"x = 1\n",
                                                       "tests/test_layer.py": b"assert 0\n"}}},
                  transformers={"files": {"src/transformers/models/llama/modeling_llama.py": b"y = 2\n"}})  # fmt: skip
    index = ce.collect("lab/Model", REV, folder, get=hub)
    by = {(s["origin"], s["repo"], s["path"]): s for s in index["sources"]}
    assert by[("huggingface", "lab/Model", "config.json")]["stored"].endswith("config.json")
    code = by[("huggingface", "lab/Model", "inference/model.py")]
    assert code["status"] == "pinned" and code.get("cached") and "stored" not in code
    assert code["scan"]["fields"]["Args"]["index_topk"]["line"] == 8
    assert not list(folder.glob("*.py")) and not any(p.name.endswith(".py") for p in folder.iterdir())
    gh = by[("github", "lab/Model-Code", "src/layer.py")]
    assert gh["revision"] == SHA and gh["url"] == f"https://raw.githubusercontent.com/lab/Model-Code/{SHA}/src/layer.py"
    assert ("github", "lab/Model-Code", "tests/test_layer.py") not in by
    assert by[("github", "lab/Private", "")]["status"] == "gated"
    missing = by[("github", "huggingface/transformers", "src/transformers/models/toy_model/")]
    assert missing["status"] == "missing" and "no implementation for model_type toy_model" in missing["reason"]
    assert by[("huggingface", "lab/Model", "r.pdf")]["cached"]
    linked = next(link for link in index["links"] if link["kind"] == "repository_file")
    assert linked["revision"] == REV and linked["linked_revision"] == "main"
    assert all(f"/{REV}/" in u for u in hub.calls if u.startswith("https://huggingface.co/"))
    onboard.check_manifest(folder)  # every stored file is in the manifest


def test_oversized_and_missing_sources_are_recorded(tmp_path, monkeypatch):
    big = json.dumps({"dim": 1, "rows": "x" * (ce.MAX_CONFIG_BYTES + 1)}).encode()
    folder, files = checkpoint(tmp_path, monkeypatch, extra={"inference/config_big.json": big})
    files.pop("README.md")
    index = ce.collect("lab/Model", REV, folder, get=FakeHub(files, large=["kernel"]))
    status = {s["path"]: s["status"] for s in index["sources"] if s["origin"] == "huggingface"}
    assert status["inference/config_big.json"] == "too_large" and status["README.md"] == "missing"


def test_collection_is_never_repeated_silently(tmp_path, monkeypatch):
    folder, files = checkpoint(tmp_path, monkeypatch)
    ce.collect("lab/Model", REV, folder, get=FakeHub(files))
    with pytest.raises(ValueError, match="already collected"):
        ce.collect("lab/Model", REV, folder, get=FakeHub(files))
    ce.collect("lab/Model", REV, folder, get=FakeHub(files), replace=True)


def test_repo_info_for_another_revision_is_refused(tmp_path, monkeypatch):
    folder, files = checkpoint(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="repo_info.json is for"):
        ce.collect("lab/Model", "2" * 40, folder, get=FakeHub(files))


# ---------------------------------------------------------------- the offline ledger


def toy_record(topk=32, layer_types=("full_attention", "full_attention")):
    facts = {"hidden_size": (64, "config:hidden_size"), "num_layers": (2, "config:num_hidden_layers"),
             "num_attention_heads": (4, "config:num_attention_heads"), "num_kv_heads": (2, "config:num_key_value_heads"),
             "head_dim": (16, "config:head_dim"), "vocab_size": (100, "config:vocab_size"),
             "dsa_index_topk": (topk, "config:index_topk"), "layer_types": (list(layer_types), "config:layer_types")}  # fmt: skip
    return {"facts": {k: {"value": v, "evidence": e} for k, (v, e) in facts.items()}, "checks": []}


def collected(tmp_path, monkeypatch, *, impl_topk=32, impl_dim=64):
    folder, files = checkpoint(tmp_path, monkeypatch)
    files["inference/config_small.json"] = json.dumps(
        {"dim": impl_dim, "n_layers": 2, "n_heads": 4, "vocab_size": 100, "index_topk": impl_topk}
    ).encode()
    ce.collect("lab/Model", REV, folder, get=FakeHub(files))
    return folder


def test_agreeing_sources_verify_and_locate_each_claim(tmp_path, monkeypatch):
    folder = collected(tmp_path, monkeypatch)
    ledger = ce.build_ledger("lab/Model", REV, folder, toy_record())
    hidden = ledger["claims"]["hidden_size"]
    assert hidden["status"] == "verified"  # embedding columns measured, two configs state it
    assert {e["group"] for e in hidden["evidence"]} == {"config", "implementation", "tensors"}
    config = next(e for e in hidden["evidence"] if e["group"] == "config")
    assert config["location"] == [{"key": "hidden_size", "line": 3}] and len(config["sha256"]) == 64
    impl = next(e for e in hidden["evidence"] if e["group"] == "implementation")
    assert impl["read_by"][0] == {"repo": "lab/Model", "file": "inference/model.py", "class": "Args", "field": "dim",
                                  "line": 4, "sha256": impl["read_by"][0]["sha256"]}  # fmt: skip
    assert ledger["claims"]["dsa_index_topk"]["status"] == "corroborated"  # two statements, nothing measures it
    head = ledger["claims"]["head_dim"]  # stated once; the q and k projection widths are consistent with it
    assert head["status"] == "corroborated" and all(
        e.get("consistency") for e in head["evidence"] if e["group"] == "tensors"
    )


def test_disagreeing_statements_are_conflicting(tmp_path, monkeypatch):
    folder = collected(tmp_path, monkeypatch, impl_topk=16)
    ledger = ce.build_ledger("lab/Model", REV, folder, toy_record())
    claim = ledger["claims"]["dsa_index_topk"]
    assert claim["status"] == "conflicting"
    assert sorted(e["value"] for e in claim["evidence"]) == [16, 32]


def test_a_config_for_another_model_is_not_evidence(tmp_path, monkeypatch):
    folder = collected(tmp_path, monkeypatch, impl_dim=128)  # the tensors measure 64
    ledger = ce.build_ledger("lab/Model", REV, folder, toy_record())
    assert ledger["implementation"]["bound_configs"] == []
    assert ledger["implementation"]["configs_for_other_models"][0]["reason"] == "hidden_size: stated 128, tensors 64"
    assert ledger["claims"]["dsa_index_topk"]["status"] == "single_source"


def test_stale_and_tampered_evidence_is_refused(tmp_path, monkeypatch):
    folder = collected(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="stale"):
        ce.build_ledger("lab/Model", "2" * 40, folder, toy_record())
    index = json.loads((folder / ce.INDEX).read_text())
    stored = next(s["stored"] for s in index["sources"] if s.get("stored"))
    cached = next(s for s in index["sources"] if s.get("cached"))
    target = rc.DOWNLOADS / folder.name / "evidence" / cached["sha256"]
    target.write_bytes(target.read_bytes() + b"# changed\n")
    with pytest.raises(ValueError, match="cached .* does not match"):
        ce.cached_text(folder, cached)
    (folder / stored).write_bytes((folder / stored).read_bytes() + b" ")
    with pytest.raises(ValueError, match="files differ from MANIFEST.json"):
        ce.build_ledger("lab/Model", REV, folder, toy_record())


def test_uncollected_evidence_is_reported_not_fatal(tmp_path, monkeypatch):
    folder, _ = checkpoint(tmp_path, monkeypatch)
    st, ledger = onboard.claims_stage("lab/Model", REV, folder, toy_record())
    assert st["status"] == "not_collected" and ledger is None and st["error"] is None


@pytest.mark.parametrize("evidence_,unavailable,expected", [
    ([{"group": "config", "value": 1}, {"group": "tensors", "value": 1}], [], "verified"),
    ([{"group": "config", "value": 1}, {"group": "implementation", "value": 1}], [], "corroborated"),
    ([{"group": "config", "value": 1}, {"group": "tensors", "value": 1, "consistency": True}], [], "corroborated"),
    ([{"group": "config", "value": 1}], [], "single_source"),
    ([{"group": "tensors", "value": 1}], [], "single_source"),
    ([{"group": "config", "value": 1}, {"group": "tensors", "value": 2}], [], "conflicting"),
    ([{"group": "config", "value": 1}, {"group": "tensors", "value": None, "conflict": True}], [], "conflicting"),
    ([{"group": "config", "value": 1}, {"group": "tensors", "value": 1}, {"group": "tensors", "value": None,
      "conflict": True}], [], "conflicting"),  # a valid measurement never outweighs a failed relation
    ([{"group": "config", "value": True}, {"group": "tensors", "value": 1}], [], "conflicting"),  # True is not 1
    ([], [], "missing"),
    ([], [{"status": "gated"}], "unavailable"),
])  # fmt: skip
def test_claim_status(evidence_, unavailable, expected):
    assert evidence.status(evidence_, unavailable) == expected


# ---------------------------------------------------------------- tensor rules from the registry


def inventory(**shapes):
    return {k.replace("__", "."): {"dtype": "BF16", "shape": v} for k, v in shapes.items()}


MLA_LAYER = dict(kv_a_layernorm=[512], kv_a_proj_with_mqa=[576, 7168], q_a_layernorm=[1536])


def mla(n, kind="indexed_mla", **extra):
    out = {}
    for i in range(n):
        for name, shape in {**MLA_LAYER, **extra}.items():
            out[f"model.layers.{i}.self_attn.{name}.weight"] = {"dtype": "BF16", "shape": shape}
    return out


def test_tensor_rules_measure_and_solve():
    measured, relations = evidence.tensor_measurements(mla(2), {"layer_types": ["indexed_mla"] * 2})
    assert measured["mla_kv_lora_rank"][0]["value"] == 512 and measured["mla_q_lora_rank"][0]["value"] == 1536
    rope = measured["mla_qk_rope_head_dim"][0]
    assert rope["value"] == 64 and rope["how"].startswith("solved from")
    by_rule = {r["rule"]: r for r in relations}
    assert by_rule["mla_kv_down_projection"]["status"] == "solved"
    assert by_rule["mla_kv_down_projection"]["solved"] == {"mla_qk_rope_head_dim": 64}
    assert by_rule["mla_kv_latent_norm"]["status"] == "measured"


def test_tensor_rules_apply_only_to_their_layer_kinds():
    facts = {"layer_types": ["full_attention", "full_attention"]}
    measured, _ = evidence.tensor_measurements(mla(2), facts)
    assert "mla_kv_lora_rank" not in measured  # GQA layers that happen to carry the tensor names are not MLA
    mixed, _ = evidence.tensor_measurements(mla(2), {"layer_types": ["full_attention", "full_attention_mla"]})
    assert mixed["mla_kv_lora_rank"][0]["tensors"] == 1


def test_layers_that_disagree_are_not_one_measurement():
    inv = mla(2)
    inv["model.layers.1.self_attn.kv_a_layernorm.weight"]["shape"] = [256]
    measured, relations = evidence.tensor_measurements(inv, {"layer_types": ["indexed_mla"] * 2})
    differ = next(r for r in relations if r["rule"] == "mla_kv_latent_norm")
    assert differ["status"] == "layers_differ" and set(differ["values"]) == {256, 512}
    assert [m.get("conflict") for m in measured["mla_kv_lora_rank"]] == [True]
    assert evidence.status([{"group": "config", "value": 512}] + [{"group": "tensors", **m} for m in
                                                                   measured["mla_kv_lora_rank"]], []) == "conflicting"  # fmt: skip


def test_a_stated_value_that_breaks_a_tensor_relation_conflicts():
    inv = {f"model.layers.0.self_attn.{k}.weight": {"dtype": "BF16", "shape": v}
           for k, v in {"q_proj": [2048, 1024], "k_proj": [1024, 1024]}.items()}  # fmt: skip
    facts = {"layer_types": ["full_attention"], "num_attention_heads": 16, "num_kv_heads": 4, "head_dim": 128}
    measured, relations = evidence.tensor_measurements(inv, facts)
    assert [(r["rule"], r["status"]) for r in relations] == [("gqa_query_projection", "holds"),
                                                             ("gqa_key_projection", "fails")]  # 4 x 128 != 1024  # fmt: skip
    assert any(m.get("conflict") for m in measured["num_kv_heads"]) and any(
        m.get("conflict") for m in measured["head_dim"]
    )


def _tensor_registry(tmp_path, mutate):
    data = yaml.safe_load(mechanisms.REGISTRY.read_text())
    mutate(data["tensor_evidence"])
    path = tmp_path / "mechanisms.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.mark.parametrize("mutate,message", [
    (lambda r: r.append(dict(r[0])), "defined twice"),
    (lambda r: r[0].update(equals="a + b"), "exactly one of measure and equals"),
    (lambda r: r[0].update(tensor="("), "not a regular expression"),
    (lambda r: r[0].update(kinds=["teleport"]), "unregistered layer kinds"),
    (lambda r: r[0].update(dim="0"), "dim must be an integer"),
    (lambda r: r[0].update(colour="red"), "unexpected fields"),
    (lambda r: r[2].update(equals="__import__('os').system('x')"), "only fact names"),
    (lambda r: r[2].update(equals="a / b"), "only fact names"),
    (lambda r: r.clear(), "non-empty list"),
])  # fmt: skip
def test_malformed_tensor_rules_are_refused(tmp_path, mutate, message):
    with pytest.raises(ValueError, match=message):
        mechanisms.registry.__wrapped__(_tensor_registry(tmp_path, mutate))


# ---------------------------------------------------------------- DeepSeek-V3.2, the acceptance case


@pytest.fixture(scope="module")
def v32():
    report, record = onboard.trace(*V32)
    return report, record


def test_deepseek_v32_evidence_is_collected_for_every_source_kind(v32):
    report, _ = v32
    claims = report["stages"]["claims"]
    assert claims["status"] == "collected" and claims["error"] is None and claims["unavailable"] == []
    impl = claims["implementation"]
    files = {tuple(f) for f in impl["files"]}
    assert {("deepseek-ai/DeepSeek-V3.2", "inference/model.py"), ("deepseek-ai/DeepSeek-V3.2", "inference/kernel.py"),
            ("deepseek-ai/DeepSeek-V3.2-Exp", "inference/model.py"),
            ("huggingface/transformers", "src/transformers/models/deepseek_v32/modeling_deepseek_v32.py")} <= files  # fmt: skip
    assert "fp8_index_kernel" in {k["name"] for k in impl["kernels"] if k["file"] == "inference/kernel.py"}
    assert [(b["repo"], b["path"], b["class"]) for b in impl["bound_configs"]] == [
        ("deepseek-ai/DeepSeek-V3.2", "inference/config_671B_v3.2.json", "ModelArgs"),
        ("deepseek-ai/DeepSeek-V3.2-Exp", "inference/config_671B_v3.2.json", "ModelArgs")]  # fmt: skip
    reports = {r.get("path") for r in claims["reports"]}
    assert "assets/paper.pdf" in reports
    index = json.loads((onboard.folder_for(*V32) / ce.INDEX).read_text())
    github = {s["path"]: s for s in index["sources"] if s["repo"] == "deepseek-ai/DeepSeek-V3.2-Exp"}
    assert (
        github["DeepSeek_V3_2.pdf"]["role"].endswith("report") and len(github["inference/model.py"]["revision"]) == 40
    )


def test_deepseek_v32_claims(v32):
    report, _ = v32
    ledger = report["ledger"]
    assert ledger["summary"] == {"verified": 16, "corroborated": 9, "single_source": 21, "conflicting": 0,
                                 "missing": 0, "unavailable": 0}  # fmt: skip
    claims = ledger["claims"]
    for fact, rule, value in (("dsa_index_num_heads", "indexer_head_weights", 64),
                              ("dsa_index_head_dim", "indexer_key_projection", 128),
                              ("mla_kv_lora_rank", "mla_kv_latent_norm", 512),
                              ("mla_qk_rope_head_dim", "mla_kv_down_projection", 64)):  # fmt: skip
        assert claims[fact]["status"] == "verified"
        measured = [e for e in claims[fact]["evidence"] if e["group"] == "tensors"]
        assert measured[0]["rule"] == rule and measured[0]["value"] == value and measured[0]["tensors"] == 61
    topk = claims["dsa_index_topk"]
    assert topk["status"] == "corroborated", "top-k is stated twice but no tensor can measure it"
    config = next(e for e in topk["evidence"] if e["group"] == "config")
    assert config["location"][0]["key"] == "index_topk" and config["location"][0]["line"] == 15
    readers = {(r["repo"], r["file"]) for r in config["location"][0]["read_by"]}
    assert ("deepseek-ai/DeepSeek-V3.2", "inference/model.py") in readers
    assert ("huggingface/transformers", "src/transformers/models/deepseek_v32/modeling_deepseek_v32.py") in readers
    impl = next(e for e in topk["evidence"] if e["group"] == "implementation")
    assert impl["read_by"][0]["class"] == "ModelArgs" and impl["read_by"][0]["field"] == "index_topk"
    assert all(r["holds"] for r in ledger["tensor_relations"]) and ledger["tensor_issues"] == []
    statuses = {r["rule"]: r["status"] for r in ledger["tensor_relations"]}
    assert statuses["indexer_query_projection"] == statuses["indexer_query_from_latent"] == "holds"


def test_deepseek_v32_ledger_reproduces_offline_without_any_cache(v32, tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "DOWNLOADS", tmp_path / "empty")
    with onboard.offline():
        again = ce.build_ledger(*V32, onboard.folder_for(*V32), v32[1])
    assert again == v32[0]["ledger"]


def test_collected_fixtures_follow_the_storage_policy():
    for folder in sorted(onboard.CANDIDATES.iterdir()):
        if not (folder / ce.INDEX).exists():
            continue
        onboard.check_manifest(folder)
        index = json.loads((folder / ce.INDEX).read_text())
        text = (folder / ce.INDEX).read_text()
        assert "/Users/" not in text and "\\\\" not in text
        assert not [p for p in folder.iterdir() if p.suffix == ".py"]
        for s in index["sources"]:
            assert s["status"] in ("pinned", "gated", "missing", "too_large", "rate_limited", "unavailable")
            if s["status"] == "pinned":
                assert len(s["sha256"]) == 64 and s["revision"] and len(s["revision"]) == 40
                assert not (s["path"].endswith(".py") and s.get("stored"))


# ---------------------------------------------------------------- reuse on existing released models


def test_reuse_on_a_different_family():
    report, _ = onboard.trace(*QWEN)
    claims = report["stages"]["claims"]
    assert claims["status"] == "collected" and claims["summary"]["conflicting"] == 0
    ledger = report["ledger"]
    head = [e for e in ledger["claims"]["head_dim"]["evidence"] if e["group"] == "tensors"]
    assert head[0]["rule"] == "gqa_query_norm" and ledger["claims"]["head_dim"]["status"] == "verified"
    checks = [(r["rule"], r["status"]) for r in ledger["tensor_relations"] if "equals" in r]
    # head width is measured from the query norm, so both head counts are solved from the projection widths
    assert checks == [("gqa_query_projection", "solved"), ("gqa_key_projection", "solved")]
    assert ledger["claims"]["num_kv_heads"]["status"] == "verified"
    assert any(link["kind"] == "not_followed" for link in json.loads(
        (onboard.folder_for(*QWEN) / ce.INDEX).read_text())["links"])  # fmt: skip


def test_reuse_on_deepseek_v3_sets_aside_configs_for_other_sizes():
    folder = onboard.folder_for(*V3)
    if not (rc.DOWNLOADS / folder.name / "evidence").exists():
        pytest.skip("DeepSeek-V3 sources are cached by checksum, not stored (tools/onboard.py collect)")
    report, _ = onboard.trace(*V3)
    impl = report["stages"]["claims"]["implementation"]
    assert {b["path"] for b in impl["bound_configs"]} >= {"inference/configs/config_671B.json"}
    other = {o["path"]: o["reason"] for o in impl["configs_for_other_models"]}
    assert other["inference/configs/config_16B.json"].startswith("hidden_size: stated 2048, tensors 7168")
    assert report["stages"]["claims"]["summary"]["conflicting"] == 0


def test_approved_fixtures_are_never_modified():
    for folder in sorted(rc.FIXTURES.iterdir()):
        if (folder / "MANIFEST.json").exists():
            assert not (folder / ce.INDEX).exists() and not list(folder.glob(ce.PREFIX + "*"))
    assert shutil  # copies of approved evidence live under tests/fixtures/candidates only


# ---------------------------------------------------------------- review fixes: tensor consistency (mutations)

WQ_B = "self_attn.indexer.wq_b.weight"
WK = "self_attn.indexer.wk.weight"


def mutated_v32(tmp_path, mutate):
    """A copy of the pinned DeepSeek-V3.2 evidence whose tensor inventory is mutated and re-pinned."""
    folder = tmp_path / onboard.folder_for(*V32).name
    shutil.copytree(onboard.folder_for(*V32), folder)
    inv = json.loads(gzip.decompress((folder / "tensors.json.gz").read_bytes()))
    mutate(inv)
    (folder / "tensors.json.gz").write_bytes(gzip.compress(rc.inventory_bytes(inv), mtime=0))
    ce.manifest(folder)
    return folder


def layer_names(inv, suffix, layers=range(61)):
    return [f"model.layers.{i}.{suffix}" for i in layers if f"model.layers.{i}.{suffix}" in inv]


def set_rows(suffix, value, layers=range(61)):
    def mutate(inv):
        for name in layer_names(inv, suffix, layers):
            inv[name]["shape"][0] = value

    return mutate


def drop(suffix, layers=range(61)):
    def mutate(inv):
        for name in layer_names(inv, suffix, layers):
            del inv[name]

    return mutate


def issue(stage, rule):
    return next(i for i in stage["tensor_issues"] if i["rule"] == rule)


@pytest.mark.parametrize("mutate,rule,status", [
    (set_rows(WQ_B, 8191, [7]), "indexer_query_projection", "layers_differ"),  # Codex: one layer changed
    (set_rows(WQ_B, 8191), "indexer_query_projection", "fails"),  # Codex: every layer changed
    (drop(WK, [5]), "indexer_key_projection", "incomplete"),
    (drop(WK), "indexer_key_projection", "missing"),
    (drop(WQ_B, [3, 4]), "indexer_query_projection", "incomplete"),
])  # fmt: skip
def test_contradictory_tensors_never_qualify(v32, tmp_path, mutate, rule, status):
    folder = mutated_v32(tmp_path, mutate)
    stage, ledger = onboard.claims_stage(*V32, folder, v32[1])
    assert stage["status"] == "conflicting" and issue(stage, rule)["status"] == status
    assert f"tensor rule {rule} {status}" in stage["error"]
    assert ledger["summary"]["conflicting"] >= 1 and ledger["summary"] != v32[0]["ledger"]["summary"]
    for fact in issue(stage, rule)["facts"]:
        assert ledger["claims"][fact]["status"] == "conflicting", fact


def test_a_failed_relation_keeps_the_independent_measurements(v32, tmp_path):
    folder = mutated_v32(tmp_path, set_rows(WQ_B, 8191))
    _, ledger = onboard.claims_stage(*V32, folder, v32[1])
    heads = ledger["claims"]["dsa_index_num_heads"]["evidence"]
    kept = [e for e in heads if e["group"] == "tensors" and not e.get("conflict")]
    failed = [e for e in heads if e.get("conflict")]
    assert kept[0]["value"] == 64 and kept[0]["rule"] == "indexer_head_weights"  # still measured, still reported
    assert failed[0]["rule"] == "indexer_query_projection" and "64 * 128" not in failed[0]["how"]
    assert "= 8192, tensor dim 0 = 8191" in failed[0]["how"]
    assert ledger["claims"]["mla_kv_lora_rank"]["status"] == "verified"  # unrelated claims are unaffected


def test_a_missing_required_tensor_contradicts_the_layer_kind(v32, tmp_path):
    folder = mutated_v32(tmp_path, drop(WK))
    _, ledger = onboard.claims_stage(*V32, folder, v32[1])
    assert ledger["claims"]["layer_types"]["status"] == "conflicting"
    assert ledger["claims"]["dsa_index_head_dim"]["status"] == "conflicting"


def test_differing_layers_are_reported_with_every_value(v32, tmp_path):
    folder = mutated_v32(tmp_path, set_rows(WQ_B, 8191, [7]))
    stage, _ = onboard.claims_stage(*V32, folder, v32[1])
    values = issue(stage, "indexer_query_projection")["values"]
    assert values == {8191: {"tensors": 1, "example": "model.layers.7.self_attn.indexer.wq_b.weight"},
                      8192: {"tensors": 60, "example": "model.layers.0.self_attn.indexer.wq_b.weight"}}  # fmt: skip


def test_a_contradiction_blocks_the_trace(v32, tmp_path, monkeypatch):
    folder = mutated_v32(tmp_path, set_rows(WQ_B, 8191))
    report, _ = onboard.trace(*V32, folder=folder)
    assert report["stages"]["claims"]["status"] == "conflicting"
    assert any(b.startswith("claims: ") and "indexer_query_projection fails" in b for b in report["blockers"])


def test_an_inventory_edited_without_repinning_is_refused(tmp_path):
    folder = tmp_path / onboard.folder_for(*V32).name
    shutil.copytree(onboard.folder_for(*V32), folder)
    inv = json.loads(gzip.decompress((folder / "tensors.json.gz").read_bytes()))
    set_rows(WQ_B, 8191)(inv)
    (folder / "tensors.json.gz").write_bytes(gzip.compress(rc.inventory_bytes(inv), mtime=0))
    with pytest.raises(ValueError, match=r"files differ from MANIFEST.json: \['tensors.json.gz'\]"):
        ce.load(*V32, folder)


def test_the_unmodified_evidence_has_no_tensor_issues(v32, tmp_path):
    folder = mutated_v32(tmp_path, lambda inv: None)
    stage, ledger = onboard.claims_stage(*V32, folder, v32[1])
    assert stage["status"] == "collected" and stage["tensor_issues"] == [] and ledger == v32[0]["ledger"]


# ---------------------------------------------------------------- review fixes: transactional refresh


def snapshot(folder):
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir())}


def leftovers(folder):
    return sorted(p.name for p in folder.parent.iterdir() if p.name.startswith((".collect-", ".previous-")))


@pytest.fixture
def first_collection(tmp_path, monkeypatch):
    folder, files = checkpoint(tmp_path, monkeypatch)
    ce.collect("lab/Model", REV, folder, get=FakeHub(files))
    return folder, files, snapshot(folder)


class Interrupt(FakeHub):
    def __init__(self, files, *, after, error):
        super().__init__(files)
        self.after, self.error = after, error

    def __call__(self, url, limit):
        if len(self.calls) >= self.after:
            raise self.error
        return super().__call__(url, limit)


@pytest.mark.parametrize("error", [
    ce.Unavailable("unavailable", "URLError for x"),  # network failure
    ce.Unavailable("rate_limited", "HTTP 429 for x"),
    KeyboardInterrupt(),  # interruption
    ValueError("unexpected"),
])  # fmt: skip
def test_a_failed_refresh_keeps_the_previous_collection(first_collection, error):
    folder, files, before = first_collection
    with pytest.raises(type(error)):
        ce.collect("lab/Model", REV, folder, get=Interrupt(files, after=2, error=error), replace=True)
    assert snapshot(folder) == before and leftovers(folder) == []
    ce.load("lab/Model", REV, folder)  # still a valid collection


def test_invalid_content_keeps_the_previous_collection(first_collection):
    folder, files, before = first_collection
    with pytest.raises((ValueError, AttributeError)):
        ce.collect("lab/Model", REV, folder, get=FakeHub({**files, "config.json": b"[1, 2]"}), replace=True)
    assert snapshot(folder) == before and leftovers(folder) == []


def test_a_checksum_failure_keeps_the_previous_collection(first_collection, monkeypatch):
    folder, files, before = first_collection
    original = ce.validate

    def corrupt_then_validate(mid, rev, staging, cache):
        blob = next(cache.iterdir())
        blob.write_bytes(blob.read_bytes() + b"corrupt")
        return original(mid, rev, staging, cache)

    monkeypatch.setattr(ce, "validate", corrupt_then_validate)
    with pytest.raises(ValueError, match="does not match its sha256"):
        ce.collect("lab/Model", REV, folder, get=FakeHub(files), replace=True)
    assert snapshot(folder) == before and leftovers(folder) == []


def test_a_failed_swap_restores_the_previous_collection(first_collection, monkeypatch):
    folder, files, before = first_collection
    real, calls = ce.os.replace, []

    def flaky(src, dst):
        calls.append((src, dst))
        if len(calls) == 2:
            raise OSError("disk full")
        return real(src, dst)

    monkeypatch.setattr(ce.os, "replace", flaky)
    with pytest.raises(OSError, match="disk full"):
        ce.collect("lab/Model", REV, folder, get=FakeHub(files), replace=True)
    assert snapshot(folder) == before and leftovers(folder) == []


def test_tampered_base_evidence_is_refused_before_any_request(first_collection):
    folder, files, _ = first_collection
    (folder / "repo_info.json").write_text((folder / "repo_info.json").read_text() + " ")
    hub = FakeHub(files)
    with pytest.raises(ValueError, match="files differ from MANIFEST.json"):
        ce.collect("lab/Model", REV, folder, get=hub, replace=True)
    assert hub.calls == []


def test_a_successful_refresh_replaces_the_collection(first_collection):
    folder, files, before = first_collection
    files = {**files, "README.md": b"# Toy, revised card text\n"}
    ce.collect("lab/Model", REV, folder, get=FakeHub(files), replace=True)
    after = snapshot(folder)
    assert after != before and after["evidence--README.md"] == b"# Toy, revised card text\n"
    assert leftovers(folder) == [] and ce.load("lab/Model", REV, folder)


# ---------------------------------------------------------------- review fixes: exact citations

NESTED = """{
 "model_type": "toy",
 "vision_config": {"hidden_size": 1152,
   "deep": {"hidden_size": 3}},
 "text_config": {
   "hidden_size": 4096,
   "layer_types": ["full_attention",
      "sliding_attention"],
   "dsa_config": {"index_topk": 2048},
   "esc\\"aped": [{"x": 1}, {"x": 2}]
 },
 "hidden_size": 7
}"""


@pytest.mark.parametrize("path,line", [
    ("vision_config.hidden_size", 3),
    ("vision_config.deep.hidden_size", 4),
    ("text_config.hidden_size", 6),
    ("hidden_size", 12),  # the root key, not the first `hidden_size` in the text
    ("text_config.layer_types.0", 7),
    ("text_config.layer_types.1", 8),
    ("text_config.dsa_config.index_topk", 9),
    ('text_config.esc"aped.1.x', 10),
    ("text_config.missing", None),
    ("text_config.layer_types.2", None),
    ("vision_config.hidden_size.deeper", None),
    ("index_topk", None),  # only nested: a root-level citation would be invented
])  # fmt: skip
def test_citations_resolve_the_full_json_path(path, line):
    assert json.loads(NESTED)  # the fixture is valid JSON
    assert evidence.json_line(NESTED, path) == line


def test_invalid_json_gives_no_location():
    assert evidence.json_locations('{"a": 1,') == {} and evidence.json_line('{"a": tru}', "a") is None


def test_the_ledger_cites_the_nested_key_it_read():
    record = {"facts": {"hidden_size": {"value": 4096, "evidence": "config:text_config.hidden_size"},
                        "vision_hidden_size": {"value": 1152, "evidence": "config:vision_config.hidden_size"},
                        "dsa_index_topk": {"value": 2048, "evidence": "config:index_topk"}}, "checks": []}  # fmt: skip
    claims = evidence.ledger(
        record=record,
        sources={"config": {"path": "config.json", "sha256": "0" * 64, "text": NESTED}},  # fmt: skip
        tensors={},
        implementation=[],
        unavailable=[],
    )
    where = lambda f: claims[f]["evidence"][0]["location"]  # noqa: E731
    assert where("hidden_size") == [{"key": "text_config.hidden_size", "line": 6}]
    assert where("vision_hidden_size") == [{"key": "vision_config.hidden_size", "line": 3}]
    assert where("dsa_index_topk") == [{"key": "index_topk", "line": None}]  # cited path absent: no line invented
