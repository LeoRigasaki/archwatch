"""Evidence ledger -> generation packet, deterministically (Phase 6E.0).

Input: one evidence ledger (tools/evidence_ledger.py) for an owner-selected checkpoint and, optionally, one
untrusted research draft. Output, in one folder: ``packet.yaml`` for tools/arch_generate.py, ``manifest.json``
binding the packet to the verified evidence, and ``report.json`` with roles, the dependency graph, missing evidence
and unsupported mechanisms.

Every role and file is derived from the evidence; nothing is copied from hand-written packets or reference packs and
no publisher code is imported or executed (Python is read with ``ast`` only):

* config: the checkpoint's JSON naming ``architectures``/``model_type``; a second JSON in the checkpoint repository
  whose keys are the fields of a configuration dataclass in the primary source is the configuration that code reads.
* primary implementation: the publisher's own code in the checkpoint repository when it consumes that JSON,
  otherwise the one source defining ``architectures[0]``.
* sources: the primary plus its same-package imports, extended to a fixed point with every model class the
  generator's static IR cannot resolve (``from_config`` of a configuration class defined elsewhere in the ledger).
* cache, activations and similar helpers: the ledger files providing names the sources import.
* mapping: a ledger module keyed by the checkpoint's ``model_type``.
* quantization: a checkpoint JSON describing quantization groups.
* tensor headers: per-file safetensors headers; a header whose file the weight index does not list is auxiliary.
* draft (multi-token prediction): for an auxiliary weight file, the alternative-runtime classes that name it, with
  their import closure in that repository; otherwise files reading the draft configuration key, then the mapping.
* cards: Markdown from the checkpoint and linked repositories.

The packet digest is the SHA-256 of the canonical packet YAML; the manifest records it with every file digest. The
generator refuses a manifest-bound packet whose digest, files or checkpoint differ, and writes a lineage record
next to its output.

Usage: python tools/packet_builder.py LEDGER.json OUT_DIR [--draft DRAFT.json --draft-url URL_OR_NOTE]
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "reader", ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import evidence_ledger as ledgers  # noqa: E402
from evidence_status import MissingEvidence  # noqa: E402

BUILDER_VERSION = "packet-builder-1"
TITLES = {"huggingface/transformers": "Transformers"}


class PacketError(ValueError):
    pass


def canonical(data):
    return yaml.safe_dump(data, sort_keys=True, allow_unicode=True, width=10**6).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------------------------- loading
class File:
    def __init__(self, row, data):
        self.row, self.url, self.repo, self.rev = row, row["url"], row["repository"], row["revision"]
        self.path, self.local, self.sha256 = row["path"], row["local"], row["sha256"]
        self.data = gzip.decompress(data) if self.local.endswith(".gz") else data
        self.json = self.tree = None
        self.kind = "other"
        name = self.path.rsplit("/", 1)[-1]
        if self.path.endswith(".py"):
            try:
                self.tree = ast.parse(self.data.decode())
                self.kind = "python"
            except (SyntaxError, UnicodeDecodeError):
                self.kind = "unparseable"
        elif name.endswith((".json", ".json.gz")) or self.local.endswith((".json", ".json.gz")):
            try:
                self.json = json.loads(self.data)
                self.kind = "json"
            except ValueError:
                self.kind = "unparseable"
        elif name.lower().endswith(".md"):
            self.kind = "card"

    @property
    def module(self):
        return self.path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")

    def entry(self, **extra):
        out = dict(path=self.local, sha256=self.sha256)
        if self.url:
            out["url"] = view_url(self.url)
        return out | extra


def view_url(url):
    """The human-readable page for a pinned file (source links in the Reader), from its pinned identity."""
    origin, repo, rev, path = ledgers.parse_url(url)
    if origin == "huggingface":
        return f"https://huggingface.co/{repo}/blob/{rev}/{path}"
    return f"https://github.com/{repo}/blob/{rev}/{path}"


def load(ledger_path, root=ROOT):
    ledger = json.loads(Path(ledger_path).read_text())
    if ledger.get("version") != 1 or not ledgers.CHECKPOINT.fullmatch(str(ledger.get("checkpoint"))):
        raise PacketError("ledger version 1 with a pinned checkpoint (org/name@<40 hex>) required")
    mid, rev = ledger["checkpoint"].split("@")
    files, missing, seen = [], [], set()
    for row in ledger["files"]:
        if row.get("origin") == "derived":
            for u in row.get("derived_from") or []:
                ledgers.parse_url(u)
            if not row.get("derived_from"):
                raise PacketError(f"derived file {row.get('local')} names no pinned sources")
        else:
            origin, repo, r, upstream = ledgers.parse_url(row["url"])
            if (origin, repo, r, upstream) != (row["origin"], row["repository"], row["revision"], row["path"]):
                raise PacketError(f"ledger row disagrees with its URL: {row['url']}")
        if row["repository"] == mid and row["revision"] != rev:
            raise PacketError(f"{row['path']} is pinned to {row['revision']}, not the checkpoint revision {rev}")
        if row.get("local") is None:
            missing.append(dict(url=row["url"], path=row["path"], reason="pinned but not stored locally"))
            continue
        path = ledgers.authorized(row["local"], root)
        if not path.is_file():
            missing.append(dict(url=row["url"], path=row["path"], reason=f"{row['local']} is absent"))
            continue
        data = path.read_bytes()
        if sha(data) != row["sha256"]:
            raise PacketError(f"changed evidence: {row['local']} no longer matches its pinned sha256")
        key = (row["repository"], row["revision"], row["path"])
        if key in seen:
            raise PacketError(f"duplicate ledger entry {key}")
        seen.add(key)
        files.append(File(row, data))
    return ledger, mid, rev, files, missing


# ---------------------------------------------------------------------------------------------- python helpers
def defined(f):
    return {n.name: n for n in f.tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))} if f.tree else {}


def imports(f):
    """(module, names, level) for every import in the file, resolved to dotted absolute module names."""
    out = []
    package = f.module.rsplit(".", 1)[0] if "." in f.module else ""
    if f.path.endswith("/__init__.py"):
        package = f.module
    for n in ast.walk(f.tree) if f.tree else []:
        if isinstance(n, ast.ImportFrom):
            if n.level:
                base = package.split(".")
                base = base[: len(base) - (n.level - 1)] if n.level > 1 else base
                module = ".".join([*base, *([n.module] if n.module else [])])
            else:
                module = n.module or ""
            out.append((module, [a.name for a in n.names], n.level))
        elif isinstance(n, ast.Import):
            out.extend((a.name, [], 0) for a in n.names)
    return out


def resolve(module, files, repo):
    """The ledger file for an imported module, in the importer's repository (longest dotted-suffix match)."""
    hits = [f for f in files if f.kind == "python" and f.repo == repo
            and (f.module == module or f.module.endswith("." + module))]  # fmt: skip
    if not hits:
        return None
    hits.sort(key=lambda f: (-len(f.module), f.path))
    return hits[0]


def resolve_name(module, name, files, repo):
    """A name imported from ``module``: the module itself, or ``module.name`` when the name is a submodule."""
    target = resolve(module, files, repo)
    if target is not None and (name in defined(target) or not name):
        return target
    sub = resolve(f"{module}.{name}", files, repo) if name else None
    return sub or target


def dataclass_fields(f):
    fields = {}
    for node in f.tree.body if f.tree else []:
        if isinstance(node, ast.ClassDef):
            names = {ast.unparse(t.target) for t in node.body if isinstance(t, ast.AnnAssign)}
            if names:
                fields[node.name] = names
    return fields


def strings(f):
    return {n.value for n in ast.walk(f.tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}


def identifiers(f):
    names = set()
    for n in ast.walk(f.tree):
        if isinstance(n, ast.Name):
            names.add(n.id)
        elif isinstance(n, ast.Attribute):
            names.add(n.attr)
        elif isinstance(n, (ast.ClassDef, ast.FunctionDef)):
            names.add(n.name)
    return names


# ---------------------------------------------------------------------------------------------- roles
def config_files(files, mid):
    return [f for f in files if f.kind == "json" and f.repo == mid and isinstance(f.json, dict)
            and ("architectures" in f.json or "model_type" in f.json)]  # fmt: skip


def checkpoint_config(files, mid, report):
    found = [f for f in config_files(files, mid) if f.path == "config.json"]
    if len(found) != 1:
        raise MissingEvidence(f"{mid}: the checkpoint config.json is not in the ledger")
    return found[0]


def native_config(files, mid, primary):
    """A checkpoint-repository JSON whose keys are the fields of a configuration dataclass in the primary source."""
    fields = dataclass_fields(primary)
    best = []
    for f in files:
        if f.kind != "json" or f.repo != mid or f.path == "config.json" or not isinstance(f.json, dict) or not f.json:
            continue
        keys = set(f.json)
        for cls, names in fields.items():
            if len(keys & names) / len(keys) >= 0.8:
                best.append((len(keys & names), f.path, f, cls))
    best.sort(key=lambda b: (-b[0], b[1]))
    return best[0][2] if best else None


def choose_primary(files, mid, config, report):
    """Publisher code in the checkpoint repository that reads a checkpoint JSON, else the class named by the config."""
    own = [f for f in files if f.kind == "python" and f.repo == mid and native_config(files, mid, f) is not None]
    own = [f for f in own if any(isinstance(n, ast.FunctionDef) and n.name == "forward"
                                 for c in defined(f).values() if isinstance(c, ast.ClassDef) for n in c.body)]  # fmt: skip
    if len(own) == 1:
        report["decisions"].append(dict(role="primary", rule="publisher implementation in the checkpoint repository "
                                         "that reads a checkpoint configuration JSON", file=own[0].url))  # fmt: skip
        return own[0]
    if len(own) > 1:
        raise PacketError(f"ambiguous publisher implementations: {[f.path for f in own]}")
    names = config.json.get("architectures") or []
    hits = [f for f in files if f.kind == "python" and names and names[0] in defined(f)]
    hits = [f for f in hits if isinstance(defined(f)[names[0]], ast.ClassDef)]
    if len(hits) != 1:
        raise MissingEvidence(f"{mid}: {len(hits)} ledger sources define the configured class {names[:1]}")
    report["decisions"].append(dict(role="primary", rule="the one source defining architectures[0]",
                                    cls=names[0], file=hits[0].url))  # fmt: skip
    return hits[0]


def package_closure(seed, files):
    """Seed files plus their imports inside the same model package tree (relative imports resolved in the ledger)."""
    out, todo = [], list(seed)
    while todo:
        f = todo.pop(0)
        if f in out:
            continue
        out.append(f)
        for module, names, level in imports(f):
            if level in (1, 2):  # the model's own package and sibling model packages
                for name in names or [""]:
                    target = resolve_name(module, name, files, f.repo)
                    if target is not None and target not in out:
                        todo.append(target)
    return out


def ir_fixpoint(sources, files, config, report):
    """Add the ledger files the generator's static IR needs: model classes built ``from_config`` of a config class."""
    import arch_generate
    import arch_ir as ir

    for _ in range(8):
        src = ir.Source({f.local: f.data.decode() for f in sources})
        root = arch_generate.find_root(src, config)
        builder = ir.Builder(src, ir.config_view(src, config, root))
        builder.instantiate(root, [ir.config_view(src, config, root)], {}, "")
        wanted = sorted({m.group(1) for u in builder.unresolved if (m := re.search(r"\((\w+)\)$", u))})
        added = []
        for cls in wanted:
            for f in files:
                if f.kind != "python" or f in sources:
                    continue
                tree_classes = [n for n in defined(f).values() if isinstance(n, ast.ClassDef)]
                declares = any(isinstance(item, ast.AnnAssign) and ast.unparse(item.target) == "config"
                               and ast.unparse(item.annotation).split(".")[-1] == cls
                               for node in tree_classes for item in node.body)  # fmt: skip
                if declares or cls in defined(f):
                    added.append(f)
        declared = {model_type_of(n) for f in sources for n in defined(f).values() if isinstance(n, ast.ClassDef)}
        for kind in sorted(nested_model_types(config) - declared):
            for f in files:
                if f.kind != "python" or f in sources:
                    continue
                configs = [
                    n.name for n in defined(f).values() if isinstance(n, ast.ClassDef) and model_type_of(n) == kind
                ]
                if configs:
                    added.append(f)
                    added += [g for g in files if g.kind == "python" and g not in sources and any(
                        isinstance(item, ast.AnnAssign) and ast.unparse(item.target) == "config"
                        and ast.unparse(item.annotation).split(".")[-1] in configs
                        for n in defined(g).values() if isinstance(n, ast.ClassDef) for item in n.body)]  # fmt: skip
                    wanted.append(kind)
        added = [f for f in dict.fromkeys(added) if f not in sources]
        if not added:
            report["unresolved_by_ir"] = sorted(builder.unresolved)
            return sources, root
        report["decisions"].append(dict(role="sources", rule="model or config class the IR resolves from_config to",
                                        classes=wanted, files=[f.url for f in added]))  # fmt: skip
        sources = package_closure([*sources, *added], files)
    raise PacketError("source fixpoint did not converge")


def model_type_of(node):
    for item in node.body:
        if (isinstance(item, ast.Assign) and [ast.unparse(t) for t in item.targets] == ["model_type"]
                and isinstance(item.value, ast.Constant)):  # fmt: skip
            return item.value.value
    return None


def nested_model_types(config):
    found = set()

    def walk(d, top):
        if isinstance(d, dict):
            if not top and isinstance(d.get("model_type"), str):
                found.add(d["model_type"])
            for v in d.values():
                walk(v, False)

    walk(config, True)
    return found


def provider_of(sources, files, predicate):
    """Ledger files outside ``sources`` that provide an imported name for which ``predicate(file, name)`` holds."""
    found = []
    for f in sources:
        for module, names, _ in imports(f):
            for name in names:
                target = resolve_name(module, name, files, f.repo)
                if target is not None and target not in sources and predicate(target, name):
                    found.append((target, name, f))
    return found


def is_cache(target, name):
    node = defined(target).get(name)
    return isinstance(node, ast.ClassDef) and any(isinstance(m, ast.FunctionDef) and m.name == "update"
                                                  for m in node.body)  # fmt: skip


def mapping_file(files, model_types, exclude):
    hits = []
    for f in files:
        if f.kind != "python" or f in exclude:
            continue
        for node in ast.walk(f.tree):
            keys = node.keys if isinstance(node, ast.Dict) else []
            if isinstance(node, ast.Assign):  # mapping["<model_type>"] = ...
                keys = [t.slice for t in node.targets if isinstance(t, ast.Subscript)]
            if any(isinstance(k, ast.Constant) and k.value in model_types for k in keys):
                hits.append(f)
                break
    return sorted(set(hits), key=lambda f: f.path)


def quantization_file(files, mid):
    hits = [f for f in files if f.kind == "json" and f.repo == mid and isinstance(f.json, dict)
            and isinstance(f.json.get("model"), dict) and "parameter_groups" in f.json["model"]]  # fmt: skip
    return hits[0] if len(hits) == 1 else None


def tensor_inventory(files):
    hits = []
    for f in files:
        if f.kind == "json" and isinstance(f.json, dict) and f.json and f.row.get("origin") == "derived":
            values = list(f.json.values())[:50]
            if all(isinstance(v, (list, dict)) and not (isinstance(v, dict) and "data_offsets" in v) for v in values):
                hits.append(f)
    return hits[0] if len(hits) == 1 else None


def safetensors_headers(files, mid):
    """{role: file} for per-file safetensors headers: ``main`` for files the weight index lists, else the stem."""
    headers = [f for f in files if f.kind == "json" and f.repo == mid and isinstance(f.json, dict)
               and any(isinstance(v, dict) and "data_offsets" in v for v in f.json.values())]  # fmt: skip
    indexed = set()
    for f in files:
        if f.kind == "json" and f.repo == mid and isinstance(f.json, dict) and "weight_map" in f.json:
            indexed |= set(f.json["weight_map"].values())
    out = {}
    for f in sorted(headers, key=lambda f: f.path):
        # a header is derived from one weight file; its role follows whether the weight index lists that file
        weight = ledgers.parse_url(f.row["derived_from"][0])[3] if f.row.get("derived_from") else f.path
        weight = weight.removesuffix(".header.json")
        f.weight_url = f.row["derived_from"][0] if f.row.get("derived_from") else f.url
        role = "main" if weight in indexed or (not indexed and "main" not in out) else Path(weight).stem
        if role in out:
            raise PacketError(f"two header files for role {role}")
        out[role] = f
    return out


def copies_section(f, sections):
    for fn in ast.walk(f.tree):
        if isinstance(fn, ast.FunctionDef) and len(fn.args.args) >= 1:
            param = fn.args.args[-1].arg
            for st in ast.walk(fn):
                if (isinstance(st, ast.Assign) and isinstance(st.value, ast.Call) and ast.unparse(st.value.func) == "dict"
                        and st.value.args and isinstance(st.value.args[0], ast.Attribute)
                        and ast.unparse(st.value.args[0].value) == param and st.value.args[0].attr in sections):  # fmt: skip
                    return True
    return False


def draft_files(files, mid, primary, sources, headers, facts, mapping, report, config):
    """Draft-model sources. Returns (key, files, header_role)."""
    auxiliary = [role for role in headers if role != "main"]
    if len(auxiliary) == 1:
        weight = Path(ledgers.parse_url(headers[auxiliary[0]].weight_url)[3]).name
        seeds = [f for f in files if f.kind == "python" and f.repo not in (mid, primary.repo)
                 and any(isinstance(n, ast.ClassDef) and weight in strings_of(n) for n in defined(f).values())]  # fmt: skip
        if not seeds:
            report["missing"].append(dict(role="draft", reason=f"no alternative-runtime class names {weight}"))
            return None, [], None
        closure, todo = [], list(seeds)
        while todo:
            f = todo.pop(0)
            if f in closure:
                continue
            closure.append(f)
            for module, names, _ in imports(f):
                for name in names or [""]:
                    target = resolve_name(module, name, files, f.repo)
                    if target is not None and target not in closure and target.repo == f.repo:
                        todo.append(target)
        # The drafter's configuration builder: a module of the drafter's repository copying a nested checkpoint
        # section that the main-model sources never read (that section configures the draft, not the main model).
        sections = {k for k, v in config.items() if isinstance(v, dict)}
        unread = sections - set().union(*(identifiers(f) | strings(f) for f in sources))
        for f in files:
            if f.kind == "python" and f.repo == seeds[0].repo and f not in closure and copies_section(f, unread):
                closure.append(f)
        report["decisions"].append(dict(role="drafter_sources", rule=f"alternative-runtime class naming {weight}, "
                                         "with its import closure in that repository",
                                         files=[f.url for f in closure]))  # fmt: skip
        return "drafter_sources", sorted(closure, key=lambda f: f.path), auxiliary[0]
    key = (facts.get("num_mtp_layers") or (None, None))[1]
    if not key:
        return None, [], None
    leaf = key.split(":")[-1].split(".")[-1]
    ignored = set()
    for node in ast.walk(primary.tree):  # tensors the primary declares it does not construct
        if isinstance(node, ast.Assign) and any(ast.unparse(t) == "_keys_to_ignore_on_load_unexpected"
                                                for t in node.targets):  # fmt: skip
            for c in ast.walk(node.value):
                if isinstance(c, ast.Constant) and isinstance(c.value, str):
                    ignored |= {w.lower() for w in re.findall(r"[A-Za-z]+", c.value)}
    tokens = {leaf.lower()} | ignored

    def reads(f):
        words = set()
        for ident in identifiers(f):
            words.add(ident.lower())
            words |= {w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", ident)}
        return bool(tokens & words)

    candidates = [f for f in files if f.kind == "python" and f not in sources and f is not mapping
                  and not _is_config_module(f) and reads(f)]  # fmt: skip
    imported = {t for t, _, _ in provider_of(sources, files, lambda t, n: True)}
    ranked = sorted(candidates, key=lambda f: (f not in imported, f.repo == mid, f.path))
    chosen = ranked + ([mapping] if mapping is not None and reads(mapping) and ranked else [])
    if chosen:
        report["decisions"].append(dict(role="mtp_sources", rule=f"files reading the draft configuration key {key} "
                                         "or the tensors the primary leaves unconstructed; imported files first, "
                                         "then the checkpoint mapping", tokens=sorted(tokens),
                                         files=[f.url for f in chosen]))  # fmt: skip
    return ("mtp_sources" if chosen else None), chosen, None


def strings_of(node):
    return {n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)}


def _is_config_module(f):
    return any(isinstance(n, ast.ClassDef) and any(ast.unparse(b).split(".")[-1].endswith("Config") for b in n.bases)
               for n in defined(f).values())  # fmt: skip


def image_processor(files, sources):
    packages = {f.path.rsplit("/", 1)[0] for f in sources}
    hits = [f for f in files if f.kind == "python" and f not in sources and f.path.rsplit("/", 1)[0] in packages
            and any(isinstance(n, ast.ClassDef) and any(x.endswith("ImageProcessor") for x in
                                                        [n.name, *(ast.unparse(b).split(".")[-1] for b in n.bases)])
                    for n in defined(f).values())]  # fmt: skip
    return hits[0] if len(hits) == 1 else None


def title(f, mid):
    if f.repo == mid:
        return f"{f.path} · {f.rev[:7]}"
    base = TITLES.get(f.repo, f.repo)
    if _is_config_module(f):
        return f"{base} configuration · {f.rev[:7]}"
    return f"{base} · {f.rev[:7]}"


# ---------------------------------------------------------------------------------------------- build
def build(ledger_path, *, draft=None, root=ROOT):
    """Return (packet, manifest, report). ``draft`` is {"path", "sha256", "origin"} for untrusted model text."""
    from archwatch import extract

    ledger, mid, rev, files, missing = load(ledger_path, root)
    report = dict(checkpoint=ledger["checkpoint"], builder=BUILDER_VERSION, decisions=[], missing=list(missing),
                  unsupported=[], roles={})  # fmt: skip
    for f in files:
        if f.kind == "unparseable":
            report["unsupported"].append(dict(file=f.url, reason="not parseable as its declared format"))
    config = checkpoint_config(files, mid, report)
    primary = choose_primary(files, mid, config, report)
    native = native_config(files, mid, primary) if primary.repo == mid else None
    consumed = native.json if native else config.json
    sources = package_closure([primary], files)
    sources, root_cls = ir_fixpoint(sources, files, consumed, report)
    facts = extract.extract(config.json)
    model_types = {config.json.get("model_type"), (config.json.get("text_config") or {}).get("model_type")} - {None}
    maps = mapping_file(files, model_types, sources)
    mapping = maps[0] if len(maps) == 1 else None
    headers = safetensors_headers(files, mid)
    tensors = tensor_inventory(files)
    cache = provider_of(sources, files, is_cache)
    quant = quantization_file(files, mid)
    draft_key, drafts, draft_header = draft_files(
        files, mid, primary, sources, headers, facts, mapping, report, config.json
    )
    processor = image_processor(files, sources)
    cards = sorted((f for f in files if f.kind == "card"), key=lambda f: (f.repo != mid, f.repo, f.path))

    selection = ledger.get("selection") or {}  # owner-selected labels, never architecture facts
    packet = dict(checkpoint=ledger["checkpoint"], publisher=selection.get("publisher") or mid.split("/")[0])
    packet["sources"] = [f.entry(title=title(f, mid)) for f in [primary] + [f for f in sources if f is not primary]]
    packet["config"] = (native or config).entry()
    if native:
        packet["model_config"] = config.entry()
    if tensors:
        packet["tensors"] = tensors.entry()
    else:
        report["missing"].append(dict(role="tensors", reason="no derived tensor inventory in the ledger"))
    if cards:
        packet["documents"] = [f.entry() for f in cards]
    if headers:
        packet["headers"] = {role: dict(f.entry(), url=view_url(f.weight_url)) for role, f in headers.items()}
    if cache:
        (target, _, _), *_ = sorted(cache, key=lambda c: c[0].path)
        packet["cache_source"] = target.entry()
    if mapping is not None:
        packet["mapping_source"] = mapping.entry()
    elif len(maps) > 1:
        report["unsupported"].append(dict(role="mapping", reason=f"{len(maps)} modules key {sorted(model_types)}"))
    if quant is not None:
        packet["quantization"] = quant.entry()
    if processor is not None:
        packet["image_processor"] = processor.entry(title=processor.path.rsplit("/", 1)[-1])
    if draft_key:
        packet[draft_key] = [f.entry() for f in drafts]
        if draft_header:
            packet["drafter_header"] = draft_header
    if draft is not None:  # untrusted: validated by the generator, never used to choose evidence
        packet["draft"] = dict(path=draft["path"], sha256=draft["sha256"])
        packet["draft_source"] = primary.local
        report["untrusted"] = dict(draft=draft)
    report["roles"] = dict(
        primary=primary.url, root_class=root_cls, configuration=(native or config).url,
        checkpoint_config=config.url, sources=[f.url for f in sources], cache=[c[0].url for c in cache],
        mapping=mapping.url if mapping else None, quantization=quant.url if quant else None,
        headers={r: f.url for r, f in headers.items()}, tensors=tensors.row["derived_from"] if tensors else None,
        draft=[f.url for f in drafts], image_processor=processor.url if processor else None,
        cards=[f.url for f in cards],
    )  # fmt: skip
    report["dependency_graph"] = graph(sources + drafts + [c[0] for c in cache], files)
    used = {e["path"] for e in _entries(packet)}
    report["unused_evidence"] = sorted(f.url or f.local for f in files if f.local not in used)
    data = canonical(packet)
    manifest = dict(
        builder=BUILDER_VERSION, checkpoint=ledger["checkpoint"], repository=mid, revision=rev,
        ledger=ledger_reference(ledger_path, root), ledger_sha256=sha(Path(ledger_path).read_bytes()),
        packet_sha256=sha(data),
        files={e["path"]: e["sha256"] for e in _entries(packet) if e is not packet.get("draft")},
        untrusted={"draft": packet["draft"]["sha256"]} if draft is not None else {},
    )  # fmt: skip
    return packet, manifest, report


def ledger_reference(ledger_path, root=ROOT):
    """The ledger as a repository-relative path under the authorized roots (verified again on every use)."""
    path = Path(ledger_path).resolve()
    rel = str(path.relative_to(Path(root).resolve())) if path.is_relative_to(Path(root).resolve()) else None
    if rel is None:
        raise PacketError(f"ledger {ledger_path} is outside the repository")
    ledgers.authorized(rel, root)
    return rel


def _entries(packet):
    for key, value in packet.items():
        if isinstance(value, dict) and "sha256" in value:
            yield value
        elif isinstance(value, list):
            yield from (v for v in value if isinstance(v, dict) and "sha256" in v)
        elif isinstance(value, dict):
            yield from (v for v in value.values() if isinstance(v, dict) and "sha256" in v)


def graph(nodes, files):
    edges = []
    for f in dict.fromkeys(nodes):
        for module, names, _ in imports(f):
            for name in names or [""]:
                target = resolve_name(module, name, files, f.repo)
                if target is not None and target is not f:
                    edges.append((f.path, name, target.path))
    return sorted(set(edges))


REGISTRY = ROOT / "config/trusted_ledgers.yaml"
TRUST = ("registered", "local")


def registry(path=None):
    """Owner-reviewed trust root: checkpoint -> the one ledger (repository path and SHA-256) accepted for it."""
    data = yaml.safe_load(Path(path or REGISTRY).read_text())
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("ledgers"), dict):
        raise PacketError("trusted ledger registry version 1 required")
    for checkpoint, row in data["ledgers"].items():
        if not ledgers.CHECKPOINT.fullmatch(checkpoint) or set(row) != {"path", "sha256", "approved_by", "reason"}:
            raise PacketError(f"malformed registry entry {checkpoint}")
        if not re.fullmatch(r"[0-9a-f]{64}", str(row["sha256"])):
            raise PacketError(f"registry entry {checkpoint}: sha256 must be 64 hex")
    return data["ledgers"]


def trust_level(manifest, registry_path=None):
    """``registered`` only when the registry names exactly this ledger (path and digest) for this checkpoint."""
    entry = registry(registry_path).get(manifest["checkpoint"])
    if entry and entry["path"] == manifest["ledger"] and entry["sha256"] == manifest["ledger_sha256"]:
        return "registered"
    return "local"


def verify(packet_path, manifest_path, root=ROOT, *, require_trusted=False, registry_path=None):
    """Establish the packet from the evidence, not from itself.

    The ledger named by the manifest is re-read and verified, then the canonical packet and manifest are rebuilt
    deterministically from that ledger (and the untrusted draft the packet names, by digest). The supplied packet and
    manifest must equal the reconstruction byte for byte, so every entry's provenance, URL, repository, revision,
    local path, digest, role, order, derived origin and the configuration identity follow from the ledger alone.
    A self-consistent packet and manifest that the ledger does not produce are refused. ``require_trusted``
    additionally requires the ledger itself to be registered in the owner-reviewed registry (the trust root), so a
    substituted ledger plus a manifest recomputed to agree with it is still refused."""
    data = Path(packet_path).read_bytes()
    manifest = json.loads(Path(manifest_path).read_text())
    expected = {"builder", "checkpoint", "repository", "revision", "ledger", "ledger_sha256", "packet_sha256",
                "files", "untrusted"}  # fmt: skip
    if not isinstance(manifest, dict) or set(manifest) != expected:
        raise PacketError(f"manifest fields differ: {sorted(set(manifest or {}) ^ expected)}")
    if manifest["builder"] != BUILDER_VERSION:
        raise PacketError(f"manifest from builder {manifest['builder']!r}, expected {BUILDER_VERSION}")
    if sha(data) != manifest["packet_sha256"]:
        raise PacketError("packet does not match its manifest digest")
    ledger = ledgers.authorized(manifest["ledger"], root) if isinstance(manifest["ledger"], str) else None
    if ledger is None or not ledger.is_file() or sha(ledger.read_bytes()) != manifest["ledger_sha256"]:
        raise PacketError("ledger missing or changed since the packet was built")
    packet = yaml.safe_load(data)
    if not isinstance(packet, dict):
        raise PacketError("packet is not a mapping")
    draft = None
    if packet.get("draft") is not None:
        d = packet["draft"]
        if not isinstance(d, dict) or set(d) != {"path", "sha256"}:
            raise PacketError("malformed draft reference")
        if sha(ledgers.authorized(d["path"], root).read_bytes()) != d["sha256"]:
            raise PacketError("research draft changed since the packet was built")
        draft = dict(path=d["path"], sha256=d["sha256"], origin="untrusted research draft")
    rebuilt, rebuilt_manifest, _ = build(ledger, draft=draft, root=root)
    if canonical(rebuilt) != data:
        raise PacketError("packet is not the one its ledger produces: " + ", ".join(_differences(rebuilt, packet)))
    if rebuilt_manifest != manifest:
        raise PacketError("manifest is not the one its ledger produces: " + ", ".join(
            sorted(k for k in expected if rebuilt_manifest.get(k) != manifest.get(k))))  # fmt: skip
    if require_trusted and trust_level(manifest, registry_path) != "registered":
        raise PacketError(f"ledger {manifest['ledger']} ({manifest['ledger_sha256'][:12]}) is not registered for "
                          f"{manifest['checkpoint']} in the trusted ledger registry")  # fmt: skip
    return packet, manifest


def _differences(a, b):
    keys = sorted(set(a) | set(b))
    return [k for k in keys if a.get(k) != b.get(k)] or ["formatting"]


def write(out, packet, manifest, report):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "packet.yaml").write_bytes(canonical(packet))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    (out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--draft", help="repository-relative path of an untrusted research draft")
    args = parser.parse_args(argv)
    draft = None
    if args.draft:
        path = ledgers.authorized(args.draft)
        draft = dict(path=args.draft, sha256=sha(path.read_bytes()), origin="untrusted research draft")
    try:
        packet, manifest, report = build(args.ledger, draft=draft)
    except MissingEvidence as error:
        parser.exit(3, f"missing evidence: {error}\n")
    except (PacketError, ledgers.LedgerError) as error:
        parser.exit(2, f"refused: {error}\n")
    write(args.out, packet, manifest, report)
    print(json.dumps(dict(packet_sha256=manifest["packet_sha256"], missing=report["missing"],
                          unsupported=report["unsupported"]), indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
