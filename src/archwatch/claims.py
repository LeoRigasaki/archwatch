"""Per-claim architecture evidence from pinned sources (Phase 6D.3). Everything here is offline and pure.

Collection (tools/onboard.py collect) pins every source to an exact revision and checksum; this module decides
which sources a checkpoint offers, reads them without executing anything, and states for every architectural
claim which sources support it, where, and whether they agree.

Source groups and what agreement between them means:

  config          the checkpoint's config.json (or params.json): a statement by the publisher
  implementation  a config the publisher's own implementation loads, bound to the class that reads it
  tensors         safetensors header shapes: a measurement of the released weights
  card            the model card's prose (production card extraction)
  derived         a value computed from other facts (production derivations)

  verified        a tensor measurement agrees with at least one other group, and nothing disagrees
  corroborated    two or more statement groups agree, nothing measures it, nothing disagrees
  single_source   one group states it
  conflicting     two groups disagree (every value and location is listed)
  missing         no pinned source states it
  unavailable     no source states it and a source that could was gated, missing or too large

Code is parsed with `ast` only: it is never imported, executed or compiled.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from urllib.parse import urlsplit

from . import extract, mechanisms

GROUPS = ("config", "implementation", "tensors", "card", "derived")
STATEMENTS = ("config", "implementation", "card")
LINK = re.compile(r"\]\(\s*(https?://[^)\s]+)|(?<![(\w])(https?://[^\s)<>\"']+)")
TEST_FILE = re.compile(r"(^|/)(tests?/|test_[^/]*\.py$|[^/]*_test\.py$)")
SKIP_JSON = re.compile(
    r"(^|/)(tokenizer[^/]*|special_tokens_map|generation_config|preprocessor_config|[^/]*index)\.json$"
)
CONFIG_NAME = re.compile(r"config|params|args", re.IGNORECASE)
ARXIV = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?")
JIT = re.compile(r"(^|\.)(jit|kernel|autotune|prim_func)$")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------- which sources a checkpoint offers


def readme_links(text: str) -> list[str]:
    """Every absolute link in a README, in order of first appearance, with trailing punctuation removed."""
    out = []
    for m in LINK.finditer(text or ""):
        url = (m.group(1) or m.group(2)).rstrip(".,;:'\"")
        if url not in out:
            out.append(url)
    return out


def classify_link(url: str, repo: str, rev: str, official: set[str]) -> dict | None:
    """What a README link offers as evidence, or None for badges, chat, social and unofficial links.

    A link into the checkpoint's own repository is re-pinned to the requested revision: the README's `main` is
    not the revision under review. GitHub repositories count only under an official organisation.
    """
    parts = urlsplit(url)
    host, path = (parts.hostname or "").casefold(), [p for p in parts.path.split("/") if p]
    if m := ARXIV.search(url):
        return {"kind": "report", "origin": "arxiv", "id": m.group(1), "url": f"https://arxiv.org/abs/{m.group(1)}"}
    if host == "huggingface.co" and len(path) >= 5 and path[2] in ("blob", "resolve"):
        if f"{path[0]}/{path[1]}".casefold() == repo.casefold():
            name = "/".join(path[4:])
            return {"kind": "repository_file", "origin": "huggingface", "path": name, "revision": rev,
                    "linked_revision": path[3]}  # fmt: skip
        return None
    if host == "github.com" and len(path) >= 2 and path[0].casefold() in official:
        if path[1].endswith((".svg", ".png", ".jpg", ".jpeg")) or (len(path) > 2 and path[2] in ("issues", "pulls")):
            return None
        if len(path) > 4 and path[2] == "blob" and path[-1].endswith((".svg", ".png", ".jpg", ".jpeg", ".gif")):
            return None
        return {"kind": "code_repository", "origin": "github", "owner": path[0], "name": path[1].removesuffix(".git")}
    if host == "github.com" and len(path) >= 2 and not url.endswith((".svg", ".png", ".jpg", ".jpeg", ".gif")):
        # Recorded so a reviewer sees it, never followed: the organisation is not an official namespace.
        return {"kind": "not_followed", "origin": "github", "owner": path[0], "name": path[1],
                "reason": f"GitHub organisation {path[0]} is not an official namespace of this publisher"}  # fmt: skip
    if parts.path.casefold().endswith(".pdf") and host.endswith(tuple(official_hosts(official))):
        return {"kind": "report", "origin": "link", "url": url}
    return None


def official_hosts(official: set[str]) -> list[str]:
    return [f"{o}.com" for o in official] + [f"{o}.ai" for o in official]


def repository_roles(files: list[str]) -> dict[str, list[str]]:
    """Files of a pinned repository grouped by the evidence they can carry (paths only; nothing is read)."""
    roles = {"config": [], "card": [], "implementation": [], "implementation_config": [], "report": [], "index": []}
    for f in sorted(files):
        name = f.rsplit("/", 1)[-1]
        if f in ("config.json", "params.json"):
            roles["config"].append(f)
        elif f == "README.md":
            roles["card"].append(f)
        elif f.endswith(".py") and not TEST_FILE.search(f):
            roles["implementation"].append(f)
        elif f.endswith(".json") and "/" in f and not SKIP_JSON.search(f) and CONFIG_NAME.search(name):
            roles["implementation_config"].append(f)  # bound to code only if a scanned class reads its keys
        elif name.endswith(".pdf"):
            roles["report"].append(f)
        elif name == "model.safetensors.index.json":
            roles["index"].append(f)
    return roles


# ---------------------------------------------------------------- reading implementation code (ast only)


def _literal(node):
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError, TypeError):
        return None


def scan_code(path: str, text: str) -> dict:
    """Classes, configuration fields with their defaults, kernels and attribute reads, each with a line number.

    `ast.parse` builds a syntax tree; nothing in the file is imported, compiled to bytecode or run.
    """
    out = {"path": path, "classes": [], "fields": {}, "kernels": [], "reads": {}, "calls": {}, "error": None}
    try:
        tree = ast.parse(text, filename=path)
    except SyntaxError as error:
        out["error"] = f"SyntaxError: {error.msg} (line {error.lineno})"
        return out
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            bases = [ast.unparse(b) for b in node.bases]
            out["classes"].append({"name": node.name, "line": node.lineno, "bases": bases})
            fields = {}
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    fields[item.target.id] = {
                        "line": item.lineno,
                        "default": _literal(item.value) if item.value else None,
                    }
            if fields:
                out["fields"][node.name] = fields
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names = [ast.unparse(d.func if isinstance(d, ast.Call) else d) for d in node.decorator_list]
            if any(JIT.search(n) for n in names):
                out["kernels"].append({"name": node.name, "line": node.lineno, "decorators": names})
        elif isinstance(node, ast.Attribute) and _config_object(node.value):
            out["reads"].setdefault(node.attr, node.lineno)
        if isinstance(node, ast.Call):
            # Call sites (self.q_proj(...), apply_rotary_pos_emb(...)): where an implementation applies an operation.
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None
            if name:
                out["calls"].setdefault(name, []).append(node.lineno)
            if isinstance(func, ast.Attribute) and isinstance(func.value, (ast.Name, ast.Attribute)):
                qualified = ast.unparse(func)  # self.q_proj, past_key_values.update: a generic name made specific
                if qualified != name and qualified.count(".") <= 3:
                    out["calls"].setdefault(qualified, []).append(node.lineno)
    out["classes"].sort(key=lambda c: c["line"])
    out["calls"] = {k: sorted(set(v)) for k, v in sorted(out["calls"].items())}
    out["structure"] = class_structure(tree)
    out["kernels"].sort(key=lambda k: k["line"])
    return out


def _callee(node):
    """(short name, qualified name) of a call: self.q_proj(...) -> ("q_proj", "self.q_proj")."""
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr, ast.unparse(func) if isinstance(func.value, (ast.Name, ast.Attribute)) else func.attr
    if isinstance(func, ast.Name):
        return func.id, func.id
    return None, None


def _ordered_calls(body):
    """Calls in a function body in evaluation order: arguments before the call that uses them, statements in
    sequence, so self.q_norm(self.q_proj(x)) lists q_proj before q_norm. Nested functions and classes are skipped:
    they are not executed by this body."""
    out = []

    def visit(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        for child in ast.iter_child_nodes(node):
            visit(child)
        if isinstance(node, ast.Call):
            name, qualified = _callee(node)
            if name:
                out.append({"name": name, "qualified": qualified, "line": node.lineno, "order": len(out)})

    for statement in body:
        visit(statement)
    return out


def _residual_adds(body):
    """Lines of `residual + x` (either order): the residual connections a forward body makes."""
    lines = []
    for statement in body:
        for node in ast.walk(statement):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                names = {n.id for n in (node.left, node.right) if isinstance(n, ast.Name)}
                if "residual" in names:
                    lines.append(node.lineno)
    return sorted(lines)


def class_structure(tree) -> dict:
    """Per class: the modules __init__ builds (self.x = Constructor(...)) and, per method, its calls in evaluation
    order and its residual additions. Static: read from the syntax tree, never executed."""
    out = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        entry = {"line": node.lineno, "bases": [ast.unparse(b) for b in node.bases], "builds": {}, "methods": {}}
        for item in node.body:
            if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            entry["methods"][item.name] = {"line": item.lineno, "calls": _ordered_calls(item.body),
                                           "residual_adds": _residual_adds(item.body)}  # fmt: skip
            if item.name == "__init__":
                for stmt in ast.walk(item):
                    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                        target = stmt.targets[0]
                        if (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                                and target.value.id == "self"):  # fmt: skip
                            built = sorted({_callee(c)[0] for c in ast.walk(stmt.value) if isinstance(c, ast.Call)}
                                           - {None})  # fmt: skip
                            subscripts = [
                                ast.unparse(x.value) for x in ast.walk(stmt.value) if isinstance(x, ast.Subscript)
                            ]
                            keywords = {k.arg: ast.unparse(k.value) for k in getattr(stmt.value, "keywords", [])
                                        if k.arg}  # fmt: skip
                            entry["builds"][target.attr] = {"line": stmt.lineno, "constructors": built,
                                                            "subscripts": subscripts, "keywords": keywords}  # fmt: skip
        out[node.name] = entry
    return out


CONFIG_NAMES = {"args", "config", "cfg", "params", "model_args", "text_config"}


def _config_object(node) -> bool:
    """`args`, `config`, ... or `self.config`, `self.args`: the objects a model reads its configuration from."""
    if isinstance(node, ast.Name):
        return node.id in CONFIG_NAMES
    return isinstance(node, ast.Attribute) and node.attr in CONFIG_NAMES and isinstance(node.value, ast.Name)


def config_readers(scans) -> dict[str, list[dict]]:
    """{config key: [where an implementation reads it]} from (repo, scan, sha256 of the code) triples."""
    out: dict[str, list[dict]] = {}
    for repo, scan, digest in scans:
        for key, line in scan["reads"].items():
            out.setdefault(key, []).append({"repo": repo, "file": scan["path"], "line": line, "sha256": digest})
    return {k: sorted(v, key=lambda r: (r["repo"], r["file"])) for k, v in out.items()}


def bind_configs(configs: dict[str, dict], scans: list[dict]) -> list[dict]:
    """Implementation configs: a JSON file whose keys are fields of one scanned configuration class.

    A JSON file is bound only when at least half of its keys (and at least three) are fields of that class, so a
    stray JSON in the repository never becomes implementation evidence.
    """
    bound = []
    for path, cfg in sorted(configs.items()):
        if not isinstance(cfg, dict) or not cfg:
            continue
        best = None
        for scan in scans:
            for cls, fields in scan["fields"].items():
                shared = set(cfg) & set(fields)
                if len(shared) >= 3 and len(shared) * 2 >= len(cfg) and (best is None or len(shared) > best[0]):
                    best = (len(shared), scan["path"], cls, fields)
        if best:
            bound.append({"path": path, "code": best[1], "class": best[2], "fields": best[3], "keys": sorted(cfg)})
    return bound


def implementation_facts(cfg: dict, config_keys: dict[str, str] | None = None) -> dict:
    """Facts an implementation config states directly: {fact: (value, "file:key")}.

    Two readers, both generic: the production extractors (HF-style or native key names), keeping only facts read
    from exactly one key present in the file, so an extractor default for an absent key ("Dense", 0) is never
    evidence; and `config_keys` ({fact: config.json key}), matching a key spelled identically in both files.
    """
    facts = {}
    for reader in (extract.extract_mistral_params, lambda c: extract.extract_with_usage(c)[0]):
        try:
            found = reader(cfg)
        except Exception:  # noqa: BLE001 - an implementation config in another dialect is simply not read
            continue
        found = found[0] if isinstance(found, tuple) else found
        for key, (value, where) in found.items():
            keys = _config_keys(where) if isinstance(where, str) else []
            if key.startswith("_") or value is None or key in facts or len(keys) != 1 or keys[0] not in cfg:
                continue
            facts[key] = (value, f"implementation:{keys[0]}")
    for fact, key in (config_keys or {}).items():
        if fact not in facts and key in cfg and cfg[key] is not None:
            facts[fact] = (cfg[key], f"implementation:{key}")
    return facts


# ---------------------------------------------------------------- tensor measurements (registry rules)

LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _expression(text: str):
    tree = ast.parse(text, mode="eval").body

    def check(node):
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            return check(node.left) | check(node.right)
        if isinstance(node, ast.Name):
            return {node.id}
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return set()
        raise ValueError(f"tensor rule expression {text!r}: only fact names, integers, +, - and *")

    return tree, check(tree)


def _evaluate(node, env):
    if isinstance(node, ast.BinOp):
        a, b = _evaluate(node.left, env), _evaluate(node.right, env)
        return a + b if isinstance(node.op, ast.Add) else a - b if isinstance(node.op, ast.Sub) else a * b
    if isinstance(node, ast.Name):
        return env[node.id]
    return node.value


def _solve(node, env, unknown, target):
    """The value of `unknown` that makes the expression equal `target`, when the expression is affine in it."""
    at = lambda x: _evaluate(node, {**env, unknown: x})  # noqa: E731
    slope = at(1) - at(0)
    if slope == 0 or (target - at(0)) % slope:
        return None
    value = (target - at(0)) // slope
    return value if at(value) == target else None


def _shapes(inventory: dict, pattern: str, dim: int, layers: set[int] | None):
    """({shape value: [tensor names]}, {layer indices with a matching tensor}) in the selected decoder layers."""
    rx, found, seen = re.compile(pattern), {}, set()
    for name, spec in inventory.items():
        if not rx.search(name):
            continue
        m = LAYER.search(name)
        if layers is not None and (not m or int(m.group(1)) not in layers):
            continue
        shape = spec["shape"]
        if -len(shape) <= dim < len(shape):
            found.setdefault(shape[dim], []).append(name)
            if m:
                seen.add(int(m.group(1)))
    return found, seen


def _values(shapes: dict) -> dict:
    """{value: {"tensors": n, "example": first tensor name}} for a report."""
    return {v: {"tensors": len(n), "example": sorted(n)[0]} for v, n in sorted(shapes.items())}


def tensor_measurements(inventory: dict, facts: dict) -> tuple[dict[str, list[dict]], list[dict]]:
    """Measure facts from header shapes with the registry's tensor rules, and report every rule's outcome.

    A `measure` rule reads one dimension directly. An `equals` rule relates a dimension to an expression of facts:
    when every other fact in it is itself measured, it solves for the remaining one; otherwise it checks the stated
    values. Rules apply only to decoder layers of their registered layer kinds.

    Returns (measurements, relations). Every applicable rule produces one relation with a `status`:
      holds / fails        the expression and the tensor dimension agree / disagree
      measured / solved    a measure rule read one value / an equals rule determined the one unmeasured fact
      layers_differ        matching tensors in different layers have different dimensions
      incomplete           some applicable layers carry the tensor and others do not
      missing              a `required` tensor is absent from every applicable layer
      unchecked            an equals rule whose facts are not all known (nothing to compare)
    Every status other than holds, measured, solved and unchecked adds a `conflict` entry to each fact the rule
    involves (and to `layer_types` for a required tensor), so a contradiction can never qualify silently. Valid
    measurements from other rules are kept as they are.
    """
    kinds = facts.get("layer_types") or []
    rules = mechanisms.registry()["tensor_evidence"]
    out: dict[str, list[dict]] = {}
    relations: list[dict] = []

    def layers_for(rule):
        if not rule["kinds"]:
            return None
        wanted = {mechanisms.canonical(k) for k in rule["kinds"]}
        return {i for i, k in enumerate(kinds) if mechanisms.canonical(k) in wanted}

    def add(fact, value, rule, names, how):
        out.setdefault(fact, []).append({
            "value": value, "rule": rule["id"], "how": how,
            "tensor": sorted(names)[0], "tensors": len(names), "dim": rule["dim"],
        })  # fmt: skip

    def conflict(rule, involved, status, detail, shapes=None):
        relation = {"rule": rule["id"], "status": status, "holds": False, "detail": detail, "tensor": rule["tensor"],
                    "dim": rule["dim"], "facts": sorted(involved), **({"values": _values(shapes)} if shapes else {})}  # fmt: skip
        relations.append(relation)
        targets = set(involved) | ({"layer_types"} if rule.get("required") else set())
        for fact in sorted(targets):
            out.setdefault(fact, []).append({"value": None, "rule": rule["id"], "how": f"{status}: {detail}",
                                             "tensor": rule["tensor"], "dim": rule["dim"], "conflict": True})  # fmt: skip

    def coverage(rule, involved, layers, seen, shapes):
        """False (and a recorded conflict) when the tensors do not cover the applicable layers consistently."""
        if layers is not None and not seen:
            if rule.get("required"):
                conflict(rule, involved, "missing",
                         f"no tensor matches {rule['tensor']} in any of the {len(layers)} applicable layers")  # fmt: skip
            return False
        if layers is not None and seen != layers:
            absent = sorted(layers - seen)
            conflict(rule, involved, "incomplete",
                     f"{len(seen)} of {len(layers)} applicable layers carry the tensor; missing in layers "
                     f"{absent[:8]}{' ...' if len(absent) > 8 else ''}", shapes)  # fmt: skip
            return False
        if len(shapes) > 1:
            conflict(rule, involved, "layers_differ", f"dimension {rule['dim']} differs across layers", shapes)
            return False
        return bool(shapes)

    measured = {}
    for rule in [r for r in rules if "measure" in r]:
        layers = layers_for(rule)
        if layers == set():
            continue
        shapes, seen = _shapes(inventory, rule["tensor"], rule["dim"], layers)
        if not coverage(rule, {rule["measure"]}, layers, seen, shapes):
            continue
        ((value, names),) = shapes.items()
        measured.setdefault(rule["measure"], value)
        add(rule["measure"], value, rule, names, "shape")
        relations.append({"rule": rule["id"], "status": "measured", "holds": True, "facts": [rule["measure"]],
                          "tensor": sorted(names)[0], "dim": rule["dim"], "tensor_value": value})  # fmt: skip
    for rule in [r for r in rules if "equals" in r]:
        layers = layers_for(rule)
        if layers == set():
            continue
        tree, needed = _expression(rule["equals"])
        shapes, seen = _shapes(inventory, rule["tensor"], rule["dim"], layers)
        if not coverage(rule, needed, layers, seen, shapes):
            continue
        ((target, names),) = shapes.items()
        base = {"rule": rule["id"], "equals": rule["equals"], "tensor": sorted(names)[0], "dim": rule["dim"],
                "tensor_value": target, "facts": sorted(needed)}  # fmt: skip
        unknown = [f for f in needed if f not in measured]
        if len(unknown) == 1 and all(f in measured for f in needed - set(unknown)):
            env = {f: measured[f] for f in needed if f in measured}
            if (value := _solve(tree, env, unknown[0], target)) is not None:
                add(unknown[0], value, rule, names, f"solved from {rule['equals']} = {target}")
                measured.setdefault(unknown[0], value)
                relations.append({**base, "status": "solved", "holds": True, "solved": {unknown[0]: value}})
                continue
            conflict(rule, needed, "fails", f"no integer {unknown[0]} makes {rule['equals']} = {target}", shapes)
            continue
        known = {f: measured.get(f, facts.get(f)) for f in needed}
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in known.values()):
            relations.append({**base, "status": "unchecked", "holds": None,
                              "detail": f"not every fact in {rule['equals']} is known"})  # fmt: skip
            continue
        value = _evaluate(tree, known)
        inputs = {f: ("tensors" if f in measured else "stated", v) for f, v in sorted(known.items())}
        if value != target:
            relations.append({**base, "status": "fails", "holds": False, "expression_value": value, "inputs": inputs})
            for fact in sorted(needed):
                out.setdefault(fact, []).append({
                    "value": None, "rule": rule["id"], "conflict": True, "tensor": sorted(names)[0], "dim": rule["dim"],
                    "how": f"fails: {rule['equals']} = {value}, tensor dim {rule['dim']} = {target}",
                })  # fmt: skip
            continue
        relations.append({**base, "status": "holds", "holds": True, "expression_value": value, "inputs": inputs})
        for f in sorted(needed - set(measured)):
            out.setdefault(f, []).append({
                "value": facts[f], "rule": rule["id"], "consistency": True,
                "how": f"consistent: {rule['equals']} = {value}, tensor dim {rule['dim']} = {target}",
                "tensor": sorted(names)[0], "tensors": len(names), "dim": rule["dim"],
            })  # fmt: skip
    return out, relations


def tensor_issues(relations: list[dict]) -> list[dict]:
    """Relations that contradict the claims: failures, differing layers, incomplete or missing tensors."""
    return [r for r in relations if r["status"] in ("fails", "layers_differ", "incomplete", "missing")]


def _measured(tensors: dict) -> dict:
    """{fact: value} for facts with one direct tensor measurement (not a consistency check)."""
    out = {}
    for fact, items in tensors.items():
        if any(m.get("conflict") for m in items):
            continue  # a contradicted measurement never selects or rejects a config
        values = {json.dumps(m["value"]) for m in items if not m.get("consistency") and m["value"] is not None}
        if len(values) == 1:
            out[fact] = json.loads(values.pop())
    return out


def overlaps(stated: dict, tensors: dict) -> bool:
    return bool(set(stated) & set(_measured(tensors)))


def disagreements(stated: dict, tensors: dict) -> list[str]:
    """Facts a config states differently from the tensor measurement, as `fact: stated X, tensors Y`."""
    measured = _measured(tensors)
    return [f"{f}: stated {stated[f][0]}, tensors {measured[f]}" for f in sorted(set(stated) & set(measured))
            if not _same(stated[f][0], measured[f])]  # fmt: skip


# ---------------------------------------------------------------- the per-claim ledger


def config_keys(record: dict) -> dict[str, str]:
    """{fact: config.json key} for facts read from exactly one config key (the facts' and checks' evidence)."""
    out = {}
    cands = [(f, v.get("evidence")) for f, v in record["facts"].items()]
    cands += [(c["field"], x["evidence"]) for c in record.get("checks", []) for x in c.get("candidates", [])]
    for fact, where in cands:
        if isinstance(where, str) and where.startswith("config:") and len(keys := _config_keys(where)) == 1:
            out.setdefault(fact, keys[0])
    return out


class _JsonLines:
    """Line numbers of every member and element in a JSON text: {(key or index, ...): line}.

    A small recursive-descent reader that follows the JSON grammar only to record where each value starts; the
    values themselves come from json.loads. Repeated keys in one object keep the last, as json.loads does.
    """

    def __init__(self, text: str):
        self.text, self.pos, self.line, self.out = text, 0, 1, {}
        self.value(())
        self.space()
        if self.pos != len(text):
            raise ValueError("trailing data after the JSON value")

    def space(self):
        while self.pos < len(self.text) and self.text[self.pos] in " \t\r\n":
            self.line += self.text[self.pos] == "\n"
            self.pos += 1

    def expect(self, char):
        self.space()
        if self.text[self.pos : self.pos + 1] != char:
            raise ValueError(f"expected {char!r} at line {self.line}")
        self.pos += 1

    def string(self):
        self.expect('"')
        start = self.pos
        while self.text[self.pos] != '"':
            self.pos += 2 if self.text[self.pos] == "\\" else 1
        self.pos += 1
        return json.loads(self.text[start - 1 : self.pos])

    def value(self, path):
        self.space()
        char = self.text[self.pos : self.pos + 1]
        if char == "{":
            self.pos += 1
            self.space()
            if self.text[self.pos] == "}":
                self.pos += 1
                return
            while True:
                self.space()
                line, key = self.line, self.string()
                self.out[(*path, key)] = line
                self.expect(":")
                self.value((*path, key))
                self.space()
                self.pos += 1
                if self.text[self.pos - 1] == "}":
                    return
                if self.text[self.pos - 1] != ",":
                    raise ValueError(f"expected ',' or '}}' at line {self.line}")
        elif char == "[":
            self.pos += 1
            self.space()
            if self.text[self.pos] == "]":
                self.pos += 1
                return
            index = 0
            while True:
                self.space()
                self.out[(*path, index)] = self.line
                self.value((*path, index))
                self.space()
                self.pos += 1
                if self.text[self.pos - 1] == "]":
                    return
                if self.text[self.pos - 1] != ",":
                    raise ValueError(f"expected ',' or ']' at line {self.line}")
                index += 1
        elif char == '"':
            self.string()
        else:
            end = self.pos
            while end < len(self.text) and self.text[end] not in ",}] \t\r\n":
                end += 1
            json.loads(self.text[self.pos : end])  # a number, true, false or null, or a ValueError
            self.pos = end


def json_locations(text: str) -> dict[tuple, int]:
    """{path: line} for a JSON text; empty when the text is not valid JSON (a location is never guessed)."""
    try:
        return _JsonLines(text).out
    except (ValueError, IndexError):
        return {}


def json_path(key: str) -> tuple:
    """A dotted config path as the extractor cites it ("text_config.layer_types.3") as a path tuple."""
    return tuple(int(p) if p.isdigit() else p for p in key.split("."))


def json_line(text: str, key: str) -> int | None:
    """1-based line of the exact path `key` (dotted, from the document root), or None if that path is absent."""
    return json_locations(text).get(json_path(key))


def _config_keys(where: str) -> list[str]:
    body = where.split(":", 1)[1] if ":" in where else where
    body = re.sub(r"\(.*?\)", "", body)
    return [k for k in re.split(r"[ +/]+", body) if re.fullmatch(r"[A-Za-z_][\w.]*", k)]


def ledger(*, record: dict, sources: dict, tensors: dict, implementation: list[dict], unavailable: list[dict]) -> dict:
    """Every claim with the sources that state or measure it, their exact locations, and one status.

    record          production analysis record (facts with evidence strings, verifier checks)
    sources         {source id: {"path", "sha256", "text" (for text sources)}} of pinned files
    tensors         tensor_measurements(...) output
    implementation  bound implementation configs, each with "facts" from implementation_facts and "text"
    unavailable     sources that could not be pinned (gated, missing, too large), with reasons
    """
    facts = record["facts"]
    checks = {c["field"]: c for c in record.get("checks", [])}
    config = sources.get("config")
    claims = {}
    for field in sorted(set(facts) | set(checks) | set(tensors)):
        if field.startswith("_"):
            continue
        evidence = []
        fact = facts.get(field)
        stated = [(fact["value"], fact["evidence"])] if fact and isinstance(fact.get("evidence"), str) else []
        stated += [(c["value"], c["evidence"]) for c in (checks.get(field) or {}).get("candidates", [])]
        for value, where in stated:
            if where.startswith("config:") and config:
                keys = _config_keys(where)
                evidence.append({
                    "group": "config", "value": value, "source": config["path"], "sha256": config["sha256"],
                    "location": [{"key": k, "line": json_line(config["text"], k)} for k in keys],
                })  # fmt: skip
                break  # one config statement per claim: the fact and its check cite the same key
        for cand in (checks.get(field) or {}).get("candidates", []):
            kind = cand["evidence"].split(":", 1)[0]
            if kind in ("card", "derived"):
                evidence.append({"group": kind, "value": cand["value"], "source": cand["evidence"],
                                 **({"raw": cand["raw"]} if "raw" in cand else {})})  # fmt: skip
            elif kind == "weights" and field not in tensors:
                evidence.append({"group": "tensors", "value": cand["value"], "source": "tensors.json.gz",
                                 "how": cand["evidence"].split(":", 1)[1]})  # fmt: skip
        for impl in implementation:
            if field in impl["facts"]:
                value, where = impl["facts"][field]
                keys = _config_keys(where)
                code_fields = impl["fields"]
                evidence.append({
                    "group": "implementation", "value": value, "repo": impl["repo"], "source": impl["path"],
                    "sha256": impl["sha256"],
                    "location": [{"key": k, "line": json_line(impl["text"], k)} for k in keys],
                    "read_by": [{"repo": impl["repo"], "file": impl["code"], "sha256": impl["code_sha256"],
                                 "class": impl["class"], "field": k, "line": code_fields[k]["line"]}
                                for k in keys if k in code_fields],
                })  # fmt: skip
        for m in tensors.get(field, []):
            evidence.append({"group": "tensors", "source": "tensors.json.gz", **m})
        claims[field] = {"status": status(evidence, unavailable), "evidence": evidence}
    return claims


def _same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def status(evidence: list[dict], unavailable: list[dict]) -> str:
    if any(e.get("conflict") for e in evidence):
        return "conflicting"  # a tensor relation, layer coverage or layer agreement contradicts the claim
    values = [e for e in evidence if e.get("value") is not None]
    if not values:
        return "unavailable" if unavailable else "missing"
    first = values[0]["value"]
    if any(not _same(first, e["value"]) for e in values[1:]):
        return "conflicting"
    groups = {e["group"] for e in values}
    measured = any(e["group"] == "tensors" and not e.get("consistency") for e in values)
    if measured and len(groups) >= 2:
        return "verified"
    if len(groups & set(STATEMENTS)) >= 2 or (len(groups) >= 2 and not measured):
        return "corroborated"
    return "single_source"


def summary(claims: dict) -> dict:
    out = dict.fromkeys(("verified", "corroborated", "single_source", "conflicting", "missing", "unavailable"), 0)
    for c in claims.values():
        out[c["status"]] += 1
    return out
