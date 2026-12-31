"""Local-only repeated-stack Reader, with separate evaluation of the serialized candidate."""

import argparse
import ast
import hashlib
import json
import re
import shutil
from pathlib import Path

import preview_dirs
import release
import visit_flow
import visit_review
import visit_score
import web_release
import yaml

from integrated.render import compare, model_colours

ROOT = release.ROOT


def read(entry):
    data = Path(entry["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError("changed evidence")
    return data


def constructors(cls):
    """Resolve only unambiguous module constructors. Retain alternatives as unknown."""
    found = {}
    for method in cls.body:
        if isinstance(method, ast.FunctionDef) and method.name == "__init__":
            for stmt in ast.walk(method):
                if isinstance(stmt, ast.Assign):
                    for dest in stmt.targets:
                        if isinstance(dest, ast.Attribute):
                            typ = ast.unparse(stmt.value.func) if isinstance(stmt.value, ast.Call) else None
                            found.setdefault(ast.unparse(dest), set()).add(typ)
    return {k: next(iter(v)) for k, v in found.items() if len(v) == 1 and None not in v}


def op_kind(symbol):
    # Classify source calls, without inferring which execution path reaches them.
    name = symbol.split(".")[-1]
    for suffix, kind in [
        ("UnweightedRMSNorm", "rmsnorm_unweighted"),
        ("RMSNorm", "rmsnorm"),
        ("LayerNorm", "layernorm"),
        ("ShortConvolution", "short_conv"),
        ("MessageGate", "message_gate"),
        ("L2Clip", "l2_clip"),
        ("BlockAttentionResidual", "block_attention_residual"),
        ("MessageAttentionResidual", "message_attention_residual"),
        ("RelativePositionBias", "relative_position_bias"),
        ("TopKRouter", "router"),
        ("Experts", "experts"),
        ("LogScale", "log_scale"),
        ("Embedding", "lookup"),
        ("Projection", "projection"),
        ("Linear", "projection"),
        ("Attention", "attention"),
    ]:
        if name.endswith(suffix):
            return kind
    return {
        "linear": "projection",
        "masked_scatter": "replace",
        "attention_interface": "attention",
        "softcap": "softcap",
        "gelu": "activation",
        "cat": "concat",
        "apply_rotary_pos_emb": "rope",
    }.get(name)


def operations(inputs):
    """Source index of assignments, dependencies and calls, scoped to their defining functions."""
    index = []
    for label, entry in inputs.items():
        if not entry["path"].endswith(".py"):
            continue
        tree = ast.parse(read(entry))
        parent = {child: n for n in ast.walk(tree) for child in ast.iter_child_nodes(n)}
        modules = {cls.name: constructors(cls) for cls in ast.walk(tree) if isinstance(cls, ast.ClassDef)}
        owners = {f: cls.name for cls in ast.walk(tree) if isinstance(cls, ast.ClassDef) for f in cls.body}
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef) or fn.name.startswith("__"):
                continue
            stored = {}
            for s in sorted(
                (
                    n
                    for n in ast.walk(fn)
                    if isinstance(n, (ast.Assign, ast.Return, ast.AugAssign))
                    or (label == "drafter" and isinstance(n, ast.Expr) and isinstance(n.value, ast.Call))
                ),
                key=lambda n: n.lineno,
            ):
                if not s.value or s.end_lineno - s.lineno >= 60:
                    continue
                guards = []
                child = s
                while child is not fn:
                    outer = parent[child]
                    if isinstance(outer, ast.If):
                        test = ast.unparse(outer.test)
                        guards.append(test if child in outer.body else "not (" + test + ")")
                    child = outer
                refs = {v.id for v in ast.walk(s.value) if isinstance(v, ast.Name)}
                target = (
                    ast.unparse(s.targets[0])
                    if isinstance(s, ast.Assign)
                    else "call"
                    if isinstance(s, ast.Expr)
                    else "return"
                    if isinstance(s, ast.Return)
                    else ast.unparse(s.target)
                )
                calls = [ast.unparse(c.func) for c in ast.walk(s.value) if isinstance(c, ast.Call)]
                types = modules.get(owners.get(fn), {})
                bindings = {call: types.get(call, call) for call in calls}
                kinds = sorted({kind for symbol in bindings.values() if (kind := op_kind(symbol))})
                index.append(
                    dict(
                        source=label,
                        scope=owners.get(fn, "") + "." + fn.name,
                        expression=ast.unparse(s.value),
                        line=s.lineno,
                        end=s.end_lineno,
                        target=target,
                        guards=guards,
                        calls=calls,
                        bindings=bindings,
                        kinds=kinds,
                        dependencies=sorted({stored[v] for v in refs if v in stored}),
                    )
                )
                for v in ast.walk(s):
                    if isinstance(v, ast.Name) and isinstance(v.ctx, ast.Store):
                        stored[v.id] = s.lineno
    return index


def generate(packet, exchange, out):
    visit_review.export(packet, exchange, out)
    doc = yaml.safe_load((out / "candidate.yaml").read_bytes())
    pk = yaml.safe_load(packet.read_bytes())
    cfg = json.loads(read(pk["config"]))
    c = cfg["text_config"]
    mid, rev = doc["checkpoint"].split("@")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", mid) or not re.fullmatch("[a-f0-9]{40}", rev):
        raise ValueError("invalid checkpoint")
    trace = doc["trace"]
    ca, p = trace["cache"], trace["parameters"]
    windows = {layer["kv"]["limit"] for layer in ca["layers"]} - {None}
    (window,) = windows
    layers = ["sliding_attention" if layer["kv"]["limit"] else "full_attention" for layer in ca["layers"]]
    context = c["model_max_length"]
    active = p["unique"] - p["vision"] - c["vocab_size"] * c["hidden_size"]
    pub = dict(
        model_type=cfg["model_type"],
        num_layers=len(layers),
        hidden_size=c["hidden_size"],
        num_attention_heads=c["num_attention_heads"],
        num_kv_heads=c["num_key_value_heads"],
        head_dim=c["head_dim"],
        attention_type="Looped GQA" if c["num_attention_heads"] > c["num_key_value_heads"] else "Looped attention",
        moe_num_experts=c["n_routed_experts"],
        moe_active_experts=c["num_experts_per_tok"],
        moe_expert_intermediate=c["intermediate_size"],
        vocab_size=c["vocab_size"],
        execution_visits=len(trace["visits"]),
        unpadded_vocab_size=c.get("unpadded_vocab_size"),
        sliding_window=c["sliding_window_size"],
        final_logit_softcapping=c.get("final_logit_softcapping"),
        num_mtp_layers=cfg["mtp_config"]["num_hidden_layers"],
        params_total=p["main"],
        params_active=p["unique"],
        params_active_non_embedding=active,
        context_length=context,
    )
    model = dict(
        id=mid,
        title=mid.split("/")[-1],
        publisher=pk["publisher"],
        layers=layers,
        context=context,
        pub=pub,
        params=dict(total=p["main"], active=p["unique"], active_non_embedding=active, mtp=p["mtp"]),
        cache=dict(fixed=ca["conv_fixed"], grow=ca["after"], window=window, window_full=ca["window_fixed"]),
        config=f"https://huggingface.co/{mid}/blob/{rev}/config.json",
        date="Local qualification",
        diagram=dict(id=mid),
        qualification=True,
    )
    doc.update(
        model=model,
        flow=visit_flow.extract(packet, json.loads((exchange / "inputs.json").read_bytes())),
        vision=cfg["vision_config"],
        drafter=cfg["mtp_config"],
        source_index=operations(json.loads((exchange / "inputs.json").read_bytes())),
    )
    doc["flow"]["modules"].update(visit_flow.draft_methods(doc["source_index"]))
    # Bind cross-pass edges to actual visit outputs. Never treat the saved restart as a message.
    graph = []
    for row in trace["visits"]:
        m = row.get("message")
        graph.append(
            dict(
                visit=row["visit"],
                hidden=row["hidden"],
                attention_history=row["blocks"],
                mlp_history=row["mlp_blocks"],
                messages={k: [*m["blocks"], m["final"]] for k in m["gates"]} if m else {},
            )
        )
    doc["visit_graph"] = graph
    doc["format"] = "repeated-reader-preview-v1"
    doc["schedule_evidence"] = sorted(
        {r["line"] for r in trace["visits"]} | {r["message"]["line"] for r in trace["visits"] if "message" in r}
    )
    doc["sources"] = {entry["path"].split("/")[-1]: entry["url"] for entry in pk["sources"]}
    doc["decoder_url"] = next(entry["url"] for entry in pk["sources"] if entry["sha256"] == doc["inputs"]["decoder"])
    target = out / "reader.yaml"
    target.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    return target


def compare_preview(lib):
    """Only adapt the local Compare template. Check every insertion point."""
    page = compare(lib)
    for anchor, replacement in [
        (
            "<span>⊕</span> Residual add",
            """'+(P(m,'execution_visits')?'Block attention residual':'<span>⊕</span> Residual add')+'""",
        ),
        (
            "fmt(P(m,'vocab_size'))+'-way projection'",
            "fmt(P(m,'unpadded_vocab_size')||P(m,'vocab_size'))+'-way projection'",
        ),
        (
            "esc(g.range)",
            """esc(g.range)+(P(m,'execution_visits')?' · '+fmt(P(m,'execution_visits'))+' total decoder visits':'')""",
        ),
    ]:
        if page.count(anchor) != 1:
            raise ValueError("Compare template changed")
        page = page.replace(anchor, replacement)
    return page


def build(name, packet, exchange, evaluation):
    with preview_dirs.staged(name, kind="release", checkpoints=[str(packet)]) as out:
        path = generate(packet, exchange, out / "generated")
        doc = yaml.safe_load(path.read_bytes())
        report = visit_score.score(doc, evaluation)
        if not all(report["checks"].values()):
            raise ValueError("failed numeric or schedule checks")
        (out / "score.json").write_text(json.dumps(report, indent=2))
        site = out / "site"
        shutil.copytree(ROOT / "site", site)
        lib = json.JSONDecoder().raw_decode((site / "reader.html").read_text().split("const D=", 1)[1])[0]
        approved = lib["models"]
        model = doc["model"]
        mid = model["id"]
        ids = [m["id"] for m in approved]
        if mid.lower() in {i.lower() for i in ids}:
            raise ValueError("duplicate checkpoint")
        colors = model_colours(ids)
        new = model_colours(ids + [mid])
        if any(colors[i] != new[i] for i in ids):
            raise ValueError("palette conflict")
        lib["models"] = [*approved, model]
        key = model["publisher"].lower()
        lib["icons"].setdefault(
            key,
            'data:image/svg+xml,%3Csvg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"%3E%3Ccircle cx="12" cy="12" r="10" fill="%23287572"/%3E%3C/svg%3E'.replace(
                '"', "%22"
            ),
        )
        (site / "catalog.js").write_text(web_release.finder(lib))
        (site / "compare.html").write_text(compare_preview(lib))
        doc["assessment"] = report["invariants"]
        payload = json.dumps({k: v for k, v in doc.items() if k != "inputs"}, ensure_ascii=True).replace("<", "\\u003c")
        script = Path(__file__).with_suffix(".js").read_text()
        page = web_release.shell(
            model["title"], f'<main id="visit"></main><script>const candidate={payload};\n{script}</script>'
        )
        (site / "visits.html").write_text(page)
        (out / "preview.json").write_text(
            json.dumps(
                dict(
                    models=len(lib["models"]),
                    approved_models=len(ids),
                    visit_route="/models/" + mid.lower(),
                    release=False,
                )
            )
        )
    print(name, mid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    for key in ["packet", "exchange", "evaluation"]:
        parser.add_argument(key, type=Path)
    opts = parser.parse_args()
    build(**vars(opts))
