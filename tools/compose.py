"""Compose a previously unseen checkpoint from registered mechanisms (Phase 6D.4). Shadow admission only.

  .venv/bin/python tools/onboard.py compose <org/name@sha>          offline: composition result, with reasons
  .venv/bin/python tools/compose.py preview <org/name@sha> ... --name <preview>
                                                                    offline: isolated Reader and Compare build

A checkpoint is admitted by structure, never by name or model type. In order, every gate must pass:

  1. identity      a pinned candidate, not excluded and not already in the catalog (no duplicate IDs)
  2. holds         no publication hold applies (DeepSeek-V3.2's indexed MLA is held explicitly)
  3. registry      every layer kind registered, every operation supported (else: the precise missing operations)
  4. evidence      collected (tools/onboard.py collect), no conflicting claim, no tensor contradiction, and every
                   fact the composition uses verified or corroborated (never a single source)
  5. composition   exactly one registry composition matches the exact tensor layout, published facts and
                   configuration policy (else: the differences from each composition)
  6. reference     the checkpoint's own Transformers implementation, pinned to a commit by collection, applies every
                   drawn operation; line anchors come from its stored call sites, never invented
  7. compiler      the reviewed family compiler (reader/admission.py) runs every structural check it always runs

The result is a candidate-v1 manifest (adapter registry-composed-v1, checked by the existing importer, which
re-derives it from pinned evidence and accepts only an exact match) and a version-2 Reader specification as
deterministic YAML. Nothing is written to the production catalog, evidence registries or release.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools"), str(ROOT / "reader")]

import yaml  # noqa: E402

from archwatch import claims, mechanisms, publication  # noqa: E402

ADAPTER = "registry-composed-v1"
ACCEPTED_EVIDENCE = ("verified", "corroborated")


class Refused(ValueError):
    def __init__(self, gate, reasons, **details):
        super().__init__(f"{gate}: " + "; ".join(reasons))
        self.gate, self.reasons, self.details = gate, list(reasons), details


# ---------------------------------------------------------------- gates


def catalog_ids():
    from catalog import CATALOG  # noqa: PLC0415

    base = yaml.safe_load(CATALOG.read_text())
    release = json.loads((ROOT / "reader/release.json").read_text())
    return {m["id"].casefold(): m["id"] for m in base["models"]} | {
        m.casefold(): m for m in [*release.get("models", []), *release.get("excluded", [])] if isinstance(m, str)
    }


def identity_gate(mid):
    from release_policy import refuse_excluded  # noqa: PLC0415

    try:
        refuse_excluded([mid], "Composition")
    except ValueError as error:
        raise Refused("identity", [str(error)]) from None
    if (known := catalog_ids().get(mid.casefold())) is not None:
        raise Refused("identity", [f"duplicate ID: {known} is already in the catalog; it keeps its reviewed route"])


def hold_gate(record):
    if reason := publication.held(record["published"]):
        raise Refused("holds", [reason], held=True)


def registry_gate(stages):
    reg = stages["registry"]
    if reg["capability"] != "supported":
        reasons = [f"unregistered layer kind {k}" for k in reg["unregistered"]]
        reasons += [f"missing operation {op}: {why}" for op, why in reg["missing_operations"].items()]
        raise Refused("registry", reasons, missing_operations=reg["missing_operations"])


def evidence_gate(stages, ledger, composition=None):
    """Collected, uncontradicted evidence; with a composition, also verified or corroborated facts for it."""
    claims_stage = stages.get("claims") or {}
    if claims_stage.get("status") != "collected" or ledger is None:
        detail = claims_stage.get("error") or claims_stage.get("next") or claims_stage.get("status")
        raise Refused("evidence", [f"claims stage is {claims_stage.get('status')}: {detail}"])
    if composition is None:
        return
    weak = {}
    for fact in composition["facts"]:
        status = (ledger["claims"].get(fact) or {}).get("status", "missing")
        if status not in ACCEPTED_EVIDENCE:
            weak[fact] = status
    if weak:
        raise Refused("evidence", [f"{f} is {s}; a composition needs verified or corroborated facts"
                                   for f, s in sorted(weak.items())], weak_facts=weak)  # fmt: skip


def _shape(expr_list, facts):
    out = []
    for dim in expr_list:
        tree, needed = claims._expression(dim)
        if not all(isinstance(facts.get(f), int) and not isinstance(facts.get(f), bool) for f in needed):
            return None
        out.append(claims._evaluate(tree, {f: facts[f] for f in needed}))
    return out


def _allowed(value, rule):
    return value in rule if isinstance(rule, list) else value == rule


def differences(name, comp, record, config):
    """Every way this checkpoint differs from one composition (empty: it matches exactly)."""
    p, out = record["published"], []
    for key, rule in comp["published"].items():
        if not _allowed(p.get(key), rule):
            out.append(f"{key} is {p.get(key)!r}, composition {name} needs {rule!r}")
    rope = p.get("rope") or {}
    if not isinstance(rope, dict) or set(rope) - set(comp["rope_keys"]):
        out.append(
            f"rope has {sorted(set(rope) - set(comp['rope_keys']))}, composition {name} allows {comp['rope_keys']}"
        )
    if p.get("sliding_window") is not None:
        out.append(f"sliding_window is {p['sliding_window']}, composition {name} has full attention only")
    n = p.get("num_layers")
    if p.get("layer_types") != [comp["layer_kind"]] * (n or 0):
        out.append(f"layer schedule is not {n} {comp['layer_kind']} layers")
    bs = p.get("block_shapes") or {}

    def compare(part, actual, expected):
        if expected is None:
            out.append(f"{part}: facts for the expected shapes are missing")
            return
        for t in sorted(set(actual) | set(expected)):
            if t not in expected:
                out.append(f"{part} tensor {t} {actual[t]} is not in composition {name}")
            elif t not in actual:
                out.append(f"{part} tensor {t} is missing (composition {name} expects {expected[t]})")
            elif actual[t] != expected[t]:
                out.append(f"{part} tensor {t} is {actual[t]}, composition {name} expects {expected[t]}")

    def expected(part):
        shapes = {t: _shape(s, p) for t, s in comp[part].items()}
        return None if any(v is None for v in shapes.values()) else shapes

    mixers = bs.get("mixers") or {}
    if set(mixers) != {comp["layer_kind"]} or (mixers.get(comp["layer_kind"]) or {}).get("layers") != n:
        out.append(f"mixers are {sorted(mixers)}, composition {name} needs {comp['layer_kind']} in all {n} layers")
    else:
        compare("mixer", mixers[comp["layer_kind"]]["tensors"], expected("mixer"))
    ffns = bs.get("ffns") or []
    if len(ffns) != 1 or ffns[0].get("layer_ranges") != [[0, (n or 0) - 1]]:
        out.append(f"feed-forward blocks do not cover all {n} layers with one layout")
    else:
        compare("ffn", ffns[0]["tensors"], expected("ffn"))
    compare("globals", bs.get("globals") or {}, expected("globals"))
    out += config_differences(name, comp, record, config)
    return out


def config_differences(name, comp, record, config):
    policy, out = comp["config"], []
    for key in record["config_coverage"]["unconsumed"]:
        if key in policy["harmless"]:
            continue
        if mechanisms.classify_config_key(key, lambda _k: False, config) == "default":
            continue  # a serialized generation default at its default value (registry serialized_defaults)
        if key not in policy["values"]:
            out.append(f"configuration key {key} is not recognised by composition {name}")
            continue
        rule, value = policy["values"][key], (config or {}).get(key, None)
        if rule == "any_when_sliding_window_off":
            if (config or {}).get("use_sliding_window") not in (False, None) or record["published"].get(
                "sliding_window"
            ):
                out.append(f"configuration key {key} matters because a sliding window is configured")
        elif not any(value is v if isinstance(v, bool) or v is None else value == v and type(value) is type(v)
                     for v in rule):  # fmt: skip
            out.append(f"configuration key {key} is {value!r}, composition {name} allows {rule!r}")
    return out


def composition_gate(record, config):
    comps = mechanisms.registry()["compositions"]
    diffs = {name: differences(name, comp, record, config) for name, comp in comps.items()}
    matches = [name for name, d in diffs.items() if not d]
    if len(matches) == 1:
        return matches[0], comps[matches[0]]
    if len(matches) > 1:
        raise Refused("composition", [f"ambiguous: compositions {matches} all match"])
    closest = sorted(diffs, key=lambda n: (len(diffs[n]), n))
    raise Refused("composition", [f"no composition matches; closest {closest[0]}: " + "; ".join(diffs[closest[0]])],
                  differences=diffs)  # fmt: skip


MODULE_LIKE = ("Linear", "Embedding", "Conv1d", "Conv2d")
STATIC = "static parse of the forward path; not executed"


def _is_module(ctor, classes):
    return ctor in classes or ctor in MODULE_LIKE or ctor.endswith(("Norm", "Embedding"))


def _builds(kind, built, classes, roles):
    """Whether one __init__ assignment matches a composition's constructor pattern."""
    ctors = built["constructors"]
    if kind.startswith("role:"):
        return roles.get(kind[5:]) in ctors
    if kind.startswith("*"):
        return any(c.endswith(kind[1:]) for c in ctors)
    if kind.startswith("[") and kind.endswith("]"):
        return kind[1:-1] in built["subscripts"]
    return kind in ctors


def _match_class(name, rule, structure, roles, role, path):
    """Problems with one class against its role: builds, unexpected modules, forward order, residual additions."""
    entry, classes, problems, lines = structure[name], set(structure), [], {}
    for attr, kind in rule["builds"].items():
        built = entry["builds"].get(attr)
        if built is None or not _builds(kind, built, classes, roles):
            problems.append(f"{path}: {name}.__init__ does not build {attr} as {kind}")
    extra = sorted(a for a, b in entry["builds"].items() if a not in rule["builds"]
                   and any(_is_module(c, classes) for c in b["constructors"]))  # fmt: skip
    if extra:
        problems.append(f"{path}: {name} builds modules the composition does not have: {extra}")
    calls = (entry["methods"].get("forward") or {}).get("calls")
    if calls is None:
        problems.append(f"{path}: {name} has no forward method")
        return problems, lines
    position = 0
    for step in rule.get("forward", []):
        wanted = f"self.{step}" if step in rule["builds"] else step
        found = next((c for c in calls[position:] if c["qualified"] == wanted or (c["name"] == wanted and "." not in wanted
                                                                                  and c["qualified"] == wanted)), None)  # fmt: skip
        if found is None:
            before = rule["forward"][rule["forward"].index(step) - 1] if rule["forward"].index(step) else None
            where = f" after {before}" if before else ""
            problems.append(f"{path}: {name}.forward never calls {wanted}{where}")
            break
        lines[f"{role}.{step}"] = found["line"]
        position = found["order"] + 1
    adds = len((entry["methods"]["forward"]).get("residual_adds", []))
    if "residual_adds" in rule and adds != rule["residual_adds"]:
        problems.append(
            f"{path}: {name}.forward makes {adds} residual additions, the composition has {rule['residual_adds']}"
        )
    return problems, lines


def implementation_gate(record, ledger_index, comp):
    """The pinned Transformers implementation of this model type, validated along its execution path.

    The classes are resolved through what each one builds: the causal-LM class builds the model class, which
    builds the decoder layer, which builds the attention and MLP classes. Each class must build exactly the modules
    its role names and call them in that order in forward (evaluation order, so arguments come first). Line anchors
    come only from those calls; a matching call elsewhere in the file (another method, an unused helper, another
    model class) is never cited. This is static evidence about the source, not proof of runtime behaviour.
    """
    model_type = mechanisms.model_type(record["published"].get("model_type"))
    path = f"src/transformers/models/{model_type}/modeling_{model_type}.py"
    source = next((s for s in ledger_index["sources"] if s["repo"] == "huggingface/transformers" and s["path"] == path
                   and s["status"] == "pinned" and s.get("scan")), None)  # fmt: skip
    if source is None:
        reason = next((s.get("reason") for s in ledger_index["sources"] if s["repo"] == "huggingface/transformers"
                       and s["status"] != "pinned"), None)  # fmt: skip
        raise Refused(
            "reference", [f"no pinned Transformers implementation {path}" + (f" ({reason})" if reason else "")]
        )
    structure = source["scan"].get("structure")
    if structure is None:
        raise Refused("reference", [f"the stored scan of {path} predates class structure; run the offline rescan"])
    rules, roles, lines, problems = comp["implementation"], {}, {}, []
    owners = [n for n, e in structure.items() if all(a in e["builds"] for a in rules["causal_lm"]["builds"])]
    if len(owners) != 1:
        raise Refused(
            "reference", [f"{path}: {len(owners)} classes build {sorted(rules['causal_lm']['builds'])}; expected one"]
        )
    roles["causal_lm"] = owners[0]
    for role, parent, attr in (("model", "causal_lm", "model"), ("decoder_layer", "model", "layers"),
                               ("attention", "decoder_layer", "self_attn"), ("mlp", "decoder_layer", "mlp")):  # fmt: skip
        built = structure[roles[parent]]["builds"].get(attr) or {"constructors": []}
        found = [c for c in built["constructors"] if c in structure]
        if len(found) != 1:
            raise Refused(
                "reference", [f"{path}: {roles[parent]}.{attr} does not build one class of this file ({found})"]
            )
        roles[role] = found[0]
    for role in mechanisms.IMPLEMENTATION_ROLES:
        found, role_lines = _match_class(roles[role], rules[role], structure, roles, role, path)
        problems += found
        lines.update(role_lines)
    if problems:
        raise Refused("reference", problems, implementation_roles=roles)
    cache, after = comp["cache"]["call"], comp["cache"]["after"]
    if lines[cache] <= lines[after] and cache.split(".")[0] == after.split(".")[0]:
        order = [c["qualified"] for c in structure[roles["attention"]]["methods"]["forward"]["calls"]]
        if order.index(cache.split(".", 1)[1]) < order.index(after.split(".", 1)[1]):
            raise Refused("reference", [f"{path}: the cache write comes before {after}"])
    anchors = {anchor: f"L{lines[ref]}" for anchor, ref in sorted(comp["anchors"].items())}
    key = f"transformers-{model_type}@{source['revision'][:7]}"
    chain = (
        " → ".join(roles[r] for r in ("causal_lm", "model", "decoder_layer"))
        + f" → {roles['attention']} and {roles['mlp']}"
    )
    entry = {
        "kind": "implementation",
        "title": f"Transformers modeling_{model_type}.py (pinned; {STATIC}; line anchors not reviewed)",
        "url": f"https://github.com/huggingface/transformers/blob/{source['revision']}/{path}",
        "applies_to": {"checkpoint": f"{record['id']}@{record['source_commit']}"},
        "caches": {comp["cache"]["representation"]: {
            "lines": f"L{lines[cache]}",
            "note": f"{roles['attention']}.forward writes the rotated keys and the values with {cache.split('.', 1)[1]} "
                    f"(L{lines[cache]}), after {after.split('.', 1)[1]} (L{lines[after]}); {STATIC}.",
        }},
        "lines": anchors,
    }  # fmt: skip
    impl = {"roles": roles, "lines": lines, "chain": chain, "structure": structure, "reads": source["scan"]["reads"],
            "path": path, "revision": source["revision"]}  # fmt: skip
    return key, entry, source, impl


# ---------------------------------------------------------------- structural properties and their evidence


def property_gate(record, config, ledger, impl, comp):
    """Every structural property the composition draws or counts, with the evidence groups that establish it.

    tensors          the exact layout already matched by the composition gate (names, shapes, absences)
    config           a value in the pinned config.json
    implementation   the validated static execution path (classes, builds, forward order); never runtime proof
    ledger           a verified or corroborated claim in the evidence ledger
    derived          computed from established facts, with the formula
    A property is established only with every group its rule requires and no contradiction.
    """
    p, config = record["published"], config or {}
    st, roles, lines = impl["structure"], impl["roles"], impl["lines"]
    claims_ = (ledger or {}).get("claims", {})
    out = {}

    def result(name, required, groups, contradictions=()):
        missing = [g for g in required if g not in groups]
        status = "conflicting" if contradictions else "missing" if missing else "established"
        out[name] = {"status": status, "evidence": groups, "requires": list(required),
                     **({"missing": missing} if missing else {}), **({"contradictions": list(contradictions)} if contradictions else {})}  # fmt: skip

    def built(role, attr):
        return st[roles[role]]["builds"].get(attr, {})

    if "dimensions" in comp["properties"]:
        states = {f: (claims_.get(f) or {}).get("status", "missing") for f in comp["facts"]}
        weak = {f: s for f, s in states.items() if s not in ACCEPTED_EVIDENCE}
        result("dimensions", ["ledger"], {} if weak else {"ledger": states},
               [f"{f} is {s}" for f, s in weak.items() if s == "conflicting"])  # fmt: skip
    if "activation" in comp["properties"]:
        groups, bad = {}, []
        if isinstance(config.get("hidden_act"), str):
            groups["config"] = f"hidden_act = {config['hidden_act']!r}"
            if config["hidden_act"] != p.get("activation"):
                bad.append(f"config hidden_act {config['hidden_act']!r} differs from published {p.get('activation')!r}")
        if "ACT2FN" in built("mlp", "act_fn").get("subscripts", []) and "hidden_act" in impl["reads"]:
            groups["implementation"] = (
                f"{roles['mlp']}.act_fn = ACT2FN[config.hidden_act], applied at L{lines['mlp.act_fn']} ({STATIC})"
            )
        result("activation", ["config", "implementation"], groups, bad)
    if "normalization" in comp["properties"]:
        groups = {"tensors": "input_layernorm, post_attention_layernorm and norm weights of hidden width, no bias"}
        norms = [built("decoder_layer", "input_layernorm"), built("decoder_layer", "post_attention_layernorm"),
                 built("model", "norm")]  # fmt: skip
        if all(any(c.endswith("RMSNorm") for c in n.get("constructors", [])) for n in norms):
            groups["implementation"] = (
                f"RMSNorm classes built by {roles['decoder_layer']} and {roles['model']} ({STATIC})"
            )
        if isinstance(config.get("rms_norm_eps"), (int, float)):
            groups["config"] = f"rms_norm_eps = {config['rms_norm_eps']}"
        result("normalization", ["tensors", "implementation"], groups)
    if "norm_placement" in comp["properties"]:
        groups = {"tensors": "only input_layernorm and post_attention_layernorm per layer"}
        if all(k in lines for k in ("decoder_layer.input_layernorm", "decoder_layer.self_attn",
                                    "decoder_layer.post_attention_layernorm", "decoder_layer.mlp")):  # fmt: skip
            groups["implementation"] = (f"{roles['decoder_layer']}.forward: norm L{lines['decoder_layer.input_layernorm']} "
                                        f"→ attention L{lines['decoder_layer.self_attn']} → norm "
                                        f"L{lines['decoder_layer.post_attention_layernorm']} → MLP L{lines['decoder_layer.mlp']} ({STATIC})")  # fmt: skip
        result("norm_placement", ["tensors", "implementation"], groups)
    if "residual" in comp["properties"]:
        adds = st[roles["decoder_layer"]]["methods"]["forward"]["residual_adds"]
        groups = {"implementation": f"{roles['decoder_layer']}.forward adds the residual at L{', L'.join(map(str, adds))} ({STATIC})"} if len(adds) == 2 else {}  # fmt: skip
        result("residual", ["implementation"], groups)
    if "rope" in comp["properties"]:
        groups, bad = {}, []
        rope = p.get("rope") or {}
        if isinstance(config.get("rope_theta"), (int, float)) and set(rope) == {"rope_theta"}:
            groups["config"] = f"rope_theta = {config['rope_theta']}, no scaling"
        elif config.get("rope_scaling") not in (None, {}):
            bad.append(f"rope_scaling is {config['rope_scaling']!r}")
        if "attention.apply_rotary_pos_emb" in lines and _builds(
            "*RotaryEmbedding", built("model", "rotary_emb"), set(st), roles
        ):
            groups["implementation"] = (
                f"{roles['attention']}.forward rotates queries and keys at L{lines['attention.apply_rotary_pos_emb']} ({STATIC})"
            )
        result("rope", ["config", "implementation"], groups, bad)
    if "attention_layout" in comp["properties"]:
        facts = ("num_attention_heads", "num_kv_heads", "head_dim")
        groups = {"tensors": "q, k, v and o projections of the composed widths"}
        if all((claims_.get(f) or {}).get("status") in ACCEPTED_EVIDENCE for f in facts):
            groups["ledger"] = {f: claims_[f]["status"] for f in facts}
        if all(
            _builds("Linear", built("attention", a), set(st), roles) for a in ("q_proj", "k_proj", "v_proj", "o_proj")
        ):
            groups["implementation"] = f"{roles['attention']} builds separate q, k, v and o projections ({STATIC})"
        result("attention_layout", ["tensors", "ledger", "implementation"], groups)
    if "cache" in comp["properties"]:
        groups = {}
        if comp["cache"]["call"] in lines:
            groups["implementation"] = (
                f"{roles['attention']}.forward writes keys and values at L{lines[comp['cache']['call']]} after RoPE ({STATIC})"
            )
        kv, hd, n = p.get("num_kv_heads"), p.get("head_dim"), p.get("num_layers")
        if all(isinstance(x, int) for x in (kv, hd, n)):
            groups["derived"] = (
                f"2 (K and V) x 2 bytes x {kv} heads x {hd} x {n} layers = {2 * 2 * kv * hd * n:,} bytes per token"
            )
        result("cache", ["implementation", "derived"], groups)
    if "embedding_tying" in comp["properties"]:
        groups, bad = {"tensors": "separate lm_head.weight and embed_tokens.weight"}, []
        tied = config.get("tie_word_embeddings")
        if tied is False:
            groups["config"] = "tie_word_embeddings = false"
        elif tied is True:
            bad.append("config ties the embeddings but a separate output head is stored")
        if _builds("Linear", built("causal_lm", "lm_head"), set(st), roles):
            groups["implementation"] = f"{roles['causal_lm']} builds a separate lm_head ({STATIC})"
        result("embedding_tying", ["tensors", "implementation"], groups, bad)
    if "biases" in comp["properties"]:
        # Tensors show no bias is stored; either the config switches biases off explicitly or the implementation
        # builds every projection with a literal bias=False. A config that switches them on contradicts the tensors.
        groups, bad = {"tensors": "no bias tensor in any attention or MLP projection"}, []
        flags = {k: config[k] for k in ("attention_bias", "mlp_bias") if k in config}
        if any(v not in (False, None) for v in flags.values()):
            bad.append(f"config enables biases: {flags}")
        elif flags and all(v is False for v in flags.values()):
            groups["config"] = ", ".join(f"{k} = false" for k in flags)
        projections = [("attention", a) for a in ("q_proj", "k_proj", "v_proj", "o_proj")]
        projections += [("mlp", a) for a in ("gate_proj", "up_proj", "down_proj")]
        if all(built(role, a).get("keywords", {}).get("bias") == "False" for role, a in projections):
            groups["implementation"] = f"every projection is built with bias=False ({STATIC})"
        result("biases", ["tensors"], groups, bad)
        if out["biases"]["status"] == "established" and not {"config", "implementation"} & set(groups):
            out["biases"].update(status="missing", missing=["config or implementation"])
    if "qk_norm" in comp["properties"]:
        groups = {"tensors": "q_norm and k_norm weights of head width"}
        if all(k in lines for k in ("attention.q_norm", "attention.k_norm", "attention.apply_rotary_pos_emb")):
            groups["implementation"] = (f"{roles['attention']}.forward normalizes queries (L{lines['attention.q_norm']}) and keys "
                                        f"(L{lines['attention.k_norm']}) before RoPE (L{lines['attention.apply_rotary_pos_emb']}) ({STATIC})")  # fmt: skip
        result("qk_norm", ["tensors", "implementation"], groups)
    failed = {k: v for k, v in out.items() if v["status"] != "established"}
    if failed:
        reasons = [f"{k} is {v['status']}" + (f": missing {', '.join(v['missing'])}" if v.get("missing") else "")
                   + (f": {'; '.join(v['contradictions'])}" if v.get("contradictions") else "") for k, v in failed.items()]  # fmt: skip
        raise Refused("properties", reasons, properties=out)
    return out


# ---------------------------------------------------------------- isolated evidence overlay


@contextmanager
def evidence_overlay(entries):
    """reader/evidence plus each composed checkpoint's reference implementation and the checkpoint record naming
    the cache that reference writes, in a temporary copy; the registries themselves are never edited."""
    import graph_evidence  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as tmp:
        overlay = Path(tmp) / "evidence"
        shutil.copytree(graph_evidence.ROOT, overlay)
        impl = yaml.safe_load((overlay / "implementations.yaml").read_text())
        for key, entry in entries.items():
            if key in impl["implementations"]:
                raise ValueError(f"implementation {key} is already registered")
            impl["implementations"][key] = entry
            checkpoint = entry["applies_to"]["checkpoint"]
            record = overlay / "checkpoints" / (checkpoint.split("@")[0].replace("/", "__") + ".yaml")
            if record.exists():
                raise ValueError(f"{checkpoint} already has reviewed checkpoint evidence")
            used_by = {rep: {"used_by": f"Transformers ({key.rsplit('@', 1)[1]})", "evidence": "reference"}
                       for rep in entry["caches"]}  # fmt: skip
            record.write_text(yaml.safe_dump({"version": 1, "checkpoint": checkpoint, "cache_used_by": used_by}))
        (overlay / "implementations.yaml").write_text(yaml.safe_dump(impl, sort_keys=False))
        saved = graph_evidence.ROOT
        graph_evidence.ROOT = overlay
        try:
            yield overlay
        finally:
            graph_evidence.ROOT = saved


# ---------------------------------------------------------------- candidate-v1 manifest


def _digest(data):
    return claims.sha256(data)


def build_manifest(record, folder, comp_name, comp, ref_key, ref_source):
    """A deterministic candidate-v1 manifest from the composed layout; every number re-derived from pinned evidence."""
    p = record["published"]
    n, h, v = p["num_layers"], p["hidden_size"], p["vocab_size"]
    shape = lambda part: {t: _shape(s, p) for t, s in comp[part].items()}  # noqa: E731
    mixer, ffn, globals_ = shape("mixer"), shape("ffn"), shape("globals")
    config = (folder / "config.json").read_bytes() if (folder / "config.json").exists() else None
    packed = (folder / "tensors.json.gz").read_bytes()
    inventory = json.loads(gzip.decompress(packed))
    total = sum(math.prod(s["shape"]) for s in inventory.values())
    layered = n * sum(math.prod(s) for s in (mixer | ffn).values()) + sum(math.prod(s) for s in globals_.values())
    if total != layered or total != p["params_total"]:
        raise Refused("compiler", [f"tensor total {total:,} differs from the composed layout {layered:,}"])
    evidence_files = (folder / "evidence.json").read_bytes()

    def op(op_id, mechanism, inputs, dims, tensors, state=(), **attributes):
        return dict(id=op_id, mechanism=mechanism, inputs=inputs, dimensions=dims, tensors=tensors,
                    state=list(state), attributes=attributes, evidence=["config", "headers", "reference"])  # fmt: skip

    heads, kv, hd = p["num_attention_heads"], p["num_kv_heads"], p["head_dim"]
    attention = op("attn", "gqa" if heads > kv > 1 else "mqa" if kv == 1 else "mha", ["input"],
                   dict(hidden=h, heads=heads, kv_heads=kv, head_dim=hd, context=p["context_length"],
                        cache_bytes_per_token=2 * 2 * kv * hd),
                   mixer, ["key", "value"], rope_theta=p["rope"]["rope_theta"], qk_norm=bool(p.get("qk_norm")),
                   pre_norm=True, residual=True)  # fmt: skip
    dense = op("ffn", "swiglu", ["attn"], dict(hidden=h, intermediate=p["ffn_intermediate"]), ffn,
               activation=p["activation"], pre_norm=True, residual=True)  # fmt: skip
    token = op(
        "tokens",
        "embedding",
        [],
        dict(vocab=v, hidden=h),
        {"model.embed_tokens.weight": globals_["embed_tokens.weight"]},
    )
    output = op("logits", "untied_head", ["decoder.ffn"], dict(hidden=h, vocab=v),
                {f"model.{t}" if t == "norm.weight" else t: s for t, s in globals_.items() if t != "embed_tokens.weight"})  # fmt: skip

    def component(cid, role, ops, layers=0):
        schedule = [dict(repeat=layers, pattern=[[o["id"] for o in ops]])] if layers else []
        return dict(id=cid, role=role, scope="drawn", layers=layers, schedule=schedule, operations=ops)

    rev = record["source_commit"]
    return dict(
        version=1,
        adapter=ADAPTER,
        checkpoint=dict(repo=record["id"], revision=rev),
        components=[
            component("embedding", "embedding", [token]),
            component("decoder", "decoder", [attention, dense], n),
            component("head", "head", [output]),
        ],  # fmt: skip
        counts=dict(policy=2, total=total, embedding=h * v, active=total - h * v, mtp=0, evidence=["headers"]),
        evidence=[
            dict(
                id="config",
                kind="config",
                source=record["id"],
                revision=rev,
                sha256=_digest(config) if config else _cached_config_digest(folder),
                locator="config.json",
                claims=["/components"],
            ),
            dict(
                id="headers",
                kind="inventory",
                source=record["id"],
                revision=rev,
                sha256=_digest(packed),
                locator="tensors.json.gz",
                claims=["/components", "/counts"],
            ),
            dict(
                id="reference",
                kind="implementation",
                source=ref_key,
                revision=ref_source["revision"],
                sha256=ref_source["sha256"],
                locator=ref_source["path"],
                claims=["/components"],
            ),
            dict(
                id="ledger",
                kind="legacy",
                source=record["id"],
                revision=rev,
                sha256=_digest(evidence_files),
                locator="evidence.json",
                claims=["/components"],
            ),
            dict(
                id="composition",
                kind="legacy",
                source="config/mechanisms.yaml",
                revision=comp_name,
                sha256=_digest(json.dumps(comp, sort_keys=True).encode()),
                locator=f"compositions.{comp_name}",
                claims=["/components"],
            ),
        ],  # fmt: skip
        review=dict(status="ready_for_review", holds=[]),
    )


def _cached_config_digest(folder):
    sources = json.loads((folder / "sources.json").read_text())
    return sources["config.json"]["sha256"]


# ---------------------------------------------------------------- the whole composition


def compose(mid, rev, *, folder=None, report=None, record=None):
    """{status: composed | refused | held, gate, reasons, ...}. Offline; uses the trace when it is not given."""
    import onboard  # noqa: PLC0415

    if report is None or record is None:
        report, record = onboard.trace(mid, rev, folder=folder)
    folder = folder or onboard.folder_for(mid, rev)
    stages, ledger = report["stages"], report.get("ledger")
    retained = {}
    if ledger:
        retained = {s: sorted(f for f, c in ledger["claims"].items() if c["status"] == s) for s in ACCEPTED_EVIDENCE}
    try:
        identity_gate(mid)  # needs no evidence: a duplicate or excluded ID is refused before anything else
        if record is None:
            raise Refused("evidence", [f"no analysis record: {'; '.join(report.get('blockers', []))}"])
        with onboard.offline():
            return {
                "status": "composed",
                "retained_facts": retained,
                **_compose(mid, rev, folder, stages, ledger, record),
            }
    except Refused as refusal:
        status = "held" if refusal.details.get("held") else "refused"
        return {"status": status, "gate": refusal.gate, "reasons": refusal.reasons, "retained_facts": retained,
                **{k: v for k, v in refusal.details.items() if k != "held"}}  # fmt: skip


def _compose(mid, rev, folder, stages, ledger, record):
    import claim_sources  # noqa: PLC0415

    identity_gate(mid)
    hold_gate(record)
    registry_gate(stages)
    comps = mechanisms.registry()["compositions"]
    config_text = _config_text(folder)
    config = json.loads(config_text) if config_text else None
    evidence_gate(stages, ledger)
    name, comp = composition_gate(record, config)
    evidence_gate(stages, ledger, comp)
    index = claim_sources.load(mid, rev, folder)
    ref_key, entry, ref_source, impl = implementation_gate(record, index, comp)
    properties = property_gate(record, config, ledger, impl, comp)
    spec = generate(record, comps[name] | {"name": name}, {ref_key: entry}, config)
    manifest = build_manifest(record, folder, name, comp, ref_key, ref_source)
    _check_manifest(manifest)
    return {"composition": name, "reference": {ref_key: entry}, "implementation": {k: impl[k] for k in ("roles", "chain", "path", "revision")},
            "properties": properties, "manifest": manifest, "specification": spec, "yaml": _dump(spec)}  # fmt: skip


def _config_text(folder):
    import onboard  # noqa: PLC0415

    try:
        return onboard.read_evidence(folder, "config.json").decode()
    except (FileNotFoundError, ValueError):
        return None


def generate(record, composition, reference, config=None):
    """The version-2 specification through specgen, with the composition's compiler and the pinned reference."""
    import admission  # noqa: PLC0415
    import specgen  # noqa: PLC0415

    accepted = set(composition["config"]["harmless"]) | set(composition["config"]["values"])
    # Serialized generation defaults at their default values were checked by the composition gate, key by key.
    accepted |= {k for k in record["config_coverage"]["unconsumed"]
                 if mechanisms.classify_config_key(k, lambda _k: False, config or {}) == "default"}  # fmt: skip
    composed = dict(composition, accepted_config=sorted(accepted))
    try:
        with evidence_overlay(reference):
            return specgen.generate(record, compiled=lambda r, d: admission.compile_composed(r, d, composed))
    except ValueError as error:
        raise Refused("compiler", [str(error)]) from None


def _dump(spec):
    import specgen  # noqa: PLC0415

    return specgen.dump(spec)


def _check_manifest(manifest):
    """The existing importer's validation (schema, identity, evidence, mechanisms, graph) on the composed manifest."""
    import candidate_import  # noqa: PLC0415
    from catalog import CatalogLoader  # noqa: PLC0415

    base = yaml.load((ROOT / "reader/catalog/archwatch.yaml").read_bytes(), Loader=CatalogLoader)
    try:
        candidate_import.validate(manifest, {m["id"]: m["revision"] for m in base["models"]})
    except ValueError as error:
        raise Refused("compiler", [f"candidate-v1: {error}"]) from None


def to_record(candidate):
    """Importer adapter: re-derive the manifest from pinned evidence; any difference is an EvidenceMismatch."""
    from candidate_import import EvidenceMismatch, canonical  # noqa: PLC0415

    mid, rev = candidate["checkpoint"]["repo"], candidate["checkpoint"]["revision"]
    result = compose(mid, rev)
    if result["status"] != "composed":
        raise ValueError(f"{mid}@{rev} does not compose: {result['gate']}: {'; '.join(result['reasons'])}")
    for key in result["manifest"]:
        if canonical(candidate.get(key)) != canonical(result["manifest"][key]):
            raise EvidenceMismatch(f"Candidate {key} differs from pinned evidence")
    if set(candidate) != set(result["manifest"]):
        raise EvidenceMismatch("Candidate fields differ from pinned evidence")
    return result


def compile_manifest(text):
    """The importer path for a composed manifest: load and validate untrusted text, then accept only an exact
    re-derivation from pinned evidence, and return the specification that re-derivation generates."""
    import candidate_import  # noqa: PLC0415
    from catalog import CatalogLoader  # noqa: PLC0415

    candidate = candidate_import.load_candidate(text)
    base = yaml.load((ROOT / "reader/catalog/archwatch.yaml").read_bytes(), Loader=CatalogLoader)
    candidate_import.validate(candidate, {m["id"]: m["revision"] for m in base["models"]})
    if candidate["adapter"] != ADAPTER:
        raise ValueError("Unsupported adapter")
    return to_record(candidate)["specification"]


# ---------------------------------------------------------------- isolated preview


def preview(checkpoints, name):
    """A full Reader and Compare build of the approved inputs plus composed specifications in build/previews/<name>.

    Built in a staging directory and swapped in only when complete (tools/preview_dirs.py), so a failed build keeps
    the previous preview and nothing outside tool-owned preview directories is ever replaced. The approved models
    keep their exact colours and outputs (checked); each composed model takes the next free colour index. The
    production catalog, evidence registries, release and site are not touched.
    """
    import preview_dirs  # noqa: PLC0415

    with preview_dirs.staged(name, kind="composed") as out:
        return _build_preview(checkpoints, out)


def _build_preview(checkpoints, out):
    import release  # noqa: PLC0415
    import wave4  # noqa: PLC0415

    from catalog import CATALOG  # noqa: PLC0415
    from integrated.render import model_colours  # noqa: PLC0415

    out = Path(out)
    results, references = {}, {}
    for mid, rev in checkpoints:
        result = compose(mid, rev)
        if result["status"] != "composed":
            raise ValueError(f"{mid}@{rev} does not compose: {result['gate']}: {'; '.join(result['reasons'])}")
        results[mid] = result
        references.update(result["reference"])
    from types import SimpleNamespace  # noqa: PLC0415

    approved = out / "approved"
    paths = wave4.generate(SimpleNamespace(out=approved, hybrids_only=False), production=True)
    baseline = release.verify(approved / "site")
    extra = []
    for mid, result in results.items():
        path = out / "composed" / (mid.replace("/", "__") + ".yaml")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(result["yaml"])
        extra.append(path)
    site = out / "site"
    site.mkdir()
    with evidence_overlay(references):
        data, diagram = wave4.build.build(site / "candidate.html", catalog=CATALOG,
                                          model_id=next(iter(results)), extra=[*paths, *extra], production=True)  # fmt: skip
        (site / "index.html").write_text(wave4.build.render(data, diagram, site=True))
        (site / "compare.html").write_text(wave4.compare(wave4.build.reader_library(data, diagram)))
    built = json.loads((site / "index.html").read_text().split("const D=", 1)[1].splitlines()[0].rstrip(";"))["models"]
    approved = {m["id"]: m for m in baseline}
    if {m["id"]: m for m in built if m["id"] in approved} != approved:
        raise ValueError("An approved model's Reader output differs in the preview")
    ids = sorted(m["id"] for m in built)
    if sorted(set(ids) - set(approved)) != sorted(results):
        raise ValueError("The preview holds models other than the approved and composed ones")
    colours = model_colours(ids)
    approved_colours = model_colours(sorted(approved))
    if {m: colours[m] for m in approved_colours} != approved_colours:
        raise ValueError("Approved colours changed")
    new = {m: colours[m] for m in results}
    used = {tuple(c) for c in approved_colours.values()}
    if any(tuple(c) in used for c in new.values()):
        raise ValueError("A composed model reuses an approved colour")
    summary = {
        "approved_models": len(approved),
        "approved_outputs_identical": True,
        "composed": {m: {"composition": r["composition"], "colour": new[m]} for m, r in results.items()},
        "models_in_preview": len(ids),
        "approved_models_present": True,
    }
    (out / "preview.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    pv = sub.add_parser("preview")
    pv.add_argument("checkpoint", nargs="+")
    pv.add_argument("--name", required=True, help="preview name: build/previews/<name> (tool-owned)")
    args = parser.parse_args(argv)
    pins = []
    for c in args.checkpoint:
        m = re.fullmatch(r"([\w.-]+/[\w.-]+)@([0-9a-f]{40})", c)
        if not m:
            parser.error("expected org/name@<40-hex sha>")
        pins.append((m[1], m[2]))
    print(json.dumps(preview(pins, args.name), indent=1))


if __name__ == "__main__":
    main()
