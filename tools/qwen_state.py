"""Offline state checks for blind Qwen4 drafts. Never supplied to the generator.

Qwen4 keeps its persistent tensors inside the cache object, so a cited line holds a cache write such as
`cache.update_conv_state(`, not a buffer name. A state entry is accepted only when the cited call, its slot
argument, the layer that owns it, the full shape (rank, axis order, symbolic and concrete axes) and the dtype
all agree. Attributes such as `rope_deltas` get the same shape and dtype checks. Unknown states are rejected,
and a cache write with fewer accepted entries than the tensors it stores is reported missing. Dimensions come
from config.json; call sites come from the pinned source. Rules are bound to one source digest.
"""

import hashlib
import re

SOURCE = "c2db686744c4bec884daf5b17e626788e94b61a2a4828b2ac4f13bb6071d9432"  # modeling_qwen4_moe.py @ ecff27c
CALL = re.compile(r"\bcache\.(update_conv_state|update_recurrent_state|update_compressed_states|update)\(")
ATTR = re.compile(r"\bself(?:\.model)?\.(\w+)\s*=(?!=)")
DTYPES = {
    "bfloat16": "bf16",
    "bf16": "bf16",
    "float32": "fp32",
    "fp32": "fp32",
    "float": "fp32",
    "int64": "i64",
    "long": "i64",
}
BATCH = re.compile(r"(?i)b|bs|bsz|batch(?:_size)?")
# Symbolic axes: batch must look like a batch axis; sequence and group axes may be any symbolic expression.
B, S, G = "batch", "sequence", "groups"


def _sites(c):
    """(owner suffix, method, slot) -> expected tensors as (axes, dtype). Integer axes are config-derived."""
    t = c["text_config"]
    rope = int(t["head_dim"] * t["rope_parameters"]["partial_rotary_factor"])
    conv = (
        2 * t["linear_key_head_dim"] * t["linear_num_key_heads"]
        + t["linear_value_head_dim"] * t["linear_num_value_heads"]
    )
    streams = t["hc_count"] * t["hidden_size"]
    kv = [B, t["num_key_value_heads"], S, t["head_dim"]]
    return {
        ("GatedDeltaNet", "update_conv_state", 0): [([B, conv, t["linear_conv_kernel_dim"]], "bf16")],
        ("GatedDeltaNet", "update_recurrent_state", 0): [
            ([B, t["linear_num_value_heads"], t["linear_key_head_dim"], t["linear_value_head_dim"]], "fp32")
        ],
        ("PLELayer", "update_conv_state", 1): [
            ([B, streams, (t["ple_conv_kernel_size"] - 1) * t["ngram_size"]], "bf16")
        ],
        ("NGramEmbedding", "update_conv_state", 2): [([B, t["ngram_size"] - 1], "i64")],
        ("Attention", "update", 0): [(kv, "bf16", "key"), (kv, "bf16", "value")],
        ("QSAIndexer", "update_compressed_states", 0): [
            ([B, G, t["indexer_head_dim"]], "bf16"),
            ([B, t["indexer_compress_ratio"], t["indexer_head_dim"] + 2 * rope], "bf16"),
        ],
    }


# Tensors stored by one write with the same shape are told apart by role, read from naming aliases.
ROLES = {"key": {"k", "key", "keys", "kcache"}, "value": {"v", "val", "value", "values", "vcache"}}


def role(name):
    """'key', 'value', or None when the name gives neither or both (e.g. 'kv', 'past_key_values')."""
    tokens = set(re.split(r"[^a-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1_\2", name).lower()))
    found = [r for r, aliases in ROLES.items() if tokens & aliases]
    return found[0] if len(found) == 1 else None


# Optional persistent attributes: name -> (owner suffixes, axes, dtype). get_rope_index returns (B, 1) int deltas.
ATTRIBUTES = {"rope_deltas": (("Model", "ForConditionalGeneration"), [B, 1], "i64")}


def axes(text):
    """Parse '(B, 2, S_total, 256)' into ['B', 2, 'S_total', 256]; None if malformed."""
    inner = text.strip()
    if not (inner[:1] in "([" and inner[-1:] in ")]"):
        return None
    parts = [p.strip() for p in inner[1:-1].split(",")]
    if not all(parts):
        return None
    return [int(p) if p.isdigit() else p for p in parts]


def fits(got, want):
    """Same rank and order; integers equal; symbols symbolic, batch axes batch-like."""
    if got is None or len(got) != len(want):
        return False
    for g, w in zip(got, want):
        if type(w) is int:
            if g != w:
                return False
        elif type(g) is int or not re.search(r"[A-Za-z]", g) or (w == B and not BATCH.fullmatch(g)):
            return False
    return True


def _call_text(lines, i):
    """The full call starting on line i (0-based), up to 12 lines."""
    text, depth = "", 0
    for line in lines[i : i + 12]:
        text += line + "\n"
        depth += line.count("(") - line.count(")")
        if depth <= 0:
            break
    return text


def _owner(lines, i):
    """Nearest enclosing top-level class or function. A helper function is attributed to the class calling it."""
    for j in range(i, -1, -1):
        m = re.match(r"(class|def) (\w+)", lines[j])
        if m:
            if m[1] == "class":
                return m[2]
            callers = [k for k, line in enumerate(lines) if re.search(rf"(?<![\w.]){m[2]}\(", line) and k != j]
            owners = {_owner(lines, k) for k in callers if not lines[k].startswith("def ")}
            return owners.pop() if len(owners) == 1 else None
    return None


def _site(lines, i, sites):
    """The site key for a cache write on line i (0-based), or None."""
    m = CALL.search(lines[i])
    if not m:
        return None
    slot = re.search(r"state_idx\s*=\s*(\d+)", _call_text(lines, i))
    owner = _owner(lines, i) or ""
    return next(
        (k for k in sites if owner.endswith(k[0]) and k[1] == m[1] and k[2] == (int(slot[1]) if slot else 0)),
        None,
    )


def _assess(states, source, config):
    if hashlib.sha256(source.encode()).hexdigest() != SOURCE:
        raise ValueError("unsupported source revision")
    lines = source.splitlines()
    sites = _sites(config)
    used = {}
    result = {}
    for s in states:
        name, line = s["name"], s["source_line"]
        issues = result.setdefault(name, [])
        if type(line) is not int or not 1 <= line <= len(lines):
            issues.append("cited line outside the source")
            continue
        got = axes(s["shape"])
        dtype = DTYPES.get(s["dtype"].lower().removeprefix("torch."))
        text = lines[line - 1]
        if CALL.search(text):
            key = _site(lines, line - 1, sites)
            if key is None:
                issues.append(f"no known state for this cache write in {_owner(lines, line - 1) or 'unknown owner'}")
                continue
            taken = used.setdefault(key, set())
            fitting = [k for k, (want, wtype, *_) in enumerate(sites[key]) if fits(got, want) and dtype == wtype]
            roles = {sites[key][k][2] for k in fitting if len(sites[key][k]) > 2}
            if len(roles) > 1:  # identical shapes: the name must say which tensor it is
                fitting = [k for k in fitting if sites[key][k][2] == role(name)]
                if not fitting:
                    issues.append(f"name does not say which of {sorted(roles)} {key[1]} stores")
                    continue
            match = next((k for k in fitting if k not in taken), None)
            if match is None and fitting:
                issues.append(f"{key[1]} in {_owner(lines, line - 1)} already has an entry for this tensor")
            elif match is None:
                issues.append(f"shape or dtype does not match {key[1]} in {_owner(lines, line - 1)}")
            else:
                taken.add(match)
            continue
        attr = ATTR.search(text)
        rule = ATTRIBUTES.get(attr[1]) if attr else None
        owner = _owner(lines, line - 1) or ""
        if rule is None or attr[1] != name.split(".")[-1] or not owner.endswith(rule[0]):
            issues.append("cited line is neither a known cache write nor a known persistent attribute")
        elif not (fits(got, rule[1]) and dtype == rule[2]):
            issues.append(f"shape or dtype does not match {attr[1]}")
    return result, used, sites, lines


def check(states, source, config):
    """Return {state name: [issues]} for every state entry; an empty list means accepted."""
    return _assess(states, source, config)[0]


def missing(states, source, config):
    """Cache writes whose stored tensors are not all covered by accepted entries, plus unmodelled writes."""
    _, used, sites, lines = _assess(states, source, config)
    out = []
    for i, line in enumerate(lines):
        if not CALL.search(line):
            continue
        key = _site(lines, i, sites)
        if key is None:
            out.append(f"L{i + 1} unmodelled cache write")
        elif len(used.get(key, ())) < len(sites[key]):
            out.append(f"L{i + 1} {key[1]} in {_owner(lines, i)}: {len(used.get(key, ()))} of {len(sites[key])}")
    return out
