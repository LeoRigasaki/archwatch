"""Semantic validation of compiled graphs (graph spec v1), separate from structural compilation.

reader/graph.py proves that a graph is well formed: known mechanisms, resolved values, tensor shapes equal to the
weight headers, valid wiring. This module proves that the drawn computation means what the checkpoint computes.
Every rule is stated over operations (`op`), wiring and values, never over a model or family name:

  integrity   every operation is known, has the right number of inputs, is reachable from the section input and
              reaches an output; element-wise operations keep their input shape; projections agree with their
              weight [out, in]
  attention   causal mask in decoders, block-diagonal in vision encoders; softmax multiplier equal to the exact
              YaRN mscale² from the configuration (1 without YaRN); the Llama-4 query scale exists exactly when the
              configuration sets it, after the query RoPE and before attention; query path (latent or direct)
              and the cached latent width from the configuration
  routing     score function equal to the implementation fact; a selection bias exactly when the configuration
              selects noaux_tc and the header stores the bias; the bias only chooses, gates come from unbiased
              scores; group-limited selection exactly when groups are configured, ranked as the code ranks them;
              renormalization, top-k, scale, expert counts and shared experts from the configuration
  feed-forward  the activation applies to the gate only; multiply joins the activated gate and the up projection
  residual    every residual add in a vision layer takes the layer input or the previous sum
  MTP         drawn exactly when the checkpoint stores MTP layers; the hidden state comes from the final norm
              (never from logits); the concatenation order equals the serving runtime's; the main path is
              final norm → output head → next token
  vision      image tokens are replaced (never added); token ID, merge factor, layer count and encoder layer
              from the configuration
  cache       every drawn cache representation equals one recomputed here from the configuration

Raises SemanticError with every violation found.
"""

import math

# Operation vocabulary: op → (minimum inputs, maximum inputs). Element-wise ops keep their input shape.
OPS = {
    "projection": (1, 1),
    "rmsnorm": (1, 1),
    "rope": (1, 1),
    "rope2d": (1, 2),
    "cache": (1, 2),
    "attention": (2, 3),
    "position_scale": (1, 1),
    "silu": (1, 1),
    "multiply": (2, 2),
    "score_sigmoid": (1, 1),
    "score_softmax": (1, 1),
    "bias_add": (1, 1),
    "group_select": (1, 1),
    "topk": (1, 1),
    "gather_normalize": (2, 2),
    "gather": (2, 2),
    "scale": (1, 1),
    "routed_experts": (2, 2),
    "weighted_sum": (2, 2),
    "shared_experts": (1, 1),
    "add": (2, 2),
    "logits": (1, 1),
    "select_token": (1, 1),
    "append": (1, 1),
    "token_ids": (1, 1),
    "lookup": (1, 1),
    "image": (1, 1),
    "patch_embed": (1, 1),
    "vision_encoder": (1, 1),
    "patch_merge": (1, 1),
    "mlp_projector": (1, 1),
    "replace": (2, 2),
    "concat": (2, 2),
    "decoder_layer": (1, 1),
    "mtp_head": (1, 1),
    "verify_draft": (1, 1),
}
ELEMENTWISE = {"rmsnorm", "rope", "silu", "position_scale", "score_sigmoid", "score_softmax", "bias_add", "scale"}
SAME_SHAPE = {"add", "multiply"}
SCORES = {"score_sigmoid", "score_softmax"}
GATES = {"gather_normalize", "gather"}
GLYPHS = {"replace": "replace", "add": "add"}  # operation → the only glyph that may draw it


class SemanticError(ValueError):
    def __init__(self, model, problems):
        self.problems = problems
        super().__init__(f"{model}: {len(problems)} semantic violation(s):\n  " + "\n  ".join(problems))


def yarn(p):
    """The YaRN parameters of a configuration, or None (two config layouts: rope.scaling or a flat rope block)."""
    rope = p.get("rope") or {}
    s = rope.get("scaling") if isinstance(rope.get("scaling"), dict) else rope
    return s if s.get("type") == "yarn" or s.get("rope_type") == "yarn" else None


def softmax_multiplier(p):
    """mscale² with mscale = 0.1 · mscale_all_dim · ln(factor) + 1 (YaRN, as DeepSeek-style MLA code applies it)."""
    s = yarn(p)
    if not s or not s.get("mscale_all_dim") or s.get("factor", 1) <= 1:
        return 1.0
    return (0.1 * s["mscale_all_dim"] * math.log(s["factor"]) + 1.0) ** 2


def cache_bytes(p, value_bytes=2):
    """Bytes per token for each MLA cache representation, from the configuration alone."""
    n, h = p["num_layers"], p["num_attention_heads"]
    rope, kv, qk, v = p["mla_qk_rope_head_dim"], p["mla_kv_lora_rank"], p["head_dim"], p["v_head_dim"]
    return {
        "mla_latent": value_bytes * (kv + rope) * n,
        "expanded_kv": value_bytes * h * (qk + v) * n,
        "expanded_kv_padded": value_bytes * h * (qk + qk) * n,
    }


class Section:
    def __init__(self, key, sec):
        self.key, self.sec = key, sec
        self.nodes = sec["nodes"]
        self.by_label = {n["n"]: n for n in self.nodes}
        self.src = {n["id"]: [e["n"] for e in n.get("from", [])] for n in self.nodes}
        self.users = {n["id"]: [] for n in self.nodes}
        for n in self.nodes:
            for s in self.src[n["id"]]:
                if s != "in" and s in self.by_label:
                    self.users[self.by_label[s]["id"]].append(n)

    def sources(self, node):
        return [self.by_label.get(s, "in") if s != "in" else "in" for s in self.src[node["id"]]]

    def ops(self, op):
        return [n for n in self.nodes if n.get("op") == op]

    def one(self, op):
        found = self.ops(op)
        return found[0] if len(found) == 1 else None

    def ancestors(self, node):
        seen, todo = {}, [node]
        while todo:
            for s in self.sources(todo.pop()):
                if s != "in" and s["id"] not in seen:
                    seen[s["id"]] = s
                    todo.append(s)
        return list(seen.values())


def width(shape):
    return math.prod(d for d in shape[1:] if isinstance(d, int)) if shape else None


def validate(model, compiled, p, facts=None, cache=None):
    """Check one compiled graph against its configuration `p`, implementation/runtime `facts` and cache spec.

    facts=None (synthetic test fixtures only) skips the rules that need a fact; a real checkpoint passes its
    registry facts, possibly empty, and then every fact-dependent rule must be satisfied."""
    strict = facts is not None
    facts = facts or {}
    problems = []

    def fact(name):
        f = facts.get(name)
        return f["value"] if f else None

    sections = {k: Section(k, s) for k, s in compiled["sections"].items()}
    for key, s in sections.items():
        say = lambda msg, key=key: problems.append(f"{key}: {msg}")  # noqa: E731
        integrity(s, p, say)
        ops = {n.get("op") for n in s.nodes}
        if "attention" in ops:
            attention(s, p, say, vision=s.sec.get("kind") == "vision_layer")
        if ops & SCORES:
            routing(s, p, fact, say, strict)
        if "multiply" in ops and "silu" in ops:
            gated_ffn(s, say)
        if "concat" in ops or "decoder_layer" in ops:
            mtp(s, p, fact, say, strict)
        if "replace" in ops or "image" in ops:
            vision(s, p, compiled, say)
        if s.sec.get("kind") == "vision_layer":
            residual(s, say)
    if len(compiled.get("layers", [])) != p.get("num_layers"):
        problems.append(
            f"schedule: {len(compiled.get('layers', []))} decoder layers drawn, configuration {p.get('num_layers')} (MTP layers are auxiliary)"
        )
    y = yarn(p)
    if y is not None:
        if y.get("factor", 0) < 1 or not y.get("original_max_position_embeddings"):
            problems.append(f"rope: unsupported YaRN parameters {y}")
        elif y["factor"] * y["original_max_position_embeddings"] != p.get("context_length"):
            problems.append(
                f"rope: YaRN factor {y['factor']} × original {y['original_max_position_embeddings']} ≠ configured positions {p.get('context_length')}"
            )
    # MTP is drawn exactly when the checkpoint stores MTP layers.
    out = sections.get(compiled.get("output") or "")
    drawn = bool(out and out.ops("decoder_layer"))
    if drawn != bool(p.get("num_mtp_layers")):
        problems.append(
            f"output: MTP drawn={drawn} but the checkpoint stores {p.get('num_mtp_layers') or 0} MTP layer(s)"
        )
    if p.get("image_token_index") is not None and not any(s.ops("replace") for s in sections.values()):
        problems.append("input: the configuration has an image token but no image-token replacement is drawn")
    if cache:
        want = cache_bytes(p)
        for r in cache.get("runtimes", []):
            rep = r.get("representation")
            if rep not in want or r.get("grow") != want[rep]:
                problems.append(f"cache: {rep} draws {r.get('grow')} bytes/token, recomputed {want.get(rep)}")
    if problems:
        raise SemanticError(model, problems)


# ---------------------------------------------------------------- general integrity
def integrity(s, p, say):
    known = {n["n"] for n in s.nodes}
    for n in s.nodes:
        op = n.get("op")
        if op not in OPS:
            say(f"{n['id']}: unknown operation {op!r}")
            continue
        lo, hi = OPS[op]
        k = len(s.src[n["id"]])
        if not lo <= k <= hi:
            say(f"{n['id']}: {op} takes {lo}–{hi} input(s), has {k}")
        for e in s.src[n["id"]]:
            if e != "in" and e not in known:
                say(f"{n['id']}: input from unknown part {e!r}")
    # Operations with their own glyph must be drawn with it (a replacement must not look like an addition).
    for n in s.nodes:
        want = GLYPHS.get(n.get("op"))
        if want and n.get("ic") != want:
            say(f"{n['id']}: {n['op']} is drawn with the {n.get('ic')!r} glyph, expected {want!r}")
    # Every part is reachable from the section input and reaches an output.
    reach, todo = set(), [n for n in s.nodes if "in" in s.src[n["id"]]]
    while todo:
        n = todo.pop()
        if n["id"] not in reach:
            reach.add(n["id"])
            todo += s.users[n["id"]]
    for n in s.nodes:
        if n["id"] not in reach:
            say(f"{n['id']}: not reachable from the section input")
        if not s.users[n["id"]] and "out" not in n:
            say(f"{n['id']}: a dead end (no consumer and no output)")
    # Shapes.
    for n in s.nodes:
        op, shape = n.get("op"), n.get("shape")
        srcs = [x for x in s.sources(n) if x != "in"]
        if not shape:
            continue
        attrs = n.get("attrs") or {}
        if op in ELEMENTWISE and srcs:
            src = srcs[0].get("shape")
            if "slice" in attrs:
                if src and src[-1] < attrs["slice"] or shape[-1] != attrs["slice"]:
                    say(f"{n['id']}: slices {attrs['slice']} of {src}, draws {shape}")
            elif src and src != shape:
                say(f"{n['id']}: {op} must keep its input shape {src}, draws {shape}")
        if op in SAME_SHAPE:
            for x in srcs:
                if x.get("shape") != shape:
                    say(f"{n['id']}: {op} joins {x['id']} {x.get('shape')} into {shape}")
        if op == "projection" and n.get("tensor") in s.sec.get("tensors", {}):
            out_, in_ = s.sec["tensors"][n["tensor"]][:2]
            if width(shape) != out_:
                say(f"{n['id']}: weight {n['tensor']} produces {out_}, the part draws {shape}")
            for x in srcs:
                w = attrs.get("slice") or width(x.get("shape"))
                if w != in_:
                    say(f"{n['id']}: weight {n['tensor']} reads {in_} values, {x['id']} supplies {w}")
        if op in {"rmsnorm"} and n.get("tensor") in s.sec.get("tensors", {}):
            if s.sec["tensors"][n["tensor"]] != [shape[-1]]:
                say(f"{n['id']}: norm weight {s.sec['tensors'][n['tensor']]} for width {shape[-1]}")
        if n.get("tensor") == "lm_head.weight" and shape[-1] != p.get("vocab_size"):
            say(f"{n['id']}: output head draws {shape[-1]} logits, vocabulary is {p.get('vocab_size')}")
        if n.get("tensor") == "norm.weight" and shape[-1] != p.get("hidden_size"):
            say(f"{n['id']}: final norm width {shape[-1]}, hidden size {p.get('hidden_size')}")


# ---------------------------------------------------------------- attention
def attention(s, p, say, vision=False):
    for a in s.ops("attention"):
        attrs = a.get("attrs") or {}
        mask = attrs.get("mask")
        if vision and mask != "block_diagonal":
            say(f"{a['id']}: a vision encoder attends within each image (block_diagonal), drawn {mask!r}")
        if not vision:
            if mask != "causal":
                say(f"{a['id']}: decoder attention must be causal, drawn {mask!r}")
            if attrs.get("qk") != p.get("head_dim"):
                say(f"{a['id']}: query/key width {attrs.get('qk')}, configuration {p.get('head_dim')}")
            want = softmax_multiplier(p)
            got = attrs.get("softmax_mult", 1.0)
            if abs(got - want) > 1e-12:
                say(f"{a['id']}: softmax multiplier {got} but the configuration's YaRN gives mscale² = {want!r}")
    if vision:
        return
    rope = (
        (p.get("rope") or {}).get("llama_4_scaling_beta"),
        (p.get("rope") or {}).get("original_max_position_embeddings"),
    )
    scales = s.ops("position_scale")
    a = s.one("attention")
    if rope[0] is None and scales:
        say("a query position scale is drawn but the configuration sets no llama_4_scaling_beta")
    if rope[0] is not None:
        if len(scales) != 1:
            say(f"the configuration sets llama_4_scaling_beta {rope[0]}; {len(scales)} query scale(s) drawn")
        else:
            q = scales[0]
            at = q.get("attrs") or {}
            if at.get("beta") != rope[0] or at.get("original") != rope[1]:
                say(f"{q['id']}: query scale β={at.get('beta')}, window {at.get('original')}; configuration {rope}")
            if [x.get("op") for x in s.sources(q) if x != "in"] != ["rope"]:
                say(f"{q['id']}: the query scale applies to the rotated query (after RoPE)")
            if a and q not in s.sources(a):
                say(f"{q['id']}: the scaled query must feed attention directly")
            if a and any(
                x != "in" and x.get("op") == "rope" and x is not q and q in s.users.get(x["id"], [])
                for x in s.sources(a)
            ):
                say(f"{q['id']}: attention also reads the unscaled query")
    if a is None:
        return
    # Query path: the rotated query descends from a latent (projection → rmsnorm → projection) or one projection.
    query = [x for x in s.sources(a) if x != "in" and x.get("op") in {"rope", "position_scale"}]
    if len(query) != 1:
        say(f"{a['id']}: expected one (rotated) query input, found {len(query)}")
        return
    chain = [x.get("op") for x in s.ancestors(query[0])]
    projections = chain.count("projection")
    latent = p.get("mla_q_lora_rank")
    if latent and ("rmsnorm" not in chain or projections != 2):
        say(f"{a['id']}: the configuration has a {latent}-wide query latent; the query path is {chain}")
    if not latent and projections != 1:
        say(f"{a['id']}: the configuration projects the query directly; the query path is {chain}")
    out_shape = a.get("shape")
    if out_shape and out_shape[1:] != [p.get("num_attention_heads"), p.get("v_head_dim")]:
        say(
            f"{a['id']}: attention output {out_shape}, configuration {p.get('num_attention_heads')} heads × {p.get('v_head_dim')}"
        )
    rot = p.get("mla_qk_rope_head_dim")
    for r in s.ops("rope"):
        at = r.get("attrs") or {}
        if at.get("rotated") != rot or ("slice" in at and at["slice"] != rot):
            say(f"{r['id']}: rotates {at}, configuration rotary width {rot}")
    caches = s.ops("cache")
    for n in s.ops("rmsnorm"):
        at = n.get("attrs") or {}
        if "slice" in at and at["slice"] != p.get("mla_kv_lora_rank"):
            say(f"{n['id']}: normalizes a {at['slice']}-wide latent, configuration {p.get('mla_kv_lora_rank')}")
    if (query[0].get("shape") or [0])[-1] != p.get("head_dim"):
        say(
            f"{query[0]['id']}: query heads {query[0].get('shape')}, configuration rotary {rot} + non-rotary = {p.get('head_dim')}"
        )
    if caches:
        c = caches[0]
        expand = [u for u in s.users[c["id"]] if u.get("op") == "projection"]
        if len(expand) != 1 or s.sources(expand[0]) != [c]:
            say(f"{c['id']}: keys and values are expanded from the cached latent by one projection")
        elif set(map(id, [x for x in s.sources(a) if x != "in"])) != {id(query[0]), id(expand[0]), id(c)}:
            say(
                f"{a['id']}: attention reads the query, the expanded keys/values and the cached rotary key, drawn {[x if x == 'in' else x['id'] for x in s.sources(a)]}"
            )
    for c in caches:
        srcs = [x.get("op") for x in s.sources(c) if x != "in"]
        if sorted(srcs) != ["rmsnorm", "rope"]:
            say(f"{c['id']}: an MLA cache holds the normalized latent and the rotated key, drawn {srcs}")
        want = p.get("mla_kv_lora_rank", 0) + p.get("mla_qk_rope_head_dim", 0)
        if c.get("shape", [None])[-1] != want:
            say(f"{c['id']}: cache width {c.get('shape')}, configuration latent + rope = {want}")


# ---------------------------------------------------------------- MoE routing
def routing(s, p, fact, say, strict=True):
    r = p.get("moe_routing") or {}
    scores = [n for n in s.nodes if n.get("op") in SCORES]
    if len(scores) != 1:
        return say(f"expected one score function, found {len(scores)}")
    score = scores[0]
    want = fact("moe_scoring") or r.get("scoring_func")
    if want is None:
        if strict:
            say("the score function is not established by an implementation fact or the configuration")
    elif score["op"] != f"score_{want}":
        say(f"{score['id']}: draws {score['op']}, the implementation scores with {want}")
    if r.get("scoring_func") and fact("moe_scoring") and r["scoring_func"] != fact("moe_scoring"):
        say(f"configuration scoring_func {r['scoring_func']} disagrees with the implementation ({fact('moe_scoring')})")
    bias = s.ops("bias_add")
    stored = any(k.endswith("e_score_correction_bias") for k in s.sec.get("tensors", {}))
    configured = r.get("topk_method") == "noaux_tc"
    if bool(bias) != configured or bool(bias) != stored:
        say(f"selection bias drawn={bool(bias)}, configured (noaux_tc)={configured}, stored in the header={stored}")
    for b in bias:
        if {u.get("op") for u in s.users[b["id"]]} - {"group_select", "topk"}:
            say(
                f"{b['id']}: the biased scores may only choose experts, they feed {[u['id'] for u in s.users[b['id']]]}"
            )
    gates = [n for n in s.nodes if n.get("op") in GATES]
    if len(gates) != 1:
        return say(f"expected one gate operation, found {len(gates)}")
    g = gates[0]
    if score not in s.sources(g):
        say(f"{g['id']}: gates must come from the unbiased scores ({score['id']})")
    if any(x != "in" and x.get("op") == "bias_add" for x in s.sources(g)):
        say(f"{g['id']}: gates read the biased scores")
    norm = bool(r.get("norm_topk_prob"))
    if (g["op"] == "gather_normalize") != norm:
        say(f"{g['id']}: draws {g['op']}, configuration norm_topk_prob={r.get('norm_topk_prob')}")
    grouped = (r.get("n_group") or 1) > 1 and (r.get("topk_group") or 1) < (r.get("n_group") or 1)
    groups = s.ops("group_select")
    if bool(groups) != grouped:
        say(
            f"group-limited selection drawn={bool(groups)}, configured n_group={r.get('n_group')} topk_group={r.get('topk_group')}"
        )
    for gs in groups:
        at = gs.get("attrs") or {}
        if at.get("groups") != r.get("n_group") or at.get("keep") != r.get("topk_group"):
            say(
                f"{gs['id']}: keeps {at.get('keep')} of {at.get('groups')} groups, configured {r.get('topk_group')} of {r.get('n_group')}"
            )
        if (strict or fact("group_score")) and at.get("rank") != fact("group_score"):
            say(f"{gs['id']}: ranks groups by {at.get('rank')!r}, the implementation by {fact('group_score')!r}")
    top = s.one("topk")
    if top is None or top.get("shape", [None])[-1] != p.get("moe_active_experts"):
        say(f"top-k draws {top and top.get('shape')}, configuration keeps {p.get('moe_active_experts')}")
    sc = s.one("scale")
    if sc is None or (sc.get("attrs") or {}).get("factor") != r.get("routed_scaling_factor"):
        say(f"routing scale {sc and sc.get('attrs')}, configuration {r.get('routed_scaling_factor')}")
    routed = s.one("routed_experts")
    at = (routed or {}).get("attrs") or {}
    if (at.get("count"), at.get("active"), at.get("width")) != (
        p.get("moe_num_experts"),
        p.get("moe_active_experts"),
        p.get("moe_expert_intermediate"),
    ):
        say(
            f"routed experts {at}, configuration {p.get('moe_num_experts')} × {p.get('moe_expert_intermediate')}, {p.get('moe_active_experts')} active"
        )
    shared = s.ops("shared_experts")
    count = p.get("moe_shared_experts") or 0
    if bool(shared) != bool(count) or len(shared) > 1:
        say(f"shared experts drawn {len(shared)} time(s), configuration {count} (drawn once, fused when several)")
    for sh in shared:
        at = sh.get("attrs") or {}
        if at.get("count") != count or at.get("width") != p.get("moe_shared_expert_intermediate"):
            say(f"{sh['id']}: {at}, configuration {count} expert(s), {p.get('moe_shared_expert_intermediate')} wide")
        if s.sources(sh) != ["in"]:
            say(f"{sh['id']}: shared experts run on every token, in parallel with the router")
        t = s.sec.get("tensors", {}).get(sh.get("tensor"))
        if t and t[0] != at.get("width"):
            say(f"{sh['id']}: header gate projection {t}, drawn width {at.get('width')}")
        joins = [u for u in s.users[sh["id"]] if u.get("op") == "add"]
        if len(joins) != 1 or not any(x != "in" and x.get("op") == "weighted_sum" for x in s.sources(joins[0])):
            say(f"{sh['id']}: the shared output is added to the weighted routed sum")


# ---------------------------------------------------------------- feed-forward and residual
def gated_ffn(s, say):
    for m in s.ops("multiply"):
        srcs = [x for x in s.sources(m) if x != "in"]
        acts = [x for x in srcs if x.get("op") == "silu"]
        if len(acts) != 1 or len(srcs) != 2 or [x.get("op") for x in srcs if x not in acts] != ["projection"]:
            say(
                f"{m['id']}: multiply joins the activated gate and the up projection, drawn {[x.get('op') for x in srcs]}"
            )
            continue
        act_src = [x for x in s.sources(acts[0]) if x != "in"]
        if [x.get("op") for x in act_src] != ["projection"]:
            say(f"{acts[0]['id']}: the activation applies to the gate projection only")
            continue
        # Which projection is the gate is fixed by the checkpoint's own tensor names (gate_proj vs up_proj).
        bound = act_src[0].get("tensor")
        if bound and bound in s.sec.get("tensors", {}) and not bound.endswith("gate_proj.weight"):
            say(f"{acts[0]['id']}: the activation applies to {bound}; SwiGLU activates the gate projection")
        up = [x for x in srcs if x not in acts][0]
        if s.sources(up) != s.sources(act_src[0]):
            say(f"{m['id']}: gate and up projections run in parallel on the same input (SwiGLU), not in sequence")
        down = [u for u in s.users[m["id"]] if u.get("op") == "projection"]
        if len(down) != 1:
            say(f"{m['id']}: the product feeds one down projection")


def residual(s, say):
    for n in s.ops("rmsnorm"):
        src = s.sources(n)
        if len(src) != 1 or not (src[0] == "in" or src[0].get("op") == "add"):
            say(f"{n['id']}: a pre-norm reads the layer input or the residual sum")
        if not any(u.get("op") == "projection" for u in s.users[n["id"]]):
            say(f"{n['id']}: a pre-norm feeds the block's projections")
    adds = s.ops("add")
    if len(adds) < 2:
        say(f"an encoder layer has an attention and a feed-forward residual; {len(adds)} add(s) drawn")
    for a in adds:
        srcs = s.sources(a)
        carries = [x for x in srcs if x == "in" or x.get("op") == "add"]
        if len(carries) != 1:
            say(
                f"{a['id']}: a residual add takes the layer input or the previous sum, drawn {[x if x == 'in' else x['id'] for x in srcs]}"
            )


# ---------------------------------------------------------------- MTP
def mtp(s, p, fact, say, strict=True):
    final = [n for n in s.nodes if n.get("tensor") == "norm.weight"]
    head = [n for n in s.nodes if n.get("tensor") == "lm_head.weight"]
    if len(final) != 1 or len(head) != 1:
        return say("the main path needs the final norm (norm.weight) and the output head (lm_head.weight)")
    if final[0] not in s.sources(head[0]):
        say("main path: the output head reads the final norm")
    nxt = [u for u in s.users[head[0]["id"]] if u.get("op") == "select_token"]
    if len(nxt) != 1 or not any(u.get("op") == "append" for u in s.users[nxt[0]["id"]]):
        say("main path: output head → next token → append")
    concat = s.one("concat")
    if concat is None:
        return say("an MTP draft joins the next-token embedding and the hidden state; no concat drawn")
    vocab = p.get("vocab_size")
    roles = {}
    for x in s.sources(concat):
        if x == "in":
            say("concat reads the section input directly")
            continue
        up = s.ancestors(x)
        if any(u.get("op") == "lookup" for u in up + [x]):
            roles[x["id"]] = "embedding"
            if not any(u.get("op") == "select_token" for u in up):
                say(f"{x['id']}: the MTP embedding is of the next token chosen by the main model")
        else:
            roles[x["id"]] = "hidden"
            if any((u.get("shape") or [None])[-1] == vocab or u.get("op") in {"logits", "select_token"} for u in up):
                say(f"{x['id']}: the MTP hidden state must not come from logits")
            src = fact("mtp_hidden_source")
            if src == "final_norm" and final[0] not in up:
                say(f"{x['id']}: the runtime feeds the hidden state after the final norm")
    if sorted(roles.values()) != ["embedding", "hidden"]:
        say(f"concat joins {roles}, expected one embedding and one hidden state")
    order = [roles.get(i) for i in (concat.get("attrs") or {}).get("order", [])]
    if set((concat.get("attrs") or {}).get("order", [])) != set(roles):
        say(f"concat order {concat.get('attrs')} does not name its inputs {sorted(roles)}")
    want = fact("mtp_concat_order")
    if want is None:
        if strict:
            say("concat order is not established by a serving-runtime fact")
    elif order != list(want):
        say(f"concat order {order}, the runtime concatenates {list(want)}")
    if concat.get("shape", [None])[-1] != 2 * p.get("hidden_size", 0):
        say(f"concat width {concat.get('shape')}, expected 2 × {p.get('hidden_size')}")
    mh = s.one("mtp_head")
    if mh is None or mh.get("shape", [None])[-1] != vocab:
        say(f"MTP head scores {mh and mh.get('shape')}, vocabulary {vocab}")


# ---------------------------------------------------------------- vision
def vision(s, p, compiled, say):
    rep = s.ops("replace")
    if len(rep) != 1:
        return say(f"image features replace the image-token embeddings; {len(rep)} replacement(s) drawn")
    r = rep[0]
    if (r.get("attrs") or {}).get("token") != p.get("image_token_index"):
        say(
            f"{r['id']}: replaces token {(r.get('attrs') or {}).get('token')}, configuration {p.get('image_token_index')}"
        )
    if sorted(x.get("op") for x in s.sources(r) if x != "in") != ["lookup", "mlp_projector"]:
        say(f"{r['id']}: replaces text embeddings (lookup) with projected image features")
    if any(n.get("op") == "add" for n in s.nodes):
        say("image features are not added to text embeddings")
    merge = s.one("patch_merge")
    if merge is None or (merge.get("attrs") or {}).get("factor") != p.get("vision_spatial_merge_size"):
        say(f"patch merge {merge and merge.get('attrs')}, configuration {p.get('vision_spatial_merge_size')}")
    enc = s.one("vision_encoder")
    if enc is None or (enc.get("attrs") or {}).get("layers") != p.get("vision_encoder_layers"):
        say(f"vision encoder {enc and enc.get('attrs')}, configuration {p.get('vision_encoder_layers')} layers")
    elif not enc.get("expand") or enc["expand"] not in compiled["sections"]:
        say(f"{enc['id']}: the encoder layer is not described (no expansion)")
    pr = s.one("mlp_projector")
    t = pr and s.sec.get("tensors", {}).get(pr.get("tensor"))
    if t is not None and (
        list(t) != [p.get("hidden_size"), p.get("vision_hidden_size")]
        or pr.get("shape", [None])[-1] != p.get("hidden_size")
    ):
        say(
            f"{pr['id']}: projector {t} → {pr.get('shape')}, configuration {p.get('vision_hidden_size')} → {p.get('hidden_size')}"
        )
    img = s.one("image")
    if img and (img.get("shape") or [None])[-1] != p.get("vision_num_channels", 0) * p.get("vision_patch_size", 0) ** 2:
        say(
            f"{img['id']}: patches of {img.get('shape')} values, configuration {p.get('vision_num_channels')} × {p.get('vision_patch_size')}²"
        )
    pe = s.one("patch_embed")
    t = pe and s.sec.get("tensors", {}).get(pe.get("tensor"))
    want = [
        p.get("vision_hidden_size"),
        p.get("vision_num_channels"),
        p.get("vision_patch_size"),
        p.get("vision_patch_size"),
    ]
    if t is not None and list(t) != want:
        say(f"{pe['id']}: patch convolution {t}, configuration {want}")
