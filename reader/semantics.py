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
  layer types  each attention section is checked against the configuration of its own layer type (per-type head
              width, key-value heads and RoPE block); a sliding-window layer masks with the configured window
  sandwich    a configuration with sandwich normalization is drawn with the sandwich layer order
  logits      a final logit soft-cap is drawn exactly when configured, between the output head and token choice
  cache       every drawn cache representation equals one recomputed here from the configuration; windowed layers
              keep the number of positions the implementation's cache keeps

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
    "attention": (2, 4),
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
    "tokenize": (1, 1),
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
    "split": (1, 1),
    "gelu_tanh": (1, 1),
    "softcap": (1, 1),
    "kv_reuse": (1, 1),
    "expert_scale": (1, 1),
    "layernorm": (1, 1),
    "index_score": (3, 3),
    "token_topk": (1, 1),
}
ELEMENTWISE = {
    "rmsnorm",
    "layernorm",
    "rope",
    "silu",
    "gelu_tanh",
    "softcap",
    "expert_scale",
    "position_scale",
    "score_sigmoid",
    "score_softmax",
    "bias_add",
    "scale",
}
SAME_SHAPE = {"add", "multiply"}
SCORES = {"score_sigmoid", "score_softmax"}
GATES = {"gather_normalize", "gather"}
GLYPHS = {"replace": "replace", "add": "add"}  # operation → the only glyph that may draw it
ACTIVATIONS = {"silu": "silu", "gelu_pytorch_tanh": "gelu_tanh"}  # configured hidden activation → drawn operation
GATED = set(ACTIVATIONS.values())
# The layer order a sandwich-normalized decoder layer must be drawn with (Gemma-style post-norms).
SANDWICH_SLOTS = ["norm", "attention", "norm", "add", "norm", "ffn", "norm", "add", "scale"]
# How many positions a sliding-window layer's cache keeps, by implementation fact.
CACHE_WINDOWS = {"sliding_window_minus_one": lambda w: w - 1, "sliding_window": lambda w: w}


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


def layer_view(p, layer_type):
    """The configuration as one attention layer type sees it: per-type head width, key-value heads and RoPE block."""
    if layer_type is None:
        return p
    q = dict(p)
    rope = p.get("rope") or {}
    if isinstance(rope.get(layer_type), dict):
        q["rope"] = rope[layer_type]
    if layer_type == "full_attention":
        if p.get("global_head_dim"):
            q["head_dim"] = p["global_head_dim"]
        # The global KV-head count applies only with attention_k_eq_v (configuration_gemma4.py L211–216); without
        # it, global layers keep num_key_value_heads at the wider head.
        if p.get("num_global_kv_heads") and p.get("attention_k_eq_v"):
            q["num_kv_heads"] = p["num_global_kv_heads"]
    return q


def is_input(e):
    """A section input: the main input ("in") or a named one ("in:<name>")."""
    return e == "in" or (isinstance(e, str) and e.startswith("in:"))


def reuse_map(p):
    """Independent transcription of configuration_gemma4.py L223–248 (kv_sharing_modes): {reusing layer: producer}
    for the last kv_shared_layer_count layers, each reading the last earlier non-reusing layer of its type."""
    count, types = p.get("kv_shared_layer_count") or 0, p.get("layer_types") or []
    first = len(types) - count
    if not count or first <= 0:
        return {}
    last = {}
    for j in range(first):
        last[types[j]] = j
    return {i: last[types[i]] for i in range(first, len(types)) if types[i] in last}


def windowed(p):
    """True when the configuration schedules sliding-window layers next to global ones."""
    return bool(p.get("sliding_window")) and "sliding_attention" in (p.get("layer_types") or [])


def cache_bytes(p, value_bytes=2, window_rule=None):
    """Bytes per token for each cache representation, from the configuration alone. With sliding-window layers the
    kv entry is {grow, window, windowed}: unbounded bytes per token, and the bytes per token of layers that keep only
    `window` positions (window_rule: the implementation fact naming how many)."""
    n, h = p["num_layers"], p["num_attention_heads"]
    if "mla_kv_lora_rank" not in p and windowed(p):

        def per(t):
            v = layer_view(p, t)
            return value_bytes * 2 * v["num_kv_heads"] * v["head_dim"]

        reuse = reuse_map(p)  # layers that reuse another layer's keys and values store nothing
        types = [t for i, t in enumerate(p["layer_types"]) if i not in reuse]
        keep = CACHE_WINDOWS.get(window_rule)
        return {
            "kv": {
                "grow": sum(per(t) for t in types if t != "sliding_attention"),
                "window": keep(p["sliding_window"]) if keep else None,
                "windowed": sum(per(t) for t in types if t == "sliding_attention"),
            }
        }
    if "mla_kv_lora_rank" not in p:  # keys and values of the key-value heads
        return {"kv": value_bytes * 2 * p["num_kv_heads"] * p["head_dim"] * n}
    rope, kv, qk, v = p["mla_qk_rope_head_dim"], p["mla_kv_lora_rank"], p["head_dim"], p["v_head_dim"]
    if "indexed_mla" in p.get("layer_types", []):
        # Indexed MLA: the plain MLA representations never apply; the indexer key is always cached with the latent.
        idx, block = p["dsa_index_head_dim"], p.get("dsa_index_key_scale_block")
        out = {"mla_latent_dsa_bf16": value_bytes * (kv + rope + idx) * n}
        if isinstance(block, int) and block > 0 and idx % block == 0:  # FP8 key + one FP32 scale per block
            out["mla_latent_dsa_fp8"] = (value_bytes * (kv + rope) + idx + 4 * (idx // block)) * n
        return out
    return {
        "mla_latent": value_bytes * (kv + rope) * n,
        "expanded_kv": value_bytes * h * (qk + v) * n,
        "expanded_kv_padded": value_bytes * h * (qk + qk) * n,
    }


class Section:
    def __init__(self, key, sec, members=()):
        self.key, self.sec, self.members = key, sec, list(members)
        self.nodes = sec["nodes"]
        self.by_label = {n["n"]: n for n in self.nodes}
        self.src = {n["id"]: [e["n"] for e in n.get("from", [])] for n in self.nodes}
        self.users = {n["id"]: [] for n in self.nodes}
        for n in self.nodes:
            for s in self.src[n["id"]]:
                if not is_input(s) and s in self.by_label:
                    self.users[self.by_label[s]["id"]].append(n)

    def sources(self, node):
        return ["in" if is_input(s) else self.by_label.get(s, "in") for s in self.src[node["id"]]]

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


def validate(model, compiled, p, facts=None, cache=None, template=None):
    """Check one compiled graph against its configuration `p`, implementation/runtime `facts` and cache spec.

    facts=None (synthetic test fixtures only) skips the rules that need a fact; a real checkpoint passes its
    registry facts, possibly empty, and then every fact-dependent rule must be satisfied."""
    strict = facts is not None
    facts = facts or {}
    problems = []

    def fact(name):
        f = facts.get(name)
        return f["value"] if f else None

    members = {}
    for i, row in enumerate(compiled.get("layers", [])):
        for k in row:
            members.setdefault(k, []).append(i)
    sections = {k: Section(k, s, members.get(k, ())) for k, s in compiled["sections"].items()}
    for key, s in sections.items():
        say = lambda msg, key=key: problems.append(f"{key}: {msg}")  # noqa: E731
        integrity(s, p, say)
        ops = {n.get("op") for n in s.nodes}
        lt = s.sec.get("layer_type")
        if "attention" in ops:
            attention(s, layer_view(p, lt), say, vision=s.sec.get("kind") == "vision_layer", fact=fact,
                      strict=strict, layer_type=lt)  # fmt: skip
        if ops & SCORES:
            routing(s, p, fact, say, strict)
        if s.sec.get("kind") == "per_layer":
            per_layer_branch(s, p, say)
        elif "multiply" in ops and ops & GATED:
            gated_ffn(s, say, p)
        if (s.sec.get("inputs") or {}).get("residual"):
            parallel_ffn(s, p, say)
        if s.sec.get("kind") == "ffn" and s.members:
            ffn_width(s, p, say)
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
    # The one exception: a reviewed implementation fact records that no pinned source builds the MTP layer, so its
    # wiring cannot be drawn without inventing it; the layer stays counted (params_mtp) and the fact is cited.
    unbuilt = fact("mtp_wiring") == "not_built_by_pinned_sources"
    if drawn != bool(p.get("num_mtp_layers")) and not (unbuilt and not drawn and p.get("num_mtp_layers")):
        problems.append(
            f"output: MTP drawn={drawn} but the checkpoint stores {p.get('num_mtp_layers') or 0} MTP layer(s)"
        )
    if unbuilt and drawn:
        problems.append("output: MTP is drawn although the implementation fact says no pinned source builds it")
    text_only = (compiled["sections"].get(compiled.get("input") or "") or {}).get("mechanism") == "text_only_input"
    if (
        p.get("image_token_index") is not None
        and not text_only
        and not any(s.ops("replace") for s in sections.values())
    ):
        problems.append("input: the configuration has an image token but no image-token replacement is drawn")
    # The layer template must describe the configured residual structure: sandwich norms, a per-layer-input branch
    # exactly when one is configured, and a trailing scale exactly when the template stores a buffer for it.
    if template is not None:
        want = SANDWICH_SLOTS[:8] if p.get("sandwich_norm") else ["norm", "attention", "add", "norm", "ffn", "add"]
        if p.get("per_layer_input_size"):
            want = want + ["per_layer", "norm", "add"]
        if template.get("buffers"):
            want = want + ["scale"]
        if template.get("slots") != want:
            problems.append(
                f"layer: sandwich_norm={p.get('sandwich_norm')}, per_layer_input_size={p.get('per_layer_input_size') or 0}: "
                f"expected {want}, the layer is drawn as {template.get('slots')}"
            )
    softcap(sections, p, problems)
    if cache:
        rule = fact("kv_cache_window")
        if windowed(p) and rule not in CACHE_WINDOWS:
            problems.append(
                f"cache: sliding-window layers need an implementation fact for how many positions they keep, got {rule!r}"
            )
        want = cache_bytes(p, window_rule=rule)
        for r in cache.get("runtimes", []):
            rep = r.get("representation")
            got = r.get("grow") if "window" not in r else {k: r.get(k) for k in ("grow", "window", "windowed")}
            if rep not in want or got != want[rep]:
                problems.append(f"cache: {rep} draws {got} bytes/token, recomputed {want.get(rep)}")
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
            if not is_input(e) and e not in known:
                say(f"{n['id']}: input from unknown part {e!r}")
    # Operations with their own glyph must be drawn with it (a replacement must not look like an addition).
    for n in s.nodes:
        want = GLYPHS.get(n.get("op"))
        if want and n.get("ic") != want:
            say(f"{n['id']}: {n['op']} is drawn with the {n.get('ic')!r} glyph, expected {want!r}")
    # Every part is reachable from the section input and reaches an output.
    reach, todo = set(), [n for n in s.nodes if any(is_input(e) for e in s.src[n["id"]])]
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
        if op in {"rmsnorm", "layernorm"} and n.get("tensor") in s.sec.get("tensors", {}):
            if s.sec["tensors"][n["tensor"]] != [shape[-1]]:
                say(f"{n['id']}: norm weight {s.sec['tensors'][n['tensor']]} for width {shape[-1]}")
        if n.get("tensor") == "lm_head.weight" and shape[-1] != p.get("vocab_size"):
            say(f"{n['id']}: output head draws {shape[-1]} logits, vocabulary is {p.get('vocab_size')}")
        if n.get("tensor") == "norm.weight" and shape[-1] != p.get("hidden_size"):
            say(f"{n['id']}: final norm width {shape[-1]}, hidden size {p.get('hidden_size')}")


# ---------------------------------------------------------------- attention
def attention(s, p, say, vision=False, fact=lambda name: None, strict=False, layer_type=None):
    for a in s.ops("attention"):
        attrs = a.get("attrs") or {}
        mask = attrs.get("mask")
        if vision and mask != "block_diagonal":
            say(f"{a['id']}: a vision encoder attends within each image (block_diagonal), drawn {mask!r}")
        if not vision:
            sliding = layer_type == "sliding_attention" and windowed(p)
            indexed = layer_type == "indexed_mla"
            if indexed and mask != "causal_topk":
                say(f"{a['id']}: an indexed MLA layer attends only to the indexer's top-k positions, drawn {mask!r}")
            elif not indexed and mask != ("sliding" if sliding else "causal"):
                say(
                    f"{a['id']}: a {layer_type or 'decoder'} layer masks {'sliding' if sliding else 'causal'}, drawn {mask!r}"
                )
            if sliding and attrs.get("window") != p.get("sliding_window"):
                say(f"{a['id']}: sliding window {attrs.get('window')}, configuration {p.get('sliding_window')}")
            if not sliding and "window" in attrs:
                say(f"{a['id']}: a global layer draws a window {attrs['window']}")
            # An explicit softmax scale (in place of 1/√head_dim) needs the implementation fact that sets it.
            if "scale" in attrs or fact("softmax_scale") is not None:
                want_scale = fact("softmax_scale")
                if want_scale == "query_pre_attn_scalar^-0.5":  # Gemma 3: modeling_gemma3.py L290
                    want_scale = p["query_pre_attn_scalar"] ** -0.5 if p.get("query_pre_attn_scalar") else None
                if want_scale is None or attrs.get("scale") is None or abs(attrs["scale"] - want_scale) > 1e-12:
                    say(
                        f"{a['id']}: softmax scale {attrs.get('scale')}, the implementation uses {fact('softmax_scale')}"
                    )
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
    v_head = p.get("v_head_dim", p.get("head_dim"))
    out_shape = a.get("shape")
    if out_shape and out_shape[1:] != [p.get("num_attention_heads"), v_head]:
        say(f"{a['id']}: attention output {out_shape}, configuration {p.get('num_attention_heads')} heads × {v_head}")
    # Rotary width: MLA rotates only its rope part; other attention rotates head_dim × partial_rotary_factor.
    rope_block = p.get("rope") or {}
    partial = rope_block.get("partial_rotary_factor", 1.0)
    if rope_block.get("rope_type") == "proportional":  # rotates 2 · ⌊partial · head_dim / 2⌋ values (rope_utils)
        rot = 2 * int(partial * p.get("head_dim", 0) // 2)
    else:
        rot = p.get("mla_qk_rope_head_dim") or int(p.get("head_dim", 0) * partial)
    scaling = rope_block.get("scaling") if isinstance(rope_block.get("scaling"), dict) else None
    for r in s.ops("rope"):
        at = r.get("attrs") or {}
        if at.get("rotated") != rot or ("slice" in at and at["slice"] != rot):
            say(f"{r['id']}: rotates {at}, configuration rotary width {rot}")
        # Linear position scaling: drawn exactly when this layer type's RoPE block configures it, with its factor.
        linear = (
            scaling.get("factor") if scaling and scaling.get("rope_type", scaling.get("type")) == "linear" else None
        )
        if at.get("linear_factor") != linear:
            say(f"{r['id']}: linear RoPE factor {at.get('linear_factor')}, configuration {linear}")
    caches = s.ops("cache")
    for n in s.ops("rmsnorm"):
        at = n.get("attrs") or {}
        if "slice" in at and at["slice"] != p.get("mla_kv_lora_rank"):
            say(f"{n['id']}: normalizes a {at['slice']}-wide latent, configuration {p.get('mla_kv_lora_rank')}")
    if (query[0].get("shape") or [0])[-1] != p.get("head_dim"):
        say(
            f"{query[0]['id']}: query heads {query[0].get('shape')}, configuration rotary {rot} + non-rotary = {p.get('head_dim')}"
        )
    shared = s.ops("kv_reuse")
    if shared:
        return kv_reuse_attention(s, p, say, a, query[0], shared, caches)
    kv = [c for c in caches if (c.get("attrs") or {}).get("representation") == "kv"]
    if kv:
        return kv_attention(s, p, say, a, query[0], kv, fact, strict, layer_type)
    index_caches = [c for c in caches if (c.get("attrs") or {}).get("representation") == "dsa_index_keys"]
    caches = [c for c in caches if c not in index_caches]
    selection = indexer(s, p, say, a, index_caches) if layer_type == "indexed_mla" or index_caches else None
    if caches:
        c = caches[0]
        expand = [u for u in s.users[c["id"]] if u.get("op") == "projection"]
        if len(expand) != 1 or s.sources(expand[0]) != [c]:
            say(f"{c['id']}: keys and values are expanded from the cached latent by one projection")
        elif set(map(id, [x for x in s.sources(a) if x != "in"])) != {id(query[0]), id(expand[0]), id(c)} | (
            {id(selection)} if selection is not None else set()
        ):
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


def indexer(s, p, say, a, caches):
    """Indexed MLA (DeepSeek sparse attention): the lightning indexer path that selects the positions attention reads.

    Checked against the configuration: queries from the normalized MLA query latent, one LayerNorm-ed key per token,
    rotary on the MLA rotary width, a cached key of the indexer width, scores from those two plus per-head weights,
    and a causal top-k of exactly the configured size feeding attention. Returns the selection node, or None.
    """
    heads, width, topk = p.get("dsa_index_num_heads"), p.get("dsa_index_head_dim"), p.get("dsa_index_topk")
    if not all(isinstance(x, int) and x > 0 for x in (heads, width, topk)):
        say("an indexed MLA layer needs the indexer heads, width and top-k from the configuration")
        return None
    selects, scores = s.ops("token_topk"), s.ops("index_score")
    if len(selects) != 1 or len(scores) != 1 or len(caches) != 1:
        say(f"an indexed MLA layer draws one index score, one top-k selection and one index key cache; drawn "
            f"{len(scores)}, {len(selects)}, {len(caches)}")  # fmt: skip
        return None
    sel, score, cache = selects[0], scores[0], caches[0]
    if (sel.get("attrs") or {}).get("k") != topk or (sel.get("attrs") or {}).get("mask") != "causal":
        say(f"{sel['id']}: selects {sel.get('attrs')}, configuration keeps the top {topk} visible positions")
    if s.sources(sel) != [score]:
        say(f"{sel['id']}: the top-k selection reads the index scores")
    if sel not in s.sources(a):
        say(f"{a['id']}: attention must read the indexer's selection")
    if cache.get("shape", [None])[-1] != width:
        say(f"{cache['id']}: index key cache width {cache.get('shape')}, configuration {width}")
    srcs = [x for x in s.sources(score) if x != "in"]
    ops_ = sorted(x.get("op") for x in srcs)
    if ops_ != ["cache", "projection", "rope"] or cache not in srcs:
        say(f"{score['id']}: index scores read the rotated queries, the cached keys and the head weights, drawn {ops_}")
        return sel
    q_rope = next(x for x in srcs if x.get("op") == "rope")
    weights = next(x for x in srcs if x.get("op") == "projection")
    if (q_rope.get("shape") or [None])[-2:] != [heads, width]:
        say(f"{q_rope['id']}: indexer queries {q_rope.get('shape')}, configuration {heads} × {width}")
    if (weights.get("shape") or [None])[-1] != heads:
        say(f"{weights['id']}: one weight per indexer head ({heads}), drawn {weights.get('shape')}")
    q_proj = [x for x in s.sources(q_rope) if x != "in"]
    latent = [x for x in s.sources(q_proj[0]) if x != "in"] if q_proj else []
    if len(q_proj) != 1 or q_proj[0].get("op") != "projection" or len(latent) != 1 or latent[0].get("op") != "rmsnorm":
        say(f"{q_rope['id']}: indexer queries come from the normalized MLA query latent through one projection")
    chain = [x.get("op") for x in s.ancestors(cache)]
    if chain[:3] != ["rope", "layernorm", "projection"]:
        say(f"{cache['id']}: an indexer key is projected, LayerNorm-ed and rotated before caching, drawn {chain}")
    norm = next((x for x in s.ancestors(cache) if x.get("op") == "layernorm"), None)
    bias = (norm or {}).get("tensor", "").removesuffix(".weight") + ".bias"
    if norm is not None and bias not in s.sec.get("tensors", {}):
        say(f"{norm['id']}: a LayerNorm has a learned bias ({bias}), not stored in this section")
    return sel


def kv_attention(s, p, say, a, query, caches, fact=lambda name: None, strict=False, layer_type=None):
    """Grouped-query (or multi-head) attention with a key-value cache: the cache holds the rotated keys and the
    unrotated values of the key-value heads; attention reads the rotated query and that cache, shared by groups of
    num_attention_heads / num_kv_heads query heads."""
    c = caches[0]
    srcs = [x for x in s.sources(c) if x != "in"]
    if sorted(x.get("op") for x in srcs) not in (["projection", "rope"], ["rope", "split"], ["rmsnorm", "rope"]):
        say(f"{c['id']}: a KV cache holds the rotated keys and the values, drawn {[x.get('op') for x in srcs]}")
    else:
        key = next(x for x in srcs if x.get("op") == "rope")
        values(s, p, say, key, next(x for x in srcs if x is not key), fact, strict, layer_type)
        if (key.get("shape") or [None, None])[1] != p.get("num_kv_heads"):
            say(
                f"{key['id']}: cached keys have {key.get('shape')}, configuration {p.get('num_kv_heads')} key-value heads"
            )
    want = 2 * p.get("num_kv_heads", 0) * p.get("head_dim", 0)
    if c.get("shape", [None])[-1] != want:
        say(f"{c['id']}: cache width {c.get('shape')}, configuration 2 × kv_heads × head_dim = {want}")
    if {id(x) for x in s.sources(a) if x != "in"} != {id(query), id(c)}:
        say(
            f"{a['id']}: attention reads the rotated query and the KV cache, drawn {[x if x == 'in' else x['id'] for x in s.sources(a)]}"
        )
    at = a.get("attrs") or {}
    if (at.get("heads"), at.get("kv_heads")) != (p.get("num_attention_heads"), p.get("num_kv_heads")):
        say(f"{a['id']}: {at.get('heads')} query heads over {at.get('kv_heads')} KV heads, configuration "
            f"{p.get('num_attention_heads')} over {p.get('num_kv_heads')}")  # fmt: skip
    norms = [n for n in s.ops("rmsnorm") if n.get("tensor", "").endswith(("q_norm.weight", "k_norm.weight"))]
    if bool(norms) != bool(p.get("qk_norm")):
        say(f"QK-norm drawn={bool(norms)}, configuration qk_norm={p.get('qk_norm')}")
    for n in norms:  # per-head norms apply before RoPE
        if not any(u.get("op") == "rope" for u in s.users[n["id"]]):
            say(f"{n['id']}: the per-head norm feeds RoPE")


def values(s, p, say, key, value, fact, strict, layer_type):
    """The cached values: a value projection, or (attention_k_eq_v on global layers) the key projection itself; an
    optional weightless norm applies to the values only."""
    proj = value
    # A weightless value norm is drawn exactly when the implementation applies one.
    if strict and (value.get("op") == "rmsnorm") != (fact("value_norm") == "weightless_rmsnorm"):
        say(
            f"{value['id']}: value norm drawn={value.get('op') == 'rmsnorm'}, implementation value_norm={fact('value_norm')!r}"
        )
    if value.get("op") == "rmsnorm":
        if value.get("tensor") or (value.get("attrs") or {}).get("learned_scale") is not False:
            say(f"{value['id']}: the value norm has no learned scale (no weight in the header)")
        up = [x for x in s.sources(value) if x != "in"]
        proj = up[0] if len(up) == 1 else None
    key_proj = [x for x in s.ancestors(key) if x.get("op") == "projection"]
    if proj is None or proj.get("op") not in ("projection", "split") or len(key_proj) != 1:
        return say(f"{value['id']}: values come from one projection, drawn {proj and proj.get('op')}")
    k_eq_v = bool(p.get("attention_k_eq_v")) and layer_type == "full_attention"
    stored = any(t.endswith("v_proj.weight") for t in s.sec.get("tensors", {}))
    if k_eq_v:
        if strict and fact("values_from_keys") != "key_projection_before_norm":
            say("values from keys: needs the implementation fact values_from_keys")
        if proj is not key_proj[0] or stored:
            say(f"{value['id']}: attention_k_eq_v reuses the key projection as values (no v_proj), drawn from "
                f"{proj.get('tensor') or proj['id']}, v_proj stored={stored}")  # fmt: skip
    elif proj is key_proj[0]:
        say(f"{value['id']}: values come from their own projection, drawn from the key projection")


def softcap(sections, p, problems):
    """A final logit soft-cap (cap · tanh(logits / cap)) is drawn exactly when configured, reading the output head
    and feeding the token choice."""
    caps = [(s, n) for s in sections.values() for n in s.ops("softcap")]
    want = p.get("final_logit_softcapping")
    if bool(caps) != bool(want) or len(caps) > 1:
        return problems.append(
            f"output: {len(caps)} logit soft-cap(s) drawn, configuration final_logit_softcapping={want}"
        )
    for s, n in caps:
        if (n.get("attrs") or {}).get("cap") != want:
            problems.append(f"{s.key}: {n['id']}: soft-cap {(n.get('attrs') or {}).get('cap')}, configuration {want}")
        if [x.get("tensor") for x in s.sources(n) if x != "in"] != ["lm_head.weight"] and not any(
            x != "in" and x.get("op") == "logits" for x in s.sources(n)
        ):
            problems.append(f"{s.key}: {n['id']}: the soft-cap reads the output head's logits")
        if not any(u.get("op") == "select_token" for u in s.users[n["id"]]):
            problems.append(f"{s.key}: {n['id']}: the capped logits choose the next token")


def kv_reuse_attention(s, p, say, a, query, shared, caches):
    """A layer reusing another layer's keys and values: it owns no cache and no key/value projections, and attention
    reads its query and the keys and values of exactly the producer layer the configuration implies."""
    if len(shared) != 1 or caches:
        return say(
            f"a KV-reusing layer reads one shared K/V and owns no cache; drawn {len(shared)} shared, {len(caches)} cache(s)"
        )
    sh = shared[0]
    if any((n.get("tensor") or "").endswith(("k_proj.weight", "v_proj.weight")) for n in s.nodes):
        say("a KV-reusing layer draws a key or value projection")
    if s.src[sh["id"]] != ["in:kv"] or (s.sec.get("inputs") or {}).get("kv", {}).get("source") != "kv_producer":
        say(f"{sh['id']}: the shared K/V must come from the kv_producer input, drawn {s.src[sh['id']]}")
    reuse = reuse_map(p)
    producers = {reuse.get(i) for i in s.members}
    if None in producers or len(producers) != 1:
        return say(
            f"layers {[i + 1 for i in s.members]} do not reuse one producer (configuration: {sorted(map(str, producers))})"
        )
    want = producers.pop() + 1
    at = sh.get("attrs") or {}
    if at.get("source_layer") != want or s.sec.get("kv_source") != want:
        say(f"{sh['id']}: reads layer {at.get('source_layer')}, the configuration's producer is layer {want}")
    if (at.get("kv_heads"), at.get("head_dim")) != (p.get("num_kv_heads"), p.get("head_dim")):
        say(
            f"{sh['id']}: shared {at.get('kv_heads')} × {at.get('head_dim')}, configuration {p.get('num_kv_heads')} × {p.get('head_dim')}"
        )
    if {id(x) for x in s.sources(a) if x != "in"} != {id(query), id(sh)}:
        say(f"{a['id']}: attention reads the query and the shared K/V")
    at = a.get("attrs") or {}
    if (at.get("heads"), at.get("kv_heads")) != (p.get("num_attention_heads"), p.get("num_kv_heads")):
        say(f"{a['id']}: {at.get('heads')} query heads over {at.get('kv_heads')} KV heads, configuration "
            f"{p.get('num_attention_heads')} over {p.get('num_kv_heads')}")  # fmt: skip


def per_layer_branch(s, p, say):
    """gate(h) → activation → × this layer's per-layer input → projection to the hidden width."""
    if not p.get("per_layer_input_size"):
        return say("a per-layer-input branch is drawn but the configuration has no per-layer inputs")
    if (s.sec.get("inputs") or {}).get("per_layer", {}).get("source") != "per_layer_input":
        say("the per-layer branch needs the per_layer_input source")
    muls = s.ops("multiply")
    if len(muls) != 1:
        return say(f"the per-layer branch multiplies once, drawn {len(muls)}")
    m = muls[0]
    srcs = s.src[m["id"]]
    if len(srcs) != 2 or "in:per_layer" not in srcs or sum(not is_input(e) for e in srcs) != 1:
        say(f"{m['id']}: multiply joins the activated gate and the per-layer input, drawn {s.src[m['id']]}")
    act = [x for x in s.sources(m) if x != "in" and x.get("op") in GATED]
    want = ACTIVATIONS.get(p.get("activation"))
    if len(act) != 1 or act[0]["op"] != want or [x.get("op") for x in s.sources(act[0]) if x != "in"] != ["projection"]:
        say(f"{m['id']}: the gate is a projection of the residual followed by {want}")
    elif s.src[s.sources(act[0])[0]["id"]] != ["in"]:
        say("the per-layer gate reads the residual stream")
    out = [n for n in s.nodes if "out" in n]
    if len(out) != 1 or out[0].get("op") != "projection" or (out[0].get("shape") or [None])[-1] != p.get("hidden_size"):
        say("the per-layer branch ends with a projection to the hidden width")
    if (m.get("shape") or [None])[-1] != p.get("per_layer_input_size"):
        say(f"{m['id']}: {m.get('shape')}, configuration per_layer_input_size {p.get('per_layer_input_size')}")


def parallel_ffn(s, p, say):
    """Dense MLP on the normalized input, router and experts on the residual from before the norm (both through their
    own norms), each branch post-normalized, then summed."""
    spec = (s.sec.get("inputs") or {}).get("residual") or {}
    if spec.get("source") != "pre_norm_residual":
        say(f"the residual input must come from before the pre-norm, declared {spec.get('source')!r}")
    if not p.get("moe_parallel_block"):
        say("a parallel MoE block is drawn but the configuration does not enable one")

    def reads(n, name):  # does n descend from section input `name` ("in" or "in:<x>")
        seen, todo = set(), [n]
        while todo:
            x = todo.pop()
            if name in s.src[x["id"]]:
                return True
            for y in s.sources(x):
                if y != "in" and y["id"] not in seen:
                    seen.add(y["id"])
                    todo.append(y)
        return False

    score = next((n for n in s.nodes if n.get("op") in SCORES), None)
    routed = s.one("routed_experts")
    if score is None or routed is None:
        return say("a parallel block needs a router score and routed experts")
    if not reads(score, "in:residual") or reads(score, "in"):
        say(f"{score['id']}: the router reads only the residual from before the pre-norm")
    for x in [y for y in s.sources(routed) if y != "in"]:
        if x.get("op") == "rmsnorm" and (s.src[x["id"]] != ["in:residual"]):
            say(f"{x['id']}: the experts' norm reads the residual from before the pre-norm")
    if not any(y != "in" and y.get("op") == "rmsnorm" and s.src[y["id"]] == ["in:residual"] for y in s.sources(routed)):
        say(f"{routed['id']}: the experts read a normalized copy of the pre-norm residual")
    dense = [m for m in s.ops("multiply") if reads(m, "in")]
    if len(dense) != 1 or reads(dense[0], "in:residual"):
        say("the dense MLP reads only the pre-FFN-normalized input")
    out = [n for n in s.nodes if "out" in n]
    if len(out) != 1 or out[0].get("op") != "add":
        return say("the two branches are summed at the section output")
    parts = [x for x in s.sources(out[0]) if x != "in"]
    if sorted(x.get("op") for x in parts) != ["rmsnorm", "rmsnorm"]:
        say(f"{out[0]['id']}: sums two post-normalized branches, drawn {[x.get('op') for x in parts]}")
    elif sorted([reads(parts[0], "in:residual"), reads(parts[1], "in:residual")]) != [False, True]:
        say(f"{out[0]['id']}: one summand is the dense MLP, the other the experts")


def ffn_width(s, p, say):
    """The drawn feed-forward width per layer: ffn_intermediate, doubled on KV-reusing layers when the configuration
    sets use_double_wide_mlp (modeling_gemma4.py L1050–1055)."""
    gate = next(
        (n for n in s.nodes if (n.get("tensor") or "").endswith(("mlp.gate_proj.weight", "mlp.gate_up_proj.weight"))),
        None,
    )
    base = p.get("ffn_intermediate") or (p.get("dense_ffn_intermediate") if p.get("moe_parallel_block") else None)
    if gate is None or not base:
        return
    reuse = reuse_map(p)
    widths = {base * (2 if p.get("double_wide_mlp") and i in reuse else 1) for i in s.members}
    drawn = (gate.get("shape") or [None])[-1] // (2 if gate["tensor"].endswith("gate_up_proj.weight") else 1)
    if len(widths) != 1 or drawn != widths.pop():
        say(
            f"{gate['id']}: drawn width {drawn} for layers {s.members[0] + 1}–{s.members[-1] + 1}, configuration gives {sorted(widths) or 'mixed widths'}"
        )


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
    # Renormalization is configured (norm_topk_prob) or fixed by the implementation (Gemma 4: always, L1314).
    norm = bool(r.get("norm_topk_prob")) if "norm_topk_prob" in r else bool(fact("moe_renormalize"))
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
    if sc is None:
        if r.get("routed_scaling_factor", 1.0) != 1.0:
            say(f"no routing scale drawn, configuration routed_scaling_factor {r.get('routed_scaling_factor')}")
    elif (sc.get("attrs") or {}).get("factor") != r.get("routed_scaling_factor"):
        say(f"routing scale {sc.get('attrs')}, configuration {r.get('routed_scaling_factor')}")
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
def gated_ffn(s, say, p=None):
    want = ACTIVATIONS.get((p or {}).get("activation"), "silu")
    for n in s.nodes:
        if n.get("op") in GATED and n.get("op") != want:
            say(f"{n['id']}: draws {n['op']}, the configured activation {(p or {}).get('activation')!r} is {want}")
    for m in s.ops("multiply"):
        srcs = [x for x in s.sources(m) if x != "in"]
        acts = [x for x in srcs if x.get("op") in GATED]
        if (
            len(acts) != 1
            or len(srcs) != 2
            or [x.get("op") for x in srcs if x not in acts] not in (["projection"], ["split"])
        ):
            say(
                f"{m['id']}: multiply joins the activated gate and the up projection, drawn {[x.get('op') for x in srcs]}"
            )
            continue
        act_src = [x for x in s.sources(acts[0]) if x != "in"]
        up = [x for x in srcs if x not in acts][0] if len(srcs) == 2 else None
        if [x.get("op") for x in act_src] == ["split"] and up is not None and up.get("op") == "split":
            # Fused gate_up_proj: the gate is the first half and the features the second, from one projection.
            parents = [s.sources(act_src[0]), s.sources(up)]
            fused = parents[0] == parents[1] and len(parents[0]) == 1 and parents[0][0] != "in"
            if not fused or not parents[0][0].get("tensor", "").endswith("gate_up_proj.weight"):
                say(f"{m['id']}: gate and features must be the two halves of one gate_up projection")
            elif ((act_src[0].get("attrs") or {}).get("part"), (up.get("attrs") or {}).get("part")) != (0, 1):
                say(
                    f"{acts[0]['id']}: the activation applies to the first half (gate), the second half is the features"
                )
            if len([u for u in s.users[m["id"]] if u.get("op") == "projection"]) != 1:
                say(f"{m['id']}: the product feeds one down projection")
            continue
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
