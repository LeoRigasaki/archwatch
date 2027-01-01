"""Reader graph for decoder stacks executed as slices and repeated passes. Static tracing only; no execution.

A model whose forward runs slices of one layer list (a prefix, a repeated middle, a suffix) has two structures:
the physical layers that own weights and the execution visits that use them. The Reader graph keeps one row per
physical layer. Each row's sections come from tracing that layer's forward; arguments that only some visits pass
(for example messages from a previous pass) stay as dynamic branches, labelled with the visits that take them.
The visit order, restarts, block histories, message producers and cache ownership come from arch_visits and are
serialized beside the graph, so a renderer or evaluator can check every cross-visit edge against the trace.
"""

import ast
import re
from collections import Counter
from pathlib import Path

import arch_ir as ir
import arch_lower as lo
import arch_trace as tr
from arch_ir import UNKNOWN, Ref
from arch_visits import modules

ROLE = {"experts": "Routed experts", "dense": "Dense feed-forward"}


def ranges(items):
    """Compact zero-based layer or visit lists as the Reader numbers them (from 1): [6, 7, 8, 18] -> '7–9, 19'."""
    out, run = [], []
    for v in sorted(i + 1 for i in items):
        if run and v == run[-1] + 1:
            run.append(v)
            continue
        if run:
            out.append(f"{run[0]}–{run[-1]}" if len(run) > 1 else str(run[0]))
        run = [v]
    if run:
        out.append(f"{run[0]}–{run[-1]}" if len(run) > 1 else str(run[0]))
    return ", ".join(out)


def forward_params(src, cls):
    fn, _ = src.method(cls, "forward")
    return fn, [a.arg for a in fn.args.args][1:]


def visit_arguments(src, layers, rows):
    """Forward parameters each physical layer receives only in some of its visits (positional extras in the trace)."""
    out = {}
    for j, layer in enumerate(layers):
        mine = [r for r in rows if r["layer"] == j]
        _, params = forward_params(src, layer.cls)
        extra = params[2:3]  # visit rows carry (hidden, history, *rest); a message occupies the third position
        with_msg = [r["visit"] for r in mine if "message" in r]
        without = [r["visit"] for r in mine if "message" not in r]
        out[j] = dict(param=extra[0] if extra and with_msg else None, present=with_msg, absent=without)
    return out


def trace_layer(builder, layer, dynamic):
    """Trace one physical layer. Tensor parameters are graph inputs. A positional extra that no visit passes keeps
    its default; one that only some visits pass stays a dynamic input, so both branches are lowered."""
    fn, params = forward_params(builder.src, layer.cls)
    kwargs = {}
    for a in fn.args.args[1:] + fn.args.kwonlyargs:
        ann = ast.unparse(a.annotation) if a.annotation is not None else ""
        kwargs[a.arg] = Ref(None, name=a.arg) if "Tensor" in ann else UNKNOWN
    for p in params[2:3]:
        if p != dynamic:
            kwargs.pop(p, None)
    t = tr.Tracer(builder)
    result = t.module(layer, [], kwargs)
    return t, result


def guard_text(guards, info):
    """Rewrite guards on a visit-dependent argument into the visits that take each branch."""
    p = info["param"]
    if not p:
        return guards
    out = []
    for g in guards:
        if g == f"{p} is None" or g == f"not ({p} is not None)":
            out.append(f"the visit is {ranges(info['absent'])} (no {lo.human(p, lead=False)})")
        elif g == f"not ({p} is None)" or g == f"{p} is not None":
            out.append(f"the visit is {ranges(info['present'])} ({lo.human(p, lead=False)} from the previous pass)")
        else:
            out.append(g)
    return out


def ancestors(node_id, by):
    seen, stack = set(), [node_id]
    while stack:
        i = stack.pop()
        if i in seen or i not in by:
            continue
        seen.add(i)
        stack.extend(r.node for r in by[i].inputs if r.node)
    return seen


def split_slots(nodes):
    """A residual layer returns residual + feed-forward output. The attention slot is the residual term with its
    ancestors; the feed-forward slot is everything else. Without that shape the layer is one slot."""
    by = {n.id: n for n in nodes}
    last = nodes[-1] if nodes else None
    if last is None or last.op != "add" or len({r.node for r in last.inputs if r.node}) != 2:
        return [nodes]
    routed = {n.id for n in nodes if n.op == "topk"}
    parts = [r.node for r in last.inputs if r.node]
    residual = [p for p in parts if not (ancestors(p, by) & routed)]
    if len(residual) != 1:
        return [nodes]
    first = ancestors(residual[0], by)
    a = [n for n in nodes if n.id in first]
    b = [n for n in nodes if n.id not in first]
    return [a, b] if a and b else [nodes]


def qualifiers(layer, all_layers, info, builder):
    """What distinguishes a layer variant structurally: absent submodules, static branch values, visit arguments."""
    out = []
    for k, v in sorted(layer.attrs.items()):
        if v is None and any(isinstance(x.attrs.get(k), ir.Instance) for x in all_layers):
            out.append("no " + lo.human(k, lead=False))
    state = tr.Tracer(builder).branch_state(layer)
    for item in state.removeprefix("|branch:").split(","):
        if item.endswith("=True"):
            out.append(lo.human(item[:-5].removeprefix("is_"), lead=False))
    message = lo.human(info["param"], lead=False) + " on later passes" if info["param"] else None
    return out, message


def stack_sections(builder, src, layers, rows, lib, claims, cite, prefix):
    """Sections and per-row keys for the physical layers of a sliced stack."""
    info = visit_arguments(src, layers, rows)
    variants, order = {}, []
    for j, layer in enumerate(layers):
        key = (ir.signature(layer), tr.Tracer(builder).branch_state(layer), info[j]["param"])
        if key not in variants:
            variants[key] = dict(rep=layer, layers=[], info=info[j])
            order.append(key)
        variants[key]["layers"].append(j)
    sections, rows_out, titles = {}, [None] * len(layers), {}
    seen = {}
    for key in order:
        v = variants[key]
        rep = v["rep"]
        t, _ = trace_layer(builder, rep, v["info"]["param"])
        # visit-dependent branches are labelled by the visits that take them, from the trace
        vinfo = dict(param=v["info"]["param"],
                     present=sorted(x["visit"] for x in rows if x["layer"] in v["layers"] and "message" in x),
                     absent=sorted(x["visit"] for x in rows if x["layer"] in v["layers"] and "message" not in x))  # fmt: skip
        for n in t.nodes:
            n.guards = guard_text(n.guards, vinfo)
        kept, _ = lo.simplify(t.nodes)
        slots = split_slots(kept)
        quals, message = qualifiers(rep, layers, vinfo, builder)
        row = []
        for s_i, nodes in enumerate(slots):
            routed = any(n.op == "topk" for n in nodes)
            attn = next(
                (n for n in nodes if n.op == "attention" and n.scope and not n.attrs.get("query")),
                next((n for n in nodes if n.op == "attention" and n.scope), None),
            )  # the mixer, not a learned-query read
            if s_i == 0 and attn is not None and len(slots) > 1:
                mod = attn.scope[-1].split(".")[-1] if attn.scope else ""
                owner = rep.attrs.get(mod)
                base = (
                    lo.documented(human_title(owner.cls, prefix)) or human_title(owner.cls, prefix)
                    if isinstance(owner, ir.Instance)
                    else "Attention"
                )
            else:
                base = ROLE["experts" if routed else "dense"] if len(slots) > 1 else human_title(rep.cls, prefix)
            # the same lowered operations in another variant reuse one section
            sig = tuple((n.op, n.label, tuple(n.lines), tuple(sorted(str(r.node) for r in n.inputs if r.node is None)),
                         tuple(n.guards)) for n in nodes)  # fmt: skip
            guarded = any(n.guards for n in nodes)
            local = [*quals] + ([message] if message and guarded else [])
            title = base + (" · " + " · ".join(local) if local else "")
            skey = seen.get(sig)
            if skey is None and title in titles.values() and s_i and row:  # same name, other operations
                title = f"{base} · after {titles[row[0]].split(' · ')[0].lower()}" + (
                    " · " + " · ".join(local) if local else "")  # fmt: skip
            if skey is None:
                skey = lo.slug(title).replace("__", "_")
                while skey in sections:
                    skey += "_"
                later = [n for o in slots[s_i + 1 :] for n in o]
                outside = {r.node for n in later for r in n.inputs}
                last = {nodes[-1].id} if s_i == len(slots) - 1 else set()
                side = {n.id: n.label for n in t.nodes}
                streams = set(forward_params(src, rep.cls)[1][:1])
                sections[skey] = lo.section(
                    lib, skey, title, "ffn" if routed else "attention", nodes, None, claims, cite, streams, side,
                    marker="experts" if routed else None, residual=set(),
                    outputs=({n.id for n in nodes} & outside) | last, main=None,
                )  # fmt: skip
                sections[skey]["layer_type"] = skey if s_i == 0 else None
                seen[sig] = skey
                titles[skey] = title
            row.append(skey)
        for j in v["layers"]:
            rows_out[j] = row
    return sections, rows_out, titles, info


def human_title(cls, prefix):
    import arch_generate

    return arch_generate.human_title(cls, prefix)


def cache_states(acct, trace, layer_paths):
    """Every persistent state, one row per owner: what writes it, its dtype and width, how much of it is kept,
    and the cache slot each visit writes (visits that share a physical layer still own separate slots)."""
    rows = []
    for j, layer in enumerate(acct["cache"]["layers"]):
        visits = [r for r in trace["visits"] if r["layer"] == j]
        slots = sorted({r["cache"] for r in visits})
        common = dict(layer=j, visits=[r["visit"] for r in visits], slots=slots)
        kv = layer.get("kv")
        if kv:
            keep = f"last {kv['limit']} tokens" if kv["limit"] is not None else "every token"
            for part in ("keys", "values"):
                rows.append(dict(state=f"attention_{part}", owner=f"{layer_paths[j]}.self_attn".lstrip("."), kind="kv",
                                 dtype=kv["dtype"], heads=kv["heads"], head_dim=kv["dim"],
                                 per_token_bytes=kv["rate"] // 2, retention=keep, window=kv["limit"],
                                 write_line=kv["line"], **common))  # fmt: skip
        for slot, conv in sorted((layer.get("conv") or {}).items(), key=lambda kv_: int(kv_[0])):
            rows.append(dict(state=f"convolution_{slot}", owner=conv["path"], kind="convolution", dtype=conv["dtype"],
                             channels=conv["channels"], kernel=conv["kernel"], retention=f"last {conv['retained']} "
                             "inputs", bytes_per_slot=conv["bytes"], write_line=conv["line"], **common))  # fmt: skip
    return rows


def execution(trace):
    """Serialized visit graph: producers are visit ids from the trace, never names or positions in a list."""
    out = []
    for r in trace["visits"]:
        row = dict(visit=r["visit"], layer=r["layer"], pass_=r["ordinal"], cache=r["cache"], hidden=r["hidden"],
                   attention_history=list(r["blocks"]), mlp_history=list(r["mlp_blocks"]))  # fmt: skip
        m = r.get("message")
        if m:
            row["messages"] = dict(blocks=list(m["blocks"]), final=m["final"], gates=dict(m["gates"]))
        out.append({("pass" if k == "pass_" else k): v for k, v in row.items()})
    restarts = [dict(visit=r["visit"], hidden=r["hidden"], previous_blocks=r["messages"]["blocks"],
                     previous_final=r["messages"]["final"]) for r in out
                if r.get("messages") and r["visit"] > 0 and out[r["visit"] - 1]["layer"] != r["layer"] - 1]  # fmt: skip
    return dict(numbering="zero-based", visits=out, restarts=restarts, final=dict(trace["final"]))


def overview(trace, layers_of):
    """Visit summary for repeated layers, from the trace."""
    by = {}
    for r in trace["visits"]:
        by.setdefault(r["layer"], []).append(r["visit"])
    repeated = sorted(j for j, v in by.items() if len(v) > 1)
    if not repeated:
        return None
    passes = max(len(v) for v in by.values())
    return (f"Layers {ranges(repeated)} run {passes} times with shared weights; "
            f"{len(trace['visits'])} visits in total from {len(by)} physical layers.")  # fmt: skip


def root_parts(tracer, segs, vocab, rows_out=()):
    """Root nodes before the first decoder slice (inputs and vision), between slices (cross-pass work) and after
    the last slice (output), dropping the vocabulary lookup and projection the Reader draws as endpoints."""
    seg_ids = {st.id for st in segs}
    nodes = [n for n in tracer.nodes]
    pos = [i for i, n in enumerate(nodes) if n.attrs.get("stack") in seg_ids]
    if not pos:
        raise ValueError("decoder slices not found in the root trace")
    first, last = pos[0], pos[-1]
    sizes = {vocab, *rows_out}  # stored and unpadded vocabulary rows
    endpoint = lambda n: n.op in ("lookup", "projection") and (n.attrs.get("shape") or [None])[0] in sizes  # noqa: E731
    pre = list(nodes[:first])  # the vocabulary lookup is drawn in the section too, not only as the endpoint
    between = [n for n in nodes[first:last] if n.attrs.get("stack") not in seg_ids and n.op != "layers"]
    head = next((n for n in nodes[last:] if endpoint(n) and n.op == "projection"), None)
    post = []
    if head is not None:
        by = {n.id: n for n in nodes}
        anc = ancestors(head.id, by)
        post = [n for n in nodes[last + 1 :] if n.id in anc and not endpoint(n)] + [head]
        record = {n.id: n for n in post if n.op == "call" and re.search(r"^[A-Z]|\.get$", str(n.attrs.get("fn") or ""))}
        for n in post:  # output records and dictionary lookups pass their tensor through
            n.inputs = [r2 for r in n.inputs for r2 in (record[r.node].inputs[:1] if r.node in record else [r])]
        post = [n for n in post if n.id not in record]
        after = nodes[nodes.index(head) + 1 :]
        reach = {head.id}
        for n in after:  # operations applied to the logits (softcap); records and the loss are not architecture
            if any(r.node in reach for r in n.inputs) and not re.search(r"loss|Output|^[A-Z]", n.label):
                reach.add(n.id)
                post.append(n)
    return pre, between, post, head


def vision_section(tracer, others, lib, claims, cite, prefix):
    """The repeated encoder layer of a non-decoder stack (for example a vision tower) as its own section."""
    out = {}
    for st in others:
        (key,) = list(st.templates)[:1] or [None]
        if key is None or len(st.templates) != 1:
            continue
        rep = st.instances[key]
        nodes, _ = lo.simplify(st.templates[key]["nodes"])
        title = human_title(rep.cls, prefix)
        skey = lo.slug(title)
        side = {n.id: n.label for n in tracer.nodes}
        sec = lo.section(lib, skey, title, "attention", nodes, None, claims, cite, set(st.streams[:1]), side,
                         residual=set(), outputs={nodes[-1].id} if nodes else None)  # fmt: skip
        sec["overview"] = f"Runs {len(st.variants)} times; one copy of the layer is drawn."
        out[st.id] = (skey, sec)
    return out


def layer_modules(inst, layers):
    return [m for m in modules(inst) if any(m is x for x in layers)]


def segment_visits(segs, layers, rows):
    """Visits executed by each slice loop, matched in execution order by member layers and message presence."""
    index = {x.path: j for j, x in enumerate(layers)}
    out, pos = {}, 0
    for st in segs:
        members = {index[m.path] for m in st.members}
        takes = "messages" in getattr(st, "streams", [])
        mine = []
        while pos < len(rows) and rows[pos]["layer"] in members and ("message" in rows[pos]) == takes:
            mine.append(rows[pos]["visit"])
            pos += 1
        out[st.id] = mine
    return out


def loop_state_section(tracer, segs, layers, lib, claims, cite, rows=(), owner=None):
    """Work the stack loops do around the layer calls: block-history appends, saved restart states and the
    previous-pass message attention. Taken from each slice's loop body; layer internals are excluded."""
    paths = {x.path for x in layers}
    nodes, seen = [], set()
    spans = segment_visits(segs, layers, rows) if rows else {}
    names = {}
    for st in segs:
        stack_node = next((n for n in tracer.nodes if n.attrs.get("stack") == st.id), None)
        if stack_node is not None:
            names[stack_node.id] = "Previous pass output"
        for tpl in st.templates.values():
            for n in tpl["nodes"]:
                inside = any(p and (s == p or s.startswith(p + ".")) for s in n.scope for p in paths)
                key = (n.op, n.label, tuple(n.lines))
                if inside or key in seen:
                    continue
                seen.add(key)
                n.guards = [g for g in n.guards if not g.startswith("for ")]
                if spans.get(st.id):
                    n.guards.append(f"the visit is {ranges(spans[st.id])}")
                nodes.append(n)
    if not nodes:
        return None
    kept, _ = lo.simplify(nodes)
    side = {n.id: n.label for n in tracer.nodes} | names
    kept = kept + loop_control(tracer.b.src, owner, rows) if owner is not None else kept
    return lo.section(lib, "loop_state", "Block history and cross-pass messages", "attention", kept, None, claims,
                      cite, {"hidden_states"}, side, residual=set(), outputs={n.id for n in kept})  # fmt: skip


def loop_control(src, owner, rows):
    """The statements that make the loop restart: saving the stream before the repeated slice, restoring it at
    the start of each later pass, and the per-pass cache offset. Found in the stack owner's forward: the saved
    names are exactly what a later in-loop assignment copies back into the layer input variable."""
    fn, _ = src.method(owner.cls, "forward")
    file = src.where[owner.cls] if owner.cls in src.where else src.where.get(_ or "", "")
    if fn is None:
        return []

    def target_names(f):
        return {x.id for x in ast.walk(f.target) if isinstance(x, ast.Name)}

    layer_loops = [f for f in ast.walk(fn) if isinstance(f, ast.For) and "self." in ast.unparse(f.iter)
                   and any(isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id in target_names(f)
                           for c in ast.walk(f))]  # loops that call their own loop variable: the layer loops  # fmt: skip
    calls = [c for f in layer_loops for c in ast.walk(f) if isinstance(c, ast.Call) and c.args
             and isinstance(c.func, ast.Name) and isinstance(c.args[0], ast.Name)]  # fmt: skip
    hidden = calls[0].args[0].id if calls else None
    offsets = {
        k.value.id for c in calls for k in c.keywords if isinstance(k.value, ast.Name) and "offset" in (k.arg or "")
    }
    names = lambda e: [x.id for x in (e.elts if isinstance(e, ast.Tuple) else [e]) if isinstance(x, ast.Name)]  # noqa: E731
    assigns = [a for a in ast.walk(fn) if isinstance(a, ast.Assign) and len(a.targets) == 1]
    restart = next((a for a in assigns if hidden in names(a.targets[0]) and names(a.value)
                    and len(names(a.value)) == len(getattr(a.value, "elts", [a.value]))
                    and any(a.lineno > f.lineno and a.end_lineno <= f.end_lineno for f in ast.walk(fn)
                            if isinstance(f, ast.For) and f not in layer_loops)), None)  # fmt: skip
    if restart is None:
        return []
    saved = set(names(restart.value))
    save = next((a for a in assigns if set(names(a.targets[0])) == saved and a.lineno < restart.lineno), None)
    later = sorted(r["visit"] for r in rows if r.get("message", {}).get("index") == 0)
    out = []
    if save is not None:
        out.append(tr.Node("loop_save", "loop_control", "save", file, [save.lineno, save.end_lineno],
                           [Ref(None, name=hidden)], [""], [], dict(saves=sorted(saved))))  # fmt: skip
    out.append(tr.Node("loop_restart", "loop_control", "restart", file, [restart.lineno, restart.end_lineno],
                       [Ref("loop_save")] if save is not None else [], [""], [f"the visit is {ranges(later)}"],
                       dict(restores=sorted(saved))))  # fmt: skip
    for a in assigns:
        if set(names(a.targets[0])) & offsets:
            out.append(tr.Node("loop_cache", "loop_control", "cache_offset", file, [a.lineno, a.end_lineno],
                               [Ref("loop_restart")], [""], [f"the visit is {ranges(later)}"], dict(per_pass=True)))  # fmt: skip
            break
    return out


def short_kind(title, key, known):
    """A layer-kind label short enough for stack captions: the approved label's first word for the base kind (or
    the title's), then one word per qualifier. The section keeps the full title."""
    base, *quals = title.split(" · ")
    root = next((k for k in sorted(known, key=len, reverse=True) if key == k or key.startswith(k + "__")), None)
    head = (known[root] if root else base).split()[0]
    words = []
    for q in quals:
        parts = q.replace("+ ", "").split()
        word = ("no " + parts[-1]) if parts[0] == "no" else ("after " + parts[1]) if parts[0] == "after" else (
            parts[0] if q.endswith("on later passes") else parts[-1])  # fmt: skip
        words.append(word)
    return " · ".join([head, *words])


def draft_text(d):
    """The drafter in one paragraph, from the evaluated drafter configuration and its parameter reconciliation."""
    parts = [f"Optional {d['layers']}-layer drafter for speculative decoding."]
    if d.get("block_size"):
        parts.append(
            f"It fills blocks of {d['block_size']} positions and drafts {d['drafted_per_block']} tokens per block."
        )
    if d.get("causal") is False and d.get("explicit_causality"):
        parts.append("Its attention is not causal within a block "
                     f"({d['causal_source']['file']} lines {d['causal_source']['lines'][0]}–{d['causal_source']['lines'][1]}).")  # fmt: skip
    if d.get("sliding_layers"):
        parts.append(
            f"Draft layers {', '.join(str(i + 1) for i in d['sliding_layers'])} use a {d['sliding_window']}-token window."
        )
    if d.get("target_taps"):
        parts.append(f"It reads target states at visits {', '.join(str(v + 1) for v in d['target_taps'])} and the final "
                     "normalized state.")  # fmt: skip
    p = d.get("parameters") or {}
    if p.get("match"):
        parts.append(f"{p['header']:,} parameters, equal to the drafter tensor header.")
    return " ".join(parts + [f"Uncertain: {u}" for u in d.get("uncertain", [])[:1]])


def use_hint(trace, full):
    """Where to look first, from the visit trace (cache sizes are on the Memory tab)."""
    repeated = sorted({r["layer"] for r in trace["visits"] if r["ordinal"] > 1})
    restart = next((r for r in trace["visits"] if r.get("message") and r["message"]["index"] == 0), None)
    if not repeated or restart is None:
        return f"Open a layer to see its operations. The Memory tab counts cache for all {len(trace['visits'])} visits."
    return (
        f"Open layer {repeated[0] + 1}: on later passes it restarts from the output of visit {restart['hidden'] + 1} and reads "
        f"messages from the previous pass. The Memory tab counts the cache of every visit, including "
        f"{full} full-attention layers."
    )


def camel_prefix(names):
    """The longest shared run of whole CamelCase words (the family prefix of the layer classes)."""
    words = [re.findall(r"[A-Z][a-z0-9]*|[0-9]+", n) for n in names]
    out = []
    for group in zip(*words):
        if len(set(group)) != 1:
            break
        out.append(group[0])
    return "".join(out[:-1] if len(out) == min(map(len, words)) else out)


def attention_name(facts, rows, sections):
    """The head-sharing scheme (as the catalog names it); the window schedule is carried by the layer kinds."""
    return facts.get("attention_type") or "attention"


def profile(trace, rows, sections, facts, acct, window, mtp_layers, vision):
    by = {}
    for r in trace["visits"]:
        by.setdefault(r["layer"], []).append(r)
    repeated = sorted(j for j, v in by.items() if len(v) > 1)
    passes = max(len(v) for v in by.values())
    restart = next((r for r in trace["visits"] if r.get("message") and r["message"]["index"] == 0), None)
    kinds = Counter(sections[r[0]]["title"].split(" · ")[0] for r in rows)
    parts = [f"{len(rows)} decoder layers run as {len(trace['visits'])} visits."]
    if repeated:
        parts.append(f"Layers {ranges(repeated)} run {passes} times with shared weights.")
    if restart is not None:
        parts.append(f"Each later pass restarts from the output of visit {restart['hidden'] + 1} and reads messages "
                     "attended from the previous pass.")  # fmt: skip
    parts.append(
        ", ".join(f"{n} {k}" for k, n in kinds.most_common()) + f" layers; the sliding window keeps {window:,} tokens."
    )
    if facts.get("moe_num_experts"):
        parts.append(
            f"Each layer routes a token to {facts['moe_active_experts']} of {facts['moe_num_experts']} experts."
        )
    if vision:
        parts.append("A vision encoder places image features into the decoder input.")
    if mtp_layers:
        parts.append(f"An optional {mtp_layers}-layer draft model ({acct['mtp']:,} parameters) is stored separately.")
    return " ".join(parts)


def build(packet, src, b, inst, stack, trace, acct, raw, model_config, urls, titles, draft, drafter=None):
    """The Reader entry for a sliced, repeated decoder stack."""
    import arch_generate as gen

    import graph

    facts = gen.facts_of(model_config)
    lo.FACTS.clear()
    lo.FACTS.update(facts)
    prefix = gen.common_prefix([inst.cls])
    owner_, layers_, _ = stack
    lo.CLASS_PREFIX = camel_prefix([x.cls for x in layers_])
    claims = lo.Claims(draft, packet.get("draft_source", packet["sources"][0]["path"]))

    if drafter:  # drafter sources cite like the model's own pinned files
        urls = {**urls, **{f: u for f, u in drafter["urls"].items() if u}}
        titles = {**titles, **{f: Path(u).name for f, u in drafter["urls"].items() if u}}

    def cite(file, title=False):
        return titles.get(file, file) if title else urls.get(file, "")

    lib = graph.load_library()
    owner, layers, _ = stack
    cfg = owner.attrs["config"]
    sections, rows, labels, info = stack_sections(b, src, layers, trace["visits"], lib, claims, cite, prefix)
    tracer = tr.Tracer(b)
    tracer.root(inst)
    ids = {x.path for x in layers}
    segs = [st for st in tracer.stacks if getattr(st, "members", None) and all(m.path in ids for m in st.members)]
    others = [st for st in tracer.stacks if st not in segs]
    vocab, hidden = cfg.get("vocab_size"), cfg.get("hidden_size")
    pre, between, post, head = root_parts(tracer, segs, vocab, (vocab - acct["parameters"]["padding_rows"],))
    vision = vision_section(tracer, others, lib, claims, cite, prefix)
    note = overview(trace, rows)
    repeated = {r["layer"] for r in trace["visits"] if r["ordinal"] > 1}
    for j in sorted(repeated):
        for key in rows[j]:
            sections[key]["overview"] = note
    g = dict(layers=rows, sections=sections, branches=[dict(residual="explicit") for _ in rows[0]])
    first = next(n for n in tracer.nodes if n.attrs.get("stack") in {st.id for st in segs})
    if pre and packet.get("image_processor"):
        import arch_image

        entry = packet["image_processor"]
        urls = {**urls, entry["path"]: entry["url"]}
        titles = {**titles, entry["path"]: entry["title"]}
        arch_image.connect(pre, entry, gen.read, b.config.get("vision_config"))
        arch_image.classify_insertions(pre, {e["path"]: gen.read(e) for e in packet["sources"]})
    if pre:
        feeds = {r.node for r in first.inputs}
        sec = lo.section(lib, "input", "Input", "input" if "input" in graph.KINDS else "embedding", pre, None, claims,
                         cite, set(), {}, outputs={n.id for n in pre if n.id in feeds})  # fmt: skip
        for node in sec["nodes"]:
            stack_id = node["source"]["attrs"].get("stack")
            if stack_id in vision:
                node["expand"] = vision[stack_id][0]
        g["sections"]["input"] = sec
        g["input"] = "input"
        for key, s in vision.values():
            g["sections"][key] = s
    state = loop_state_section(tracer, segs, layers, lib, claims, cite, trace["visits"], owner)
    if state:
        g["sections"]["loop_state"] = state
    entry = None
    if drafter and post:  # the optional drafter reads target hidden states and shares the head: open it from here
        fn, owner_cls = drafter["source"].method(drafter["cls"], "forward")
        if fn is not None:
            entry = tr.Node("drafter_entry", "layers", "draft_model", drafter["source"].where[owner_cls],
                            [fn.lineno, fn.end_lineno], [Ref(r.node) for r in head.inputs[:1]], [""],
                            ["a draft model is loaded for speculative decoding"], dict(optional=True))  # fmt: skip
            logits = post[-1]  # the last operation on the logits stays an output once the entry follows it
            post = post + [entry]
    if post:
        last = next(n for n in reversed(tracer.nodes) if n.attrs.get("stack") in {st.id for st in segs})
        g["sections"]["output"] = lo.section(lib, "output", "Output", "output", post, None, claims, cite,
                                             {"hidden_states"}, {last.id: "Layers"},
                                             residual=set(),
                                             outputs={post[-1].id, head.id} | ({entry.id, logits.id} if entry else set()))  # fmt: skip
        g["output"] = "output"
    if drafter:
        import arch_draft

        def draft_cite(file, title=False):
            return Path(file).name if title else drafter["urls"].get(file) or ""

        draft_sections, _ = arch_draft.sections(drafter, lib, draft_cite)
        g["sections"].update(draft_sections)
        g["drafter"] = arch_draft.summary(drafter, len(trace["visits"]))
        for node in g["sections"].get("output", {}).get("nodes", []):
            if node["source"]["name"] == "draft_model" and "draft_model" in draft_sections:
                node["expand"] = "draft_model"
                node["n"] = "Draft model"  # the last part of the section: no edge refers to its label
                node["d"] = draft_text(g["drafter"])
                node["s"] = f"{len(drafter['masking']['layer_types'])} layers · optional"
    import arch_semantics

    arch_semantics.kinds(g["sections"], {**src.files, **(drafter["files"] if drafter else {})})
    g["execution"] = execution(trace)
    g["execution"]["cache_states"] = cache_states(acct, trace, [x.path for x in layers])
    p, c = acct["parameters"], acct["cache"]
    limits = {layer["kv"]["limit"] for layer in c["layers"]} - {None}
    window = max(limits) if limits else 0
    kinds = [r[0] for r in rows]
    full = [j for j, layer in enumerate(c["layers"]) if layer["kv"]["limit"] is None]
    arch = dict(
        model_type=facts.get("model_type", raw.get("model_type")),
        num_layers=len(rows),
        schedule=[dict(pattern=kinds, repeat=1)],
        layer_type_counts=dict(Counter(kinds)),
        context_length=cfg.get("max_position_embeddings"),
        hidden_size=hidden,
        vocab_size=vocab,
        unpadded_vocab_size=vocab - p["padding_rows"],
        params_total=p["main"],
        params_stored=p["stored"],
        params_active=p["unique"],
        params_mtp=p["mtp"] or None,
        params_vision=p["vision"],
        num_attention_heads=facts.get("num_attention_heads"),
        num_kv_heads=facts.get("num_kv_heads"),
        head_dim=facts.get("head_dim"),
        attention_type=attention_name(facts, rows, sections),
        tied_embeddings=bool(facts.get("tied_embeddings")),
        moe_num_experts=facts.get("moe_num_experts"),
        moe_active_experts=facts.get("moe_active_experts"),
        moe_expert_intermediate=facts.get("moe_expert_intermediate"),
        sliding_window=cfg.get("sliding_window") if window else None,
        full_attention_layers=full,
        execution_visits=len(trace["visits"]),
        repeated_layers=sorted({r["layer"] for r in trace["visits"] if r["ordinal"] > 1}),
        passes=max(r["ordinal"] for r in trace["visits"]),
        weight_applications_per_token=p["effective"],
    )
    arch = {k: v for k, v in arch.items() if v is not None}
    mid, rev = packet["checkpoint"].split("@")
    url = f"https://huggingface.co/{mid}"
    params = dict(total=p["main"], active=p["unique"])
    spec = ["vocabulary", "embedding"]
    if p["mtp"]:
        params["mtp"] = p["mtp"]
        spec += ["mtp-params", "stored-params"]
    cache = dict(grow=c["after"], fixed=c["conv_fixed"], window=window, window_full=c["window_fixed"])
    mtp_layers = (raw.get("mtp_config") or {}).get("num_hidden_layers")
    reader = dict(
        title=mid.split("/")[1],
        publisher=packet.get("publisher", mid.split("/")[0]),
        profile=dict(
            intro=profile(trace, rows, sections, facts, p, window, mtp_layers, bool(vision)),
            use=use_hint(trace, len(full)),
            risk="Generated research preview from pinned code, configuration and tensor headers. Descriptions come "
            "from an unreviewed research draft. Capabilities and evaluation results have not been reviewed.",
            input="Text and images" if vision else "Text",
            reason="",
            tools="",
        ),
        context=arch.get("context_length"),
        context_detail=dict(configured=arch.get("context_length")),
        params=params,
        cache=cache,
        source_commit=rev,
        source_url=f"{url}/tree/{rev}",
        card=f"{url}/blob/{rev}/README.md",
        config=f"{url}/blob/{rev}/config.json",
        bench=[],
        spec=spec,
        spec_note="Generated from pinned code, configuration and tensor headers. Active counts every weight a token "
        "touches once (including embeddings, the padded head and vision); repeated passes are counted separately.",
    )
    inputs = {e["path"]: e["sha256"] for e in packet["sources"]}
    if processor := packet.get("image_processor"):
        inputs[processor["path"]] = processor["sha256"]
    entry = dict(id=mid, revision=rev, reader=reader, diagram=dict(extra=True, dense=0, tags={}), architecture=arch,
                 qualification=True, graph=dict(hybrid=g, inputs=inputs))  # fmt: skip
    return entry, labels
