"""Lower supported single-draft-layer implementations from pinned Python and stored tensors."""

import ast
import re


def require(ok, msg):
    if not ok:
        raise ValueError("MTP: " + msg)


def build(packet, read, config, tensors, graph, unbuilt, count):
    sources = packet["mtp_sources"]
    texts = [read(e).decode() for e in sources]
    tree = ast.parse(texts[0])
    cfg = config.get("text_config", config)
    h, v = cfg["hidden_size"], cfg["vocab_size"]
    streams = cfg.get("hc_count", 1)
    split = streams > 1
    n = cfg["num_hidden_layers"]
    prefix = "mtp." if split else f"model.layers.{n}."

    def group(p):
        return {
            k[len(p) :]: (r[1] if isinstance(r, list) else r["shape"]) for k, r in tensors.items() if k.startswith(p)
        }

    weights = group(prefix)
    require(
        weights and count({k: r for k, r in tensors.items() if k.startswith(prefix)}) == unbuilt, "unaccounted tensors"
    )
    if split:
        require(
            cfg["mtp"]["layer_types"] == ["full_attention"] and not cfg["mtp_use_dedicated_embeddings"],
            "unsupported draft configuration",
        )
        layer = cfg["layer_types"].index("full_attention")
        base = group(f"model.language_model.layers.{layer}.")
        require(base and group(prefix + "layers.0.") == base, "draft block")
        require("MtpLayerHC" in texts[1] and '["tie_last_hidden_states"] = False' in texts[1], "draft input")
        patterns = []
        for call in ast.walk(ast.parse(texts[2])):
            if isinstance(call, ast.Call) and ast.unparse(call.func) == "WeightRenaming":
                args = {a.arg: a.value.value for a in call.keywords if isinstance(a.value, ast.Constant)}
                target = args.get("target_patterns", "")
                if target in {
                    "layers.0." + key + "." for key in ("e_proj", "h_proj", "enorm", "hnorm", "hyper_connection_mixer")
                }:
                    patterns.append((args["source_patterns"], target))
        mapping = {}
        for k in weights:
            if k.startswith("layers.0."):
                continue
            matches = {re.sub(a, b, k) for a, b in patterns if re.match(a, k)}
            require(len(matches) == 1, "missing rename " + k)
            mapping[matches.pop()] = weights[k]
        r = cfg["hc_lowrank"]
        require(
            mapping
            == {
                "layers.0." + k + ".weight": s
                for k, s in {
                    "e_proj": [h, h],
                    "h_proj": [h, h],
                    "enorm": [h],
                    "hnorm": [streams * h],
                    "hyper_connection_mixer.hc_norm": [streams * h],
                    "hyper_connection_mixer.input_mix_weight_down": [r, streams * h],
                    "hyper_connection_mixer.input_mix_weight_up": [streams * h, r],
                }.items()
            },
            "projection contract",
        )
    else:
        base = group(f"model.layers.{n - 1}.")
        require(base and all(weights.get(k) == s for k, s in base.items()), "draft block")
        require(
            {k: s for k, s in weights.items() if k not in base}
            == {
                "enorm.weight": [h],
                "hnorm.weight": [h],
                "eh_proj.weight": [h, 2 * h],
                "embed_tokens.weight": [v, h],
                "shared_head.head.weight": [v, h],
                "shared_head.norm.weight": [h],
            },
            "joined projection contract",
        )
    matches = [
        fn
        for cls in tree.body
        if isinstance(cls, ast.ClassDef)
        for fn in cls.body
        if isinstance(fn, ast.FunctionDef)
        and fn.name == "forward"
        and "self.mtp_block(" in ast.unparse(fn)
        and "self.enorm(" in ast.unparse(fn)
        and ("self.hyper_connection_mixer(" in ast.unparse(fn)) == split
    ]
    require(len(matches) == 1, "ambiguous draft forward")
    fn = matches[0]
    calls = {ast.unparse(x.func): x for x in ast.walk(fn) if isinstance(x, ast.Call)}

    def call(name):
        require(name in calls, name)
        return calls[name]

    def site(expr):
        candidates = [
            x
            for method in ast.walk(tree)
            if isinstance(method, ast.FunctionDef) and method.name in ("forward_layer", "_project_to_logits", "forward")
            for x in ast.walk(method)
            if isinstance(x, ast.Call) and ast.unparse(x) == expr
        ]
        require(len(candidates) == 1, expr)
        return candidates[0]

    sec = graph["sections"]["output"]
    sec["label"] = "Output + MTP"
    sec["inputs"]["token"] = dict(label="Next token", lane=2)
    sec["inputs"]["layers"]["label"] = "Raw streams" if split else "Layers"
    names = {"token": "in:token", "hidden": "in:layers"}

    def emit(key, expr, title, op, inputs, lane, col, width, desc):
        a, b = expr.lineno, expr.end_lineno
        cite = dict(url=sources[0]["url"] + f"#L{a}-L{b}", lines=f"{a}-{b}", title="Draft implementation")
        source = dict(file=sources[0]["path"], lines=[a, b], name=key, attrs={}, op=op, scope="mtp")
        edges = [dict(n=names[k]) for k in inputs.split()]
        names[key] = title
        sec["nodes"].append(
            dict(
                id="mtp_" + key,
                op=op,
                n=title,
                s=width,
                d=desc,
                optional=True,
                ic="norm" if op == "rmsnorm" else "ff",
                tags=[],
                col=col,
                lane=lane,
                cite=cite,
                source=source,
                example=dict(id="op_step", args=dict(op=op)),
                **{"from": edges},
            )
        )

    width = f"{h:,}"
    emit(
        "embed",
        site("self.embed_tokens(input_ids)"),
        "Draft token",
        "lookup",
        "token",
        2,
        0,
        width,
        "Look up the next token using " + ("the main embedding." if split else "the draft embedding."),
    )
    emit(
        "en",
        call("self.enorm"),
        "Token RMS",
        "rmsnorm",
        "embed",
        2,
        1,
        width,
        "Normalize the token embedding." if split else "Zero the embedding at position zero, then normalize.",
    )
    emit(
        "hn",
        call("self.hnorm"),
        "Hidden RMS",
        "rmsnorm",
        "hidden",
        3,
        1,
        f"{streams} × {width}",
        "Normalize each stream before the final mix." if split else "Normalize the previous hidden state.",
    )
    if split:
        require(
            "self.e_proj(self.enorm(inputs_embeds))" in ast.unparse(fn)
            and "self.h_proj(hidden_states) + inputs_embeds.unsqueeze(-2)" in ast.unparse(fn)
            and "self.shared_head = main_model.lm_head" in texts[0]
            and "self.embed_tokens = main_model.get_input_embeddings()" in texts[0],
            "shared head or fusion",
        )
        for key, slot, lane, title in [("ep", "e_proj", 2, "Token map"), ("hp", "h_proj", 3, "Stream map")]:
            emit(
                key,
                call("self." + slot),
                title,
                "projection",
                "en" if lane == 2 else "hn",
                lane,
                2,
                width + " → " + width,
                "Project the token once." if lane == 2 else "Apply the same matrix to each stream.",
            )
        join = next(x for x in ast.walk(fn) if isinstance(x, ast.BinOp) and isinstance(x.op, ast.Add))
        emit(
            "join",
            join,
            "Broadcast add",
            "add",
            "hp ep",
            3,
            3,
            f"{streams} × {width}",
            "Add the projected token to every projected stream.",
        )
    else:
        require(
            "torch.cat([inputs_embeds, previous_hidden_states], dim=-1)" in ast.unparse(call("self.eh_proj")),
            "fusion order",
        )
        emit(
            "concat",
            call("torch.cat"),
            "Token then hidden",
            "concat",
            "en hn",
            3,
            2,
            f"{2 * h:,}",
            "Concatenate the two normalized vectors in this order.",
        )
        emit(
            "join",
            call("self.eh_proj"),
            "Joint map",
            "projection",
            "concat",
            3,
            3,
            f"{2 * h:,} → {width}",
            "Return to the decoder width.",
        )
    emit(
        "block",
        call("self.mtp_block"),
        "Draft block",
        "draft",
        "join",
        3,
        4,
        "1 layer",
        "Apply the extra sparse decoder layer with its own cache and routed experts.",
    )
    emit(
        "finish",
        call("self.hyper_connection_mixer" if split else "self.shared_head"),
        "Draft mix" if split else "Final RMS",
        "mean" if split else "rmsnorm",
        "block",
        3,
        5,
        width,
        "Average gated streams." if split else "Normalize the residual sum once before computing logits.",
    )
    head = (
        site("self.shared_head(hidden_states)")
        if split
        else next(
            x for x in ast.walk(tree) if isinstance(x, ast.Call) and "mtp_layer.shared_head.head," in ast.unparse(x)
        )
    )
    emit(
        "head",
        head,
        "Draft logits",
        "projection",
        "finish",
        3,
        6,
        f"{v:,}",
        "Score the proposed token using the main head."
        if split
        else "Score the proposed token with the stored draft head.",
    )
    return dict(tensors=len(weights), params=unbuilt, shared_head=split, streams=streams, source=prefix)
