"""Static, evidence-backed refinements for the preview graph."""

import ast


def refine(g, config, sources, defaults):
    c = config.get("text_config", config)
    if not c.get("hc_count"):
        return
    code = next(iter(sources.values()))
    defs = {n.name: n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)}
    for branch in g["branches"]:
        branch["gated_residual"] = True
    for sec in g["sections"].values():
        for node in sec["nodes"]:
            src = node["source"]
            if src["scope"] == "mtp":
                continue
            name, op = src["name"], src["op"]
            meta = {}
            if name == "select_compression_indices":
                fn = ast.unparse(defs[name])
                required = [
                    "complete_groups = query_counts // group_size",
                    "group_budget = budget // group_size",
                    "select_topk_indices(scores, group_budget)",
                    "if include_tail:",
                    "tail = complete_groups * group_size",
                    "tail >= query_counts",
                    "include_tail: bool=True",
                ]
                if not all(x in fn for x in required):
                    raise ValueError("unsupported selection semantics")
                size = c["indexer_compress_ratio"]
                budget = c["indexer_budget"] // size
                meta = dict(complete_only=True, groups=budget, group_size=size, tail_outside_budget=True)
                node["d"] = (
                    f"Select up to {budget} complete groups of {size} by score. Append the unfinished tail of 0–{size - 1} tokens outside the budget. A group that just closed must win selection to include its last token."
                )
                node["s"] = f"{budget} groups + tail"
                node["example"] = dict(id="op_step", args=dict(op="groups", size=size, budget=budget))
            elif name == "scores" and op == "sum":
                if "scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)" not in code:
                    raise ValueError("score reduction")
                meta = dict(heads=c["indexer_n_heads"], scale_dim=c["indexer_head_dim"], weighted=False)
                node["d"] = (
                    f"Sum the positive dot products over {meta['heads']} heads without learned head weights, then divide by √{meta['scale_dim']}."
                )
            elif name == "apply_rotary_pos_emb":
                width = int(c["head_dim"] * c["partial_rotary_factor"])
                meta = dict(width=width, interleaved=c["rope_parameters"]["mrope_interleaved"])
                node["s"] = f"First {width} channels"
                node["d"] = (
                    "Rotate the first channels using interleaved multimodal positions. Pooled keys use the first position in their group."
                )
            elif op in ("rmsnorm", "gated_rmsnorm"):
                meta = dict(weight="plain" if op == "gated_rmsnorm" else "one_plus_w")
                node["d"] = (
                    "Apply RMS normalization with the learned weight, then the sigmoid output gate."
                    if op == "gated_rmsnorm"
                    else "Apply RMS normalization with scale 1 + w."
                )
                if name == "hc_norm":
                    node["d"] += " Normalize each stream separately and keep the raw streams for the residual."
            elif name == "mixed_input" and op == "mean":
                node["d"] = "Average the normalized streams after weighting each channel by its sigmoid gate."
            elif name == "injection_weights":
                node["d"] = (
                    f"Project normalized streams, divide by {c['hc_count']} and apply twice the sigmoid. Each stream gets its own write weight."
                )
            elif name == "injection":
                node["d"] = "Scale the block output by each stream’s write weight before adding it to the raw stream."
            elif name == "router_top_value" and op == "divide":
                flag = c.get("norm_topk_prob", True if "norm_topk_prob: bool = True" in defaults else None)
                meta = dict(flag="norm_topk_prob", enabled=flag)
                node["d"] = (
                    f"Divide selected probabilities by their sum when norm_topk_prob is enabled. Configured or default value: {flag}."
                )
            elif "gated_delta_rule" in name:
                meta = dict(stage="chunk" if "chunk" in name else "recurrent", state="recurrent")
                node["d"] = (
                    "Normalize Q and K and scale Q by the inverse square root of its width. Decay the state, write the key times the gated prediction error, then read with Q. Chunked prefill and recurrent decoding share the state."
                )
                node["example"] = dict(id="op_step", args=dict(op="delta"))
            if meta:
                src["contract"] = meta
