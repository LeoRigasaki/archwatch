"""Independent offline checks on serialized preview records. No generator imports."""

import ast
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "qwen4-35b-a3b": "c7b1b9879a97e492379fbee55c1098ea318dae62ae0ba022ba984eb4ff125a5a",
    "deepseek-v3.2": "3b24e56d70c5a61ad92bf83193085d88509aaaab9f3da31e8671d21f5b5068fa",
}


def check(doc, model, g, qwen):
    key = "qwen4-35b-a3b" if qwen else "deepseek-v3.2"
    raw = (ROOT / f"build/6d6/packets/{key}.yaml").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINS[key]:
        raise ValueError("unreviewed input packet")
    packet = yaml.safe_load(raw)
    problems = set()

    def need(condition, code):
        if not condition:
            problems.add(code)

    need(
        model["id"] + "@" + model["revision"] == packet["checkpoint"] and model.get("qualification") is True,
        "checkpoint",
    )
    files = packet["sources"] + packet["mtp_sources"]
    need(model["graph"]["inputs"] == {e["path"]: e["sha256"] for e in files}, "sources")
    refs = {}
    expressions = set()
    for e in files + [packet["draft"], packet["config"], packet["tensors"]]:
        data = (ROOT / e["path"]).read_bytes()
        need(hashlib.sha256(data).hexdigest() == e["sha256"], "source digest")
        if "url" in e:
            if e in packet["sources"]:
                expressions.update(
                    (e["path"], x.lineno, x.end_lineno, ast.unparse(x))
                    for x in ast.walk(ast.parse(data))
                    if isinstance(x, (ast.expr, ast.AugAssign))
                )
            refs[e["path"]] = (e["url"], len(data.splitlines()))
    prov = doc["generated"]
    a = model["architecture"]
    params = model["reader"]["params"]
    need(
        a["params_total"] == params["total"]
        and a["params_mtp"] == params["mtp"]
        and a["params_active"] == params["active"]
        and a["params_stored"] == params["total"] + params["mtp"] == prov["params_from_headers"],
        "parameter agreement",
    )
    need(a["num_layers"] == len(g["layers"]) and a["num_mtp_layers"] == 1, "layers")
    need(
        prov["params_from_constructors"] == params["total"]
        and a["params_active_non_embedding"] == params["active_non_embedding"],
        "constructor counts",
    )
    need(prov["cache"]["reader"] == model["reader"]["cache"], "cache agreement")
    for sec in g["sections"].values():
        seen = {"in"} | {"in:" + x for x in sec.get("inputs", {})}
        for n in sec["nodes"]:
            s = n["source"]
            lo, hi = s["lines"]
            url, length = refs.get(s["file"], ("", 0))
            need(
                1 <= lo <= hi <= length
                and n["cite"]["url"] == url + f"#L{lo}-L{hi}"
                and n["cite"]["lines"] == f"{lo}-{hi}",
                "citation",
            )
            need(n["op"] == s["op"] and n["n"] not in seen and all(e["n"] in seen for e in n["from"]), "dataflow")
            post = s["attrs"].get("post", [])
            ranges = s["attrs"].get("post_lines", [])
            need(
                len(post) == len(ranges)
                and all(
                    (s["file"], a, b, expr.removesuffix(" (self.route_scale = 2.5)")) in expressions
                    for expr, (a, b) in zip(post, ranges)
                ),
                "folded expression",
            )
            seen.add(n["n"])
    nodes = [n for n in g["sections"]["output"]["nodes"] if n["source"]["scope"] == "mtp"]
    edges = {
        "embed": ["in:token"],
        "en": ["embed"],
        "hn": ["in:layers"],
        "block": ["join"],
        "finish": ["block"],
        "head": ["finish"],
    }
    edges.update(
        {"ep": ["en"], "hp": ["hn"], "join": ["hp", "ep"]} if qwen else {"concat": ["en", "hn"], "join": ["concat"]}
    )
    names = {n["n"]: n["source"]["name"] for n in nodes}
    need(
        {n["source"]["name"]: [names.get(e["n"], e["n"]) for e in n["from"]] for n in nodes} == edges
        and len(nodes) == len(edges),
        "draft edges",
    )
    lines = dict(
        zip(
            (
                "embed en hn ep hp join block finish head" if qwen else "embed en hn concat join block finish head"
            ).split(),
            [665, 371, 372, 371, 374, 374, 376, 385, 519] if qwen else [211, 119, 120, 123, 122, 126, 139, 228],
            strict=True,
        )
    )
    need(
        all(
            n.get("optional")
            and n["source"]["file"] == packet["mtp_sources"][0]["path"]
            and n["source"]["lines"][0] == lines.get(n["source"]["name"])
            for n in nodes
        ),
        "draft evidence",
    )
    need(
        prov["mtp"]["params"] == params["mtp"]
        and prov["mtp"]["shared_head"] is qwen
        and prov["mtp"]["tensors"] == (31 if qwen else 1571),
        "draft weights",
    )
    if qwen:
        import qwen_state

        states = json.loads((ROOT / packet["draft"]["path"]).read_text())["state"]
        args = (
            states,
            (ROOT / packet["sources"][0]["path"]).read_text(),
            json.loads((ROOT / packet["config"]["path"]).read_text()),
        )
        need(not any(qwen_state.check(*args).values()) and not qwen_state.missing(*args), "state evidence")
        need(
            a["num_layers"] == 40
            and a["hidden_size"] == 2048
            and a["num_attention_heads"] == 16
            and a["num_kv_heads"] == 2
            and a["head_dim"] == 256
            and a["moe_active_experts"] == 8
            and a["moe_num_experts"] == 256,
            "architecture dimensions",
        )
        need(all(b.get("gated_residual") for b in g["branches"]) and len(g["branches"]) == 2, "gated frame")
    else:
        need(g["layers"] == [["indexed_mla", "dense"]] * 3 + [["indexed_mla", "experts"]] * 58, "schedule")
        need(
            sum(r["layers"] * r["per_token_bytes"] for r in prov["cache"]["rows"]) == model["reader"]["cache"]["grow"],
            "buffer growth",
        )
    return sorted(problems)


def invariants(inv, g, rows):
    def test(k, ok):
        inv[k] = "pass" if ok else "fail"

    def nodes(key):
        return g["sections"][key]["nodes"]

    def src(key):
        return [n["source"] for n in nodes(key)]

    att = src("full_attention")
    select = [n for n in nodes("full_attention") if n["source"]["name"] == "select_compression_indices"]
    valid = (
        len(select) == 1
        and select[0]["source"].get("contract")
        == dict(complete_only=True, groups=512, group_size=4, tail_outside_budget=True)
        and select[0]["d"]
        == "Select up to 512 complete groups of 4 by score. Append the unfinished tail of 0–3 tokens outside the budget. A group that just closed must win selection to include its last token."
    )
    for k in ("SPARSE-01", "SPARSE-03", "SPARSE-06"):
        test(k, valid)
    score = [s for s in att if s["name"] == "scores"]
    test(
        "SPARSE-04",
        [s["op"] for s in score] == ["matmul", "relu", "sum"]
        and score[-1].get("contract") == dict(heads=4, weighted=False, scale_dim=128)
        and "math.sqrt(self.index_head_dim)" in str(score[-1]["attrs"].get("post")),
    )
    rotations = [s for s in att if s["name"] == "apply_rotary_pos_emb"]
    test(
        "ROPE-02", len(rotations) == 3 and all(s.get("contract") == dict(width=64, interleaved=True) for s in rotations)
    )
    norms = [
        s for key in g["sections"] for s in src(key) if s["scope"] != "mtp" and s["op"] in ("rmsnorm", "gated_rmsnorm")
    ]
    test(
        "NORM-02",
        norms
        and all(
            s.get("contract", {}).get("weight") == ("plain" if s["op"] == "gated_rmsnorm" else "one_plus_w")
            for s in norms
        ),
    )
    test(
        "ROUTE-03",
        [s.get("contract") for s in src("experts") if s["op"] == "divide" and s["name"] == "router_top_value"]
        == [dict(flag="norm_topk_prob", enabled=True)],
    )
    test(
        "RES-04",
        all(
            any(
                s["name"] == "injection_weights"
                and "2 * torch.sigmoid" in str(s["attrs"].get("post"))
                and "self.hc_count" in str(s["attrs"].get("post"))
                for s in src(k)
            )
            and any(s["name"] == "mixed_input" and s["op"] == "mean" for s in src(k))
            for k in {i for pair in g["layers"] for i in pair}
        ),
    )

    def linked(k, chain):
        nodes_by_name = {n["n"]: n for n in nodes(k)}
        frontier = set()
        for i, (name, op) in enumerate(chain):
            frontier = {
                n["n"]
                for n in nodes_by_name.values()
                if n["source"]["name"] == name
                and n["op"] == op
                and (not i or any(e["n"] in frontier for e in n["from"]))
            }
        return bool(frontier)

    test(
        "SPARSE-04",
        inv["SPARSE-04"] == "pass"
        and linked(
            "full_attention",
            [("scores", "matmul"), ("scores", "relu"), ("scores", "sum"), ("select_compression_indices", "helper")],
        ),
    )
    test(
        "ROUTE-02",
        inv["ROUTE-02"] == "pass"
        and linked(
            "experts",
            [
                ("shared_expert_gate", "projection"),
                ("shared_expert_output", "sigmoid"),
                ("shared_expert_output", "multiply"),
                ("expert_output", "add"),
            ],
        ),
    )

    def signature(section, name):
        return next(s["attrs"] for s in src(section) if s["name"] == name)

    q = signature("full_attention", "q_proj")
    idx = signature("full_attention", "index_qk_proj")
    gate = signature("experts", "gate")
    test(
        "FUSED-01",
        inv["FUSED-01"] == "pass"
        and q["shape"] == [8192, 2048]
        and idx["shape"] == [640, 2048]
        and "self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim"
        in idx.get("split", "")
        and gate["shape"] == [1024, 2048]
        and "chunk(2, dim=-1)" in gate.get("split", ""),
    )
    rec = True
    stages = True
    for key in ("linear_attention", "linear_attention+ple"):
        seq = src(key)
        rules = [n for n in nodes(key) if "gated_delta_rule" in n["source"]["name"]]
        labels = {n["n"]: n["source"]["name"] for n in nodes(key)}
        rec &= (
            signature(key, "in_proj_qkv")["shape"] == [8192, 2048]
            and len(rules) == 3
            and all(
                [labels.get(e["n"]) for e in r["from"]][:5] == ["causal_conv1d_forward"] * 3 + ["g", "beta"]
                and r["source"]["attrs"].get("callee_span")
                == ([238, 376] if "chunk" in r["source"]["name"] else [380, 444])
                for r in rules
            )
        )
        stages &= any(
            n["source"]["op"] == "gated_rmsnorm"
            and [labels.get(e["n"]) for e in n["from"]]
            == ["torch_recurrent_gated_delta_rule", "core_attn_out", "in_proj_z"]
            for n in nodes(key)
        )
        rec &= any(s["name"] == "beta" and s["op"] == "sigmoid" for s in seq) and any(
            s["op"] == "softplus" and "-self.A_log" in str(s["attrs"].get("post")) for s in seq
        )
        stages &= {r["source"].get("contract", {}).get("stage") for r in rules} == {"chunk", "recurrent"} and any(
            {e["n"] for e in n["from"]} == {r["n"] for r in rules}
            for n in nodes(key)
            if n["source"]["name"] == "update_recurrent_state"
        )
    test("REC-03", stages)
    test("REC-02", rec and stages and all(r["source"]["attrs"].get("callee_span") for r in rules))
    expected = {
        "gdn_conv_state": (30, 65536),
        "gdn_recurrent_state": (30, 2097152),
        "ple_conv_state": (1, 147456),
        "ple_ngram_ctx_state": (1, 16),
        "qsa_kv_cache_keys": (10, 1024),
        "qsa_kv_cache_values": (10, 1024),
        "qsa_compressed_keys_cache": (10, 256),
        "qsa_compression_tail": (10, 2048),
    }
    test("CACHE-01", len(rows) == len(expected) and {r["state"]: (r["layers"], r["bytes"]) for r in rows} == expected)
    test(
        "FUSED-03",
        all(
            s.get("lines")
            and len(s["attrs"].get("post", [])) == len(s["attrs"].get("post_lines", []))
            and all(s["lines"][0] <= a <= b for a, b in s["attrs"].get("post_lines", []))
            for k in g["sections"]
            for s in src(k)
        )
        and inv["FUSED-02"] == "pass"
        and inv["FUSED-01"] == "pass"
        and linked(
            "experts",
            [
                ("gate", "projection"),
                ("act_fn", "activation"),
                ("current_hidden_states", "multiply"),
                ("current_hidden_states", "projection"),
            ],
        )
        and linked(
            "full_attention",
            [
                ("q_proj", "projection"),
                ("attn_output", "sigmoid"),
                ("attn_output", "multiply"),
                ("o_proj", "projection"),
            ],
        ),
    )
