"""Offline diagnostic scoring only. Source overlap never establishes semantic correctness."""

import ast
import hashlib
import json
import sys
import textwrap
from pathlib import Path

import yaml

PIN = "00e11b0766eba7389e704be3c9a05261aafe4b423651ceaf519a3a71f6c7b71e"
SOURCES = dict(
    decoder="tf_model",
    vision="tf_vision",
    cache="tf_cache",
    activation="tf_activations",
    image="tf_image_processor",
    processor="tf_processor",
    drafter="sg_mtp",
    kernels="sg_mtp_kernels",
    draft_base="sg_dflash",
    draft_mixin="sg_dspark",
)


def verify_graph(doc, s, cache, roles):
    """Replay the frozen schedule independently of the tracer, including boundary timing."""
    trace = doc["trace"]
    rows = trace["visits"]
    graph = doc["visit_graph"]
    loop = s["loop"]
    start, end = loop["first"], loop["last"] + 1
    width = end - start
    history = []
    previous = "embedding"
    captured = []
    first_history = None
    results = dict(history=len(rows) == len(graph) == s["visits"], messages=True, ownership=True, storage=True)
    full, sliding, *convs = cache["states"]
    for i, (r, g) in enumerate(zip(rows, graph)):
        j = r["layer"]
        repeat = start + width <= i < start + loop["passes"] * width
        ordinal = (i - start) // width + 1 if repeat else 1
        if i == start or (repeat and (i - start) % width == 0):
            if first_history is None:
                first_history = history.copy()
            if repeat:
                producers = [*captured, i - 1]
                history = first_history.copy()
                previous = start - 1
            captured = []
        expected_slot = s["physical_layers"] + i - end if repeat else j
        results["ownership"] &= (r["cache"], r["ordinal"], r["visit"], g["visit"]) == (expected_slot, ordinal, i, i)
        results["history"] &= (
            r["hidden"] == g["hidden"] == previous and r["blocks"] == g["attention_history"] == history
        )
        if j in s["block_boundaries"]:
            if start < j < end:
                captured.append(previous)
            history.append(previous)
        results["history"] &= r["mlp_blocks"] == g["mlp_history"] == history
        msg = r.get("message")
        if repeat:
            results["messages"] &= bool(
                msg
                and msg["index"] == j - start
                and [*msg["blocks"], msg["final"]] == producers
                and set(msg["gates"].values()) == {role + "_message" for role in roles}
                and len(msg["gates"]) == len(roles)
                and g["messages"] == dict.fromkeys(msg["gates"], producers)
            )
        else:
            results["messages"] &= not msg and not g["messages"]
        layer = trace["cache"]["layers"][j]
        ref = full if j in s["full_attention_layers"] else sliding
        kv = layer["kv"]
        results["storage"] &= (
            kv["limit"] == ref.get("retained_tokens")
            and kv["rate"] == ref["per_token_bytes"] == kv["heads"] * kv["dim"] * 4
            and kv["dtype"] == "bfloat16"
        )
        results["storage"] &= len(layer["conv"]) == len(convs)
        for idx, contract in enumerate(convs):
            slot = layer["conv"][str(idx)]
            results["storage"] &= (
                slot["channels"] == contract["channels"]
                and slot["retained"] == slot["kernel"] == contract["kernel"]
                and slot["dtype"] == "float32"
                and slot["bytes"] == slot["channels"] * slot["kernel"] * 4
            )
        previous = i
    results["history"] &= trace["final"]["blocks"] == history and trace["final"]["hidden"] == previous
    model = doc["model"]
    mem = model["cache"]
    results["display_cache"] = all(
        mem["fixed"] + mem["grow"] * int(n) + mem["window_full"] * min(int(n), mem["window"]) // mem["window"]
        == expected
        for n, expected in cache["numbers"]["totals_transformers"].items()
    )
    results["display_parameters"] = all(
        model["params"][a] == trace["parameters"][b]
        for a, b in (("total", "main"), ("active", "unique"), ("mtp", "mtp"))
    )
    results["preview_only"] = doc["release"] is False and model["qualification"] is True
    return results


def flow_checks(flow, schedule):
    """Require direct edges where ports matter. A reachable ancestor need not be the correct input."""
    results = dict(
        flow_layers=len(set(flow["layers"])) == len(flow["layers"]) == schedule["physical_layers"],
        kv_path=True,
        attention_gate=True,
        router_path=True,
        vision_path=True,
        flow_links=set(flow["layers"]) <= flow["modules"].keys(),
        sink_path=True,
    )
    vision_count = 0
    for path, module in flow["modules"].items():
        nodes = {n["id"]: n for n in module["nodes"]}
        if len(nodes) != len(module["nodes"]):
            raise ValueError("duplicate flow node")

        def parents(n):
            return [r["node"] for r in n["inputs"] if r["node"] is not None]

        def kind(name):  # token attention only: learned-query mixes over stored states are residual inputs
            return [n for n in nodes.values() if n["kind"] == name and not n.get("learned_query")]

        seen = set()
        pending = set()

        def visit(key):
            if key in pending or key not in nodes:
                raise ValueError("cycle or broken flow edge")
            if key not in seen:
                pending.add(key)
                for p in parents(nodes[key]):
                    visit(p)
                pending.remove(key)
                seen.add(key)

        for key in nodes:
            visit(key)

        def follows(start, *steps):
            current = {start}
            for step in steps:
                current = {n["id"] for n in kind(step) if current.intersection(parents(n))}
            return bool(current)

        if module["source"] == "vision" and module["cls"].endswith("EncoderLayer"):
            vision_count += 1
            results["vision_path"] &= any(
                follows(
                    a["id"],
                    "projection",
                    "multiply",
                    "add",
                    "layernorm",
                    "projection",
                    "activation",
                    "projection",
                    "multiply",
                    "add",
                )
                for a in kind("attention")
            )
        if path not in flow["layers"]:
            continue
        if len(kind("cache")) != 1 or len(kind("attention")) != 1:
            raise ValueError("missing or ambiguous attention/cache")
        cache, attn = kind("cache")[0], kind("attention")[0]
        ports = parents(attn)
        results["kv_path"] &= (
            len(set(parents(cache))) == 2
            and len(ports) >= 3
            and all(
                any(r["node"] == cache["id"] and r["port"] == idx for r in nodes[key]["inputs"])
                for idx, key in enumerate(ports[1:3])
            )
        )
        query = [n for n in kind("projection") if n["scope"] and n["scope"][-1].endswith(".q_proj")]
        if len(query) != 1 or len(parents(query[0])) != 1:
            raise ValueError("ambiguous query source")
        q_input = parents(query[0])
        results["sink_path"] &= (
            len(ports) >= 5
            and nodes[ports[-1]]["kind"] == "projection"
            and parents(nodes[ports[-1]]) == q_input
            and nodes[ports[-2]]["kind"] == "gather"
        )
        results["attention_gate"] &= any(
            set(parents(mul)) == {attn["id"], sig["id"]}
            and follows(mul["id"], "projection", "conv")
            and any(nodes[p]["kind"] == "projection" and parents(nodes[p]) == q_input for p in parents(sig))
            for mul in kind("multiply")
            for sig in kind("sigmoid")
        )
        results["router_path"] &= any(
            parents(gather) == [score["id"], top["id"]]
            and follows(score["id"], "add", "topk")
            and any(nodes[p]["kind"] == "add" and score["id"] in parents(nodes[p]) for p in parents(top))
            and follows(gather["id"], "sum", "add", "divide", "multiply")
            and follows(gather["id"], "divide", "multiply")
            for score in kind("activation")
            for top in kind("topk")
            for gather in kind("gather")
        )
    results["vision_path"] &= vision_count == schedule["vision"]["layers"]
    return results


def source_checks(doc, folder):
    # Read only independently pinned publisher files on the evaluation side.
    ref = folder.parents[1] / "reference" / folder.name
    manifest = (ref / "FREEZE.sha256").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != (folder / "REFERENCE").read_text().split()[-1]:
        raise ValueError("reference changed")
    by_hash = {
        h: ref / name
        for h, name in (line.split(maxsplit=1) for line in manifest.decode().splitlines())
        if name.startswith("./sources/")
    }
    pinned = {}
    for role in SOURCES:
        digest = doc["inputs"][role]
        data = by_hash[digest].read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("source changed")
        pinned[role] = data.decode().splitlines()

    def source(node):
        start, end = node["lines"]
        lines = pinned[node["source"]]
        if not 1 <= start <= end <= len(lines):
            raise ValueError("invalid source location")
        return "\n".join(lines[start - 1 : end])

    methods = {}
    for module in doc["flow"]["modules"].values():
        for node in module["nodes"]:
            snippet = source(node)
            if node["source"] != "drafter":
                continue
            methods.setdefault(module["cls"].split(".")[-1], []).append(node)
            stmt = ast.parse(textwrap.dedent(snippet)).body[0]
            if ast.unparse(stmt.value) != node["expression"]:
                raise ValueError("drafter expression mismatch")

    def chain(name, *calls):
        rows = methods.get(name, [])
        prev = set()
        for i, call in enumerate(calls):
            prev = {
                r["id"]
                for r in rows
                if call in r["expression"] and (not i or prev.intersection(x["node"] for x in r["inputs"]))
            }
        return bool(prev)

    return dict(
        draft_k=chain(
            "write_target_hidden_kv",
            "_mix_norm(",
            "kv_proj_ctx(",
            ".split(",
            "k_norm_ctx(",
            "apply_k_rope(",
            "k.view(",
            ".store(",
        ),
        draft_v=chain("write_target_hidden_kv", "kv_proj_ctx(", ".split(", "v.view(", ".store("),
        draft_recurrence=chain("_rnn_step", "rnn_inputs(", "rnn_gates(self.rnn_proj("),
        draft_embed=chain("forward_embed", "self.mask_embed", "hidden.view(")
        and chain("forward_embed", "input_ids.view(", "self.embed_tokens("),
    )


def local_paths(flow, ops, paths):
    """Conservative reachability within each module, keeping branch guards visible for review."""
    results = []
    for name, module in flow["modules"].items():
        if name not in flow["layers"] and not module["cls"].endswith("EncoderLayer"):
            continue
        nodes = {node["id"]: node for node in module["nodes"]}
        ancestry = {}

        def upstream(key):
            if key not in ancestry:
                ancestors = set()
                for edge in nodes[key]["inputs"]:
                    parent = edge["node"]
                    if parent is not None:
                        ancestors.add(parent)
                        ancestors.update(upstream(parent))
                ancestry[key] = ancestors
            return ancestry[key]

        matches = {}
        for op in ops:
            dims = op["dims"]
            hits = []
            for key, node in nodes.items():
                if node["kind"] not in op["accepted_types"]:
                    continue
                shape = node.get("shape")
                if shape and "in" in dims and "out" in dims and shape != [dims["out"], dims["in"]]:
                    continue
                if shape and "width" in dims and len(shape) == 1 and shape[0] != dims["width"]:
                    continue
                if op["id"] in ("dec.k_proj", "dec.v_proj") and not any(
                    part.endswith("." + op["id"].split(".")[-1]) for part in node["scope"]
                ):
                    continue
                if any(
                    SOURCES.get(role) == w["source_key"]
                    and 0 <= hi - lo < 60
                    and lo <= w["lines"][1]
                    and hi >= w["lines"][0]
                    for role, lo, hi in [[node["source"], *node["lines"]], *node.get("sites", [])]
                    for w in op["evidence_windows"]
                ):
                    hits.append(key)
            if hits:
                matches[op["id"]] = hits
        pairs = []
        for path in paths["required"]:
            for a, b in zip(path, path[1:]):
                if a in matches and b in matches:
                    pairs.append(
                        dict(edge=[a, b], reachable=any(set(matches[a]) & upstream(target) for target in matches[b]))
                    )
        results.append(dict(module=name, candidates=matches, required_segments=pairs))
    return results


def score(doc, folder):
    manifest = (folder / "MANIFEST.sha256").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != PIN:
        raise ValueError("evaluation changed")
    for row in manifest.decode().splitlines():
        digest, name = row.split(maxsplit=1)
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)

    def read(name):
        return yaml.safe_load((folder / (name + ".yaml")).read_bytes())

    if doc["checkpoint"] != read("evidence_rules")["pinned"]["model"]:
        raise ValueError("checkpoint mismatch")
    t = doc["trace"]
    p = t["parameters"]
    s = read("schedule")
    loop = s["loop"]
    start, stop = loop["first"], loop["last"] + 1
    order = list(range(start)) + list(range(start, stop)) * loop["passes"] + list(range(stop, s["physical_layers"]))
    c = t["cache"]
    checks = {
        "layers": len(c["layers"]) == s["physical_layers"],
        "order": [r["layer"] for r in t["visits"]] == order,
        "slots": sorted(r["cache"] for r in t["visits"]) == list(range(s["visits"])),
        "full": [i for i, r in enumerate(c["layers"]) if r["kv"]["limit"] is None] == s["full_attention_layers"],
    }
    expected = read("numbers")["exact"]
    for k, name in dict(
        main="main_logical_parameters",
        text="text_logical_parameters",
        vision="vision_parameters",
        mtp="mtp_parameters",
        stored="stored_including_mtp",
        unique="unique_weights_touched_per_token",
        inactive="inactive_experts_per_token",
        routed="routed_experts_all_layers",
        padding_rows="lm_head_padding_rows",
    ).items():
        checks[k] = p[k] == expected[name]
    checks["extra"] = list(p["extra"].values()) == [expected["per_extra_pass"]] * (loop["passes"] - 1)
    checks["effective"] = (
        p["effective"]
        == expected["unique_weights_touched_per_token"] + (loop["passes"] - 1) * expected["per_extra_pass"]
    )
    for n, want in read("cache")["numbers"]["totals_transformers"].items():
        total = 0
        for visit in t["visits"]:
            layer = c["layers"][visit["layer"]]
            kv = layer["kv"]
            total += sum(slot["bytes"] for slot in layer["conv"].values()) + kv["rate"] * min(
                int(n), kv["limit"] or int(n)
            )
        checks["cache_" + str(n)] = total == want
    paths = read("paths")
    ops = read("operations")["operations"]
    verdicts = {}
    if "visit_graph" in doc:
        checks.update(verify_graph(doc, s, read("cache"), paths["ports"]["loop.messages"]))
        checks.update(source_checks(doc, folder))
        checks.update(flow_checks(doc["flow"], s))
        pub = doc["model"]["pub"]
        dims = next(op["dims"] for op in ops if op["id"] == "dec.attention")
        checks["profile"] = (
            pub["execution_visits"] == s["visits"]
            and pub["num_layers"] == s["physical_layers"]
            and pub["num_attention_heads"] == dims["heads"]
            and pub["num_kv_heads"] == dims["kv_heads"]
            and pub["head_dim"] == dims["head_dim"]
            and pub["sliding_window"] == s["sliding_window"]
            and doc["model"]["layers"]
            == [
                "full_attention" if i in s["full_attention_layers"] else "sliding_attention"
                for i in range(s["physical_layers"])
            ]
            and all((a["kv"]["heads"], a["kv"]["dim"]) == (dims["kv_heads"], dims["head_dim"]) for a in c["layers"])
        )
        verdicts = {
            "LOOP-01": ["layers", "order", "ownership"],
            "LOOP-02": ["order", "history"],
            "ATT-03": ["profile", "full", "storage"],
            "CACHE-01": [
                "storage",
                "ownership",
                "slots",
                "display_cache",
                "order",
                *[k for k in checks if k.startswith("cache_")],
            ],
        }
    invariants = read("invariants")["invariants"]
    for key, item in invariants.items():
        rules = verdicts.get(key, [])
        item["checks"] = rules
        item["status"] = ("pass" if all(checks[k] for k in rules) else "fail") if rules else "unverifiable"
    if checks.get("messages") is False:
        invariants["LOOP-03"]["status"] = "fail"
    overlaps = {}
    for op in ops:
        overlaps[op["id"]] = [
            node["id"]
            for node in doc["correction"]["merged_nodes"]
            if 0 <= node["end_line"] - node["start_line"] < 60
            and any(
                SOURCES.get(node["source"]) == w["source_key"]
                and node["start_line"] <= w["lines"][1]
                and node["end_line"] >= w["lines"][0]
                for w in op["evidence_windows"]
            )
        ]
    # Distinguish source candidates from verified semantic roles. Local assignments alone
    # cannot prove runtime layer scope, port identity or a cross-function dependency.
    candidates = {}
    for op in ops:
        sites = [
            (r["source"], r["scope"], r["line"])
            for r in doc.get("source_index", [])
            if set(r["kinds"]).intersection(op["accepted_types"])
            and any(
                SOURCES.get(r["source"]) == w["source_key"]
                and r["line"] <= w["lines"][1]
                and r["end"] >= w["lines"][0]
                and 0 <= r["end"] - r["line"] < 60
                for w in op["evidence_windows"]
            )
        ]
        candidates[op["id"]] = dict(
            sites=sites,
            severity=op["severity_if_missing"],
            optional=op["optional"],
            status="scope and dimensions unverified" if sites else "no typed site",
        )
    path_checks = []
    for category in ("required", "forbidden"):
        for path in paths[category]:
            ids = [label.split("|")[0].split("@")[0].split(" ")[0] for label in path]
            missing = [x for x in ids if not candidates.get(x, {}).get("sites")]
            path_checks.append(
                dict(
                    category=category,
                    path=path,
                    missing_sites=missing,
                    status="incomplete" if missing and category == "required" else "unverifiable",
                )
            )
    return dict(
        local_paths=local_paths(doc["flow"], ops, paths) if "flow" in doc else [],
        operations=candidates,
        paths=path_checks,
        admitted=False,
        checks=checks,
        citation_overlap_only=overlaps,
        issues=doc["correction"]["issues"],
        invariants=invariants,
        pending=[k for k, v in invariants.items() if v["severity"] == "blocking" and v["status"] != "pass"],
    )


if __name__ == "__main__":
    src, folder, out = map(Path, sys.argv[1:])
    result = score(yaml.safe_load(src.read_bytes()), folder)
    out.write_text(json.dumps(result, indent=2))
    print("failed checks", [k for k, v in result["checks"].items() if not v])
