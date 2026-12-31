"""Offline accounting for packed routed stacks. Keep storage, unique active and visits separate."""

import ast
import json
import math
import re
from collections import Counter, defaultdict

import arch_flow as flow
import arch_ir as ir
from arch_visits import modules


def logical(row, format_name):
    shape = row["shape"]
    if any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError("invalid header dimensions")
    n = math.prod(shape)
    dtype = row["dtype"]
    if dtype in ("U8", "I8") and format_name == "NVFP4":
        return n * 2
    if dtype in ("F8_E4M3", "F8_E5M2", "BF16", "F16", "F32", "F64"):
        return n
    raise ValueError(f"unsupported storage {dtype} in {format_name}")


def inventory(headers, tensors):
    seen = {}
    for role, rows in headers.items():
        for key, row in rows.items():
            if key == "__metadata__":
                continue
            if key in seen:
                raise ValueError(f"overlapping header {key}")
            seen[key] = {k: row[k] for k in ("shape", "dtype")}
    if seen != tensors:
        raise ValueError("shards disagree with tensor inventory")


def buffer_suffixes(src, mapping):
    buffers = {
        t.attr
        for cls in src.classes.values()
        for n in ast.walk(cls)
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and ast.unparse(n.value.func).endswith(".Buffer")
        for t in n.targets
        if isinstance(t, ast.Attribute)
    }
    out = set()
    for n in ast.walk(ast.parse(mapping)):
        if not isinstance(n, ast.Call) or ast.unparse(n.func) != "WeightRenaming":
            continue
        kw = {k.arg: ir.constant(k.value) for k in n.keywords}
        before, after = kw.get("source_patterns"), kw.get("target_patterns")
        if (
            isinstance(before, str)
            and isinstance(after, str)
            and after.split(".")[-1] in buffers
            and re.fullmatch(r"[\w.]+", before)
        ):
            out.add("." + before)
    return tuple(out)


def check_banks(groups, rows, layers, mapping):
    """Pair serialized banks with constructor parameters via the upstream conversion table."""
    targets = defaultdict(set)
    for call in ast.walk(ast.parse(mapping)):
        if not isinstance(call, ast.Call):
            continue
        fields = {k.arg: ir.constant(k.value) for k in call.keywords if k.arg in ("source_patterns", "target_patterns")}
        source = fields.get("source_patterns")
        names = fields.get("target_patterns")
        if isinstance(source, str) and ".experts." in source.replace(chr(92), ""):
            for name in names if isinstance(names, list) else [names]:
                if isinstance(name, str):
                    targets[source.split(".")[-1]].add(name.split(".")[-1])
    seen = {}
    for group in groups:
        algo = group["compute_dtype"].upper()
        for key in group["tensors"]:
            if ".experts." not in key:
                continue
            if key in seen or key not in rows:
                raise ValueError("duplicate or missing quantized expert")
            seen[key] = algo
            match = re.search(r"\.(\d+)\.[^.]+\.experts\.([^.]+)$", key)
            if not match or int(match[1]) >= len(layers):
                raise ValueError("unresolved quantized expert")
            (bank,) = [v for v in modules(layers[int(match[1])]) if v.path.endswith(".experts")]
            names = targets[match[2]].intersection(bank.attrs)
            if len(names) != 1:
                raise ValueError("ambiguous expert conversion")
            shape = bank.attrs[names.pop()].shape
            formats = {"NVFP4": ("U8", "uint8", "F8_E4M3", 2), "MXFP8": ("F8_E4M3", "float8_e4m3fn", "U8", 1)}
            if algo not in formats:
                raise ValueError("unknown expert format")
            dtype, out, scale, pack = formats[algo]
            block = group["weight_block_shape"][-1]
            if rows[key]["dtype"] != dtype or group["output_dtype"] != out:
                raise ValueError("expert format mismatch")
            if (
                type(block) is not int
                or block <= 0
                or shape[-1] % block
                or rows[key]["shape"] != [*shape[:-1], shape[-1] // pack]
            ):
                raise ValueError("expert layout mismatch")
            metadata = {"_scale": (scale, [*shape[:-1], shape[-1] // block])}
            if algo == "NVFP4":
                metadata.update(_amax=("F32", [shape[0]]), _outer_scale_denominator=("F32", [1]))
            for suffix in ("_scale", "_amax", "_outer_scale_denominator"):
                row = rows.get(key + suffix)
                if (row and (row["dtype"], row["shape"])) != metadata.get(suffix):
                    raise ValueError(f"expert metadata mismatch {key + suffix}")
    if set(seen) != {
        key for key in rows if ".experts." in key and not key.endswith(("_amax", "_scale", "_outer_scale_denominator"))
    }:
        raise ValueError("unmapped expert weights")
    return seen


def parameters(src, raw, headers, tensors, mapping, stack, visits, root, groups):
    if "main" not in headers or set(headers) - {"main", "mtp"} or (raw.get("mtp_config") and not headers.get("mtp")):
        raise ValueError("missing or unknown shard role")
    inventory(headers, tensors)
    owner, layers, _ = stack
    cfg = owner.attrs["config"]
    fmt = raw.get("quantization_config", {}).get("quant_algo")
    formats = check_banks(groups, headers["main"], layers, mapping)
    if fmt and fmt not in formats.values():
        raise ValueError("quantization default absent from expert groups")
    excluded = buffer_suffixes(src, mapping)
    counts = Counter()
    experts = Counter()
    for role, rows in headers.items():
        for key, row in rows.items():
            if key == "__metadata__":
                continue
            base = re.split(r"[._](?:amax|scale|outer_scale_denominator)$", key)[0]
            if base != key and base in rows and rows[base]["dtype"] in ("U8", "I8", "F8_E4M3", "F8_E5M2"):
                continue
            if key.endswith(excluded):
                continue
            n = logical(row, formats.get(key, fmt))
            counts[role] += n
            if role == "main" and ".experts." in key:
                if len(row["shape"]) < 3 or row["shape"][0] != cfg.get("num_local_experts"):
                    raise ValueError("expert bank shape")
                m = re.search(r"\.(\d+)\.[^.]+\.experts\.", key)
                if not m:
                    raise ValueError("unresolved expert owner")
                experts[int(m[1])] += n
            elif row["dtype"] in ("U8", "I8"):
                raise ValueError(f"unclassified packed tensor {key}")
    if set(experts) != set(range(len(layers))):
        raise ValueError("missing expert banks")
    n, k = cfg.get("num_local_experts"), cfg.get("num_experts_per_tok")
    if not 0 < k <= n:
        raise ValueError("invalid expert budget")
    inactive = {}
    for j, layer in enumerate(layers):
        banks = [v for v in modules(layer) if v.path.endswith(".experts")]
        if len(banks) != 1 or ir.params(banks[0]) != experts[j]:
            raise ValueError(f"packed expert count disagrees at layer {j}")
        inactive[j] = experts[j] // n * (n - k)
    vision = [
        v
        for v in modules(root)
        if isinstance(v.attrs.get("config"), ir.Config)
        and v.attrs["config"].cls == root.attrs["config"].get("vision_config").cls
    ]
    if not vision:
        raise ValueError("missing vision source")
    visual = max(map(ir.params, vision))
    padding = cfg.get("vocab_size") - cfg.get("unpadded_vocab_size", cfg.get("vocab_size"))
    main = counts["main"]
    if padding < 0 or main != ir.params(root) + padding * cfg.get("hidden_size"):
        raise ValueError("logical header count disagrees with constructor and vocabulary padding")
    unique = main - sum(inactive.values())
    extra = Counter()
    for r in visits:
        if r["ordinal"] > 1:
            j = r["layer"]
            extra[r["ordinal"]] += ir.params(layers[j]) - inactive[j]
    return dict(
        main=main,
        text=main - visual,
        vision=visual,
        mtp=counts["mtp"],
        stored=sum(counts.values()),
        routed=sum(experts.values()),
        inactive=sum(inactive.values()),
        unique=unique,
        extra=dict(extra),
        effective=unique + sum(extra.values()),
        padding_rows=padding,
        padding_origin="configuration",
        expert_formats=dict(Counter(formats.values())),
        extra_scope="repeated decoder layers only, excludes model-level message queries",
    )


def retention(code):
    """Read the key/value history slices, excluding the current output tensor."""
    results = defaultdict(set)
    for node in ast.walk(ast.parse(code)):
        if (
            not isinstance(node, ast.Assign)
            or not isinstance(node.value, ast.Subscript)
            or ast.unparse(node.value.value).startswith("self.")
        ):
            continue
        dest = ast.unparse(node.targets[0])
        if dest not in ("self.keys", "self.values"):
            continue
        for s in ast.walk(node.value.slice):
            if isinstance(s, ast.Slice) and s.lower and "self.sliding_window" in ast.unparse(s.lower):
                if (
                    not isinstance(s.lower, ast.BinOp)
                    or not isinstance(s.lower.op, ast.Add)
                    or ast.unparse(s.lower.left) != "-self.sliding_window"
                ):
                    raise ValueError("unsupported retention")
                results[dest].add(ast.literal_eval(s.lower.right))
    if len(results["self.keys"]) != 1 or results["self.keys"] != results["self.values"]:
        raise ValueError("unverified sliding retention")
    return next(iter(results["self.keys"]))


def cache(src, stack, visits, code):
    delta = retention(code)
    trim = flow.conv_retention(code)
    owner, layers, _ = stack
    cfg = owner.attrs["config"]
    dtype = cfg.get("torch_dtype", cfg.get("dtype"))
    width = {"float16": 2, "bfloat16": 2, "float32": 4}[dtype]
    specs = []
    for j, layer in enumerate(layers):
        if any(r["layer"] == j and r["ordinal"] > 1 for r in visits):
            flow.propagation(src, layer)
        slots = {}
        attn = []
        for obj in modules(layer):
            attrs = obj.attrs
            if "sliding_window" in attrs and "num_key_value_heads" in attrs:
                fn, _ = src.method(obj.cls, "forward")
                writes = [
                    n for n in ast.walk(fn) if isinstance(n, ast.Call) and ast.unparse(n.func).endswith(".update")
                ]
                if len(writes) != 1 or attrs["layer_idx"] != j:
                    raise ValueError("unresolved KV write")
                flow.check_write(fn, writes[0], dtype)
                win = attrs["sliding_window"]
                h, d = attrs["num_key_value_heads"], attrs["head_dim"]
                attn.append(
                    dict(
                        line=writes[0].lineno,
                        heads=h,
                        dim=d,
                        dtype=dtype,
                        rate=2 * h * d * width,
                        limit=None if win is None else win - delta,
                    )
                )
            if "conv_idx" not in attrs:
                continue
            idx = attrs["conv_idx"]
            if idx in slots or attrs["layer_idx"] != j:
                raise ValueError("duplicate or displaced convolution slot")
            fn, _ = src.method(obj.cls, "forward")
            calls = [
                n
                for n in ast.walk(fn)
                if isinstance(n, ast.Call)
                and any(k.arg == "state_idx" and ast.unparse(k.value) == "self.conv_idx" for k in n.keywords)
            ]
            if len(calls) != 1:
                raise ValueError("unsupported convolution state")
            helper = src.functions[ast.unparse(calls[0].func)]
            (write,) = [
                n
                for n in ast.walk(helper)
                if isinstance(n, ast.Call) and ast.unparse(n.func).endswith(".update_conv_state")
            ]
            state_dtype = flow.check_write(fn, calls[0], dtype, helper, write)
            kernel = attrs["conv_kernel_size"]
            weights = [v for v in attrs.values() if isinstance(v, ir.Leaf) and v.kind in ("conv", "param")]
            (weight,) = weights
            shape = weight.shape
            channels = shape[0] if weight.kind == "conv" else shape[-1]
            if (shape[-1] if weight.kind == "conv" else shape[0]) != kernel:
                raise ValueError("kernel mismatch")
            if not 0 < kernel - trim <= kernel:
                raise ValueError("invalid convolution retention")
            slots[idx] = dict(
                path=obj.path.lstrip("."),
                line=write.lineno,
                channels=channels,
                kernel=kernel,
                dtype=state_dtype,
                retained=kernel - trim,
                bytes=channels * (kernel - trim) * (4 if state_dtype == "float32" else 2),
            )
        if set(slots) != set(range(cfg.get("number_of_conv_states"))):
            raise ValueError("missing convolution slot")
        (kv,) = attn
        if cfg.get("local_layer_ids", None) is not None and (j in cfg.get("local_layer_ids")) != (
            kv["limit"] is not None
        ):
            raise ValueError("inconsistent local layers")
        specs.append(dict(kv=kv, conv=slots))
    fixed = window = before = after = 0
    for r in visits:
        spec = specs[r["layer"]]
        kv = spec["kv"]
        before += kv["rate"]
        if kv["limit"] is None:
            after += kv["rate"]
        elif kv["limit"] <= 0:
            raise ValueError("invalid window")
        else:
            window += kv["rate"] * kv["limit"]
        fixed += sum(v["bytes"] for v in spec["conv"].values())
    return dict(layers=specs, conv_fixed=fixed, window_fixed=window, before=before, after=after)


def reconcile(report, draft, source):
    """Draft citations can describe several slots. Never allocate from draft labels."""
    sites = defaultdict(set)
    for s in report["cache"]["layers"]:
        kv = s["kv"]
        sites[kv["line"]].add((kv["dtype"], kv["heads"], "K", kv["dim"]))
        for slot in s["conv"].values():
            sites[slot["line"]].add((slot["dtype"], slot["channels"], slot["retained"]))
    seen = set()
    out = []
    lines = source.splitlines()
    for item in draft.get("state", []):
        line = item["source_line"]
        text = lines[line - 1] if type(line) is int and 0 < line <= len(lines) else ""
        axes = [v.strip() for v in item["shape"].strip("[]()").split(",")]
        if line in sites:
            matches = [
                d
                for d in sites[line]
                if item["dtype"] == d[0]
                and axes[0] == "B"
                and len(axes) == len(d)
                and all(
                    a == str(b) or a == "C" and i == 0 and len(d) == 3 for i, (a, b) in enumerate(zip(axes[1:], d[1:]))
                )
            ]
            status = (
                "invalid shape or dtype"
                if not matches
                else "duplicate"
                if line in seen
                else "partial"
                if len(matches) != len(sites[line]) or "C" in axes
                else "matched"
            )
            if matches:
                seen.add(line)
        elif ".copy_(" in text:
            status = "in-place update, no additional state"
        elif ".Buffer(" in text:
            status = "module buffer, reject"
        elif "deepcopy" in text and axes == [f"{len(report['visits'])}_cache_layers"]:
            status = "schedule only"
        else:
            status = "unsupported citation"
        out.append(dict(name=item["name"], status=status))
    missing = sorted(set(sites) - seen)
    return dict(
        claims=out,
        missing_sites=missing,
        complete=not missing and all(row["status"] in ("matched", "schedule only") for row in out),
    )


def analyze(packet, src, root, stack, trace, raw, tensors, draft, source, read):
    headers = {role: json.loads(read(entry)) for role, entry in packet["headers"].items()}
    trace["parameters"] = parameters(
        src,
        raw,
        headers,
        tensors,
        read(packet["mapping_source"]).decode(),
        stack,
        trace["visits"],
        root,
        json.loads(read(packet["quantization"]))["model"]["parameter_groups"],
    )
    trace["cache"] = cache(src, stack, trace["visits"], read(packet["cache_source"]).decode())
    trace["draft_state"] = reconcile(trace, draft or {}, source)
    return trace
