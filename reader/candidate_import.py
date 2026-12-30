"""Shadow admission only. No discovery, publication or release writes."""

import json
import math
from graphlib import TopologicalSorter
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

from catalog import CatalogLoader
from release_policy import refuse_excluded

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = yaml.safe_load((ROOT / "docs/candidate-v1.schema.yaml").read_bytes())
Draft202012Validator.check_schema(SCHEMA)
VALIDATOR = Draft202012Validator(SCHEMA)


MECHANISMS = frozenset(
    (
        "embedding",
        "head",
        "untied_head",
        "swiglu",
        "dense",
        "experts",
        "gqa",
        "gated gqa",
        "mha",
        "mqa",
        "mla",
        "short_conv",
        "mamba2",
        "mlp",
        "gated_delta_net",
        "kda",
    )
)


class EvidenceMismatch(ValueError):
    """A well-formed candidate disagrees with independently reconstructed fields."""


class AdmissionBlocked(ValueError):
    """Pinned evidence contradicts a count outright; no review state can admit the candidate."""


FLOAT_DTYPES = frozenset({"F32", "F16", "BF16"})


def _positive(value):
    return type(value) is int and value > 0


def rows_finding(name, shape, vocab_size, hidden_size):
    """("pass" | "hold" | "block", message) for one [rows, hidden] matrix. The single row rule for every path."""
    rows, cols = shape
    if cols != hidden_size:
        layout = "transposed" if (rows, cols) == (hidden_size, vocab_size) else "of another width"
        return "hold", f"{name} {shape} is {layout} relative to hidden_size {hidden_size}"
    if rows < vocab_size:
        return "block", f"{name} has {rows} rows for vocab_size {vocab_size}"
    if rows > vocab_size:
        return "hold", f"{name} has {rows - vocab_size} more rows than vocab_size {vocab_size}; not treated as padding"
    return "pass", ""


VOCABULARY_HOLD = "Vocabulary check: "


def vocabulary_hold(vocab_size, hidden_size, tensors, inputs, heads, tied, biases=()):
    """Compare the configured vocabulary with the stored input embedding, any separate output head and its bias.

    `vocab_size`, `hidden_size` and `tied` must come from the pinned config, never from tensor shapes; `tied` is
    True, False or None (absent), and anything else is malformed. `inputs`, `heads` and `biases` name tensors in
    `tensors` (archwatch.weights.vocabulary_matrices). Every finding is collected before deciding: BLOCK > HOLD >
    PASS. AdmissionBlocked is raised when any stored matrix or bias has fewer rows than the configured vocabulary,
    whatever else is ambiguous; otherwise a hold reason is returned for missing, ambiguous or extra-row evidence,
    and None when everything matches. Extra rows are never subtracted and never assumed to be padding. The
    tokenizer's vocabulary is deliberately not used: it measures tokenizer padding, not stored parameters.
    """
    findings, short = [], []
    vocab_ok, hidden_ok = _positive(vocab_size), _positive(hidden_size)
    if not vocab_ok:
        findings.append("configured vocab_size missing or malformed; not inferred from tensors")
    if not hidden_ok:
        findings.append("configured hidden_size missing or malformed")
    if type(tied) not in (bool, type(None)):
        findings.append(f"tie_word_embeddings is malformed ({tied!r}); not coerced")
        tied = None
    if len(inputs) != 1:
        findings.append(f"{len(inputs)} candidate input embeddings; expected exactly one")
    if len(heads) > 1:
        findings.append(f"{len(heads)} candidate output heads; expected at most one")
    if tied is True and heads:
        findings.append("config ties the embeddings but a separate output head is stored")
    if tied is False and not heads:
        findings.append("config unties the embeddings but no output head is stored")
    if len(biases) > len(heads):
        findings.append("output-head bias stored without a single output head")
    for name, rank in [*((n, 2) for n in [*inputs, *heads]), *((n, 1) for n in biases)]:
        t = tensors[name]
        shape = t.get("shape") if isinstance(t, dict) else None
        if not isinstance(shape, list) or len(shape) != rank or not all(_positive(x) for x in shape):
            findings.append(f"{name} has malformed shape {shape!r}")
            continue
        if t.get("dtype") not in FLOAT_DTYPES or t.get("tp_parts") or t.get("fp4_packed"):
            findings.append(f"{name} uses a packed, quantized or sharded layout ({t.get('dtype')})")
            continue
        if not vocab_ok:
            continue
        if rank == 1:
            kind, message = (
                ("block", f"{name} has {shape[0]} entries for vocab_size {vocab_size}")
                if shape[0] < vocab_size
                else ("hold", f"{name} has {shape[0] - vocab_size} more entries than vocab_size {vocab_size}")
                if shape[0] > vocab_size
                else ("pass", "")
            )
        else:
            kind, message = rows_finding(name, shape, vocab_size, hidden_size if hidden_ok else shape[1])
        (short if kind == "block" else findings if kind == "hold" else []).append(message)
    if short:
        raise AdmissionBlocked(VOCABULARY_HOLD + "; ".join(short))
    return VOCABULARY_HOLD + "; ".join(findings) if findings else None


def check_manifest_vocabulary(candidate, components):
    """The same row rule on the shapes a manifest records, so an edited manifest cannot skip it.

    The builders derive shapes and vocabulary from pinned evidence; the compile paths then require an exact replay.
    This check also refuses a manifest whose own embedding or head disagrees with its own vocabulary.
    """
    from archwatch import weights

    status, holds = candidate["review"]["status"], candidate["review"]["holds"]
    findings, short, seen = [], [], 0
    for component in components.values():
        if component["role"] not in ("embedding", "head") or component["scope"] != "drawn":
            continue
        for op in component["operations"]:
            dims = op["dimensions"]
            vocab, hidden = dims.get("vocab_size", dims.get("vocab")), dims.get("hidden_size", dims.get("hidden"))
            for name, shape in op["tensors"].items():
                # Embedding side: every matrix except per-layer lookup tables (excluded by the counting rules).
                # Head side: only the output projection; norms and residual projections are not vocabulary-sized.
                kind = weights._component(name)
                if len(shape) != 2 or kind == "lookup_embedding" or (component["role"] == "head" and kind != "lm_head"):
                    continue
                seen += component["role"] == "embedding"
                if not (_positive(vocab) and _positive(hidden)):
                    findings.append(f"{name} has no recorded vocab_size and hidden_size")
                    continue
                kind, message = rows_finding(name, shape, vocab, hidden)
                (short if kind == "block" else findings if kind == "hold" else []).append(message)
    if short:
        raise AdmissionBlocked(VOCABULARY_HOLD + "; ".join(short))
    if seen != 1:
        findings.append(f"{seen} recorded input embedding matrices; expected exactly one")
    if findings and status == "ready_for_review":
        raise ValueError(VOCABULARY_HOLD + "ready candidate has unresolved findings: " + "; ".join(findings))
    if findings and not any(h.startswith(VOCABULARY_HOLD) for h in holds):
        raise ValueError(VOCABULARY_HOLD + "findings require a recorded vocabulary hold: " + "; ".join(findings))


class CandidateLoader(CatalogLoader):
    def flatten_mapping(self, node):
        if any(key.tag == "tag:yaml.org,2002:merge" for key, _ in node.value):
            raise ValueError("YAML merges are not candidate data")
        super().flatten_mapping(node)


def load_candidate(text):
    # Bound nesting before construction. Shared tensor shapes may use YAML aliases.
    if len(text) > 2_000_000:
        raise ValueError("Candidate too large")
    depth = 0
    for event in yaml.parse(text, Loader=CandidateLoader):
        if isinstance(event, yaml.events.CollectionStartEvent):
            depth += 1
            if depth > 32:
                raise ValueError("Candidate too deep")
        elif isinstance(event, yaml.events.CollectionEndEvent):
            depth -= 1
    return yaml.load(text, Loader=CandidateLoader)


def check_data(value):
    # Count expanded nodes, including repeated aliases, before schema traversal.
    pending = [(value, 0)]
    budget = 200000
    while pending:
        item, depth = pending.pop()
        budget -= 1
        if depth > 32 or budget < len(pending):
            raise ValueError("Excessive or recursive candidate data")
        if isinstance(item, dict):
            if any(type(key) is not str for key in item):
                raise ValueError("Expected string keys")
            pending.extend((v, depth + 1) for v in item.values())
        elif isinstance(item, list):
            pending.extend((v, depth + 1) for v in item)
        elif type(item) is float:
            if not math.isfinite(item):
                raise ValueError("Non-finite number")
        elif item is not None and type(item) not in (int, str, bool):
            raise ValueError("Invalid candidate scalar")


def unique(items):
    index = {}
    for row in items:
        if row["id"] in index:
            raise ValueError(f"Duplicate ID: {row['id']}")
        index[row["id"]] = row
    return index


def check_batch(candidates, base):
    """Check identity before merging entries into any ID-keyed dictionary."""
    seen = set()
    for candidate in candidates:
        check_data(candidate)
        VALIDATOR.validate(candidate)
        pin = candidate["checkpoint"]
        mid = pin["repo"]
        if any(v != v.strip() for v in pin.values()):
            raise ValueError("Invalid checkpoint whitespace")
        refuse_excluded([mid], "Candidate")
        if mid in seen:
            raise ValueError(f"Duplicate candidate or replacement: {mid}")
        seen.add(mid)
        if mid in base or "replaces" in pin:
            if base.get(mid) != pin["revision"] or pin.get("replaces") != pin["revision"]:
                raise ValueError(f"Invalid replacement: {mid}")


def validate(candidate, base, *, replay=False):
    check_batch([candidate], base)
    evidence = unique(candidate["evidence"])
    components = unique(candidate["components"])
    if candidate["review"]["status"] != "ready_for_review" and not (replay and candidate["review"]["status"] == "held"):
        raise ValueError("Candidate is not ready for shadow compilation")
    if not set(candidate["counts"]["evidence"]) <= evidence.keys():
        raise ValueError("Unknown count evidence")
    pin = candidate["checkpoint"]
    for row in evidence.values():
        if row["kind"] in {"config", "inventory", "index"} and (
            row["revision"] != pin["revision"] or row["source"] != pin["repo"]
        ):
            raise ValueError("Evidence checkpoint mismatch")
    counts = candidate["counts"]
    if max(counts["embedding"], counts["active"] or 0) > counts["total"]:
        raise ValueError("Impossible parameter counts")
    if not any(evidence[k]["kind"] == "inventory" and "/counts" in evidence[k]["claims"] for k in counts["evidence"]):
        raise ValueError("Missing inventory for counts")
    roles = [c["role"] for c in components.values() if c["scope"] == "drawn"]
    if sorted(roles) != ["decoder", "embedding", "head"]:
        raise ValueError("Expected one drawn decoder, embedding and head")
    check_manifest_vocabulary(candidate, components)
    if bool(counts["mtp"]) != any(c["role"] == "mtp" for c in components.values()):
        raise ValueError("MTP component mismatch")
    # "input" is the incoming layer state. Recurrent edges belong in state,
    # not the acyclic graph of operations within a single step.
    dependencies = {}
    for component in components.values():
        if component["scope"] != "drawn":
            if (
                component["scope"] != "counted_only"
                or component["operations"]
                or component["layers"]
                or component["schedule"]
            ):
                raise ValueError("Unsupported component scope")
            continue
        if (component["role"] == "decoder") != (0 < component["layers"] <= 10000) or component["layers"] > 10000:
            raise ValueError("Invalid component depth")
        ops = unique(component["operations"])
        if any("." in key or key == "input" for key in [component["id"], *ops]):
            raise ValueError("Ambiguous graph ID")
        for op in ops.values():
            node = (component["id"], op["id"])
            dependencies[node] = set()
            for ref in op["inputs"]:
                if ref == "input":
                    continue
                source, _, name = ref.partition(".")
                dependencies[node].add((source, name) if name else (component["id"], ref))
            if not set(op["evidence"]) <= evidence.keys():
                raise ValueError("Unknown operation evidence")
            kinds = {evidence[k]["kind"] for k in op["evidence"] if "/components" in evidence[k]["claims"]}
            if not {"config", "inventory"} <= kinds:
                raise ValueError("Missing operation evidence")
            if op["mechanism"] not in MECHANISMS:
                raise ValueError("Unsupported mechanism in components")
            if len(op["inputs"]) != len(set(op["inputs"])):
                raise ValueError("Duplicate operation input")
        layers = 0
        used = set()
        for group in component["schedule"]:
            layers += group["repeat"] * len(group["pattern"])
            for layer in group["pattern"]:
                if not set(layer) <= ops.keys():
                    raise ValueError("Unknown scheduled operation")
                used.update(layer)
        if layers != component["layers"]:
            raise ValueError("Schedule length mismatch")
        if layers and used != ops.keys():
            raise ValueError("Unscheduled decoder operation")
    if any(not refs <= dependencies.keys() for refs in dependencies.values()):
        raise ValueError("Unknown operation input")
    TopologicalSorter(dependencies).prepare()
    for component in components.values():
        for group in component["schedule"]:
            for layer in group["pattern"]:
                available = set()
                for name in layer:
                    node = (component["id"], name)
                    if any(dep[0] == node[0] and dep not in available for dep in dependencies[node]):
                        raise ValueError("Out-of-order layer dependency")
                    available.add(node)


def compile_candidate(text):
    """Only registered adapters can turn an untrusted manifest into a Reader spec."""
    import llama_import
    import specgen

    candidate = load_candidate(text)
    base = yaml.load((ROOT / "reader/catalog/archwatch.yaml").read_bytes(), Loader=CatalogLoader)
    validate(candidate, {m["id"]: m["revision"] for m in base["models"]})
    if candidate["adapter"] == "registry-composed-v1":
        # Phase 6D.4 (tools/compose.py): admission by registry composition. The manifest is accepted only when
        # it equals the one re-derived from the checkpoint's pinned evidence, and the specification comes from
        # that re-derivation, never from the submitted text.
        import compose

        return compose.to_record(candidate)["specification"]
    adapters = {llama_import.ADAPTER: llama_import.to_record}
    adapter = adapters.get(candidate["adapter"])
    if adapter is None:
        raise ValueError("Unsupported adapter")
    return specgen.generate(adapter(candidate))


def canonical(value):
    """Preserve JSON scalar types (Python equality treats true and 1 as equal)."""
    return json.dumps(value, sort_keys=True, allow_nan=False)
