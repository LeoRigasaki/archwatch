"""Implementation compatibility: compare stored tensor shapes with the pinned modelling code, read as text.

hybrid_oracle checks that stored tensors agree with the config and counts what is stored. This module asks a
different question: does the implementation shipped with the checkpoint allocate the same shape? Disagreements are
accepted only where evidence/conflicts.yaml records them exactly for that checkpoint and revision. Anything else
fails: an unrecorded conflict, a recorded conflict that no longer reproduces, a changed source file, or an
allocation this reader cannot locate unambiguously. Nothing here executes downloaded code.
"""

import hashlib
import re
from pathlib import Path

import yaml

REGISTRY = Path(__file__).with_name("evidence") / "conflicts.yaml"
EXACT = re.compile(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}")
COMPARED = ("tensor", "layers", "stored", "implementation", "implementation_key", "source", "sha256", "lines")

# KimiDeltaAttention: self.A_log = torch.nn.Parameter(torch.log(torch.empty(self.<attr>, ...
A_LOG = re.compile(r"self\.A_log\s*=\s*torch\.nn\.Parameter\(\s*torch\.log\(\s*torch\.empty\(\s*self\.(\w+)\s*,")
BINDING = r"self\.{attr}\s*=\s*config\.linear_attn_config\[\"(\w+)\"\]"


class ConflictError(ValueError):
    pass


def _line(source, index):
    return source.count("\n", 0, index) + 1


def kda_a_log(config, headers, source, name):
    """Conflicts between stored KDA A_log tensors and their allocation in the pinned `source` (str)."""
    lin = config.get("text_config", config)["linear_attn_config"]
    found = list(A_LOG.finditer(source))
    if len(found) != 1:
        raise ConflictError(f"{name}: A_log allocation found {len(found)} times; expected exactly once")
    attr = found[0].group(1)
    binding = list(re.finditer(BINDING.format(attr=re.escape(attr)), source))
    if len(binding) != 1:
        raise ConflictError(f"{name}: self.{attr} is not bound to exactly one linear_attn_config key")
    key = binding[0].group(1)
    if type(lin.get(key)) is not int or lin[key] < 1:
        raise ConflictError(f"{name}: linear_attn_config.{key} is not a positive integer")
    shapes = {tuple(t["shape"]) for k, t in headers.items() if k.endswith(".self_attn.A_log")}
    layers = sum(k.endswith(".self_attn.A_log") for k in headers)
    if len(shapes) != 1 or layers != len(lin["kda_layers"]):
        raise ConflictError(f"{name}: A_log is not stored once per KDA layer with one shape")
    stored, expected = list(shapes.pop()), [lin[key]]
    if stored == expected:
        return []
    start, end = _line(source, found[0].start()), _line(source, found[0].end())
    return [
        dict(
            tensor="self_attn.A_log",
            layers=layers,
            stored=stored,
            implementation=expected,
            implementation_key=f"linear_attn_config.{key}",
            source=name,
            sha256=hashlib.sha256(source.encode()).hexdigest(),
            lines=f"L{_line(source, binding[0].start())}, L{start}" + (f"–{end}" if end != start else ""),
        )
    ]


def recorded(checkpoint):
    data = yaml.safe_load(REGISTRY.read_text())
    if data.get("version") != 1 or not isinstance(data.get("conflicts"), dict):
        raise ConflictError("conflicts.yaml: unsupported format")
    for key, listed in data["conflicts"].items():  # validate the whole file, not only the entry asked for
        if not EXACT.fullmatch(str(key)) or not isinstance(listed, list) or not listed:
            raise ConflictError(f"conflicts.yaml: {key!r} is not an exact checkpoint with recorded conflicts")
    entries = [e for listed in data["conflicts"].values() for e in listed]
    for entry in entries:
        missing = [k for k in (*COMPARED, "counted", "params_effect", "published", "hold") if k not in entry]
        if missing or entry["counted"] != "stored" or entry["published"] != "unchanged":
            raise ConflictError(f"conflicts.yaml: incomplete entry for {checkpoint}: {missing}")
        if entry["params_effect"] != entry["layers"] * (_numel(entry["implementation"]) - _numel(entry["stored"])):
            raise ConflictError(f"conflicts.yaml: params_effect does not follow from the shapes for {checkpoint}")
    return data["conflicts"].get(checkpoint, [])


def _numel(shape):
    n = 1
    for x in shape:
        n *= x
    return n


def check(checkpoint, found):
    """`found` must equal the recorded conflicts for `checkpoint` (repo@revision), field for field."""
    if not EXACT.fullmatch(checkpoint):
        raise ConflictError(f"not an exact checkpoint: {checkpoint}")
    want = [{k: e[k] for k in COMPARED} for e in recorded(checkpoint)]
    if want != found:
        raise ConflictError(f"{checkpoint}: implementation conflicts differ from evidence/conflicts.yaml")
    return recorded(checkpoint)


def holds(checkpoint):
    return [e["hold"] for e in recorded(checkpoint)]
