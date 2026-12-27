"""Profile text bound to structured fields.

Admission writes the profile of a graph-described model as templates whose numbers are placeholders ({name} or
{name|raw}); the compiler renders them from the verified architecture and the compiled cache. A template may not
contain a digit outside a placeholder, so no number in a profile can be typed by hand or drift from its field.
"""

import re

from graph import BYTES_PER_CACHE_VALUE, render

TEXT_FIELDS = ("intro", "use", "risk", "reason", "tools", "input")
LITERAL_DIGIT = re.compile(r"\d")
PLACEHOLDER = re.compile(r"\{[^{}]*\}")


class ProfileError(ValueError):
    pass


def environment(p, cache):
    """Values a profile may cite: scalar architecture fields, derived layer positions, cache bytes per token."""
    env = {k: v for k, v in p.items() if type(v) in (int, float, str, bool)}
    dense = p.get("dense_layers") or 0
    env.update(
        last_dense_layer=dense,  # 1-based index of the last dense layer
        moe_first_layer=dense + 1,
        cache_bits=8 * BYTES_PER_CACHE_VALUE,
        sliding_layers=(p.get("layer_type_counts") or {}).get("sliding_attention"),
        global_layers=(p.get("layer_type_counts") or {}).get("full_attention"),
        expanded_values_per_layer=p["num_attention_heads"] * (p["head_dim"] + p["v_head_dim"])
        if {"num_attention_heads", "head_dim", "v_head_dim"} <= p.keys()
        else None,
    )
    env.update({f"cache_{rep}": grow for rep, grow in cache.items()})
    return {k: v for k, v in env.items() if v is not None}


def check(template, where):
    for k, text in template.items():
        if k not in TEXT_FIELDS:
            raise ProfileError(f"{where}: unknown profile field {k!r}")
        if m := LITERAL_DIGIT.search(PLACEHOLDER.sub("", text)):
            raise ProfileError(
                f"{where}: profile.{k} has a literal number at {text[max(0, m.start() - 20) : m.end() + 20]!r}; use a field placeholder"
            )


def render_profile(template, p, cache, where):
    check(template, where)
    env = environment(p, cache)
    return {k: render(v, env, f"{where} profile.{k}") for k, v in template.items()}
