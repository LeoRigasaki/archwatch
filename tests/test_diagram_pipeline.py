import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
from archwatch import diagram_checks, diagram_spec  # noqa: E402


def test_glm_rejected_svg_fails_dimensions_connect():
    root = diagram_checks.parse((ROOT / "tests/fixtures/diagrams/glm-4-9b-0414-rejected.svg").read_text())
    assert diagram_checks.svg_dimension_problems(root) == [
        'ffn: "down: Linear 13696 -> 4096" takes 13696 but is fed 27392'
    ]


@pytest.mark.parametrize("svg", sorted((ROOT / "diagrams/generated").glob("*.svg")), ids=lambda p: p.stem)
def test_every_approved_diagram_passes_dimensions_connect(svg):
    assert diagram_checks.svg_dimension_problems(diagram_checks.parse(svg.read_text())) == []


def test_split_and_multiply_explain_width_changes_and_per_head_norms_keep_width():
    nodes = {
        "in": "input (4096)",
        "gu": "gate_up: Linear 4096 -> 27392",
        "split": "split: 2 x 13696",
        "act": "SiLU",
        "mul": "multiply",
        "down": "down: Linear 13696 -> 4096",
        "out": "output (4096)",
    }
    edges = [
        ("in", "gu"),
        ("gu", "split"),
        ("split", "act"),
        ("act", "mul"),
        ("split", "mul"),
        ("mul", "down"),
        ("down", "out"),
    ]
    assert diagram_checks.dimension_problems(nodes, edges) == []
    bad = dict(nodes, split="split: 2 x 12000")
    assert diagram_checks.dimension_problems(bad, edges)[0].startswith('"split: 2 x 12000" splits 24000 but is fed')
    heads = {
        "in": "input (1152)",
        "q": "q: Linear 1152 -> 1024",
        "n": "q norm (256)",
        "o": "output projection: 1024 -> 1152",
    }
    assert diagram_checks.dimension_problems(heads, [("in", "q"), ("q", "n"), ("n", "o")]) == []


def test_fused_gate_up_specs_draw_an_explicit_split():
    spec = diagram_spec.build_spec(json.loads((ROOT / "data/models/zai-org__GLM-4-9B-0414.json").read_text()))
    ffn = next(p for k, p in spec["zoom_panels"].items() if "ffn" in k)
    labels = [n["label"] for n in ffn["nodes"]]
    assert "gate_up: Linear 4096 -> 27392" in labels and "split: 2 x 13696" in labels and "multiply" in labels
    assert diagram_checks.spec_dimension_problems(spec) == []


def test_v2_template_shows_exact_vocabulary_and_title_rounding_v1_is_unchanged():
    record = json.loads((ROOT / "data/models/deepseek-ai__DeepSeek-V2-Lite.json").read_text())
    v1, v2 = diagram_spec.build_spec(record, "v1"), diagram_spec.build_spec(record, "v2")
    assert diagram_spec.CURRENT_TEMPLATE == "v2"
    assert v1["model"]["summary_line"].startswith("16B parameters") and "Vocabulary: 100K" in diagram_spec.dump(
        v1, record
    )
    assert v2["model"]["summary_line"].startswith("15.7B parameters") and v2["model"]["title_label"].endswith("(15.7B)")
    assert "Vocabulary: 102,400" in diagram_spec.dump(v2, record) and "100K" not in v2["model"]["vocabulary"]


def test_gpt_oss_router_named_mlp_router_builds_a_spec_with_its_expert_count():
    from archwatch import diagram_checks, diagram_spec

    record = json.loads((ROOT / "data/models/openai__gpt-oss-20b.json").read_text())
    spec = diagram_spec.build_spec(record, diagram_spec.CURRENT_TEMPLATE)
    spec = spec if isinstance(spec, dict) else yaml.safe_load(spec)
    labels = [n["label"] for n in spec["zoom_panels"]["moe"]["nodes"]]
    assert "router: 32 experts, top 4" in labels and "4 experts: 2880 -> 2880 -> 2880" in labels
    assert diagram_checks.spec_dimension_problems(spec) == []
