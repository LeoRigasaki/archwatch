"""Compare is assembled from its sources and the Reader's own files; it never carries a copy of Reader code."""

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DIAGRAM = ROOT / "reader/diagram"
SOURCES = {
    "page": ROOT / "reader/compare/page.html",
    "compare": ROOT / "reader/compare/compare.js",
    "architecture": DIAGRAM / "architecture.js",
    "facts": DIAGRAM / "block-facts.js",
    "drawings": DIAGRAM / "drawings.js",
}
SHARED = ("architecture", "drawings", "facts")
# Compare page state: the shared modules must not depend on it, so the Reader overview can use them as they are.
PAGE_STATE = {"A", "B", "solo", "tab", "render", "openSec", "selStep", "custOpen", "onlyDiff", "facts", "bits", "tok"}


def render():
    spec = importlib.util.spec_from_file_location("integrated_render", ROOT / "reader/integrated/render.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def code(text):
    """Source with comments and string literals blanked: names in prose, markup or captions are not references."""
    text = re.sub(r"(?m)^\s*//.*$", "", text)
    return re.sub(r"'(?:[^'\\\n]|\\.)*'", lambda m: " " * len(m.group(0)), text)


def top_level_names(text):
    names = []
    for line in text.splitlines():
        if m := re.match(r"function\s+([A-Za-z_$][\w$]*)", line):
            names.append(m.group(1))
        elif m := re.match(r"(?:const|let)\s+([A-Za-z_$][\w$]*)\s*=", line):
            names.append(m.group(1))
    return names


def test_sources_carry_no_copy_of_reader_code():
    for name, path in SOURCES.items():
        text = path.read_text()
        for marker in ("function block(", "const tile=", "function icon(", "@font-face", "const shade="):
            assert marker not in text, (name, marker)
    assert not (ROOT / "reader/integrated/compare.html").exists()


def test_assembly_reads_the_live_reader_files():
    page = render().compare_page()
    assert (DIAGRAM / "draw.js").read_text() in page
    for part in ("kind", "palette", "icon", "graph-icon"):
        assert render().javascript((DIAGRAM / f"glyph-{part}.js").read_text(), site=True).strip() in page
    assert (ROOT / "reader/src/theme.css").read_text() in page
    for name in ("compare", *SHARED):
        assert SOURCES[name].read_text() in page
    assert "__SCRIPT__" not in page and "__THEME__" not in page
    assert page.count("__DATA__") == 1


def test_shared_modules_do_not_read_compare_state():
    for name in SHARED:
        used = set(re.findall(r"(?<![\w.$])[A-Za-z_$][\w$]*", code(SOURCES[name].read_text())))
        assert not used & PAGE_STATE, (name, sorted(used & PAGE_STATE))


def test_every_top_level_declaration_is_used():
    texts = {name: SOURCES[name].read_text() for name in ("compare", *SHARED)}
    everything = "\n".join(texts.values()) + SOURCES["page"].read_text()
    everything += (DIAGRAM / "app.js").read_text() + (DIAGRAM / "glyph-icon.js").read_text()
    for name, text in texts.items():
        for decl in top_level_names(text):
            uses = len(re.findall(r"(?<![\w$])" + re.escape(decl) + r"(?![\w$])", everything))
            assert uses > 1, (name, decl)


def test_site_choices_preserve_portable_source_and_reject_broken_slots():
    select = render().javascript
    source = "a/*@site*/b/*@classic:c@end*/d"
    assert select(source, site=True) == "abd"
    assert select(source) == "acd"
    for broken in [source[:-8], source.replace("b", "/*@site*/"), "/*@classic:oops@end*/"]:
        with pytest.raises(ValueError):
            select(broken)


def test_compare_does_not_set_global_model_or_stub_reader_helpers():
    script = render().reader_glyphs()
    assert "function modelIcon(p,kind,label)" in script
    assert "let p=" not in script
    assert "p={" not in SOURCES["drawings"].read_text()
    for name in ("mgText", "mgVision", "unified", "globalKV", "kvCount"):
        assert f"{name}=()=>" not in script
