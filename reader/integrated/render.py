"""Compose the two reviewed pages from shared sources and a single validated model library."""

import colorsys
import json
import re
from pathlib import Path

base = Path(__file__).resolve().parent


# Explicit template choices preserve the original portable export, including its whitespace.
# The active site implementation is normal JS. Only the legacy alternative is commented.
VARIANT = re.compile(r"/\*@(?P<mode>site|hybrid)\*/(.*?)/\*@classic:(.*?)@end\*/", re.S)


def javascript(source, *, site=False, hybrid=False):
    modes = {"site": site, "hybrid": hybrid}

    def select(match):
        for branch in match[2], match[3]:
            if any(token in branch for token in ("/*@site", "/*@hybrid", "/*@classic", "@end*/")):
                raise ValueError("Nested Reader variant")
        return match[2] if modes[match["mode"]] else match[3]

    result = VARIANT.sub(select, source)
    if any(marker in result for marker in ("/*@site", "/*@hybrid", "/*@classic", "@end*/")):
        raise ValueError("Malformed Reader variant")
    return result


def palette(ms):
    if len(ms) != 52 or len({m["id"] for m in ms}) != 52:
        raise ValueError("Expected 52 unique Reader models")
    colors = {}
    for i, m in enumerate(sorted(ms, key=lambda m: m["id"])):
        h = i * 0.61803398875 % 1

        def col(lightness):
            return "#%02x%02x%02x" % tuple(round(x * 255) for x in colorsys.hls_to_rgb(h, lightness, 0.67))

        colors[m["id"]] = list(map(col, [0.92, 0.73, 0.55, 0.29]))
    colors["deepseek-ai/DeepSeek-R1"] = ["#ffe8de", "#ffae92", "#f27655", "#ab3a22"]
    colors["moonshotai/Kimi-K2-Base"] = ["#d7f9ea", "#83deba", "#31b78c", "#057153"]
    if len({x[3] for x in colors.values()}) != 52:
        raise ValueError("Duplicate model colour")
    return "const palette52=" + json.dumps(colors) + ";"


def compare(data):
    ms = data["models"]

    def fields(obj, keys):
        return {key: obj.get(key) for key in keys.split()}

    def projection(m):
        row = fields(m, "id title publisher params cache context pub layers config menu_rank date")
        g = m["diagram"].get("graph")
        row["graph"] = None
        if g:
            sections = {}
            for key, section in g["sections"].items():
                if key.startswith("input"):
                    continue
                entry = fields(section, "label kind layer_type features marker")
                entry["features"] = section.get("features") or []
                entry["nodes"] = [
                    fields(node, "id n s op ic lane col from out attrs shape d optional") for node in section["nodes"]
                ]
                sections[key] = entry
            row["graph"] = {"layers": g["layers"], "template": g.get("layer"), "sections": sections}
        return row

    comparison = fields(data, "kinds icons")
    comparison["models"] = [projection(m) for m in ms]
    c = compare_page()
    c = c.replace("__DATA__", json.dumps(comparison, ensure_ascii=True).replace("<", "\\u003c"))
    return c


def reader_glyphs():
    """Isolate the compact Compare drawings and bind model values for one icon at a time."""
    diagram = base.parent / "diagram"

    def source(name):
        return javascript((diagram / name).read_text(), site=True)

    return "\n".join(
        [
            "const arr=(n,f)=>Array.from({length:n},(_,i)=>f(i)).join('');",
            "const {modelIcon,tile,color,pal,ice,teal,lapis,ochre,block}=(()=>{",
            """const paper='#fbfaf6',dash='stroke-dasharray="3 4"',compactIcon=true;""",
            source("draw.js"),
            source("glyph-kind.js"),
            source("glyph-palette.js"),
            "function modelIcon(p,kind,label){",
            source("glyph-icon.js"),
            source("glyph-graph-icon.js"),
            "return icon(kind,label)}",
            "return {modelIcon,tile,color,pal,ice,teal,lapis,ochre,block}})();",
        ]
    )


def compare_page():
    """Compare from its sources: page shell, the Reader's theme and glyphs, the shared modules and the page script."""
    page = (
        (base.parent / "compare" / "page.html")
        .read_text()
        .replace("__THEME__", (base.parent / "src" / "theme.css").read_text(), 1)
    )
    parts = [
        (base.parent / "diagram" / "block-facts.js").read_text(),
        reader_glyphs(),
        (base.parent / "diagram" / "architecture.js").read_text(),
        (base.parent / "diagram" / "drawings.js").read_text(),
        (base.parent / "compare" / "compare.js").read_text(),
    ]
    return page.replace("__SCRIPT__", "\n".join(parts), 1)
