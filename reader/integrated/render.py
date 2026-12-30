"""Compose the two reviewed pages from shared sources and a single validated model library."""

import colorsys
import json
import re
from pathlib import Path

base = Path(__file__).resolve().parent


# Explicit template choices preserve the original portable export, including its whitespace.
# The active site implementation is normal JS. Only the legacy alternative is commented.
VARIANT = re.compile(r"/\*@(?P<mode>site|hybrid|candidate)\*/(.*?)/\*@classic:(.*?)@end\*/", re.S)


def javascript(source, *, site=False, hybrid=False, candidate=False):
    # candidate: Reader code for mechanisms no approved model uses (e.g. indexed MLA), selected only in a build that
    # contains such a model (a version-2 spec added its layer kind); off, the output is exactly the reviewed text.
    modes = {"site": site, "hybrid": hybrid, "candidate": candidate}

    def select(match):
        for branch in match[2], match[3]:
            if any(token in branch for token in ("/*@site", "/*@hybrid", "/*@candidate", "/*@classic", "@end*/")):
                raise ValueError("Nested Reader variant")
        return match[2] if modes[match["mode"]] else match[3]

    result = VARIANT.sub(select, source)
    if any(marker in result for marker in ("/*@site", "/*@hybrid", "/*@candidate", "/*@classic", "@end*/")):
        raise ValueError("Malformed Reader variant")
    return result


PALETTE = base / "palette.json"


def shades(index, generator):
    """The four shades for a registry index: hue steps by the golden ratio, fixed saturation and lightness."""
    h = index * generator["hue_step"] % 1
    return [
        "#%02x%02x%02x" % tuple(round(x * 255) for x in colorsys.hls_to_rgb(h, lightness, generator["saturation"]))
        for lightness in generator["lightness"]
    ]


def model_colours(ids, registry=None):
    """Model ID -> four shades. Registered models keep their exact recorded colours whatever else is in the build.

    A model without an entry is a candidate: it takes the next free registry indices in ID order, never a retired
    or already used index, and the registry itself is not changed. Production membership requires registration.
    """
    registry = registry or json.loads(PALETTE.read_text())
    ids = list(ids)
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate Reader model")
    known = registry["models"]
    used = {e["index"] for e in known.values()} | set(registry.get("retired", {}).values())
    if len(used) != len(known) + len(registry.get("retired", {})):
        raise ValueError("Colour registry reuses an index")
    colours = {m: list(known[m]["palette"]) for m in ids if m in known}
    nxt = registry["next_index"]
    for m in sorted(set(ids) - set(known)):
        while nxt in used:
            nxt += 1
        colours[m] = shades(nxt, registry["generator"])
        used.add(nxt)
    if len({tuple(v) for v in colours.values()}) != len(colours) or len({v[3] for v in colours.values()}) != len(
        colours
    ):
        raise ValueError("Duplicate model colour")
    return {m: colours[m] for m in ids}


def palette(ms):
    return "const modelPalette=" + json.dumps(model_colours(sorted(m["id"] for m in ms))) + ";"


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
