"""Package the public routes around the reviewed Reader and Compare builds."""

import json
import re
import shutil
from html import escape
from pathlib import Path

import reference_pages as ref

from integrated.render import model_colours

WEB = Path(__file__).resolve().parents[1] / "reader/web"
ORIGIN = ref.settings()["site_url"].rstrip("/")
FEATURED = [
    "Qwen/Qwen3-Next-80B-A3B-Instruct",
    "deepseek-ai/DeepSeek-R1",
    "meta-llama/Meta-Llama-3-8B-Instruct",
    "openai/gpt-oss-20b",
    "zai-org/GLM-4.7-Flash",
    "microsoft/phi-2",
]
ICONS = {
    "Thinking Machines Lab": "thinkingmachines",
    "Moonshot AI": "kimi",
    "Z.ai": "zai",
    "Liquid AI": "liquid",
    "Mistral AI": "mistral",
    "Alibaba Qwen": "qwen",
}


def finder(data):
    colors = model_colours(m["id"] for m in data["models"])
    rows, icons = [], {}
    for m in data["models"]:
        p = m["publisher"]
        pub = m["pub"]
        icons[p] = data["icons"][ICONS.get(p, p.lower())]
        rows.append(
            dict(
                id=m["id"],
                name=m["title"],
                p=p,
                a=pub["attention_type"],
                b=pub["params_total"],
                l=pub["num_layers"],
                k="MoE" if pub.get("moe_num_experts") else "Dense",
                types=list(dict.fromkeys(m["layers"])),
                c=colors[m["id"]],
            )
        )
    return f"const models={json.dumps(rows)};const icons={json.dumps(icons)};"


def shell(title, body):
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)} · ArchWatch</title><link rel="icon" href="/favicon.svg">
<link rel="stylesheet" href="/type.css"><link rel="stylesheet" href="/style.css">
<link rel="stylesheet" href="/pages.css">
<header class="webnav"><a href="/">ArchWatch</a><a href="/models">Models</a>
<a href="/rankings">Rankings</a><a href="/compare">Compare</a><a href="/concepts">Concepts</a></header>
{body}
<footer class="webnav"><a href="/about">About</a><a href="/sitemap">Site map</a>
<a href="/feed.xml">Analysis feed</a><a href="https://github.com/LeoRigasaki/archwatch">GitHub ↗</a></footer>
<script src="/guides.js"></script></html>"""


def publish(source, site):
    raw = (source / "index.html").read_text()
    data = json.JSONDecoder().raw_decode(raw.split("const D=", 1)[1])[0]
    models = data["models"]
    paths = {m["id"]: "/models/" + m["id"].lower() for m in models}
    if len(set(paths.values())) != len(models):
        raise ValueError("Ambiguous public model path")
    site.mkdir(exist_ok=True)
    shutil.copyfile(source / "index.html", site / "reader.html")
    shutil.copyfile(source / "compare.html", site / "compare.html")
    for name in ("type.css", "finder.js", "models.html", "pages.css", "guides.js"):
        shutil.copyfile(WEB / name, site / name)
    lookup = {m["id"]: m for m in models}
    picks = []
    for mid in FEATURED:
        m = lookup[mid]
        publisher = m["publisher"]
        logo = data["icons"][ICONS.get(publisher, publisher.lower())]
        svg = (WEB / "illustrations" / (mid.replace("/", "__") + ".svg")).read_text()
        if f'aria-label="{mid} architecture"' not in svg:
            raise ValueError(f"Wrong homepage illustration for {mid}")
        picks.append(
            dict(
                id=mid,
                title=m["title"],
                logo=f'<img src="{logo}" alt="">',
                size=f"{m['pub']['params_total'] / 1e9:.1f}B",
                svg=svg,
            )
        )
    (site / "features.js").write_text("const picks=" + json.dumps(picks) + ";")
    (site / "catalog.js").write_text(finder(data))
    (site / "index.html").write_text((WEB / "index.html").read_text().replace("{{count}}", str(len(models))))
    published, _, _ = ref.inventory()
    (site / "feed.xml").write_text(ref.analysis_feed(published))
    (site / "style.css").write_text(ref.CSS)
    shutil.copyfile(ref.CODE / "reference_assets/favicon.svg", site / "favicon.svg")
    (site / "models").mkdir(exist_ok=True)
    for stem, record, _ in published.values():
        url = paths[record["id"]]
        (site / "models" / (stem + ".html")).write_text(
            f'<meta name="robots" content="noindex"><meta http-equiv="refresh" content="0;url={url}"><a href="{url}">Open model</a>'
        )
    (site / "data").mkdir(exist_ok=True)
    (site / "data/concepts.json").write_text(
        json.dumps({"schema_version": "archwatch-concept-registry/1", "concepts": ref.concepts()})
    )
    figures = site / "concepts/figures"
    figures.mkdir(parents=True, exist_ok=True)
    for key, lesson in ref.lessons().items():
        (figures / f"{key}.svg").write_text(ref.concept_diagrams.render(key, lesson))
    guides = {}
    for name, content in ref.guide_pages(published).items():
        title = content.split("<title>")[1].split(" · ")[0]
        body = "<main" + content.split("<main", 1)[1].split("</main>", 1)[0] + "</main>"
        body = (
            body.replace("../concepts/index.html", "/concepts")
            .replace("../data/", "/data/")
            .replace('"figures/', '"/concepts/figures/')
        )
        body = re.sub(
            r'href="\.\./models/([^"]+)\.html(?:#[^"]*)?"', lambda m: f'href="{paths[m[1].replace("__", "/")]}"', body
        )
        body = re.sub(r'href="([a-z0-9-]+)\.html"', r'href="/concepts/\1"', body)
        body = body.replace("../review/index.html", "/about").replace(
            "Inspect the review queue", "How verification works"
        )
        if name != "index.html":
            guides["/concepts/" + Path(name).stem] = title
        (site / "concepts" / name).write_text(shell(title, body))
    (site / "about.html").write_text(shell("About", (WEB / "about.html").read_text()))
    groups = {
        "Explore": {
            "/": "Home",
            "/models": "Find a model",
            "/compare": "Compare",
            "/rankings": "Rankings",
            "/concepts": "Concepts",
            "/about": "About",
            "/sitemap": "Site map",
        },
        "Models": {paths[m["id"]]: m["title"] for m in models},
        "Concepts": guides,
    }
    links = '<main class="wrap info"><h1>Site map</h1>'
    urls = []
    for label, group in groups.items():
        links += f"<h2>{label}</h2><ul>"
        for path, text in sorted(group.items()):
            urls.append(f"<url><loc>{ORIGIN}{escape(path)}</loc></url>")
            links += f'<li><a href="{escape(path)}">{escape(text)}</a></li>'
        links += "</ul>"
    (site / "sitemap.html").write_text(shell("Site map", links + "</main>"))
    (site / "sitemap.xml").write_text(
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">' + "\n".join(urls) + "</urlset>"
    )
    (site / "robots.txt").write_text(f"User-agent: *\nAllow: /\nSitemap: {ORIGIN}/sitemap.xml\n")
