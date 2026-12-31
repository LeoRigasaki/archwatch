"""Build a non-publishable, offline visit explorer from checked evidence and a correction."""

import html
import json
import sys
from pathlib import Path

import arch_generate
import inkling_review
import yaml


def export(packet, exchange, out):
    out.mkdir(parents=True, exist_ok=True)
    trace = arch_generate.main(packet, out / "trace.json", analysis=True)
    # Read the serialized trace so the review uses the same representation as offline replay.
    trace = json.loads((out / "trace.json").read_bytes())
    review = inkling_review.review(exchange, trace)
    doc = {
        "format": "visit-review-v1",
        "checkpoint": trace["checkpoint"],
        "release": False,
        "inputs": {k: v["sha256"] for k, v in json.loads((exchange / "inputs.json").read_bytes()).items()},
        "response": inkling_review.sha((exchange / "response.json").read_bytes()),
        "trace": trace,
        "correction": review,
    }
    path = out / "candidate.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    render(yaml.safe_load(path.read_bytes()), out / "index.html")
    print(len(review["merged_nodes"]), review["issues"])


def render(doc, path):
    esc = html.escape
    trace = doc["trace"]
    parts = [
        """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>ArchWatch · Visit review</title><style>
body{background:#10181e;color:#e9f3f3;max-width:960px;margin:auto;padding:4vw;font:16px/1.55 system-ui;overflow-wrap:anywhere}
small,summary{color:#82e4c0}h1,h2{line-height:1.2}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(87px,1fr));gap:6px}
button,details,article{background:#1b2c37;border:1px solid #385564;color:inherit;border-radius:9px;padding:12px;margin-bottom:5px}
button{cursor:pointer;font:inherit}button[aria-pressed=true]{background:#87e8c1;color:#10181e}summary{cursor:pointer}
input{padding:10px;width:90%;font:inherit}a{color:#a8deff}</style>
<small>ARCHWATCH / LOCAL REVIEW • UNAPPROVED</small>""",
        f"<h1>{esc(doc['checkpoint'].split('@')[0])}</h1>",
    ]
    p = trace["parameters"]
    parts.append(
        f"<p>{p['main']:,} main parameters · {p['mtp']:,} separate draft parameters</p><h2>Decoder visits</h2>Zero-based. Select a visit to inspect its inputs and storage.<section>"
    )
    for r in trace["visits"]:
        parts.append(f"<button>V{r['visit']}<br>L{r['layer']} · P{r['ordinal']}</button>")
    parts.append("</section>")
    for r in trace["visits"]:
        spec = trace["cache"]["layers"][r["layer"]]
        msg = r.get("message")
        text = f"Hidden input ← {r['hidden']} · Block history {r['blocks']} · MLP history {r['mlp_blocks']}"
        if msg:
            text += f"<br>Messages ← previous blocks {msg['blocks']} and final visit {msg['final']}"
        text += f"<br>Cache slot {r['cache']} · KV retention {spec['kv']['limit'] or 'full context'} · {sum(v['bytes'] for v in spec['conv'].values()):,} convolution bytes"
        parts.append(f"<article hidden>{text}</article>")
    review = doc["correction"]
    parts.append(
        "<h2>Open checks</h2>"
        + esc(" · ".join(review["issues"] + review["unknowns"]))
        + '<h2>Proposed operations</h2><input placeholder="Filter by operation or source" aria-label="Filter operations">'
    )
    for n in review["merged_nodes"]:
        parts.append(
            f"<details><summary>{esc(n['id'])} · {esc(n['component'])}</summary>{esc(n['operation'])}<br>Inputs ← {esc(', '.join(n['inputs']))}<br>{esc(n['output_shape'])} · {esc(n['source'])} lines {n['start_line']}–{n['end_line']}</details>"
        )
    parts.append("""<script>
const buttons=document.querySelectorAll("button"), panels=document.querySelectorAll("article");
buttons.forEach((b,i)=>b.onclick=()=>buttons.forEach((x,j)=>{x.setAttribute("aria-pressed",i===j);panels[j].hidden=i!==j}));buttons[0].click();
document.querySelector("input").oninput=e=>document.querySelectorAll("details").forEach(d=>d.hidden=!d.textContent.toLowerCase().includes(e.target.value.toLowerCase()))
</script>""")
    path.write_text("".join(parts))


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
