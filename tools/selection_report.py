"""Render a Model Selection V2 run: comparison report (JSON, Markdown), fact sheets and an offline preview.

Inputs: replay decisions, the run snapshot (pinned config text), hand-reviewed mappings
(build/selection/inputs/reviewed_mappings.yaml, applied wherever the same model, concept and document occur)
and an optional manual_review.yaml with editorial judgements. Reviewed mappings override automated leads in the
fact-sheet JSON, Markdown and HTML alike. Nothing is fetched; every external string is escaped in HTML.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections import Counter
from pathlib import Path

import yaml

from archwatch import calc, concepts, selection

ROOT = Path(__file__).resolve().parents[1]
REVIEWED = ROOT / "build/selection/inputs/reviewed_mappings.yaml"
LADDER = [
    ("A", "A · this branch's watcher"),
    ("A_main", "A_main · production main's watcher"),
    ("R", "R · V2 ranking of A's admitted pool"),
    ("E_eq", "E_eq · + V2 eligibility, A's inspection count"),
    ("E", "E · + full inspection budget"),
    ("D", "D · + corrected intake allocation"),
    ("C1", "C1 · + expanded feeds"),
    ("C2", "C2 · + editorial leads"),
]


def esc(value) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def config_line(raw: str | None, evidence_str: str) -> int | None:
    if not raw or not evidence_str or not evidence_str.startswith(("config:", "params.json")):
        return None
    key = re.split(r"[ /(+]", evidence_str.split(":", 1)[-1])[0].split(".")[-1].split("[")[0]
    for n, line in enumerate(raw.splitlines(), 1):
        if key and re.search(r'"' + re.escape(key) + r'"\s*:', line):
            return n
    return None


def load(run_dir: Path, variant: str | None):
    out_dir = run_dir / "variants" / variant if variant else run_dir
    replays = sorted(out_dir.glob("decisions-*.json"))
    if not replays:
        raise SystemExit("run `replay` first")
    decisions = [json.loads(p.read_text()) for p in replays]
    snap = json.loads((run_dir / "snapshot/snapshot.json").read_text())
    review = {}
    for path in (out_dir / "manual_review.yaml", run_dir / "manual_review.yaml"):
        if path.exists():
            review = yaml.safe_load(path.read_text()) or {}
            break
    reviewed = (yaml.safe_load(REVIEWED.read_text()) or {}).get("mappings", []) if REVIEWED.exists() else []
    return out_dir, decisions, [p.name for p in replays], snap, review, reviewed


def picks_of(d, key):
    if key == "A":
        return d["A"]["selected"], []
    if key == "A_main":
        m = d.get("A_main") or {}
        return m.get("selected") or [], []
    m = d["methods"].get(key)
    return (m["analysis"]["selected"], m["research"]["selected"]) if m else ([], [])


# ---------------------------------------------------------------- fact sheets


def apply_reviews(repo, rows, reviewed):
    """Hand-reviewed mappings override automated leads: confirmed rows gain the checked location, rejected leads
    are kept only as rejected, and confirmed mappings the automation missed are added."""
    mine = [m for m in reviewed if m["model"] == repo]
    by_concept = {}
    for m in mine:
        by_concept.setdefault(m["concept"], []).append(m)
    for row in rows:
        for m in by_concept.pop(row["id"], []):
            entry = {
                "document": m["document"],
                "relationship": m.get("relationship", "reviewed"),
                "section": m["location"],
                "link": m.get("link"),
                "status": f"manually {m['verdict']}",
                "polarity": m.get("polarity"),
                "note": m["note"],
            }
            if m["verdict"] == "confirmed":
                row["where_discussed"] = [entry] + [
                    w for w in row["where_discussed"] if w["status"].startswith("manually")
                ]
                row["verification"] = "report location manually verified"
            else:
                row["rejected_leads"] = row.get("rejected_leads", []) + [entry]
                row["where_discussed"] = [w for w in row["where_discussed"] if w.get("document") != m["document"]]
    reg = concepts.registry()
    for concept, ms in by_concept.items():
        for m in ms:
            if m["verdict"] != "confirmed":
                continue
            item = reg.get(concept, {})
            rows.append(
                {
                    "id": concept,
                    "title": item.get("title"),
                    "explanation": " ".join(str(item.get("summary", "")).split()),
                    "how_used": m.get("how_used") or m["note"],
                    "layers": m.get("layers", "see report"),
                    "evidence": [],
                    "where_discussed": [
                        {
                            "document": m["document"],
                            "relationship": m.get("relationship", "reviewed"),
                            "section": m["location"],
                            "link": m.get("link"),
                            "status": "manually confirmed",
                            "polarity": m.get("polarity"),
                            "note": m["note"],
                        }
                    ],
                    "association": "added by manual review (no config rule matched)",
                    "verification": "report location manually verified; config does not state it",
                }
            )
    return rows


def fact_sheet(repo, d, snap, selected_by, reviewed):
    reg = concepts.registry()
    insp = d["inspected"].get(repo, {})
    info = insp.get("info") or {}
    ext = insp.get("extraction") or {}
    values = ext.get("values") or {}
    a = d["assessments"].get(repo) or {}
    fp = a.get("fingerprint") or {}
    ev = d["evidence"].get(repo) or {}
    analysis = d["analysis"].get(repo) or {}
    raw = (snap["configs"].get(f"{repo}@{info.get('sha')}") or {}).get("raw")
    cfg_name = insp.get("config_file") or "config.json"
    base = f"https://huggingface.co/{repo}"
    pinned = f"{base}/blob/{info.get('sha')}/{cfg_name}" if info.get("sha") else None
    docs = {r["id"]: {**d["documents"].get(r["id"], {}), **r} for r in ev.get("reports", [])}
    claims = (ev.get("verification") or {}).get("claims", {})
    params = a.get("params") or {"source": "not assessed"}
    if analysis.get("params", {}).get("headline_total"):
        p = analysis["params"]
        active = p.get("active") or {}
        params = {
            "total": p["headline_total"],
            "active": active.get("active") if isinstance(active, dict) else None,
            "mtp": p.get("mtp"),
            "source": "safetensors headers counted by ArchWatch (weights.count via pipeline.analyze)",
        }
    card_params = (ev.get("verification") or {}).get("card_params") or {}
    try:
        cache = (
            calc.cache_model(values)
            if values.get("layer_type_counts") and fp.get("understood")
            else {"note": "not computed: config not fully understood or cache rule unqualified"}
        )
    except Exception as error:
        cache = {"note": f"cache rule not applicable: {type(error).__name__}"}
    rows = []
    for hit in a.get("concepts", []):
        item = reg.get(hit["key"], {})
        located = []
        for doc in docs.values():
            if not str(doc.get("relationship", "")).startswith(("exact", "family")):
                continue
            for m in doc.get("concepts", []):
                if m["concept"] == hit["key"]:
                    link = (doc.get("full_text_url") or doc.get("url") or "") + (
                        f"#{m['anchor']}" if m.get("anchor") else ""
                    )
                    located.append(
                        {
                            "document": doc["id"],
                            "relationship": doc.get("relationship"),
                            "section": m["section"],
                            "page": m.get("page"),
                            "figure_or_table": m.get("figure_or_table"),
                            "link": link,
                            "polarity": m.get("polarity"),
                            "status": m["status"],
                        }
                    )
        evid = [
            {
                "field": f,
                "value": values.get(f),
                "config_line": config_line(raw, (ext.get("evidence") or {}).get(f, "")),
                "claim_status": (claims.get(f) or {}).get("status", "not cross-checked"),
            }
            for f in hit["fields"]
        ]
        status = "config-stated (extractor)" + (
            ", verifier: " + ", ".join(sorted({e["claim_status"] for e in evid})) if evid else ""
        )
        rows.append(
            {
                "id": hit["key"],
                "title": item.get("title"),
                "explanation": " ".join(str(item.get("summary", "")).split()),
                "how_used": hit["scope"],
                "layers": sorted(
                    k
                    for k in (values.get("layer_type_counts") or {})
                    if selection.TOKEN_CONCEPTS.get(f"mixer:{k}") == hit["key"]
                )
                or "model-wide or not layer-specific",
                "evidence": evid,
                "where_discussed": located[:3],
                "association": "config rule match (model-specific); report locations are leads until reviewed",
                "verification": status,
            }
        )
    rows = apply_reviews(repo, rows, reviewed)
    near = a.get("nearest") or {}
    canonical = ev.get("canonical")
    open_items = list(ev.get("missing", []))
    open_items += [
        f"contradictory: {k} ({', '.join(c['sources'])})" for k, c in claims.items() if c["status"] == "contradictory"
    ]
    open_items += a.get("flags", []) + (fp.get("unknown") or [])
    ready = a.get("readiness") or {}
    return {
        "id": repo,
        "selected_by": selected_by,
        "overview": {
            "name": repo.split("/", 1)[1],
            "publisher": a.get("publisher") or repo.split("/")[0],
            "hub_created_at": info.get("created_at"),
            "release_date_note": "Hub repository creation date; an official announcement date is not captured",
            "hub_url": f"{base}/tree/{info.get('sha')}" if info.get("sha") else base,
            "revision": info.get("sha"),
            "base_model": info.get("base_model"),
            "relation": info.get("base_model_relation") or a.get("relation"),
            "closest_catalogued": near.get("id"),
            "canonical_source": canonical,
            "modalities": [
                x
                for x in [
                    "text",
                    "vision" if "modality:vision-encoder" in fp.get("tokens", {}) else None,
                    info.get("pipeline_tag"),
                ]
                if x
            ],
            "license": info.get("license"),
        },
        "why_selected": {
            "priority": a.get("priority"),
            "basis": a.get("priority_basis"),
            "evidence_confidence": a.get("confidence"),
            "analysis_readiness": ready.get("analysis"),
            "research_needed": ready.get("research_needed"),
            "publication_readiness": ready.get("publication"),
            "reasons": a.get("reasons", {}),
            "distinguishing": {
                "vs": near.get("id"),
                "adds": near.get("added"),
                "lacks": near.get("removed"),
                "dimension_changes": near.get("changed_dims"),
            },
        },
        "architecture": {
            "generation": values.get("generation_type")
            or "autoregressive decoder (no other generation type in config)",
            "decoder_type": values.get("decoder_type"),
            "params": params,
            "params_publisher_reported": {k: v.get("raw") for k, v in card_params.items()} or None,
            "schedule": fp.get("schedule"),
            "schedule_status": fp.get("schedule_status"),
            "understood": fp.get("understood"),
            "depth": fp.get("depth"),
            "mixers": values.get("layer_type_counts"),
            "attention": values.get("attention_type"),
            "heads": {
                "query": values.get("num_attention_heads"),
                "kv": values.get("num_kv_heads"),
                "head_dim": values.get("head_dim"),
            },
            "ffn": {
                "type": values.get("decoder_type"),
                "experts": values.get("moe_num_experts"),
                "active": values.get("moe_active_experts"),
                "shared": values.get("moe_shared_experts"),
            },
            "mechanism_tokens": fp.get("tokens"),
            "unmodelled_keys": fp.get("unconsumed_structural"),
            "context_length": values.get("context_length"),
            "cache": cache,
        },
        "concepts": rows,
        "card_mechanisms": ev.get("card_mechanisms", []),
        "comparison": {
            "closest": near.get("id"),
            "closest_status": near.get("status"),
            "similarity": near.get("similarity"),
            "shared": near.get("shared"),
            "differences": (near.get("added") or []) + (near.get("removed") or []),
            "dimension_changes": near.get("changed_dims"),
            "canonical_source": canonical,
            "unresolved": (fp.get("unknown") or [])
            + [f"unmodelled config key {k}" for k in (fp.get("unconsumed_structural") or [])[:8]],
        },
        "sources": {
            "model_card": f"{base}/blob/{info.get('sha')}/README.md" if info.get("sha") else None,
            "model_card_read": ev.get("readme_available"),
            "pinned_config": pinned,
            "custom_code": [f"{base}/blob/{info.get('sha')}/{f}" for f in fp.get("custom_code", [])],
            "documents": [
                {
                    k: doc.get(k)
                    for k in (
                        "id",
                        "title",
                        "version",
                        "relationship",
                        "found_by",
                        "format",
                        "url",
                        "full_text_url",
                        "sha256",
                        "error",
                        "kind",
                    )
                }
                | {
                    "sections": len(doc.get("sections", [])),
                    "affirmative_concepts": doc.get("affirmative_concepts"),
                    "leads": doc.get("leads"),
                }
                for doc in docs.values()
            ],
            "claims": claims,
            "verifier_mode": (ev.get("verification") or {}).get("mode"),
        },
        "capabilities": {
            "rows": ev.get("evaluations", []),
            "comparable": ev.get("capability"),
            "note": "publisher-reported card values as written; capability significance only from one table comparing named models on the same rows",
        },
        "efficiency": {
            "signals": a.get("reasons", {}).get("efficiency", []),
            "params": params,
            "measured": "no documented inference measurement captured",
        },
        "detailed_analysis": analysis or None,
        "review_status": {
            "open_items": open_items,
            "research_needed": ready.get("research_needed"),
            "publication": ready.get("publication"),
        },
    }


# ---------------------------------------------------------------- comparison


def summarize(decisions, names, snap, review, reviewed):
    d = decisions[-1]
    hashes = {n: x["decision_hash"] for n, x in zip(names, decisions)}
    ladder = []
    prev = None
    for key, title in LADDER:
        analysis, research = picks_of(d, key)
        m = d["methods"].get(key) if key in d["methods"] else None
        row = {"key": key, "title": title, "analysis": analysis, "research": research}
        if m:
            row.update(
                ledger=m["ledger"],
                shortfall=m["analysis"]["shortfall"],
                qualified=m["analysis"]["qualified"],
                research_qualified=m["research"]["qualified"],
                canonical_additions=m.get("canonical_additions"),
                substitutions=m.get("substitutions"),
                excluded=len(m["excluded"]),
                lookalikes=m.get("lookalikes"),
            )
        elif key == "A":
            row.update(
                ledger={
                    "workload": d["A"]["workload"],
                    "admitted": len(d["A"]["admitted"]),
                    "intake": len(d["A"]["intake"]),
                }
            )
        elif key == "A_main":
            am = d.get("A_main") or {}
            row.update(
                ledger={k: am.get(k) for k in ("metadata_calls", "config_calls", "listing_calls", "live_requests")},
                misses=len(am.get("misses", [])),
                error=am.get("error"),
                main_commit=am.get("main_commit"),
                followed=am.get("followed_publishers"),
            )
        if prev and key not in ("A_main",):
            base = prev
            row["vs_previous"] = {
                "from": base["key"],
                "added": [r for r in analysis if r not in base["analysis"]],
                "removed": [r for r in base["analysis"] if r not in analysis],
            }
        ladder.append(row)
        if key != "A_main":
            prev = row
    all_ids = {}
    for row in ladder:
        for r in row["analysis"]:
            all_ids.setdefault(r, []).append(f"{row['key']} (analysis)")
        for r in row["research"]:
            all_ids.setdefault(r, []).append(f"{row['key']} (research)")
    sheets = [fact_sheet(r, d, snap, all_ids[r], reviewed) for r in sorted(all_ids)]
    return {
        "captured_at": d["captured_at"],
        "baseline_head": snap["baseline_head"],
        "policy_version": d["policy_version"],
        "policy_hash": d["policy_hash"],
        "snapshot_hash": d["snapshot_hash"],
        "replay_hashes": hashes,
        "replays_identical": len(hashes) >= 2 and len(set(hashes.values())) == 1,
        "replay_misses": d.get("replay_misses", []),
        "ladder": ladder,
        "A": {k: d["A"][k] for k in ("admitted", "outcomes", "reasons", "discovery_errors")},
        "A_main": d.get("A_main"),
        "intake_D": d["intake_D"],
        "feed_value": d["feed_value"],
        "feed_notes": d["feed_notes"],
        "analysis": d["analysis"],
        "retrospective": d["retrospective"],
        "coverage_gaps": d["concept_coverage"]["gaps"],
        "documents": {
            k: {kk: v.get(kk) for kk in ("title", "version", "format", "url", "sha256", "error")}
            | {"sections": len(v.get("sections", []))}
            for k, v in d["documents"].items()
        },
        "excluded": {k: (v or {}).get("excluded", {}) for k, v in d["methods"].items()},
        "cost": {
            "hub_capture": snap.get("source_log"),
            "evidence_capture": {
                k: (v if isinstance(v, int) else len(v)) for k, v in (snap.get("evidence_log") or {}).items()
            },
            "capture_seconds": snap.get("capture_seconds"),
            "analysis_seconds": {r: (v or {}).get("seconds") for r, v in d["analysis"].items()},
        },
        "catalog_counts": dict(Counter(s for i in d["catalog"].values() for s in i["status"])),
        "sheets": sheets,
        "review": review,
        "reviewed_mappings": [m for m in reviewed if m["model"] in all_ids],
    }


# ---------------------------------------------------------------- markdown


def sheet_markdown(s):
    o, w, ar, c = s["overview"], s["why_selected"], s["architecture"], s["comparison"]
    p = ar["params"]
    lines = [
        f"# {o['name']}",
        "",
        f"*Selected by: {', '.join(s['selected_by'])}. Experimental fact sheet; automated report locations are research leads until reviewed.*",
        "",
        "## Model overview",
    ]
    lines += [
        f"- Publisher: {o['publisher']}",
        f"- Hub: {o['hub_url']}",
        f"- Revision: `{o['revision']}`",
        f"- Hub created: {o['hub_created_at']} ({o['release_date_note']})",
        f"- Base / relation: {o['base_model'] or '—'} / {o['relation'] or '—'}",
        f"- Closest catalogued: {o['closest_catalogued'] or '—'}",
        f"- Canonical source: {o['canonical_source'] or '—'}",
        f"- Modalities: {', '.join(o['modalities'])}",
        f"- License: {o['license'] or 'not captured'}",
    ]
    lines += [
        "",
        "## Why this model was selected",
        f"- Priority **{w['priority']}**: {w['basis']}",
        f"- Evidence confidence: {w['evidence_confidence']}",
        f"- Analysis readiness: {w['analysis_readiness']} {('— ' + '; '.join(w['research_needed'])) if w['research_needed'] else ''}",
        f"- Publication readiness: {'; '.join(w['publication_readiness'] or [])}",
    ]
    lines += [f"- {selection.REASON_TITLES[k]}: {'; '.join(v)}" for k, v in w["reasons"].items()]
    lines += [
        "",
        "## Architecture",
        f"- Parameters: total {p.get('total') or 'unavailable'}, active {p.get('active') or '—'} — {p.get('source')}",
    ]
    if ar["params_publisher_reported"]:
        lines.append(f"- Publisher-reported (card): {ar['params_publisher_reported']}")
    lines += [
        f"- Schedule ({ar['schedule_status']}, fully understood: {ar['understood']}): "
        + ", ".join(f"{b['repeat']}× [{' + '.join(b['pattern'])}]" for b in (ar["schedule"] or [])),
        f"- Depth: {ar['depth']}",
        f"- Attention: {ar['attention']} {ar['heads']}; FFN {ar['ffn']}; context {ar['context_length']}",
        f"- Mechanism tokens: {', '.join(ar['mechanism_tokens'] or {})}",
        f"- Unmodelled config keys: {', '.join(ar['unmodelled_keys'] or []) or '—'}",
    ]
    lines += ["", "## Related concepts"]
    for r in s["concepts"]:
        loc = (
            "; ".join(
                f"{x['document']} — {x['section']}{(' p.' + str(x['page'])) if x.get('page') else ''}{(' ' + x['figure_or_table']) if x.get('figure_or_table') else ''} [{x.get('polarity') or ''}; {x['status']}]"
                for x in r["where_discussed"]
            )
            or "no reviewed or affirmative report location"
        )
        lines.append(
            f"- `{r['id']}` {r['title']}: {r['how_used']} Layers: {r['layers']}. Evidence: "
            + (
                ", ".join(
                    f"{e['field']}={e['value']} (line {e['config_line']}, {e['claim_status']})" for e in r["evidence"]
                )
                or "—"
            )
            + f". Where discussed: {loc}. Status: {r['verification']}."
        )
        for x in r.get("rejected_leads", []):
            lines.append(f"  - rejected lead: {x['document']} {x['section']} — {x['note']}")
    lines += [
        f"- Card states (publisher-reported): {m['concept']} [{m['polarity']}] in {m['where']}"
        for m in s["card_mechanisms"]
        if m["polarity"] == "affirmative"
    ]
    lines += [
        "",
        "## Architectural comparison",
        f"- Closest: {c['closest']} (similarity {c['similarity']}); shared {', '.join(c['shared'] or [])}; differences {', '.join(c['differences']) or 'dimensions only'}",
        f"- Unresolved: {'; '.join(c['unresolved']) or '—'}",
    ]
    lines += [
        "",
        "## Technical reports and primary sources",
        f"- Model card: {s['sources']['model_card']}",
        f"- Pinned configuration: {s['sources']['pinned_config']}",
    ]
    lines += [
        f"- {x.get('title') or x['id']} {x.get('version') or ''} — {x.get('relationship')}; affirmative: {x.get('affirmative_concepts')}; {x.get('url')}"
        for x in s["sources"]["documents"]
    ] or ["- No technical report linked or retrievable (recorded, not assumed)"]
    cap = s["capabilities"]["comparable"] or {}
    lines += [
        "",
        "## Capabilities and evaluations",
        f"- {s['capabilities']['note']}",
        f"- Comparable evidence: {cap.get('summary', '—')}",
    ]
    lines += ["", "## Detailed analysis (existing pipeline)"]
    da = s["detailed_analysis"]
    lines += [
        f"- {k}: {v}"
        for k, v in (da or {}).items()
        if k in ("outcome", "publication", "reader", "review_queue", "params", "reason")
    ] or ["- not in the analysis shortlist"]
    lines += ["", "## Review status"] + [f"- {i}" for i in s["review_status"]["open_items"]]
    return "\n".join(lines) + "\n"


def markdown(s):
    out = [
        f"# Model Selection V2.1 comparison ({s['captured_at']})",
        "",
        f"- Policy `{s['policy_version']}` `{s['policy_hash'][:12]}`; snapshot `{s['snapshot_hash'][:16]}`; replays "
        + ", ".join(f"{k} `{v[:12]}`" for k, v in s["replay_hashes"].items())
        + f" → {'identical' if s['replays_identical'] else 'DIFFERENT'}; offline misses {len(s['replay_misses'])}",
        "",
    ]
    out += [
        "## Method ladder",
        "",
        "| method | analysis queue (5 processing picks) | research queue | change vs previous |",
        "|---|---|---|---|",
    ]
    for r in s["ladder"]:
        vs = r.get("vs_previous") or {}
        out.append(
            f"| {r['title']} | {', '.join(r['analysis']) or '—'} | {', '.join(r['research']) or '—'} | +{vs.get('added', [])} −{vs.get('removed', [])} |"
        )
    out += ["", "## Detailed analysis on the shortlist"] + [
        f"- `{k}`: {v.get('outcome')}; {v.get('publication')}; {v.get('reader')}; params {((v.get('params') or {}).get('headline_total'))}"
        for k, v in s["analysis"].items()
    ]
    out += ["", "## Feed value"] + [f"- {k}: {v}" for k, v in s["feed_value"].items()]
    rv = s.get("review") or {}
    if rv.get("recommendation"):
        out += ["", "## Recommendation", rv["recommendation"].strip()]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- html

CSS = """
:root{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#62605a;--line:#e3e0d8;--card:#fff;--acc:#2f5d8a;--ok:#2e7d4f;--warn:#9a5d10;--bad:#a33a3a}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--fg:#ecebe6;--mut:#a3a199;--line:#33322e;--card:#1c1c1a;--acc:#8ab4dc;--ok:#7fc29b;--warn:#e0b26b;--bad:#e08a8a}}
*{box-sizing:border-box}a{color:var(--acc)}body{margin:0;font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;background:var(--bg);color:var(--fg)}
header,main{max-width:1200px;margin:auto;padding:16px;overflow-wrap:break-word}td code,td a{overflow-wrap:anywhere}th{white-space:nowrap}
h1{font-size:1.35rem;margin:.2rem 0}h2{font-size:1.15rem;border-bottom:1px solid var(--line);padding-bottom:4px}h3{font-size:1rem;margin:.9rem 0 .3rem}
.meta{color:var(--mut);font-size:.85rem}nav{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);z-index:2}
nav div{max-width:1200px;margin:auto;padding:8px 16px;display:flex;gap:10px;flex-wrap:wrap;align-items:center}nav a{text-decoration:none;font-size:.9rem}
input[type=search]{flex:1;min-width:180px;padding:7px 10px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg)}
section{margin:22px 0}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;min-width:0}.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.88rem}th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}th{color:var(--mut);font-weight:600}
code{font-size:.85em}.chip{display:inline-block;border:1px solid var(--line);border-radius:999px;padding:0 8px;margin:2px;font-size:.78rem}
.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}.mut{color:var(--mut)}details{margin:8px 0}summary{cursor:pointer;font-weight:600}
.sched{display:flex;flex-wrap:wrap;gap:3px}.sched span{font-size:.75rem;border-radius:4px;padding:1px 6px;background:var(--line)}.hidden{display:none}
@media (max-width:600px){body{font-size:14px}th,td{padding:5px}}
"""
JS = """const q=document.getElementById('q');q.addEventListener('input',()=>{const t=q.value.toLowerCase().trim();
document.querySelectorAll('[data-search]').forEach(e=>e.classList.toggle('hidden',!!t&&!e.dataset.search.includes(t)));});"""


def table(headers, rows):
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    return (
        "<div class='scroll'><table><tr>"
        + head
        + "</tr>"
        + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
        + "</table></div>"
    )


def link(url, text=None):
    return f"<a href='{esc(url)}'>{esc(text or url)}</a>" if url else "—"


def anchor(repo):
    return link(f"#sheet-{repo.replace('/', '__')}", repo)


def sheet_html(s):
    o, w, ar, c, src = s["overview"], s["why_selected"], s["architecture"], s["comparison"], s["sources"]
    p = ar["params"]
    search = " ".join([s["id"], *s["selected_by"], *(ar["mechanism_tokens"] or {}), *w["reasons"]]).lower()
    sched = (
        "".join(f"<span>{esc(b['repeat'])}× {esc(' + '.join(b['pattern']))}</span>" for b in (ar["schedule"] or []))
        or f"<span class='warn'>schedule {esc(ar['schedule_status'])}</span>"
    )
    reasons = (
        "".join(
            f"<li><b>{esc(selection.REASON_TITLES[k])}</b>: {esc('; '.join(v))}</li>" for k, v in w["reasons"].items()
        )
        or "<li class='mut'>none</li>"
    )
    crow = []
    for r in s["concepts"]:
        where = (
            "<br>".join(
                (link(x.get("link"), x["section"]) if x.get("link") else esc(x["section"]))
                + (f" · p.{esc(x['page'])}" if x.get("page") else "")
                + (f" · {esc(x['figure_or_table'])}" if x.get("figure_or_table") else "")
                + f"<br><span class='meta'>{esc(x['document'])} — {esc(x.get('relationship'))}; statement: {esc(x.get('polarity') or '—')}; <b class='{'ok' if 'manually confirmed' in x['status'] else 'warn'}'>{esc(x['status'])}</b></span>"
                for x in r["where_discussed"]
            )
            or "<span class='mut'>no reviewed or affirmative location</span>"
        )
        where += "".join(
            f"<br><span class='bad'>rejected lead: {esc(x['document'])} {esc(x['section'])} — {esc(x['note'])}</span>"
            for x in r.get("rejected_leads", [])
        )
        evid = (
            "<br>".join(
                f"<code>{esc(e['field'])}={esc(json.dumps(e['value']) if not isinstance(e['value'], str) else e['value'])}</code> "
                + (
                    link(src["pinned_config"] + f"#L{e['config_line']}", f"line {e['config_line']}")
                    if e["config_line"] and src["pinned_config"]
                    else ""
                )
                + f" <span class='meta'>{esc(e['claim_status'])}</span>"
                for e in r["evidence"]
            )
            or "<span class='mut'>—</span>"
        )
        crow.append(
            [
                f"<code>{esc(r['id'])}</code><br><span class='meta'>{esc(r['title'])}</span>",
                esc(r["explanation"]),
                esc(r["how_used"]) + f"<br><span class='meta'>layers: {esc(r['layers'])}</span>",
                evid,
                where,
                esc(r["verification"]),
            ]
        )
    docs = (
        "".join(
            f"<li>{link(x.get('url'), x.get('title') or x['id'])} {esc(x.get('version') or '')} — <b class='{'ok' if str(x.get('relationship')).startswith('exact') else 'warn'}'>{esc(x.get('relationship'))}</b> <span class='meta'>({esc(x.get('format') or x.get('error'))}; {esc(x.get('found_by'))}; affirmative concepts {esc(x.get('affirmative_concepts'))})</span></li>"
            for x in src["documents"]
        )
        or "<li class='warn'>No technical report, official page or reference implementation linked or retrievable (recorded, not assumed).</li>"
    )
    claims = (
        table(
            ["field", "status", "sources"],
            [
                [
                    f"<code>{esc(k)}</code>",
                    f"<span class='{'ok' if v['status'] == 'verified' else 'bad' if v['status'] == 'contradictory' else 'mut'}'>{esc(v['status'])}</span>",
                    esc(", ".join(v["sources"])),
                ]
                for k, v in sorted(src["claims"].items())
            ],
        )
        if src["claims"]
        else "<p class='mut'>verifier not run</p>"
    )
    cap = s["capabilities"]["comparable"] or {}
    evals = (
        table(
            ["benchmark", "columns", "values", "setup"],
            [
                [
                    esc(r["benchmark"]),
                    esc(" | ".join(r["columns"])),
                    esc(" | ".join(r["values"])),
                    esc(", ".join(r["setup_hints"]) or "not stated"),
                ]
                for r in s["capabilities"]["rows"][:15]
            ],
        )
        if s["capabilities"]["rows"]
        else "<p class='mut'>No evaluation table in the card.</p>"
    )
    da = s["detailed_analysis"]
    da_html = (
        table(
            ["check", "result"],
            [
                [esc(k), esc(json.dumps(v) if not isinstance(v, str) else v)]
                for k, v in da.items()
                if k in ("outcome", "publication", "reader", "review_queue", "params", "reason", "hold")
            ],
        )
        if da
        else "<p class='mut'>Not in the detailed-analysis shortlist.</p>"
    )
    mech = "".join(
        f"<span class='chip'>{esc(m['concept'])} · {esc(m['polarity'])}</span>" for m in s["card_mechanisms"]
    )
    return f"""<details class='card' id='sheet-{esc(s["id"].replace("/", "__"))}' data-search="{esc(search)}"><summary>{esc(s["id"])} <span class='meta'>{esc(w["priority"])} · {esc(w["analysis_readiness"])} · {esc(", ".join(s["selected_by"]))}</span></summary>
<h3>Model overview</h3><p>{link(o["hub_url"], o["name"])} · {esc(o["publisher"])} · revision <code>{esc((o["revision"] or "")[:12])}</code> · Hub created {esc((o["hub_created_at"] or "")[:10])} <span class='meta'>({esc(o["release_date_note"])})</span><br>base {esc(o["base_model"] or "—")} ({esc(o["relation"] or "no derivative relation")}) · closest catalogued {esc(o["closest_catalogued"] or "—")} · canonical source {esc(o["canonical_source"] or "—")} · modalities {esc(", ".join(o["modalities"]))} · license {esc(o["license"] or "not captured")}</p>
<h3>Why this model was selected</h3><p>Priority <b>{esc(w["priority"])}</b>: {esc(w["basis"])}<br>Evidence confidence <b>{esc(w["evidence_confidence"])}</b> · Analysis readiness <b>{esc(w["analysis_readiness"])}</b> {esc("(" + "; ".join(w["research_needed"]) + ")" if w["research_needed"] else "")}<br>Publication readiness: {esc("; ".join(w["publication_readiness"] or []))}</p><ul>{reasons}</ul>
<h3>Architecture</h3><div class='sched'>{sched}</div><p>Parameters: <b>{esc(p.get("total") or "unavailable")}</b> total, {esc(p.get("active") or "—")} active <span class='meta'>({esc(p.get("source"))})</span>{("<br>Publisher-reported: " + esc(ar["params_publisher_reported"])) if ar["params_publisher_reported"] else ""}<br>
generation {esc(ar["generation"])} · decoder {esc(ar["decoder_type"])} · depth {esc(ar["depth"])} · attention {esc(ar["attention"])} {esc(ar["heads"])} · FFN {esc(ar["ffn"])} · context {esc(ar["context_length"])} · fully understood {esc(ar["understood"])}</p>
<p>{" ".join(f"<span class='chip'>{esc(t)}</span>" for t in (ar["mechanism_tokens"] or {}))}</p><p class='meta'>Unmodelled config keys: {esc(", ".join(ar["unmodelled_keys"] or []) or "—")}</p>
<h3>Related concepts</h3>{table(["concept", "mechanism", "how this model uses it", "model-specific evidence", "where it is discussed", "verification"], crow) if crow else "<p class='mut'>none</p>"}<p class='meta'>Publisher card mechanisms: {mech or "—"}</p>
<h3>Architectural comparison</h3><p>Closest: <code>{esc(c["closest"])}</code> ({esc(", ".join(c["closest_status"] or []))}, similarity {esc(c["similarity"])}). Shared {esc(", ".join(c["shared"] or []))}. Differences {esc(", ".join(c["differences"]) or "dimensions only")}. Canonical source: {esc(c["canonical_source"] or "—")}.<br>Unresolved: {esc("; ".join(c["unresolved"]) or "—")}</p>
<h3>Technical reports and primary sources</h3><ul><li>Model card {link(src["model_card"])}</li><li>Pinned configuration {link(src["pinned_config"])}</li>{"".join(f"<li>Code {link(u)}</li>" for u in src["custom_code"])}{docs}</ul>
<h3>Verifier claims (config · card · code; {esc(src["verifier_mode"] or "—")})</h3>{claims}
<h3>Capabilities</h3><p class='meta'>{esc(s["capabilities"]["note"])}. Comparable evidence: {esc(cap.get("summary", "—"))}</p>{evals}
<h3>Detailed analysis (existing pipeline, safetensors headers)</h3>{da_html}
<h3>Review status</h3><ul>{"".join(f"<li>{esc(i)}</li>" for i in s["review_status"]["open_items"])}</ul></details>"""


def vs_cell(vs):
    if not vs:
        return "—"
    rows = [f"<span class='ok'>+ {esc(x)}</span>" for x in vs["added"]] + [
        f"<span class='bad'>− {esc(x)}</span>" for x in vs["removed"]
    ]
    return "<br>".join(rows or ["no change"]) + f"<br><span class='meta'>vs {esc(vs['from'])}</span>"


def ledger_cell(ledger):
    if not isinstance(ledger, dict):
        return "—"
    used = ledger.get("used", ledger)
    extra = (
        f"<br><span class='meta'>{esc(ledger['candidates_assessed'])} candidates assessed</span>"
        if "candidates_assessed" in ledger
        else ""
    )
    return f"<code>{esc(json.dumps(used, sort_keys=True))}</code>{extra}"


def render_html(s):
    lad = table(
        ["method", "analysis queue (processing picks)", "research queue", "vs previous", "ledger"],
        [
            [
                esc(r["title"]),
                "<br>".join(anchor(x) for x in r["analysis"]) or "<span class='mut'>—</span>",
                "<br>".join(anchor(x) for x in r["research"]) or "<span class='mut'>—</span>",
                vs_cell(r.get("vs_previous")),
                ledger_cell(r.get("ledger")),
            ]
            for r in s["ladder"]
        ],
    )
    ana = table(
        ["model", "outcome", "publication gate", "Reader", "params (headers)", "review queue", "seconds"],
        [
            [
                anchor(k),
                esc(v.get("outcome")),
                esc(v.get("publication") or v.get("reason")),
                esc(v.get("reader")),
                esc((v.get("params") or {}).get("headline_total")),
                esc(", ".join(v.get("review_queue") or [])),
                esc(v.get("seconds")),
            ]
            for k, v in s["analysis"].items()
        ],
    )
    feeds = table(
        ["feed", "requests", "new candidates", "eligible", "qualified", "selected"],
        [
            [
                esc(k),
                esc(v["requests"]),
                esc(v["new_candidates"]),
                esc(v["eligible"]),
                esc(v["qualified"]),
                esc(", ".join(v["selected"]) or "—"),
            ]
            for k, v in s["feed_value"].items()
        ],
    )
    am = s.get("A_main") or {}
    main_html = f"<p>main commit <code>{esc(am.get('main_commit'))}</code>; followed publishers {esc(am.get('followed_publishers'))}; picks {esc(am.get('selected'))}; misses {esc(len(am.get('misses', [])))}; {esc(am.get('error') or '')}</p>"
    retro = s["retrospective"]
    leg = retro.get("legacy") or {}
    cases = table(
        ["case", "kind", "V2 priority", "readiness", "basis / exclusion", "legacy outcome"],
        [
            [
                f"<code>{esc(c['id'])}</code>",
                esc(c["kind"]),
                esc(c.get("priority", "—")),
                esc((c.get("readiness") or {}).get("analysis")),
                esc(c.get("basis") or c.get("excluded") or c.get("catalogued") or ""),
                esc(leg.get("outcomes", {}).get(c["id"], "not discovered"))
                + (" · top 5" if c["id"] in leg.get("selected", []) else ""),
            ]
            for c in retro["cases"]
        ],
    )
    var = table(
        ["pair", "verified identical", "similar structure", "only first", "only second", "dims"],
        [
            [
                f"<code>{esc(v['a'])}</code> → <code>{esc(v['b'])}</code>",
                esc(v.get("verified_identical", v.get("result"))),
                esc(v.get("similar_structure")),
                esc(", ".join(v.get("only_a", []))),
                esc(", ".join(v.get("only_b", []))),
                f"<code>{esc(json.dumps(v.get('dims', {})))}</code>",
            ]
            for v in retro["variants"]
        ],
    )
    hist = table(
        ["catalogued model", "created", "priority", "readiness", "basis"],
        [
            [
                f"<code>{esc(h['id'])}</code>",
                esc(str(h["created_at"])[:10]),
                esc(h["priority"]),
                esc(h["readiness"]),
                esc(h["basis"]),
            ]
            for h in retro["history"]
        ],
    )
    rv = s.get("review") or {}
    judg = (
        table(
            ["model", "judgement", "useful"],
            [
                [f"<code>{esc(j['id'])}</code>", esc(j["judgement"]), esc(j.get("useful"))]
                for j in rv.get("judgements", [])
            ],
        )
        if rv.get("judgements")
        else ""
    )
    maps = (
        table(
            ["verdict", "model", "concept", "document", "location", "statement", "note"],
            [
                [
                    f"<b class='{'ok' if m['verdict'] == 'confirmed' else 'bad'}'>{esc(m['verdict'])}</b>",
                    f"<code>{esc(m['model'])}</code>",
                    esc(m["concept"]),
                    esc(m["document"]),
                    esc(m["location"]),
                    esc(m.get("polarity")),
                    esc(m["note"]),
                ]
                for m in s["reviewed_mappings"]
            ],
        )
        if s["reviewed_mappings"]
        else ""
    )
    rec = (
        (
            "<div class='card'><h3>Recommendation</h3><p>"
            + esc(rv["recommendation"].strip()).replace("\n\n", "</p><p>")
            + "</p></div>"
        )
        if rv.get("recommendation")
        else ""
    )
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>ArchWatch · Model Selection V2.1</title><style>{CSS}</style></head><body>
<header><h1>Model Selection V2.1 — corrected comparison</h1><div class='meta'>Captured {esc(s["captured_at"])} · baseline <code>{esc(s["baseline_head"][:12])}</code> · policy {esc(s["policy_version"])} <code>{esc(s["policy_hash"][:12])}</code> · snapshot <code>{esc(s["snapshot_hash"][:12])}</code> · replays {esc(", ".join(f"{k}={v[:10]}" for k, v in s["replay_hashes"].items()))} <b class='{"ok" if s["replays_identical"] else "bad"}'>{"identical" if s["replays_identical"] else "NOT identical"}</b> · offline misses {len(s["replay_misses"])}</div>
<p class='meta'>Priority (significance), evidence confidence and readiness are separate. Parameter counts come only from safetensors headers (existing counter) or the publisher's card. Report locations are research leads until manually reviewed.</p></header>
<nav><div><a href='#ladder'>Method ladder</a><a href='#analysis'>Detailed analysis</a><a href='#feeds'>Feeds</a><a href='#main'>Production main</a><a href='#retro'>Retrospective</a><a href='#review'>Review</a><a href='#sheets'>Fact sheets</a><input id='q' type='search' placeholder='Filter…' aria-label='Filter'></div></nav>
<main>
<section id='ladder'><h2>Method ladder (each step changes one thing)</h2>{lad}<p class='meta'>Corrected intake: {esc(len(s["intake_D"]["revisits"]))} revisits, {esc(len(s["intake_D"]["new"]))} new releases, {esc(len(s["intake_D"]["dropped_new"]))} new releases still beyond the cap.</p></section>
<section id='analysis'><h2>Detailed analysis on the shortlist (pipeline.analyze, safetensors headers)</h2>{ana}</section>
<section id='feeds'><h2>Feed value</h2>{feeds}<p class='meta'>{esc("; ".join(s["feed_notes"]) or "")}</p></section>
<section id='main'><h2>Production main's watcher</h2>{main_html}</section>
<section id='retro'><h2>Retrospective</h2><h3>Cases: V2 vs legacy gates</h3>{cases}<h3>Variants</h3>{var}<h3>Catalogued models judged against the catalog before them</h3>{hist}</section>
<section id='review'><h2>Manual review (applied to fact sheets)</h2>{maps}{judg}{rec}</section>
<section id='sheets'><h2>Fact sheets ({len(s["sheets"])})</h2>{"".join(sheet_html(x) for x in s["sheets"])}</section>
</main><script>{JS}</script></body></html>"""


def build_report(run_dir: Path, variant: str | None = None):
    out_dir, decisions, names, snap, review, reviewed = load(run_dir, variant)
    s = summarize(decisions, names, snap, review, reviewed)
    sheets_dir = out_dir / "factsheets"
    sheets_dir.mkdir(exist_ok=True)
    for sheet in s["sheets"]:
        stem = sheet["id"].replace("/", "__")
        (sheets_dir / f"{stem}.json").write_text(json.dumps(sheet, indent=1, sort_keys=True, default=str))
        (sheets_dir / f"{stem}.md").write_text(sheet_markdown(sheet))
    (out_dir / "report.json").write_text(json.dumps(s, indent=1, sort_keys=True, default=str))
    (out_dir / "report.md").write_text(markdown(s))
    page = render_html(s)
    (out_dir / "preview.html").write_text(page)
    print(
        json.dumps(
            {
                "report": str(out_dir / "report.md"),
                "preview": str(out_dir / "preview.html"),
                "factsheets": str(sheets_dir),
                "preview_sha256": hashlib.sha256(page.encode()).hexdigest(),
                "replays_identical": s["replays_identical"],
            },
            indent=1,
        )
    )
