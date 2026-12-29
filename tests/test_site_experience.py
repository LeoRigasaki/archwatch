"""Public downloads, guide membership and real user flows retain the publication boundary."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

from test_browser_console import chrome, server  # noqa: F401
from test_site import builder

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "build/reference"


def test_guide_membership_and_downloads_use_only_published_models():
    site = builder()
    published, held, _ = site.inventory()
    exports = {p.stem: json.loads(p.read_text()) for p in (SITE / "data/models").glob("*.json")}
    assert set(exports) == {stem for stem, _, _ in published.values()}
    for stem, rec, pub in published.values():
        data = exports[stem]
        assert data["published"] == pub
        assert set(data["evidence"]) <= set(pub)
        assert "facts" not in data and "candidates" not in json.dumps(data)
        for evidence in data["evidence"].values():
            assert all(rec["source_commit"] in url for url in evidence["sources"])
        for key in site.concept_keys(pub):
            guide = (SITE / "concepts" / (key + ".html")).read_text()
            assert f"../models/{stem}.html" in guide
    for repo in held:
        assert repo.replace("/", "__") not in exports
    gqa = (SITE / "concepts/gqa.html").read_text()
    assert "DeepSeek-V2-Lite.html" not in gqa  # MLA is not GQA despite having head counts
    assert "DeepSeek-V2-Lite.html" in (SITE / "concepts/mla.html").read_text()


def test_feed_uses_analysis_times_and_contains_only_published_models():
    site = builder()
    published, _, _ = site.inventory()
    items = ET.parse(SITE / "feed.xml").findall("./channel/item")
    assert len(items) == len(published)
    assert {item.findtext("title") for item in items} == {rec["id"].split("/")[-1] for _, rec, _ in published.values()}
    for item in items:
        assert item.findtext("pubDate") and item.findtext("guid").split("#")[-1] in {
            rec["source_commit"] for _, rec, _ in published.values()
        }
