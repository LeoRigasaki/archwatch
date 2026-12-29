"""Compare two built sites in Chrome. Run with the baseline and candidate site directories."""

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

# Compare the actual DOM, including SVG paths and labels. Keep work bounded to a single model per call.
READER = """id=>{
 const i=M.findIndex(m=>m.id===id);
 const snapshots=[];
 openModel(i,'Overview');
 snapshots.push(main.innerHTML);
 openModel(i,'Architecture');
 const host=document.querySelector('#diagram'), root=host.shadowRoot;
 const capture=()=>snapshots.push(root.querySelector('#world').innerHTML,root.querySelector('#learn').innerHTML);
 snapshots.push(host.dataset.model,host.dataset.groups,main.innerHTML);
 capture();
 const n=M[i].pub.num_layers;
 for(const index of [0,n-1]){host.api.jump(index);capture()}
 return snapshots
}"""
COMPARE = """([id,other])=>{
 const snapshots=[];
 const capture=()=>snapshots.push(document.querySelector('#app').innerHTML);
 const a=MS.find(m=>m.id===id);
 openOverview(id);capture();
 for(const b of [a,MS.find(m=>m.id===other)]){
  solo=null; A=a; B=b;openSec=null;selStep=null;
  for(onlyDiff of [false,true]){
   for(tab of ['overview','architecture','memory','customize']){
    bits='rel';tok=8192;facts=PRESETS['Quick look'].slice();
    render();capture();
    if(tab==='architecture'){
     const buttons=[...document.querySelectorAll('.bsec')];
     for(const btn of buttons){
      btn.click();capture();openSec=null;selStep=null;
     }
    }
    if(tab==='customize')for(const preset of Object.values(PRESETS)){facts=preset.slice();render();capture()}
    if(tab==='memory')for(bits of [16,8,4]){tok=32768;render();capture()}
   }
  }
 }
 return snapshots
}"""


def check(browser, dirs, name, width, script, removed=()):
    pages = []
    errors = []
    for folder in dirs:
        p = browser.new_page(viewport={"width": width, "height": 900})
        p.on("pageerror", lambda e: errors.append(str(e)))
        page = folder / name
        if name == "index.html" and (folder / "reader.html").exists():
            page = folder / "reader.html"
        p.goto(page.resolve().as_uri())
        p.evaluate("document.fonts.ready")
        pages.append(p)
    ids = [p.evaluate("D.models.map(m=>m.id)") for p in pages]
    assert all(len(set(x)) == len(x) for x in ids)
    # A membership change is allowed only as the exact, named removal; every retained model is compared by ID.
    assert set(ids[0]) - set(ids[1]) == set(removed) and set(ids[1]) <= set(ids[0]), "unexpected membership change"
    retained = ids[1]
    if not removed:
        assert ids[0] == ids[1]
    count = 0
    for i, mid in enumerate(retained):
        arg = mid if script is READER else [mid, retained[(i + 1) % len(retained)]]
        pair = [
            p.evaluate(
                """async i=>{
         const values=("""
                + script
                + """)(i);
         const encoder=new TextEncoder();
         return Promise.all(values.map(async v=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',encoder.encode(v)))).join(',')))
        }""",
                arg,
            )
            for p in pages
        ]
        assert not errors, errors
        assert pair[0] == pair[1], (name, width, mid, [j for j, (a, b) in enumerate(zip(*pair)) if a != b][:10])
        count += len(pair[0])
    print(name, width, len(retained), "models,", count, "DOM comparisons", flush=True)
    for p in pages:
        p.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sites", type=Path, nargs=2)
    parser.add_argument("--removed", nargs="*", default=[], help="exact IDs present only in the first site")
    args = parser.parse_args()
    dirs = args.sites
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        for w in [1440, 390]:
            check(browser, dirs, "index.html", w, READER, args.removed)
            check(browser, dirs, "compare.html", w, COMPARE, args.removed)
