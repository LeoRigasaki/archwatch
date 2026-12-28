"""Compare two built sites in Chrome. Run with the baseline and candidate site directories."""

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

# Compare the actual DOM, including SVG paths and labels. Keep work bounded to a single model per call.
READER = """i=>{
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
COMPARE = """i=>{
 const snapshots=[];
 const capture=()=>snapshots.push(document.querySelector('#app').innerHTML);
 openOverview(MS[i].id);capture();
 for(const j of [i,(i+1)%MS.length]){
  solo=null; A=MS[i]; B=MS[j];openSec=null;selStep=null;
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


def check(browser, dirs, name, width, script):
    pages = []
    errors = []
    for folder in dirs:
        p = browser.new_page(viewport={"width": width, "height": 900})
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.goto((folder / name).resolve().as_uri())
        p.evaluate("document.fonts.ready")
        pages.append(p)
    ids = [p.evaluate("D.models.map(m=>m.id)") for p in pages]
    assert ids[0] == ids[1] and len(set(ids[0])) == 52
    count = 0
    for i, mid in enumerate(ids[0]):
        pair = [
            p.evaluate(
                """async i=>{
         const values=("""
                + script
                + """)(i);
         const encoder=new TextEncoder();
         return Promise.all(values.map(async v=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',encoder.encode(v)))).join(',')))
        }""",
                i,
            )
            for p in pages
        ]
        assert not errors, errors
        assert pair[0] == pair[1], (name, width, mid, [j for j, (a, b) in enumerate(zip(*pair)) if a != b][:10])
        count += len(pair[0])
    print(name, width, len(ids[0]), "models,", count, "DOM comparisons", flush=True)
    for p in pages:
        p.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sites", type=Path, nargs=2)
    dirs = parser.parse_args().sites
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        for w in [1440, 390]:
            check(browser, dirs, "index.html", w, READER)
            check(browser, dirs, "compare.html", w, COMPARE)
