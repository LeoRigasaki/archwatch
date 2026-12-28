"""Apply the reviewed V2 presentation to the qualification bundle and derive Compare from its graph records."""

import colorsys
import json
import re
from pathlib import Path

base = Path(__file__).resolve().parent


def render(s):
    data = json.loads(s.split("const D=", 1)[1].splitlines()[0].rstrip(";"))
    ms = data["models"]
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
    palette = "const palette52=" + json.dumps(colors) + ";"

    def sub(a, b):
        nonlocal s
        if a not in s:
            raise ValueError(f"Missing Reader template anchor: {a}")
        s = s.replace(a, b, 1)

    sub(
        "let scene,restoring",
        (base / "layout.js").read_text() + (base / "panel.js").read_text() + "let scene,restoring",
    )
    sub("  [...scene.examples.values()].map(exampleMarkup).join('')", "  '';study()")
    sub("for(let [key,d] of scene.examples){", "for(let [key,d] of []){")
    sub("const d=scene.examples.get(n.v.entry?n.parents.at(-1):n.v.id);", "const d=null;")
    s = s.replace("y+=d.h+6", "y+=0").replace("if(d.item.y===", "if(false&&d.item.y===")
    sub(
        "const pageable=v.tier<2&&!nodes[0].entry;",
        """const pageable=v.tier<2&&!nodes[0].entry;
 if(pageable&&v.tier===0&&groups[v.root]?.n>1){
 const q=groups[v.root],n=nodes.find(a=>route.includes(a.id))||nodes.find(a=>openings.has(a.id))||nodes[0];
 v.title=range(q.start,q.end)+' · '+q.n+'× · '+(hasRepeat(q)?n.label:'Layer '+(n.i+1));
 nodes=[n];v.total=1
 }""",
    )
    sub(
        "function activate(key){",
        """function activate(key){
 if(scene.points.get(key)?.v.root!=null){
 const q=groups[scene.points.get(key).v.root];
 if(q&&q.n>1&&!openings.has(key)){if(hasRepeat(q)){openPath([key,repKey(q.start)]);draw(null,repKey(q.start))}else jump(q.start);return}
 }""",
    )
    sub(
        "let caption=txt(side",
        """if(q&&!mgVision()){
 title=q.period===1?(q.n+'× '+(isMoE(q.start)?'MoE':'Dense')):q.n+'× block';
 desc=range(q.start,q.end)+(q.period===1?' · '+compact(name(p.layer_types[q.start])):' · '+q.period+' layers')
 }else if(!q&&!trace&&!mgVision()&&p.vocab_size&&['head','embed'].includes(id))desc=(id==='head'?[p.hidden_size,p.vocab_size]:[p.vocab_size,p.hidden_size]).map(fmt).join(' → ');
 let caption=txt(side""",
    )
    sub("title.length<7)?23:16", "title.length<7)?17:16")
    sub("width/460", "width/495")

    sub(
        "let controlX=offset;",
        """if(q&&numbered()){
 const dense=q.start<p.dense_layers;
 const side2=side>0?'start':'end';
 caption+=mono(side*(offset+13),35,p.num_attention_heads+' heads',blue,side2,12);
 const tx=-side*85,align=side>0?'end':'start';
 caption+=txt(tx,-9,dense?'SwiGLU':'8 of '+p.moe_num_experts,14,ink,align,false,600)
 +mono(tx,10,dense?'18,432 wide':'+ 1 shared',blue,align,12)
 +mono(tx,27,dense?'':'2,048 wide',blue,align,12)
 }
 let controlX=offset;""",
    )
    sub(
        "target(-216,-42,432,84)+drawing+caption+plus+",
        "target(-216,-42,432,84)+drawing+caption+(q&&numbered()?group(-side*105,0,plus):plus)+",
    )
    sub(
        "items.push({label,pic:icon(k),kind:k",
        "items.push({label,sub:numbered()?(a===1?p.num_attention_heads+' heads':a===2?(isMoE(i)?'8 + 1 shared':'18,432'):k==='norm'?'7,168':''):'',pic:icon(k),kind:k",
    )

    sub(
        "function chunking(){",
        palette
        + """
function signature(i){
 const row=rec.graph?.layers[i];
 return JSON.stringify([p.layer_types[i],isMoE(i),row])
}
function chunking(){""",
    )
    sub("p.layer_types.map((k,i)=>k+isMoE(i))", "p.layer_types.map((k,i)=>signature(i))")
    sub("p.model_type==='lfm3'?alignedGroups(p.layer_types,'full_attention'):", "")
    sub("color(p.layer_types[start+j])[3]", "mgVision()?color(p.layer_types[start+j])[3]:palette52[rec.id]")
    sub("offset=109,c=hot||major?blue:ink", "offset=109,c=q&&!mgVision()?palette52[rec.id][3]:hot||major?blue:ink")
    sub(
        "if(q&&numbered()){",
        """if(q&&!numbered()&&!mgVision()){
 const tx=-side*85,align=side>0?'end':'start';
 let seq=[];
 for(let j=q.start;j<q.start+q.period;j++){
 let label=compact(name(p.layer_types[j]));
 if(seq.at(-1)?.label===label)seq.at(-1).n++;else seq.push({label,n:1})
 }
 let labels=q.period===1?[fmt(p.hidden_size)+' wide',feed(q.start)]:seq.map(x=>(x.n>1?x.n+'× ':'')+x.label);
 if(labels.length>3)labels=[q.period+' layers',fmt(p.hidden_size)+' wide'];
 labels.forEach((l,j)=>caption+=txt(tx,5+(j-(labels.length-1)/2)*16,esc(l),Math.min(13,190/l.length),c,align,false,550))
 }
 if(q&&numbered()){""",
    )
    sub("(q&&numbered()?group", "(q&&!mgVision()?group")
    sub("q.n+'× '+(isMoE(q.start)?'MoE':'Dense')", "q.n+'× '+(isMoE(q.start)?'MoE':'layer'+(q.n===1?'':'s'))")
    sub(
        "page==='rank'?'current':'');",
        """page==='rank'?'current':'')+btn('Compare',"location.href='compare.html#a='+encodeURIComponent(m().id)");""",
    )
    sub(
        "if(!location.hash)openModel",
        """if(params.has('rank'))return rankPage();
 if(!location.hash)openModel""",
    )
    sub(
        "panel();resetView()",
        """host.dataset.groups=JSON.stringify(groups);
 panel();resetView()""",
    )
    sub(
        "clearFocus();selectedLayer=i;openPath([...ancestry(i),layerKey(i)])",
        "clearFocus();openings.clear();selectedLayer=i;openPath([...ancestry(i),layerKey(i)])",
    )
    sub(
        "</head>",
        """<style>
@media(max-width:540px){header .top{display:flex;justify-content:space-between;gap:3px}header .brand{font-size:0!important;gap:0}header .brand svg{width:26px}header #nav{gap:3px}header #nav button{padding:4px;font-size:12px}header .grow{display:none}}
</style></head>""",
    )
    sub("q.n+'× block'", "q.n+' × '+q.period")
    sub(
        "q.n+'× '+(isMoE(q.start)?'MoE':'layer'+(q.n===1?'':'s'))",
        "q.n+(isMoE(q.start)?'× MoE':q.n===1?' layer':' layers')",
    )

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
    return s, c


def reader_glyphs():
    """The Reader's own glyph code, read from reader/diagram so Compare never carries a copy.

    draw.js, the layer-kind constants from core.js, icon() from app.js and graph.js's override of it run in their own
    scope; the stubs answer the few Reader globals that icon() consults."""
    diagram = base.parent / "diagram"
    app, core, graph = [(diagram / name).read_text() for name in ("app.js", "core.js", "graph.js")]
    start = app.index("function icon(k,label=''){")
    icon = app[start : app.index("\nfunction stack(", start)]
    constants = "\n".join(line for line in core.splitlines() if re.match(r"const (QD|C|shade|color)=", line))
    override = graph[graph.index("icon=(base=>function(k,label=''){") : graph.index("})(icon);") + len("})(icon);")]
    names = "icon,tile,color,pal,ice,teal,lapis,ochre,block"
    rule = "// " + "-" * 111
    return "\n".join(
        [
            "",
            "// ---- The Reader's glyph code, verbatim (reader/diagram: draw.js, core.js constants, icon() from app.js) "
            + "-" * 12,
            "const arr=(n,f)=>Array.from({length:n},(_,i)=>f(i)).join('');",
            "let p={};const paper='#fbfaf6',dash='stroke-dasharray=\"3 4\"',mgText=()=>false,mgVision=()=>false,"
            + "unified=()=>false,globalKV=()=>false,kvCount=()=>p.num_kv_heads;",
            "const {" + names + "}=(()=>{",
            (diagram / "draw.js").read_text(),
            constants,
            icon,
            override,
            "return {" + names + "}})();",
            rule,
            "",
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
        reader_glyphs(),
        (base.parent / "diagram" / "architecture.js").read_text(),
        (base.parent / "diagram" / "drawings.js").read_text(),
        (base.parent / "compare" / "compare.js").read_text(),
    ]
    return page.replace("__SCRIPT__", "\n".join(parts), 1)
