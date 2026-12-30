// Shared renderer for graph-described models (graph spec v1, docs/reader-graph-spec.md). Included by build.py
// only when a catalog contains a model with a compiled `graph`, so other Readers are byte-identical. Every node,
// wire, label, dimension, lane, caption, example and citation comes from rec.graph, which reader/graph.py
// compiles from catalog/mechanisms.yaml and the model's verified record. Nothing here names a model or family.
const graphOf=()=>rec?.graph;
const graphSection=(i,a)=>graphOf()?.sections[graphOf().layers[i]?.[a-1]];

// ---------------------------------------------------------------------------------------------------------
// Lane layout. Parts carry {lane, col, from}; wires follow `from` only and carry data-edge="source→target".
// Routing: same lane → straight; other lane → along the source lane to the boundary before the target, then
// vertically; track → along a fractional lane; down/up → the same column. Boundaries never hold a glyph.
const graphLaned=v=>!!graphOf()&&!!v.children&&openings.has(v.id);
measureNode=(base=>function(v,limit=1080,route=[]){
 if(!graphLaned(v))return base(v,limit,route);
 const kids=v.children(),nodes=kids.nodes;
 if(!nodes.length||!nodes.every(n=>n.entry?.lane!=null))return base(v,limit,route);
 v.w=limit;v.expanded=true;v.graphLanes=true;
 const slim=limit<560,pad=slim?4:16,margin=slim?7:18;
 v.total=v.count=nodes.length;v.paged=false;v.start=0;
 v.nodes=nodes.map(n=>measureNode(n,limit-2*pad,route));
 v.example=prepareExample(v);
 v.example.w=Math.min(544,limit-2*pad);
 v.example.h=v.example.w<340?348:v.example.w<440?330:305;
 // Named inputs may enter on a lane no part occupies (e.g. a per-layer input): that lane is laid out too.
 const used=new Set(nodes.flatMap(n=>(n.entry.from||[]).map(e=>e.n).filter(x=>x.startsWith('in:')).map(x=>x.slice(3))));
 const inLanes=Object.entries(kids.inputs||{}).filter(([k])=>used.has(k)).map(([,x])=>x.lane||0);
 const cols=Math.max(...nodes.map(n=>n.entry.col))+1,lanes=Math.max(...nodes.map(n=>n.entry.lane),...inLanes)+1;
 v.w=Math.min(limit,Math.max(326,cols*158+2*margin+(slim?0:72),v.example.w+2*pad));
 // A left gutter holds the section-input label on wide screens.
 const gutter=!slim&&kids.inLabel?72:0,dx=(v.w-2*margin-gutter)/cols,s=Math.min(1,(dx-12)/115),labelY=Math.round(27*s+21),caps=kids.captions||[];
 let y=44;const ys=[];
 for(let l=0;l<lanes;l++){y+=caps[l]?76:60;ys.push(y);y+=labelY+34}
 for(const c of v.nodes){
  c.dx=dx;c.x=-v.w/2+margin+gutter+dx*(c.entry.col+.5);c.y=ys[c.entry.lane];
  c.s=c.kind==='add'?Math.max(.78,s):s;c.socket=(c.kind==='add'?17:54)*c.s;c.labelY=labelY
 }
 v.rows=ys.map((y,l)=>({nodes:v.nodes.filter(c=>c.entry.lane===l).sort((a,b)=>a.entry.col-b.entry.col),y,skips:[],parts:true}));
 v.grid={dx,margin:margin+gutter,ys,captions:caps,inLane:kids.inLane||0,inLabel:kids.inLabel||'',inputs:kids.inputs||{}};
 v.rowBottom=ys.at(-1)+labelY+28;y=v.rowBottom;
/*@site*/ const d=v.example;d.x=-d.w/2;d.y=y+4;
/*@classic: const d=v.example;d.x=-d.w/2;d.y=y+4;y+=d.h+6;
@end*/ // An expanded part (a reusable sub-mechanism, e.g. one encoder layer) opens below, as in every other region.
 for(const c of v.nodes)if(c.expanded){c.top=y+10;c.shift=0;y=c.top+c.h}
 v.h=y+pad+3;v.above=v.rows[0].y;v.below=v.h-v.above;
 return v
})(measureNode);
// Caption lines of a part, as glyphButton wraps them (inline.js), so wires end below the caption.
const graphLines=c=>{const sz=c.dx<95?11:c.dx<120?12:14;return c.label.length*sz*.56>c.dx-5&&c.label.includes(' ')?2:1};
function graphArt(v){
 const {dx,margin,ys,captions,inLane,inLabel,inputs}=v.grid,half=v.w/2,by=new Map(v.nodes.map(c=>[c.label,c]));
 const X=c=>-half+margin+dx*(c+.5),B=c=>X(c)-dx/2,pitch=ys[1]-ys[0]||150;
 const Y=l=>{const f=Math.floor(l),last=ys.length-1;return f<0||f>=last?ys[f<0?0:last]+(l-(f<0?0:last))*pitch:ys[f]+(l-f)*(ys[f+1]-ys[f])};
 // Edge labels need room; narrow screens keep the wires and the lane captions only.
 const label=(x,y,s,anchor='middle')=>s&&dx>=100?txt(x,y,esc(s),10.5,faint,anchor,true,500):'';
 let a='';
 captions.forEach((s,l)=>{if(s&&ys[l]!=null)a+=txt(dx>=100?B(0)+10:-half+7,ys[l]-56,esc(s),11.5,faint,'start',false,650)});
 for(const t of v.nodes)for(const e of t.entry.from||[]){
  const tx=t.x-t.socket-1,opt=t.entry.optional||e.optional,stroke=opt?mint:ink;
  const attr=(opt?'stroke-dasharray="4 3" ':'')+'marker-end="url(#arrN)" data-edge="'+esc(e.n+'→'+t.label)+'"';
  let d,lx,ly,anchor='middle';
  if(e.n==='in'&&e.track!=null){
   const y0=Y(inLane),ty=Y(e.track),b=B(t.entry.col);
   d='M'+(-half)+' '+y0+'H'+B(0)+'V'+ty+'H'+b+'V'+t.y+'H'+tx;lx=(B(0)+b)/2;ly=ty-5
  }else if(e.n.startsWith('in:')){
   // A named input (residual before a norm, a per-layer input, another layer's K and V) enters on its own lane.
   // Same lane: straight in. Another lane: along its own lane to the boundary before the target column, then up or
   // down (the layout's routing rule), so it never runs through the parts of another lane.
   const spec=inputs[e.n.slice(3)]||{},y0=Y(spec.lane||0);
   d=t.entry.lane===(spec.lane||0)?'M'+(-half)+' '+y0+'H'+tx:'M'+(-half)+' '+y0+'H'+B(t.entry.col)+'V'+t.y+'H'+tx;
   lx=tx-4;ly=t.y-9;anchor='end'
  }else if(e.n==='in'){
   const y0=Y(inLane);
   d=t.entry.lane===inLane&&t.entry.col===0?'M'+(-half)+' '+y0+'H'+tx:'M'+(-half)+' '+y0+'H'+B(0)+'V'+t.y+'H'+tx;
   lx=tx-4;ly=t.y-9;anchor='end'
  }else{
   const s=by.get(e.n);
   if(!s)throw Error('Graph: unknown source '+e.n+' for '+t.label);
   const sx=s.x+s.socket;
   if(e.down){const y1=s.y+s.labelY+6,y2=t.y-46*t.s;d='M'+s.x+' '+y1+'V'+y2;lx=s.x+6;ly=(y1+y2)/2+4;anchor='start'}
   else if(e.up){const y1=s.y-46*s.s,y2=t.y+t.labelY+8+13*(graphLines(t)-1);d='M'+s.x+' '+y1+'V'+y2;lx=s.x+6;ly=(y1+y2)/2;anchor='start'}
   else if(e.track!=null){const ty=Y(e.track),b1=B(s.entry.col+1),b2=B(t.entry.col);d='M'+sx+' '+s.y+'H'+b1+'V'+ty+'H'+b2+'V'+t.y+'H'+tx;lx=(b1+b2)/2;ly=ty-5;a+=dot(b1,s.y,2.2,stroke)}
   else if(s.entry.lane===t.entry.lane){d='M'+sx+' '+s.y+'H'+tx;lx=(sx+tx)/2;ly=s.y-8}
   else{const b=B(t.entry.col);d='M'+sx+' '+s.y+'H'+b+'V'+t.y+'H'+tx;lx=b+5;ly=(s.y+t.y)/2+4;anchor='start'}
  }
  a+=path(d,stroke,1.25,attr)+label(lx,ly,e.label,anchor)
 }
 if(v.nodes.some(t=>(t.entry.from||[]).some(e=>e.n==='in')))a+=dot(B(0),Y(inLane),2.4,ink)+label(-half+4,Y(inLane)-9,inLabel,'start');
 for(const [k,spec] of Object.entries(inputs||{}))if(v.nodes.some(t=>(t.entry.from||[]).some(e=>e.n==='in:'+k)))
  a+=dot(B(0),Y(spec.lane||0),2.4,ink)+label(-half+4,Y(spec.lane||0)-9,spec.label,'start');
 for(const t of v.nodes)if(t.entry.out){
  const opt=t.entry.optional;
  a+=path('M'+(t.x+t.socket)+' '+t.y+'H'+half,opt?mint:ink,1.25,(opt?'stroke-dasharray="4 3" ':'')+(t.entry.loop?'data-loop="true" ':'')+'data-edge="'+esc(t.label+'→out')+'"')+label(half-4,t.y-9,t.entry.out,'end')
 }
 return a
}
rowArt=(base=>function(v,row,index){
 if(!v.graphLanes)return base(v,row,index);
 return index===0?graphArt(v):''
})(rowArt);

// ---------------------------------------------------------------------------------------------------------
// Parts, layer labels and the output stage, all from the compiled sections.
// An ordered join (attrs.order, compiled from the library) shows its order from that data: input wires are numbered
// and the details name the order, so the drawing cannot disagree with the compiled graph.
const graphOrder=(sec,e)=>{
 const order=e.attrs?.order;if(!order)return null;
 const byId=Object.fromEntries(sec.nodes.map(x=>[x.id,x.n]));
 return order.map(id=>{const src=byId[id],edge=(e.from||[]).find(f=>f.n===src);return {id,label:src,role:edge?.label||src}})
};
const graphEntries=sec=>sec.nodes.map(e=>{
 const o=graphOrder(sec,e);
 if(!o)return {...e};
 return {...e,order:o.map(x=>x.role),s:e.s+' · order '+o.map(x=>x.role).join(', '),
  from:e.from.map(f=>{const i=o.findIndex(x=>x.label===f.n);return i<0?f:{...f,label:(i+1)+' · '+(f.label||f.n)}})}
});
let graphMeta={};
parts=(base=>function(i,a){
 const sec=a!==0&&graphSection(i,a);
 if(!sec){graphMeta={};return base(i,a)}
 graphMeta={captions:sec.captions,inLabel:sec.inLabel,inputs:sec.inputs};
 return graphEntries(sec)
})(parts);
feed=(base=>function(i){const sec=graphSection(i,2);return sec?sec.label:base(i)})(feed);
layerNode=(base=>function(i){
 const v=base(i);if(!graphOf())return v;
 const layerKids=v.children;
 v.children=()=>{const r=layerKids();r.nodes=r.nodes.map(op=>{const kids=op.children;return {...op,children:()=>{const c=kids();return c.parts?{...c,...graphMeta}:c}}});return r};
 return v
})(layerNode);
const graphOutput=()=>graphOf()?.output&&graphOf().sections[graphOf().output];
const graphInput=()=>graphOf()?.input&&graphOf().sections[graphOf().input];
rootNode=(base=>function(id){
 const r=base(id),sec=id==='out'?graphOutput():id==='input'?graphInput():null;
 if(!sec)return r;
 r.children=()=>graphKids(sec,id,'',3);
 return r
})(rootNode);
// A section's parts as diagram nodes. A part with `expand` opens the compiled sub-mechanism in place.
function graphKids(sec,id,sep,tier){
 return {captions:sec.captions,inLabel:sec.inLabel,inputs:sec.inputs,nodes:graphEntries(sec).map((e,j)=>{
  const n={label:e.n,sub:e.s,pic:icon(e.ic,e.n),kind:e.ic,id:id+sep+j,tier,hot:!!focusTag&&e.tags.includes(focusTag),entry:e};
  const inner=e.expand&&graphOf().sections[e.expand];
  if(inner){n.title=e.n+' · '+inner.label;n.children=()=>graphKids(inner,n.id,'-',tier)}else n.leaf=true;
  return n
 })}
}
// An expandable part both opens its sub-mechanism and shows its own details.
activate=(base=>function(key){
 const node=scene.points.get(key),v=node?.v;
 if(!graphOf()||!v?.entry||!v.children)return base(key);
 if(trace&&timer){pause();panel()}
 selectedLayer=v.i??-1;trailKey=key;
 if(openings.has(key)){openings.delete(key);for(const id of openings)if(routeFor(id).includes(key))openings.delete(id);selection=null}
 else{openings.add(key);selection={key,entry:v.entry,i:v.i};activeExamples.set(node.parents.at(-1),key)}
 draw(key)
})(activate);
// Replace: one token slot of a row is swapped for a feature (image tokens replaced by image features).
// @include glyph-graph-icon.js

// ---------------------------------------------------------------------------------------------------------
// Reusable worked examples, referenced by id from mechanism nodes (catalog/mechanisms.yaml `examples`).
// The routing miniature follows the sigmoid / bias-for-choice / normalize / scale rule with the bound settings.
// The routing miniature follows the bound settings: sigmoid or softmax scores, a selection bias (or none),
// group-limited selection (2 groups of 2, keep 1) when the model ranks groups first, optional renormalization and
// the routing scale. Gates always come from the unbiased scores.
// Sample selection bias (0, 0, +0.5, −0.4): with it the kept group (A, B or C, D) changes inside the slider range, so
// every routing variant answers the slider (illustrative values, not real activations).
const graphRoute=(x,a)=>{
 const logit=[x,1,.5,-1],bias=a.uses_bias?[0,0,.5,-.4]:[0,0,0,0],E=[3,1,5,2],shared=2;
 const s=a.scoring==='softmax'?softmax(logit):logit.map(sigmoid),choice=s.map((v,j)=>v+bias[j]);
 const grouped=a.n_group>a.topk_group,groupScore=[choice[0]+choice[1],choice[2]+choice[3]];
 const keep=grouped?(groupScore[1]>groupScore[0]?1:0):null,allowed=[0,1,2,3].filter(j=>!grouped||Math.floor(j/2)===keep);
 const top=allowed.sort((p,q)=>choice[q]-choice[p]||p-q).slice(0,2),sum=top.reduce((t,j)=>t+s[j],0)+1e-20;
 const norm=top.map(j=>a.norm?s[j]/sum:s[j]),w=norm.map(v=>v*a.scale),routed=top.reduce((t,j,u)=>t+w[u]*E[j],0);
 return {logit,bias,s,choice,grouped,groupScore,keep,top,norm,w,E,routed,shared,total:routed+shared}
};
// Exact GELU: 0.5 · x · (1 + erf(x / √2)); erf by Abramowitz–Stegun 7.1.26 (|error| < 1.5e-7).
const graphErf=z=>{const t=1/(1+.3275911*Math.abs(z)),y=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*Math.exp(-z*z);return z<0?-y:y};
const graphGelu=x=>.5*x*(1+graphErf(x/Math.SQRT2));
const graphName=j=>'ABCD'[j];
const graphExamples={/*@candidate*/
 layernorm:(c,a)=>c.out('LayerNorm subtracts the mean of the '+fmt(a.width)+' values, divides by their standard deviation, then applies a learned weight and bias (here weight 1, bias 0). RMSNorm would skip the mean and the bias.',x=>{const v=[x,1,3],m=(x+4)/3,sd=Math.sqrt(v.reduce((t,u)=>t+(u-m)**2,0)/3)||1;return transformPair(v,v.map(u=>(u-m)/sd),'Key','LayerNorm')},x=>{const m=(x+4)/3,sd=Math.sqrt([x,1,3].reduce((t,u)=>t+(u-m)**2,0)/3)||1;return 'mean '+c.f(m)+' · sd '+c.f(sd)+' → ['+[x,1,3].map(u=>c.f((u-m)/sd)).join(', ')+']'},'First value',-4,4,.25,2),
 index_cache:(c,a)=>c.out('Every token adds one '+fmt(a.width)+'-wide indexer key per layer: '+fmt(a.width)+' FP8 bytes plus a 4-byte FP32 scale per '+fmt(a.block)+' values, across '+fmt(a.layers)+' layers. Move the context length.',x=>transformPair([x],[x*1024*(a.width+4*a.width/a.block)*a.layers/2**30],'Tokens (thousands)','GiB of indexer keys'),x=>fmt(x*1024)+' tokens × '+fmt(a.width+4*a.width/a.block)+' B × '+fmt(a.layers)+' layers = '+c.f(x*1024*(a.width+4*a.width/a.block)*a.layers/2**30,3)+' GiB','Tokens (thousands)',1,160,1,32),
 index_score:(c,a)=>c.out('Score one visible position with 2 of the '+fmt(a.heads)+' indexer heads: head weight × ReLU(query · key / √'+fmt(a.width)+'), summed over heads. Head 1 has weight 1, head 2 weight −0.5, so head 2 counts against the position when it matches.',x=>transformPair([x,2-x],[Math.max(0,x)-.5*Math.max(0,2-x)],'Head dot products','Index score'),x=>'1 × ReLU('+c.f(x)+') − 0.5 × ReLU('+c.f(2-x)+') = '+c.f(Math.max(0,x)-.5*Math.max(0,2-x)),'Head 1 dot product',-3,4,.25,1),
 token_topk:(c,a)=>c.out('The current token and earlier tokens are eligible. Keep up to '+fmt(a.k)+' positions with the highest scores. In this example, keep 2 of 5 visible positions.',x=>{const s=[x,.4,1.2,-.3,.8],top=[0,1,2,3,4].sort((p,q)=>s[q]-s[p]||p-q).slice(0,2);return c.cells(j=>'pos '+(j+1),j=>c.f(s[j]),j=>top.includes(j))},x=>{const s=[x,.4,1.2,-.3,.8],top=[0,1,2,3,4].sort((p,q)=>s[q]-s[p]||p-q).slice(0,2).sort();return 'keep positions '+top.map(j=>j+1).join(' and ')},'Score of position 1',-2,3,.1,0),/*@classic:@end*/
 projection:(c,a)=>c.out('A 3 → 2 projection stands in for '+fmt(a.in)+' → '+fmt(a.out)+'. Weights [1, 1, 0] and [1, 0, −1].',x=>transformPair([x,1,3],[x+1,x-3],'Input','Output'),x=>'['+x+' + 1, '+x+' − 3] = ['+c.f(x+1)+', '+c.f(x-3)+']','First input',-4,4,.25,2),
 latent_split:(c,a)=>c.out('The same normalized input feeds a second projection. Two outputs form the latent and one the rotary key, like '+fmt(a.latent)+' + '+fmt(a.rope)+'.',x=>transformPair([x,1,3],[x+1,x-3,2*x],'Normalized h','Latent, rotary'),x=>'latent ['+c.f(x+1)+', '+c.f(x-3)+'] · rotary key '+c.f(2*x),'First input',-4,4,.25,2),
 head_expand:(c,a)=>c.out('Expand a 2-value latent into two heads. Head 1 keeps [x, 2]; head 2 gets [x + 2, x − 2]. Real heads are '+fmt(a.width)+' wide, '+fmt(a.heads)+' of them.',x=>transformPair([x,2],[x,2,x+2,x-2],'Latent','2 heads × 2'),x=>'['+c.f(x)+', 2] · ['+c.f(x+2)+', '+c.f(x-2)+']','Latent value',-4,4,.25,1),
 kv_expand:(c,a)=>c.out('Rebuild a key and a value from one cached latent. Real keys use '+fmt(a.nope)+' latent-derived coordinates and values '+fmt(a.v)+'.',x=>transformPair([x,2],[2*x,x-2],'Latent','Key, value'),x=>'key '+c.f(2*x)+' · value '+c.f(x-2),'Latent value',-4,4,.25,1),
 rmsnorm:c=>c.alias('RMSNorm'),
 rope:(c,a)=>c.alias('RoPE','Only '+fmt(a.rot)+' coordinates rotate. This pair turns by 0.65 radians per step.'),
 attention:(c,a)=>c.alias('Causal attention','Queries and keys are '+fmt(a.width)+' wide ('+fmt(a.nope)+' + '+fmt(a.rope)+'); scores are scaled by 1/√'+fmt(a.width)+'. Only current and earlier tokens participate.'),
 cache_compare:c=>{
  const caches=graphOf().caches;
  return c.out('One sequence across all layers/*@candidate*/, in the bytes each representation stores (16-bit values, or FP8 with its scales where stated),/*@classic: at 2 bytes per value,@end*/ for each cache representation the runtimes use. Runtime overhead is excluded.',x=>transformPair([x],caches.map(r=>x*1024*r.grow/2**30),'Tokens (thousands)','GiB per representation'),x=>fmt(x*1024)+' tokens · '+caches.map(r=>r.name+' '+c.f(x*1024*r.grow/2**30,3)+' GiB').join(' · '),'Tokens (thousands)',1,198,1,32)
 },
 silu:c=>c.alias('SiLU'),
 attention_yarn:(c,a)=>c.alias('Causal attention','Scores are multiplied by '+roundTo(a.mult,4)+'/√'+fmt(a.width)+': YaRN (factor '+fmt(a.factor)+') multiplies the usual 1/√'+fmt(a.width)+' by mscale². Only current and earlier tokens participate.'),
 position_scale:(c,a)=>c.out('The query is multiplied by 1 + '+a.beta+' · ln(1 + ⌊position / '+fmt(a.original)+'⌋). Move the position: the factor stays 1 inside the first window and grows by steps after.',x=>transformPair([x],[1+a.beta*Math.log(1+Math.floor(x/a.original))],'Position','Query scale'),x=>'⌊'+fmt(x)+' / '+fmt(a.original)+'⌋ = '+Math.floor(x/a.original)+' → × '+c.f(1+a.beta*Math.log(1+Math.floor(x/a.original)),4),'Position',0,1048576,8192,65536),
 patch_embed:(c,a)=>c.out('Cut an image into '+a.patch+' × '+a.patch+' patches; each patch of '+a.patch+' × '+a.patch+' × '+a.channels+' values becomes one '+fmt(a.width)+'-wide vector. Move the image side to count patches.',x=>transformPair([x],[Math.ceil(x/a.patch)**2],'Image side (px)','Patches'),x=>'⌈'+x+' / '+a.patch+'⌉² = '+fmt(Math.ceil(x/a.patch)**2)+' patches','Image side (px)',a.patch,1540,a.patch,448),
 vision_encoder:(c,a)=>c.alias('RMSNorm','Each of the '+a.layers+' encoder layers starts with an RMSNorm over '+fmt(a.width)+' values; here the same rescaling on four values.'),
 patch_merge:(c,a)=>c.out('Neighbouring '+a.merge+' × '+a.merge+' patches are joined into one feature, so the token count drops by '+(a.merge*a.merge)+'. Move the image side.',x=>transformPair([Math.ceil(x/a.patch)**2],[Math.ceil(Math.ceil(x/a.patch)/a.merge)**2],'Patches','Image tokens'),x=>fmt(Math.ceil(x/a.patch)**2)+' patches → '+fmt(Math.ceil(Math.ceil(x/a.patch)/a.merge)**2)+' image tokens','Image side (px)',a.patch*a.merge,1540,a.patch,448),
 vision_projector:(c,a)=>c.out('Between its two linear maps ('+fmt(a.width)+' → '+fmt(a.hidden)+' → '+fmt(a.hidden)+') the projector applies exact GELU, x · Φ(x) with the normal CDF Φ.',x=>{const g=graphGelu(x),pts=Array.from({length:81},(_,j)=>(j?'L':'M')+(50+4*j)+' '+(83-16*graphGelu(j/10-4)));return path('M40 83h340M210 4v95',faint)+path(pts.join(''),blue,2.5)+dot(210+x*40,83-16*g,6,blue)},x=>'GELU('+x+') = '+c.f(graphGelu(x),4),'Input',-4,4,.25,1),
 image_insert:(c,a)=>c.out('The prompt holds image tokens (ID '+a.token+'). Each is replaced, in order, by one projected image feature; text embeddings stay as they are.',x=>transformPair([1,x,x,1],[1,x,x,1],'Text + image tokens','Embeddings'),x=>'1 text + '+x+' image + 1 text tokens = '+(x+2)+' positions','Image tokens',1,8,1,2),
 multiply:c=>c.alias('Multiply'),
 // A slice of one fused projection (attrs.part of attrs.of consecutive parts, compiled from the library).
 split:(c,a,item)=>{
  const {part,of}=item.entry.attrs,v=x=>Array.from({length:2*of},(_,j)=>j===0?x:j+1),pick=x=>v(x).slice(2*part,2*part+2);
  return c.out('One fused output of '+2*of+' values is cut into '+of+' consecutive parts; this part takes values '+(2*part+1)+'–'+(2*part+2)+'.',x=>transformPair(v(x),pick(x),'Fused output','This part'),x=>'['+v(x).map(y=>c.f(y)).join(', ')+'] → ['+pick(x).map(y=>c.f(y)).join(', ')+']','First value',-4,4,.25,1)
 },
 gelu_tanh:c=>{
  const g=x=>.5*x*(1+Math.tanh(Math.sqrt(2/Math.PI)*(x+.044715*x**3)));
  return c.out('GELU with the tanh approximation: 0.5 · x · (1 + tanh(√(2/π) · (x + 0.044715 x³))). It passes large positive gates and damps negative ones smoothly.',x=>{const pts=Array.from({length:81},(_,j)=>(j?'L':'M')+(50+4*j)+' '+(83-16*g(j/10-4)));return path('M40 83h340M210 4v95',faint)+path(pts.join(''),blue,2.5)+dot(210+x*40,83-16*g(x),6,blue)},x=>'GELU_tanh('+x+') = '+c.f(g(x),4),'Gate value',-4,4,.25,1)
 },
 softcap:(c,a)=>c.out('Soft capping squashes each logit into (−'+a.cap+', +'+a.cap+'): cap · tanh(x / cap). Small logits barely change; large ones approach the cap.',x=>transformPair([x],[a.cap*Math.tanh(x/a.cap)],'Raw logit','Capped'),x=>a.cap+' · tanh('+x+' / '+a.cap+') = '+c.f(a.cap*Math.tanh(x/a.cap),3),'Raw logit',-90,90,1,40),
 // Drawn from this section's own head counts (sliding and global layers differ), never the model-wide value.
 gemma_attention:(c,a)=>{
  const q=a.heads,h=a.kv_heads,r=q/h,pos=(j,N)=>24+(j+.5)*372/N,group=x=>Math.floor((x-1)/r);
  return c.out((h===1?'All '+fmt(q)+' query heads read one shared key-value head':'Each of the '+fmt(q)+' query heads reads one of '+fmt(h)+' key-value heads ('+fmt(r)+' per group)')+(a.window?', only across the last '+fmt(a.window)+' positions':', across every position')+(a.scalar?'. Score multiplier is 1/√'+a.scalar+' from the configured query scalar.':'. Score multiplier is 1 (no head-width scaling).'),
   x=>arr(q,j=>{const u=pos(j,q),v=pos(Math.floor(j/r),h),on=Math.floor(j/r)===group(x);
     return path('M'+u+' 77L'+v+' 31',on?blue:'#cdd9ed',j===x-1?2.7:1)+tile(u,77,Math.min(9,168/q),8,j===x-1?lapis:on?teal:pal)})+
    arr(h,j=>tile(pos(j,h),33,Math.min(17,167/h),10,j===group(x)?lapis:ice))+
    worldLabel(210,12,h+(h===1?' key/value head':' key/value heads'),ink,12)+worldLabel(210,103,q+' query heads',ink,12),
   x=>'Query '+x+' → KV '+(group(x)+1)+'   ·   '+r+' per group','Query head',1,q,1,1)
 },
 gqa_attention:(c,a)=>c.alias('GQA','Each of the '+fmt(a.heads)+' query heads reads one of '+fmt(a.kv_heads)+' shared key-value heads ('+fmt(a.heads/a.kv_heads)+' per group); scores are scaled by 1/√'+fmt(a.width)+' and only current and earlier tokens participate.'),
 block_attention:(c,a)=>{
  const img=j=>j<3?1:2,q=x=>Math.round(x)-1;
  return c.out('Patches A, B, C come from image 1 and D from image 2. A query patch attends to every patch of its own image, earlier or later, and to none of another image. '+fmt(a.heads)+' heads, each '+fmt(a.width)+' wide, scaled by 1/√'+fmt(a.width)+'.',x=>c.cells(j=>graphName(j)+' · image '+img(j),j=>img(j)===img(q(x))?'attends':'masked',j=>img(j)===img(q(x))),x=>'Query '+graphName(q(x))+' attends to '+[0,1,2,3].filter(j=>img(j)===img(q(x))).map(graphName).join(', '),'Query patch',1,4,1,2)
 },
 residual_add:c=>c.alias('Residual add'),
 'router.logits':(c,a)=>c.moe(a,'Each expert gets one logit from the normalized hidden state. Move expert A\'s logit; every MoE step uses these numbers.',t=>c.cells(j=>graphName(j),j=>c.f(t.logit[j],2),()=>false),t=>'Logits '+c.list(t.logit)),
 'router.sigmoid':(c,a)=>c.moe(a,a.scoring==='softmax'?'A softmax turns the four logits into probabilities that compete and sum to one.':'A sigmoid maps each logit to (0, 1) on its own, unlike a softmax.',t=>transformPair(t.logit,t.s,'Logits',a.scoring==='softmax'?'Softmax':'Sigmoid'),t=>'Scores '+c.list(t.s)),
 'router.bias':(c,a)=>c.moe(a,'Add the selection bias (0, 0, +0.5, −0.4). The biased scores are used only to choose.',t=>transformPair(t.s,t.choice,'Scores','Biased'),t=>'Biased '+c.list(t.choice)),
 'router.topk':(c,a)=>c.moe(a,(a.uses_bias?'Keep the highest biased scores':'Keep the highest scores')+(a.n_group>a.topk_group?' among the experts of the kept group.':'. Every expert competes in one group.'),t=>c.cells(j=>graphName(j)+'  '+c.f(t.choice[j],2),j=>t.top.includes(j)?'chosen':t.grouped&&Math.floor(j/2)!==t.keep?'masked':'–',j=>t.top.includes(j)),t=>'Choose '+c.picked(t)+(a.uses_bias?' by biased score':' by score')),
 'router.groups':(c,a)=>c.moe(a,'Groups first: here A, B form group 1 and C, D group 2. Each group scores the sum of its two highest biased scores and only the best group stays; the model keeps '+a.topk_group+' of '+a.n_group+' groups.',t=>c.cells(j=>graphName(j)+'  '+c.f(t.choice[j],2),j=>j%2?'':'group '+(Math.floor(j/2)+1)+' '+c.f(t.groupScore[Math.floor(j/2)],2),j=>Math.floor(j/2)===t.keep),t=>'Group sums '+c.f(t.groupScore[0],3)+' · '+c.f(t.groupScore[1],3)+' → keep group '+(t.keep+1)+' ('+(t.keep?'C, D':'A, B')+')'),
 'router.normalize':(c,a)=>!a.norm?c.moe(a,'Take the chosen experts\' probabilities as their weights, without renormalization.',t=>transformPair(t.top.map(j=>t.s[j]),t.norm,'Chosen','Weights'),t=>t.top.map((j,u)=>graphName(j)+' '+c.f(t.norm[u],3)).join(' · ')+' (sum '+c.f(t.norm.reduce((p,q)=>p+q,0),3)+')'):c.moe(a,'Gather the '+(a.uses_bias?'unbiased ':'')+'scores of the chosen experts and divide by their sum.',t=>transformPair(t.top.map(j=>t.s[j]),t.norm,'Unbiased','Normalized'),t=>t.top.map((j,u)=>graphName(j)+' '+c.f(t.s[j],3)+' / '+c.f(t.top.reduce((s,i)=>s+t.s[i],0),3)+' = '+c.f(t.norm[u],3)).join(' · ')),
 // A learned scale per expert (one value each), applied to the chosen experts' normalized weights; sample scales.
 'router.expert_scale':(c,a)=>{const sc=[1.2,0.8,1,1.5];return c.moe(a,'Multiply each chosen weight by that expert\'s own learned scale (one of '+fmt(a.experts)+' values). Sample scales: A 1.2, B 0.8, C 1, D 1.5.',t=>transformPair(t.norm,t.top.map((j,u)=>t.norm[u]*sc[j]),'Normalized','Scaled'),t=>t.top.map((j,u)=>graphName(j)+' '+c.f(t.norm[u],3)+' × '+sc[j]+' = '+c.f(t.norm[u]*sc[j],3)).join(' · '))},
 'router.scale':(c,a)=>c.moe(a,'Multiply the normalized weights by the routed scaling factor, '+a.scale+'.',t=>transformPair(t.norm,t.w,'Normalized','Scaled'),t=>t.top.map((j,u)=>graphName(j)+' '+c.f(t.norm[u],3)+' × '+a.scale+' = '+c.f(t.w[u],3)).join(' · ')),
 'experts.run':(c,a)=>c.moe(a,'Only the chosen experts run. Their sample outputs are 3, 1, 5 and 2.',t=>c.cells(j=>graphName(j)+'  out '+t.E[j],j=>t.top.includes(j)?'runs':'skipped',j=>t.top.includes(j)),t=>'Run '+t.top.map(j=>graphName(j)+' → '+t.E[j]).join(' · ')),
 'experts.weighted_sum':(c,a)=>c.moe(a,'Weight each chosen output by its scaled routing weight and add.',t=>c.cells(j=>graphName(j)+'  out '+t.E[j],j=>t.top.includes(j)?'× '+c.f(t.w[t.top.indexOf(j)],3):'–',j=>t.top.includes(j)),t=>t.top.map((j,u)=>c.f(t.w[u],3)+' × '+t.E[j]).join(' + ')+' = '+c.f(t.routed,3)),
 'experts.shared':(c,a)=>c.moe(a,'The shared expert runs on every token, whichever experts the router picks. Its sample output, 2, is added without a routing weight.',t=>transformPair([t.routed,t.shared],[t.total],'Routed, shared','MoE output'),t=>'Routed '+c.f(t.routed,3)+' + shared '+t.shared+' = '+c.f(t.total,3)+' · route '+c.picked(t)),
 'experts.add':(c,a)=>c.moe(a,'Add the routed sum and the shared expert output. This update goes to the residual add.',t=>transformPair([t.routed,t.shared],[t.total],'Routed, shared','MoE output'),t=>'Routed '+c.f(t.routed,3)+' + shared '+t.shared+' = '+c.f(t.total,3)+' · route '+c.picked(t)),
 'decode.logits':c=>c.alias('Logits'),
 'decode.next':c=>c.alias('Decode','Greedy decoding picks the highest probability; this token is t + 1.'),
 'decode.append':c=>c.out('Normal decoding appends the chosen token and runs the whole model again: one token per pass.',x=>transformPair([x],[x+1],'Tokens so far','After this pass'),x=>x+' tokens → '+(x+1)+' tokens after one pass','Tokens so far',1,12,1,4),
 lookup:c=>c.alias('Lookup'),
 'mtp.concat':(c,a,item)=>{
  // The join follows the compiled order of this node (graphEntries), not a fixed convention.
  const order=item.entry.order||['e','h'],v=x=>({e:[2,-1],h:[x,1]}),txt=x=>({e:'[2, −1]',h:'['+c.f(x)+', 1]'});
  const joined=x=>order.flatMap(r=>v(x)[r]);
  return c.out('Join a 2-value normalized embedding e and a 2-value normalized hidden state h in the drawn order ('+order.join(', ')+'), like '+fmt(a.hidden)+' + '+fmt(a.hidden)+'.',x=>transformPair(joined(x),joined(x),order.join(', '),'Joined'),x=>order.map(r=>txt(x)[r]).join(' + ')+' → ['+joined(x).map(y=>c.f(y)).join(', ')+']','First h value',-4,4,.25,1)
 },
 'mtp.project':(c,a)=>c.out('The projection maps the joined vector back to the model width, here 4 → 2 instead of '+fmt(2*a.hidden)+' → '+fmt(a.hidden)+'. Weights [1, 0, 1, 0] and [0, 1, 0, 1].',x=>transformPair([2,-1,x,1],[2+x,0],'Joined','Projected'),x=>'[2 + '+c.f(x)+', −1 + 1] = ['+c.f(2+x)+', 0]','First h value',-4,4,.25,1),
 'mtp.layer':c=>c.out('The layer adds its attention and MoE updates to the projected vector, like any decoder layer. Sample update [1, −1].',x=>transformPair([x,0],[x+1,-1],'Projected','Layer output'),x=>'['+c.f(x)+' + 1, 0 − 1] = ['+c.f(x+1)+', −1]','Input value',-4,4,.25,1),
 'mtp.head':c=>c.alias('Softmax','The head scores the vocabulary for token t + 2; its top choice is the draft.'),
 'mtp.verify':c=>c.out('The draft t + 2 is “blue”. On the next pass the main model scores it with the slider value against 1 for “clear” and −0.5 for “green”. Greedy verification keeps the draft only if it is the main model\'s top choice.',x=>transformPair([x,1,-.5],softmax([x,1,-.5]),'Main-model scores','Probabilities'),x=>x>1?'Accept “blue”: 2 tokens from one main pass':'Reject: keep the main model\'s “clear”, 1 token','Score for “blue”',-3,5,.25,2)
};
calculation=(base=>function(d,raw){
 const ex=graphOf()&&d.item.entry?.example;
 if(!ex)return base(d,raw);
 const n=d.item.label,run=graphExamples[ex.id];
 if(!run)throw Error('Missing example '+ex.id);
 const c={f:roundTo,
  alias:(to,desc)=>{const r=base({...d,item:{...d.item,label:to}},raw);return desc?{...r,desc}:r},
  out:(desc,svg,answer,label,min,max,step,start)=>{const x=raw??start;return {desc,svg:fig(420,107,n+' worked example',svg(x)),answer:answer(x),label,min,max,step,x}},
  cells:(top,bottom,on)=>arr(4,j=>worldLabel(60+100*j,16,top(j),ink,13)+tile(60+100*j,53,27,15,on(j)?lapis:pal)+worldLabel(60+100*j,96,bottom(j),ink,13)),
  list:v=>v.map((x,j)=>graphName(j)+' '+roundTo(x,3)).join(' · '),
  picked:t=>t.top.map(graphName).join(' + ')};
 c.moe=(a,desc,svg,answer)=>c.out(desc+' Miniature: 4 experts, keep 2; the model keeps '+fmt(a.k)+' of '+fmt(a.experts)+'.',x=>svg(graphRoute(x,a)),x=>answer(graphRoute(x,a)),'Expert A logit',-3,4,.25,1);
 return run(c,ex.args,d.item)
})(calculation);
// Details: the node's primary source, with its line anchor and any qualification.
evidence=(base=>function(d){
 let s=base(d);const e=graphOf()&&d.item.entry,cite=e?.cite;
 if(!cite)return s;
 const extra=(e.qualified?'<small>'+esc(e.qualified)+'</small>':'')+'<small>Source: <a target="_blank" rel="noopener" href="'+esc(cite.url)+'">'+esc(cite.title)+(cite.lines?' · '+esc(cite.lines):'')+' ↗</a></small>';
 return s.replace(/<\/div>$/,extra+'</div>')
})(evidence);

// ---------------------------------------------------------------------------------------------------------
// Overview, navigation and concepts from the graph.
const graphKind=i=>graphSection(i,2)?.overview||feed(i);
const graphMarker=i=>graphSection(i,2)?.marker;
collapsed=(base=>function(id){
 const s=base(id),q=groups?.[id];
 if(!graphOf()||!q)return s;
 const r=range(q.start,q.end),kind=graphKind(q.start);
 // Narrow screens keep the range only on the canvas; the kind stays in the accessible name, the layer menu and the key.
 const shown=surface.clientWidth<440?r:r+' · '+kind;
 return s.replace('>'+esc(r)+'</text>','>'+esc(shown)+'</text>').replace('aria-label="Expand '+esc(q.n+'× '+r)+'"','aria-label="Expand '+esc(q.n+'× '+r+' · '+kind)+'"')
})(collapsed);
const graphMarks={experts:()=>arr(4,j=>tile(-21+14*j,-17-(j%2)*4,9,8,j===1||j===2?lapis:pal)),dense:()=>tile(0,-16,30,8,teal)};
stack=(base=>function(start,n,max=4){
 const s=base(start,n,max),m=graphOf()&&graphMarks[graphMarker(start)];
 return m?s+m():s
})(stack);
const graphSwatch={experts:lapis,dense:teal};
// Residual branches of a layer, from the compiled graph: by default attention then FFN; a template may declare more
// (e.g. a per-layer-input branch) and whether each has a pre-norm and a post-norm. Each branch is drawn with the
// existing parts (norm, block, norm, add) and residual arc; a block that also reads the residual from before its
// pre-norm gets a second wire from the branch start (taps).
const graphBranches=()=>graphOf()?.branches;
slots=(base=>function(){const b=graphBranches();return b?b.map((_,j)=>j+1):base()})(slots);
const graphSteps=()=>graphBranches().flatMap((b,j)=>[...(b.pre_norm?[0]:[]),j+1,...(b.post_norm?[0]:[]),0]);
sectionType=(base=>function(){return graphBranches()?graphSteps()[section]:base()})(sectionType);
const graphTaps=(i,items)=>{
 const taps=[];
 items.forEach((it,j)=>{
  const sec=it.a&&graphSection(i,it.a);
  if(sec&&Object.values(sec.inputs||{}).some(x=>x.source==='pre_norm_residual')){
   let start=j;while(start>0&&items[start-1].kind==='norm')start--;
   taps.push([start,j])
  }
 });
 return taps
};
operationList=(base=>function(i){
 if(!graphOf())return base(i);
 if(!graphBranches()){
  const r=base(i);let a=0;
  for(const it of r.items)if(it.kind!=='norm'&&it.kind!=='add')it.a=++a;
  r.taps=graphTaps(i,r.items);
  return r
 }
 layer=i;
 const items=[],residual=[],norm=mgVision()?'LayerNorm':mgText()||rec.tags.rmsnorm?'RMSNorm':'Norm';
 const push=(label,k,accent,a)=>{const j=items.length;items.push({label,pic:icon(k),kind:k,hot:accent,id:'op'+i+'-'+j,detail:label,a})};
 graphBranches().forEach((b,j)=>{
  const a=j+1,sec=graphSection(i,a),start=items.length;
  if(b.pre_norm)push(norm,'norm',focusTag==='rmsnorm');
  const kind=a===1?p.layer_types[i]:sec?.marker==='experts'?'moe':'ff';
  const hot=(ops(i)[a]||[]).includes(focusTag)||!!sec?.nodes.some(n=>(n.tags||[]).includes(focusTag));
  push(a===1?compact(name(p.layer_types[i])):sec?.label||feed(i),kind,hot,a);
  if(b.post_norm)push(norm,'norm',focusTag==='rmsnorm');
  residual.push([start,items.length]);push('Add','add',focusTag==='attention-residuals'||focusTag==='mg-skip')
 });
 return {items,residual,taps:graphTaps(i,items)}
})(operationList);
layerNode=(base=>function(i){
 const v=base(i);if(!graphOf())return v;
 const kids=v.children;
 v.children=()=>{const r=kids();r.taps=operationList(i).taps;return r};
 return v
})(layerNode);
rowArt=(base=>function(v,row,index){
 let a=base(v,row,index);
 const taps=graphOf()&&v.tier===2&&v.children?v.children().taps:null;
 if(taps&&taps.length){
  const all=v.children().nodes,ids=row.nodes.map(n=>n.id);
  for(const [s0,t0] of taps){
   const n=row.nodes.find(x=>x.id===all[s0]?.id),m=row.nodes.find(x=>x.id===all[t0]?.id);
   if(!n||!m||!ids.includes(n.id)||!ids.includes(m.id))continue;
   const x0=n.x-n.socket-6,top=-40*m.s;
   // In the row's own frame, as the residual arcs are drawn (the base wraps them in translate(0 row.y)).
   a+='<g transform="translate(0 '+row.y+')">'+dot(x0,0,2,ink)+path('M'+x0+' 0V-66H'+m.x+'V'+top,ink,1.15,'marker-end="url(#arrN)" data-tap="'+esc(m.label)+'"')+'</g>'
  }
 }
 return a
})(rowArt);
// Norm and add steps keep the existing details, described as the first branch's steps are. A template that stores a
// per-layer scalar buffer ends its last add with the existing "Layer scalar" step.
detailList=(base=>function(){
 if(!graphOf())return base();
 const items=operationList(layer).items,it=items[section];
 let list;
 if(graphBranches()&&it&&(it.kind==='norm'||it.kind==='add')){
  const saved=section,branches=graphOf().branches;
  section=it.kind==='add'?(p.sandwich_norm?3:2):0;graphOf().branches=undefined;
  try{list=base()}finally{section=saved;graphOf().branches=branches}
 }else list=base();
 const b=graphOf().buffers?.layer_scalar;
 if(!b||mg()||!p.sandwich_norm||section!==items.length-1)return list;
 return list.map(v=>v.n!=='Updated stream'?v:{n:'Layer scalar',s:'1 stored value per layer',
  d:'Multiply the residual sum by this layer\'s stored scalar before the next layer. The '+fmt(b)+' scalars ('+fmt(b/p.num_layers)+' per layer) are buffers saved with the weights, not learned parameters.',ic:'out',tags:[]})
})(detailList);
init=(base=>function(i,vision=false){
 base(i,vision);
 if(!graphOf())return;
 for(const [k,list] of Object.entries(graphOf().endpoints||{}))endpoints[k]=list.map(x=>x.slice());
 const out=graphOutput();
 if(out){endpointNames.out=out.label;endpoints.out=out.nodes.map(e=>[e.n,e.d,e.ic])}
 const inp=graphInput();
 if(inp){endpointNames.input=inp.label;endpoints.input=inp.nodes.map(e=>[e.n,e.d,e.ic])}
 $('layers').innerHTML='<option value="-1" disabled>Go to layer</option>'+arr(p.num_layers,j=>'<option value="'+j+'">Layer '+(j+1)+' · '+esc(name(p.layer_types[j]))+' · '+esc(graphKind(j))+'</option>');
 const counts={};
 for(let j=0;j<p.num_layers;j++){const k=graphKind(j);counts[k]=counts[k]||{n:0,m:graphMarker(j)};counts[k].n++}
 $('key').innerHTML+=Object.entries(counts).map(([k,v])=>{const c=graphSwatch[v.m]||pal;return '<span><i style="background:'+c[1]+';color:'+c[3]+'"></i>'+esc(k)+' × '+v.n+'</span>'}).join('');
 resetView()
})(init);
const graphOutConcept=k=>{const o=graphOutput();return o&&o.concept===k&&!locations(k).length?o:null};
concept=(base=>function(k,next=false){
 if(!graphOutConcept(k))return base(k,next);
 clearFocus();focusTag=k;openPath([slot('out')]);draw(null,slot('out'))
})(concept);
draw=(base=>function(anchor,focus){
 base(anchor,focus);
 const o=focusTag&&graphOutConcept(focusTag);
 if(o){const b=$('tagline').querySelector('button');if(b)b.textContent=o.concept_label+' · Show →'}
})(draw);
