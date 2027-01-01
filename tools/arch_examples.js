// Preview-only Reader addition (tools/arch_preview.py): a worked example for one generated operation on sample
// values, used by parts that no shared library example describes. Not in the reviewed renderer: adopting it in
// reader/diagram/graph.js is a production change that needs review.
graphExamples.op_step=(c,a,item)=>{
  const op=a.op,d=item.entry.d||'',ex=(text,pair,answer,label='Input',min=-4,max=4,step=.25,start=2)=>c.out((d&&!/[.!?)]$/.test(d)?d+'.':d)+' Example: '+text,pair,answer,label,min,max,step,start);
  const unit=(text,f,head='Input',tail='Output')=>ex(text,x=>transformPair([x],[f(x)],head,tail),x=>c.f(x)+' → '+c.f(f(x),3));
  if(op==='image_preprocess')return ex('with sample tiles 4 pixels wide, round up to cover the last partial tile.',x=>transformPair([x],[Math.ceil(x/4)],'Pixels','Tile columns'),x=>Math.ceil(x/4)+' columns · '+(Math.ceil(x/4)*4-x)+' padding pixels','Image width',1,16,1,7);
  if(op==='prepend')return ex('reserve the first slot for a class token of value 2, then write the patches.',x=>transformPair([x,1],[2,x,1],'Patches','With class token'),x=>'[2, '+c.f(x)+', 1]');
  if(op==='groups')return ex('complete groups compete for slots. The open tail is added separately.',x=>transformPair([x],[Math.min(a.budget,Math.floor(x/a.size))*a.size+x%a.size],'Visible','Selected'),x=>Math.min(a.budget,Math.floor(x/a.size))+' groups + '+x%a.size+' tail tokens','Visible',a.budget*a.size-4,a.budget*a.size+12,1,a.budget*a.size+3);
  if(op==='write')return unit('add an update x with weight 0.75 to a raw stream value of 2.',x=>2+.75*x);
  if(op==='projection'||op==='helper')return unit('one output of a linear map with weight 2.',x=>2*x);
  if(op==='lookup')return ex('read a row of [2, 4, 7].',x=>transformPair([x],[[2,4,7][x]],'ID','Value'),x=>'Value '+[2,4,7][x],'ID',0,2,1,1);
  if(op==='rmsnorm')return unit('first channel of [x, 1] with unit RMS scale.',x=>x/Math.sqrt((x*x+1)/2+1e-6));
  if(op==='layers'||op==='draft')return unit('one residual update inside the block. Add a sample update of 0.5 to x.',x=>x+.5);
  if(op==='mean')return ex('average three values [x, 1, 3].',x=>transformPair([x,1,3],[(x+4)/3],'Values','Mean'),x=>'('+c.f(x)+' + 1 + 3) / 3 = '+c.f((x+4)/3,3));
  if(op==='sum')return ex('add three values [x, 1, 3].',x=>transformPair([x,1,3],[x+4],'Values','Sum'),x=>c.f(x)+' + 1 + 3 = '+c.f(x+4));
  if(op==='abs')return unit('take the magnitude.',Math.abs);
  if(op==='sqrt')return unit('take the square root of the magnitude.',x=>Math.sqrt(Math.abs(x)));
  if(op==='sign')return unit('keep only the sign: −1, 0 or 1.',Math.sign);
  if(op==='exp')return unit('exponentiate.',Math.exp);
  if(op==='relu')return unit('negative values become 0.',x=>Math.max(0,x));
  if(op==='softplus')return unit('softplus = ln(1 + eˣ), a smooth positive value.',x=>Math.log1p(Math.exp(x)));
  if(op==='sigmoid')return unit('σ(x) maps any value into (0, 1).',sigmoid);
  if(op==='silu'||op==='activation')return unit('SiLU(x) = x × σ(x).',x=>x*sigmoid(x));
  if(op==='score_softmax')return ex('softmax over two scores [x, 0].',x=>transformPair([x,0],softmax([x,0]),'Scores','Probabilities'),x=>'['+softmax([x,0]).map(v=>c.f(v,3)).join(', ')+']');
  if(op==='divide')return unit('divide by a sample value of 2.',x=>x/2);
  if(op==='subtract')return unit('subtract a sample value of 1.',x=>x-1);
  if(op==='add')return unit('add a second input with sample value 1.',x=>x+1);
  if(op==='multiply')return unit('multiply by a second input with sample value 0.75.',x=>.75*x);
  if(op==='matmul')return ex('dot product of [x, 1] with [1, 2].',x=>transformPair([x,1],[x+2],'Row','Dot product'),x=>c.f(x)+' × 1 + 1 × 2 = '+c.f(x+2));
  if(op==='mask')return ex('the mask keeps position 1 and blocks position 2, which becomes 0 here (−∞ before a softmax).',x=>transformPair([x,1.2],[x,0],'Before','After mask'),x=>'['+c.f(x)+', 1.2] → ['+c.f(x)+', 0]');
  if(op==='gather')return ex('read entries 3 and 1 of [x, 1, 3] by index.',x=>transformPair([x,1,3],[3,x],'Source','Gathered'),x=>'[3, '+c.f(x)+']');
  if(op==='topk')return ex('keep the 2 largest of [x, 0.4, 1.2, −0.3].',x=>{const s=[x,.4,1.2,-.3];return transformPair(s,[...s].sort((p,q)=>q-p).slice(0,2),'Scores','Kept')},x=>'keep '+[x,.4,1.2,-.3].sort((p,q)=>q-p).slice(0,2).map(v=>c.f(v)).join(' and '));
  if(op==='concat')return ex('join [x] and [1, 2] end to end.',x=>transformPair([x],[x,1,2],'First part','Joined'),x=>'['+c.f(x)+', 1, 2]');
  if(op==='cache')return ex('store this token\'s value after two earlier ones; later tokens read all three.',x=>transformPair([1,2],[1,2,x],'Stored','After writing'),x=>'[1, 2, '+c.f(x)+']');
  if(op==='repeat')return ex('copy one value into four streams.',x=>transformPair([x],[x,x,x,x],'One stream','Four copies'),x=>'4 × '+c.f(x));
  if(op==='cumsum')return ex('running total of [x, 1, 1].',x=>transformPair([x,1,1],[x,x+1,x+2],'Values','Running total'),x=>'['+c.f(x)+', '+c.f(x+1)+', '+c.f(x+2)+']');
  if(op==='hash')return ex('combine two token IDs into one table row: (31 × x + 7) mod 11.',x=>transformPair([x,7],[(31*x+7)%11],'Token IDs','Row'),x=>'(31 × '+x+' + 7) mod 11 = '+(31*x+7)%11,'Token ID',0,20,1,5);
  if(op==='replace')return ex('a placeholder position takes the value prepared for it (here 2); other positions keep theirs.',x=>transformPair([x,-1],[x,2],'Before','After'),x=>'['+c.f(x)+', 2]');
  if(op==='conv')return ex('two causal taps with weights [0.5, 1] over the previous value 1 and this one.',x=>transformPair([1,x],[.5+x],'Previous, current','Output'),x=>'0.5 × 1 + 1 × '+c.f(x)+' = '+c.f(.5+x));
  if(op==='delta')return unit('one state cell: decayed value 0.5 moves toward the new value with strength 0.75.',x=>.5+.75*(x-.5));
  if(op==='rotate')return ex('an orthogonal rotation mixes [x, 1] without changing its length.',x=>transformPair([x,1],[(x+1)/Math.SQRT2,(x-1)/Math.SQRT2],'Before','After'),x=>'['+c.f((x+1)/Math.SQRT2,3)+', '+c.f((x-1)/Math.SQRT2,3)+']');
  if(op==='rope_tables')return ex('one rotary frequency of 0.5 radians per position: the table holds cos and sin of position × 0.5.',x=>transformPair([x],[Math.cos(x*.5),Math.sin(x*.5)],'Position','cos, sin'),x=>'cos '+c.f(Math.cos(x*.5),3)+' · sin '+c.f(Math.sin(x*.5),3),'Position',0,16,1,3);
  return ex('this step is not simulated here; its code is cited under Details.',x=>transformPair([x],[],'Input',''),()=>'see Details');
 };

// Keep preview presentation local to the generated records.
operationList=(base=>function(i){
 const r=base(i);
 if(graphBranches()?.[0]?.gated_residual){
  for(const item of r.items){
   if(item.kind==='add'){item.label=item.detail='GR Write';item.pic=icon('gate');item.kind='gate'}
   else if(item.a){item.label=item.detail=graphSection(i,item.a).label}
  }
 }
 return r
})(operationList);
detailList=(base=>function(){
 const item=graphBranches()?.[0]?.gated_residual&&operationList(layer).items[section];
 if(item?.label==='GR Write')return [{n:'Gated residual write',s:'Raw stream + scaled update',ic:'gate',tags:[],d:'Each raw stream receives the block output multiplied by its own write weight. GR Read uses normalized streams to compute those weights.',example:{id:'op_step',args:{op:'write'}}}];
 return base()
})(detailList);

// Wrap only generated diagrams. Preserve the original topology and reroute long edges between rows.
measureNode=(base=>function(v,limit=1080,route=[]){
 if(!graphOf()?.autoPreview||!graphLaned(v))return base(v,limit,route);
 const kids=v.children(),ns=kids.nodes;
 if(!ns.length||!ns.every(n=>n.entry?.lane!=null))return base(v,limit,route);
 const cols=Math.max(3,Math.min(7,Math.floor((limit-42)/119)));
 const index=new Map(),used=new Set(),height=[];
 for(const n of ns){
  const t=n.entry={...n.entry,from:n.entry.from.map(e=>({...e}))};
  const deps=t.from.map(e=>index.get(e.n)).filter(Boolean);
  t.depth=Math.max(0,...deps.map(p=>p.depth+1));t.band=Math.floor(t.depth/cols);t.col=t.depth%cols;
  t.lane=deps.find(p=>p.band===t.band)?.lane||0;
  while(used.has([t.band,t.col,t.lane].join()))t.lane++;
  used.add([t.band,t.col,t.lane].join());height[t.band]=Math.max(height[t.band]||0,t.lane+1);
  index.set(t.n,t)
 }
 const total=height.reduce((a,b)=>a+b,0);
 for(const t of index.values())t.lane+=height.slice(0,t.band).reduce((a,b)=>a+b,0);
 let j=0;kids.inputs=Object.fromEntries(Object.entries(kids.inputs||{}).map(([k,val])=>[k,{...val,lane:total+j++}]));
 for(const t of index.values())for(const e of t.from){
  delete e.down;delete e.up;delete e.track;
  const p=index.get(e.n);
  if(p&&(p.lane!==t.lane||t.col!==p.col+1))e.track=t.lane-.48+.08*(p.col%3);
  if(e.n==='in'&&t.col>0)e.track=t.lane-.45;
 }
 const original=v.children;v.children=()=>kids;
 try{return base(v,limit,route)}finally{v.children=original}
})(measureNode);

// Label the stream read without changing graph endpoints or their wiring.
parts=(base=>function(i,a){
 const entries=base(i,a);
 if(!graphBranches()?.[0]?.gated_residual)return entries;
 return entries.map(e=>e.source?.name==='hc_norm'?{...e,s:'GR Read · '+e.s}:e);
})(parts);
