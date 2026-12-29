// Compare page: state, tabs, picker and layout. Model logic lives in reader/diagram/architecture.js and drawings in
// reader/diagram/drawings.js; the Reader's glyph code is injected from reader/diagram at build time.
const D=__DATA__,MS=D.models,$=id=>document.getElementById(id);
const iconMap={Meta:'meta',OpenAI:'openai',DeepSeek:'deepseek','Moonshot AI':'kimi',Google:'google','Alibaba Qwen':'qwen',Microsoft:'microsoft',NVIDIA:'nvidia','Mistral AI':'mistral','Liquid AI':'liquid','Z.ai':'zai',baidu:'baidu'};
const logo=m=>{if(iconMap[m.publisher]&&D.icons[iconMap[m.publisher]])return '<img src="'+D.icons[iconMap[m.publisher]]+'" alt="">';
 const t=(m.publisher.match(/[A-Za-z0-9]+/g)||['?']).slice(0,2).map(w=>w[0]).join('').toUpperCase();
 return '<img alt="" src="data:image/svg+xml,'+encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><rect width="24" height="24" rx="6" fill="#eaf0fb"/><text x="12" y="12.5" text-anchor="middle" dominant-baseline="central" font-family="system-ui" font-weight="700" font-size="9" fill="#334968">'+t+'</text></svg>')+'">'};
const byId=Object.fromEntries(MS.map(m=>[m.id,m]));
const SIDE={a:{c:'#244ed6',t:'#edf3ff',name:'A'},b:{c:'#00836d',t:'#e2f6ef',name:'B'}};
let A=null,B=null,onlyDiff=false,bits='rel',tok=8192;
const bitsFor=m=>bits==='rel'?bitsOf(m):bits;
const memAt=(m,t)=>m.params.total*bitsFor(m)/8+cacheAt(m,Math.min(t,m.context));
function mkS(){const ms=[A,B].filter(Boolean);
 const maxH=Math.max(...ms.map(m=>P(m,'hidden_size')||1)),maxL=Math.max(...ms.map(m=>m.layers.length));
 const ffnMax=Math.max(1,...ms.map(m=>P(m,'moe_num_experts')?P(m,'dense_ffn_intermediate')||0:P(m,'ffn_intermediate')||0));
 const big=Math.max(...ms.map(m=>m.params.total)),unit=[1e8,2.5e8,5e8,1e9,2e9,5e9,1e10,2e10].find(u=>big/u<=640)||5e10;
 const usedW=m=>{const E=P(m,'moe_num_experts');if(!E)return P(m,'ffn_intermediate')||0;const ew=P(m,'moe_expert_intermediate')||0;
  return (P(m,'moe_active_experts')||0)*ew+(P(m,'moe_shared_experts')||0)*(P(m,'moe_shared_expert_intermediate')||ew)+(P(m,'moe_parallel_block')?P(m,'dense_ffn_intermediate')||0:0)};
 const maxW=Math.max(1,...ms.map(usedW)),maxE=Math.max(0,...ms.map(m=>P(m,'moe_num_experts')||0));
 const S={unit,side:Math.max(4,Math.min(9,Math.ceil(Math.sqrt(big/unit/3)))),width:w=>200*w/maxW,cols:Math.min(32,Math.max(8,Math.ceil(Math.sqrt(maxE*2))))};
 return {S,usedW,unit}}
function visuals(){const ms=[A,B].filter(Boolean),{S,usedW,unit}=mkS();
 const T=pair(A&&pileParts(A,S),B&&pileParts(B,S)),H=pair(A&&headParts(A),B&&headParts(B)),Fd=pair(A&&ffnParts(A,S),B&&ffnParts(B,S)),Ex=pair(A&&expertParts(A,S),B&&expertParts(B,S));
 const kinds=m=>{const c={};m.layers.forEach(k=>c[k]=(c[k]||0)+1);return Object.entries(c).map(([k,v])=>'<span class="sw" style="background:'+color(k)[3][1]+';border-color:'+color(k)[3][3]+'"></span>'+v+' '+esc(kname(k))).join('<br>')};
 const cap={
  tower:m=>{const t=m.params.total,a=active(m);return '<b>'+scale(t)+' parameters'+(a?', '+scale(a)+' used per token':', all used by every token')+'</b><span class="detail">'+(a?Math.round(a/t*100)+'% of the weights work on each token':'Dense: no routing')+' · '+m.layers.length+' layers × '+fmt(P(m,'hidden_size'))+' wide</span>'},
  heads:m=>{const q=P(m,'num_attention_heads'),kv=P(m,'num_kv_heads');if(!q)return '<span class="muted">Not published</span>';
   return P(m,'attention_type')==='MLA'?'<b>'+q+' query heads read one compressed latent</b><span class="detail">The cache keeps '+fmt(P(m,'mla_kv_lora_rank'))+' latent values'+(P(m,'mla_qk_rope_head_dim')?' + '+P(m,'mla_qk_rope_head_dim')+' for position':'')+' per token instead of '+q+' keys and values</span>'
    :kv===q?'<b>'+q+' heads, each with its own keys and values</b>':'<b>'+q+' query heads share '+kv+' key-value heads</b><span class="detail">'+Math.round(q/kv)+' queries read each key-value head · '+fmt(P(m,'head_dim'))+' wide per head</span>'},
  experts:m=>{const E=P(m,'moe_num_experts'),K=P(m,'moe_active_experts');return !E?'<b>No experts</b><span class="detail">The one feed-forward above is all there is</span>':'<b>'+E+' experts stored, '+K+' used per token</b><span class="detail">The router picks a different '+K+' for every token; the lit tiles show how many, not which.</span>'},
  ffn:m=>{const E=P(m,'moe_num_experts'),u=usedW(m);if(!u)return '<span class="muted">Not published</span>';
   if(!E)return '<b>Each token passes through all '+fmt(u)+' of its width</b><span class="detail">One dense feed-forward, nothing stored beyond what is used</span>';
   const sh=P(m,'moe_shared_experts'),K=P(m,'moe_active_experts');
   return '<b>Each token passes through '+fmt(u)+' of width</b><span class="detail">'+K+' of '+E+' experts, '+fmt(P(m,'moe_expert_intermediate'))+' wide each'+(sh?' · '+sh+' shared expert':'')+(P(m,'moe_parallel_block')?' · a '+fmt(P(m,'dense_ffn_intermediate'))+'-wide dense MLP':'')+'.</span>'}};
 const cell=(m,svg,c)=>!m?pending:'<figure>'+(svg||'')+'<figcaption>'+c(m)+'</figcaption></figure>';
 const legend={tower:'Each cube is '+scale(unit)+' parameters, on both sides. <span class="li"><i class="lg" style="background:#1c50f5"></i>used by every token</span><span class="li"><i class="lg" style="background:#e7edf7"></i>stored, used only when routed to</span>',
  heads:'<span class="li"><i class="lg" style="background:#c9dbff"></i>query head</span> <span class="li"><i class="lg" style="background:#8bdbcd"></i>key-value head</span>'+(ms.some(m=>P(m,'attention_type')==='MLA')?' <span class="li"><i class="lg" style="background:#ffcf8f"></i>compressed latent</span>':''),
  experts:'One tile per expert, the same size on both sides. <span class="li"><i class="lg" style="background:#1c50f5"></i>used per token</span><span class="li"><i class="lg" style="background:#e7edf7"></i>waiting</span>',
  ffn:'Width one token passes through, to one scale on both sides. <span class="li"><i class="lg" style="background:#1c50f5"></i>routed expert</span><span class="li"><i class="lg" style="background:#ffcf8f"></i>shared expert</span> <span class="li"><i class="lg" style="background:#8bdbcd"></i>dense block</span>'};
 const vrow=(name,sub,svgs,c)=>'<div class="vrow"><div class="dk"><b>'+name+'</b><span class="vsub">'+sub+'</span></div><div class="dv">'+cell(A,svgs[0],c)+'</div><div class="dv">'+cell(B,svgs[1],c)+'</div></div>';
 const key=(...xs)=>xs.map(([c,t])=>'<span class="li"><i class="lg" style="background:'+c+'"></i>'+t+'</span>').join('');
 return {size:vrow('Size','1 cube = '+scale(unit)+' parameters<br>'+key(['#1c50f5','used per token'],['#e7edf7','stored only']),T,cap.tower),
  heads:vrow('Attention heads',key(['#c9dbff','query head'],['#8bdbcd','key-value head'])+(ms.some(m=>P(m,'attention_type')==='MLA')?key(['#ffcf8f','compressed latent']):''),H,cap.heads),
  ffn:vrow('Feed-forward','Width each token passes through, same scale<br>'+key(['#1c50f5','expert'],['#ffcf8f','shared'],['#8bdbcd','dense']),Fd,cap.ffn),
  experts:ms.some(m=>P(m,'moe_num_experts'))?vrow('Experts','1 tile = 1 expert<br>'+key(['#1c50f5','used per token'],['#e7edf7','waiting']),Ex,cap.experts):''}}

const readerHref=m=>'/models/'+m.id.toLowerCase();
const overviewHref=m=>'#model='+encodeURIComponent(m.id);
function blueprint(){const ga=A?groupsOf(A):[],gb=B?groupsOf(B):[],keys=[];
 for(const g of [...ga,...gb])if(!keys.includes(g.align))keys.push(g.align);
 // order rows by where the block first appears in either model
 const firstAt=k=>Math.min(...[ga,gb].map(gs=>{const x=gs.find(g=>g.align===k);return x?x.ix[0]/(gs===ga?A:B).layers.length:9}));keys.sort((x,y)=>firstAt(x)-firstAt(y));
 const factMap=(m,g)=>{const f={};if(g)for(const s of g.secs)for(const [l,v] of secFacts(m,s))f[secName(s)+'·'+l]=v;return f};
 const both=A&&B;
 const chip=(label,v,other)=>'<span class="bf'+(both&&other!==undefined&&other!==v?' d':both?' s':'')+'"><i>'+esc(label)+'</i>'+esc(v)+'</span>';
 const blockHTML=(m,g,og,side)=>{if(!m)return '<div class="bcell">'+pending+'</div>';if(!g)return '<div class="bcell gap"></div>';
  const of=og?factMap(side==='a'?B:A,og):{};
  const norm=P(m,'normalization_type')&&/layer/i.test(P(m,'normalization_type'))?'LayerNorm':'RMSNorm',sandwich=!!P(m,'sandwich_norm');
  const secs=g.secs.filter(s=>['attention','ffn','per_layer'].includes(s.kind)).map(s=>{const nm=secName(s);
   const sk=g.align+'|'+s.kind,isOpen=openSec===sk;
   const box='<button class="bsec'+(isOpen?' open':'')+'" onclick="secOpen(event,\''+g.align+'\',\''+s.kind+'\')" aria-expanded="'+isOpen+'"><span class="bsec-h">'+glyph(m,secIcon(s),nm,40,30)+'<b>'+esc(nm)+'</b><i class="bgo">'+(isOpen?'Close':'Open')+'</i></span><span class="bfs">'+secFacts(m,s).map(([l,v])=>chip(l,v,og?of[nm+'·'+l]:undefined)).join('')+'</span></button>';
   return '<div class="ru"><div class="radd"><span>⊕</span> Residual add</div>'+box+'<div class="rnorm">'+(s.kind==='per_layer'?'Gated by the per-layer input':sandwich?norm+' before & after':norm)+'</div></div>'}).reverse().join('');
  const lt=g.lt,c=color(lt)[3];
  return '<div class="bcell"><div class="block'+(openSec&&openSec.startsWith(g.align+'|')?' open':'')+'">'+
   '<div class="bhead"><span class="bx" style="color:'+c[3]+'">'+g.n+'×</span><span class="bt"><b>'+esc(blockName(g))+'</b><span class="br">'+esc(g.range)+'</span></span><span class="bstk"><svg viewBox="-24 -34 48 46">'+arr(Math.min(4,g.n),i=>tile(0,4-i*7,22,6,c)).toString()+'</svg></span></div>'+
   '<div class="bbody">'+secs+'</div></div></div>'};
 const flow=(lab,fa,fb,ic)=>'<div class="brow io"><div class="bcell">'+(A?'<div class="io-b">'+glyph(A,ic,lab,38,28)+'<span><b>'+lab+'</b>'+fa+'</span></div>':pending)+'</div><div class="bmid"></div><div class="bcell">'+(B?'<div class="io-b">'+glyph(B,ic,lab,38,28)+'<span><b>'+lab+'</b>'+fb+'</span></div>':pending)+'</div></div>';
 const ioval=(m,v,o)=>'<span class="bf'+(both?(v!==o?' d':' s'):'')+'">'+esc(v)+'</span>';
 const emb=m=>m?(fmt(P(m,'vocab_size'))+' tokens × '+fmt(P(m,'hidden_size'))):'';
 const head=m=>m?(P(m,'tied_embeddings')?'Tied to the embedding':'Own '+fmt(P(m,'vocab_size'))+'-way projection')+(P(m,'final_logit_softcapping')?' · soft-cap '+P(m,'final_logit_softcapping'):''):'';
 const mtpN=m=>m?(P(m,'num_mtp_layers')||0):0,nextT=m=>m?(mtpN(m)?'Next token + '+mtpN(m)+' MTP draft module':'Next token'):'';
 let rows=flow('Prediction',ioval(A,nextT(A),nextT(B)),ioval(B,nextT(B),nextT(A)),'out')+flow('Output head',ioval(A,head(A),head(B)),ioval(B,head(B),head(A)),'out')+flow('Final norm',ioval(A,A&&(P(A,'normalization_type')&&/layer/i.test(P(A,'normalization_type'))?'LayerNorm':'RMSNorm')+' · '+fmt(P(A,'hidden_size')),B&&(P(B,'normalization_type')&&/layer/i.test(P(B,'normalization_type'))?'LayerNorm':'RMSNorm')+' · '+fmt(P(B,'hidden_size'))),ioval(B,B&&(P(B,'normalization_type')&&/layer/i.test(P(B,'normalization_type'))?'LayerNorm':'RMSNorm')+' · '+fmt(P(B,'hidden_size')),A&&(P(A,'normalization_type')&&/layer/i.test(P(A,'normalization_type'))?'LayerNorm':'RMSNorm')+' · '+fmt(P(A,'hidden_size'))),'norm');
 for(const k of [...keys].reverse()){const a=ga.find(g=>g.align===k),b=gb.find(g=>g.align===k);
  rows+='<div class="brow">'+blockHTML(A,a,b,'a')+'<div class="bmid"></div>'+blockHTML(B,b,a,'b')+'</div>';
  if(openSec&&openSec.startsWith(k+'|')){const kind=openSec.split('|')[1],sa=a&&{...a.secs.find(s=>s.kind===kind),record:a.record},sb=b&&{...b.secs.find(s=>s.kind===kind),record:b.record};
   const sa2=sa&&sa.kind?sa:null,sb2=sb&&sb.kind?sb:null;   rows+='<div class="bparts mech-open"><div class="mech-t"><b>'+esc(secName(sa2||sb2))+'</b><a class="lnk" href="'+readerHref((sa2?A:B))+'" target="_blank" rel="noopener">Every step in the Reader ↗</a><button class="lnk" onclick="openSec=null;render()">Close</button></div>'+secDetail(sa2,sb2,kind)+'</div>'}}
 rows+=flow('Embedding',ioval(A,emb(A),emb(B)),ioval(B,emb(B),emb(A)),'embed')+flow('Input tokens',ioval(A,'Token ids','Token ids'),ioval(B,'Token ids','Token ids'),'embed');
 const tag=m=>m?'<span class="tot">'+scale(m.params.total)+(active(m)?' · '+scale(active(m))+' active':'')+' · '+m.layers.length+' layers</span>':'';
 return '<section class="blueprint'+(B?'':' solo')+'">'+
  '<div class="brow tops"><div class="bcell">'+tag(A)+'</div><div class="bmid"></div><div class="bcell">'+tag(B)+'</div></div>'+rows+'</section>'}
function summaryParts(){if(!(A&&B))return null;const a=A,b=B,na=a.title,nb=b.title;
 const L=m=>m.layers.length,at=m=>P(m,'attention_type'),E=m=>P(m,'moe_num_experts')||0,K=m=>P(m,'moe_active_experts')||0,H=m=>P(m,'num_attention_heads'),dl=m=>E(m)?(P(m,'dense_layers')||0):null;
 const scaleOf=m=>{const s=m.graph&&Object.values(m.graph.sections).flatMap(x=>x.nodes).find(n=>n.id==='scale');return s&&s.attrs?s.attrs.factor:null};
 const grp=m=>{const s=m.graph&&Object.values(m.graph.sections).flatMap(x=>x.nodes).find(n=>n.id==='groups');const r=s&&(s.s||'').match(/(\d+) of (\d+) groups/);return r?[+r[1],+r[2]]:null};
 const mtp=m=>P(m,'num_mtp_layers')||0,ratio=(x,y)=>{const r=Math.max(x,y)/Math.min(x,y);return r===2?'twice':r===4?'four times':r>=10?'about '+Math.round(r).toLocaleString('en-US')+'×':(+r.toFixed(1))+'×'};
 const fewer=(x,y)=>{const r=Math.max(x,y)/Math.min(x,y);return r===2?'half as many':r===4?'a quarter as many':r===3?'a third as many':(+r.toFixed(1))+'× fewer'};
 const lname=(m,i)=>{const g=m.graph;if(g){const row=g.layers[i]||[],sec=row.map(k=>g.sections[k]).find(x=>x&&x.kind==='attention');if(sec)return sec.label}return friendlyKind(m,m.layers[i])};
 const mix=m=>{const c={};m.layers.forEach((k,i)=>{const n=lname(m,i);c[n]=(c[n]||0)+1});return Object.entries(c).map(([k,v])=>v+' '+k).join(' + ')},kset=m=>[...new Set(m.layers)].sort().join();
 const both=[],sameMix=kset(a)===kset(b);if(L(a)===L(b))both.push(L(a)+' '+(sameMix&&at(a)&&at(a)===at(b)?at(a)+' ':'')+'layers');else if(sameMix&&at(a)&&at(a)===at(b))both.push(at(a)+' attention');
 if(P(a,'hidden_size')===P(b,'hidden_size'))both.push('a '+fmt(P(a,'hidden_size'))+'-wide hidden state');
 if(sameMix&&new Set(a.layers).size>1&&schedOf(a.layers)===schedOf(b.layers))both.push('the same layer pattern ('+schedText(a)+')');
 const routeSame=E(a)&&E(b)&&K(a)===K(b);
 const s1=both.length||routeSame?'<p class="lead"><b>Both models '+(both.length?'use '+(both.length>1?both.slice(0,-1).join(', ')+' and '+both.at(-1):both[0]):'')+(both.length&&routeSame?', and ':'')+(routeSame?'route each token to '+K(a)+' experts':'')+'.</b></p>':'';
 const d=[];
 if(E(a)&&E(b)&&E(a)!==E(b)){const [bg,sm]=E(a)>E(b)?[a,b]:[b,a],pct=Math.round((E(bg)/E(sm)-1)*100);d.push(bg.title+' offers '+(pct<100?pct+'% more':ratio(E(bg),E(sm))+' as many')+' routed experts ('+E(bg)+' vs '+E(sm)+').')}
 if(!!E(a)!==!!E(b)){const [mo,de]=E(a)?[a,b]:[b,a];d.push(mo.title+' routes each token through '+K(mo)+' of '+E(mo)+' experts; '+de.title+' runs all of its feed-forward weights for every token.')}
 if(H(a)&&H(b)&&H(a)!==H(b)){const [mo,le]=H(a)>H(b)?[a,b]:[b,a];d.push(le.title+' uses '+fewer(H(mo),H(le))+' attention heads ('+H(le)+' vs '+H(mo)+').')}
 const ga=grp(a),gb=grp(b);if(!!ga!==!!gb){const [g,u]=ga?[a,b]:[b,a],gg=ga||gb;d.push(g.title+' first keeps '+gg[0]+' of '+gg[1]+' expert groups before picking experts; '+u.title+' ranks all of its experts at once.')}
 if(dl(a)!=null&&dl(b)!=null&&dl(a)!==dl(b))d.push(na+' starts with '+dl(a)+' dense layer'+(dl(a)===1?'':'s')+', '+nb+' with '+dl(b)+', before the expert layers begin.');
 if(!!mtp(a)!==!!mtp(b))d.push((mtp(a)?na:nb)+' adds a multi-token prediction module.');
 const sa=scaleOf(a),sb=scaleOf(b);if(sa&&sb&&sa!==sb)d.push('Routed expert weights are scaled by '+sa+' in '+na+' and '+sb+' in '+nb+'.');
 if(!sameMix)d.push(na+' is built from '+mix(a)+' layers; '+nb+' from '+mix(b)+'.');
 else if(L(a)!==L(b))d.push(na+' has '+L(a)+' layers, '+nb+' '+L(b)+'.');
 if(P(a,'hidden_size')!==P(b,'hidden_size'))d.push('Hidden width: '+fmt(P(a,'hidden_size'))+' in '+na+', '+fmt(P(b,'hidden_size'))+' in '+nb+'.');
 const wa=P(a,'sliding_window'),wb=P(b,'sliding_window');if(wa&&wb&&wa!==wb)d.push('Sliding layers look back '+fmt(wa)+' tokens in '+na+' and '+fmt(wb)+' in '+nb+'.');
 const gka=hasGlobal(a)?P(a,'num_global_kv_heads')||P(a,'num_kv_heads'):null,gkb=hasGlobal(b)?P(b,'num_global_kv_heads')||P(b,'num_kv_heads'):null;if(gka&&gkb&&gka!==gkb)d.push('Global layers keep '+gka+' key-value heads in '+na+' and '+gkb+' in '+nb+'.');
 if(!!P(a,'attention_k_eq_v')!==!!P(b,'attention_k_eq_v'))d.push((P(a,'attention_k_eq_v')?na:nb)+' takes values straight from the keys in its global layers.');
 const ra=ropeBase(a),rb=ropeBase(b);if(ra&&rb&&ra!==rb)d.push('Their RoPE base differs: '+fmt(ra)+' vs '+fmt(rb)+'.');
 if(a.params.total/b.params.total>=1.5||b.params.total/a.params.total>=1.5){const [bg,sm]=a.params.total>b.params.total?[a,b]:[b,a];d.push(bg.title+' stores '+ratio(bg.params.total,sm.params.total)+' the parameters ('+scale(bg.params.total)+' vs '+scale(sm.params.total)+').')}
 if(!!P(a,'kv_shared_layer_count')!==!!P(b,'kv_shared_layer_count')){const x=P(a,'kv_shared_layer_count')?a:b;d.push(x.title+' lets '+P(x,'kv_shared_layer_count')+' layers reuse keys and values from earlier layers.')}
 if(!!P(a,'per_layer_input_size')!==!!P(b,'per_layer_input_size'))d.push((P(a,'per_layer_input_size')?na:nb)+' feeds a per-layer input into every layer.');
 // why the same latent cache despite different heads
 let why='';const la=P(a,'mla_kv_lora_rank'),lb=P(b,'mla_kv_lora_rank');
 if(at(a)==='MLA'&&at(b)==='MLA'&&la===lb&&H(a)!==H(b)){const xa=(a.cache.runtimes||[]).find(r=>r.representation==='expanded_kv'),xb=(b.cache.runtimes||[]).find(r=>r.representation==='expanded_kv');
  why='<div class="why"><b>Why their caches match:</b> both cache only the '+fmt(la)+' latent values plus '+P(a,'mla_qk_rope_head_dim')+' rotary key values per token per layer ('+(perTok(a)/1024).toFixed(3).replace(/0+$/,'')+' KiB per token across all layers). The attention heads are rebuilt from that latent after the cache, so the head count never reaches it.'+
   (xa&&xb?' If a runtime expands the cache into full keys and values instead, the heads do count: '+na+' needs '+(xa.grow/2**20).toFixed(2)+' MiB per token and '+nb+' '+(xb.grow/2**20).toFixed(2)+' MiB.':'')+'</div>'}
 return {s1,d,why}}
let openSec=null,selStep=null;
function secOpen(ev,align,kind){ev.stopPropagation();const k=align+'|'+kind;openSec=openSec===k?null:k;selStep=null;render();
 const el=document.querySelector('.mech-open');if(el)el.scrollIntoView({behavior:'smooth',block:'nearest'})}

function secDetail(sa,sb,kind){const {S}=mkS();let pic='';
 const fig=(m,svg,c)=>'<figure>'+(svg||'')+'<figcaption>'+c+'</figcaption></figure>';
 if(kind==='attention'){const lin=s=>s&&/linear|mamba|kda|delta|short_conv/.test(s.layer_type||'');
  const kvOf=(m,s)=>{if(!s)return null;const f=secFacts(m,s).find(x=>x[0]==='KV heads');return f?+String(f[1]).replace(/,/g,''):null};
  const da=A&&sa&&!lin(sa)?headParts(A,{kv:kvOf(A,sa)}):null,db=B&&sb&&!lin(sb)?headParts(B,{kv:kvOf(B,sb)}):null;
  if(da||db){const [fa,fb]=pair(da,db);pic='<div class="sdpic'+(B?'':' one')+'">'+(A?fig(A,fa,sa?esc(secName(sa)):''):'')+(B?fig(B,fb,sb?esc(secName(sb)):''):'')+'</div>'}}
 if(kind==='ffn'){const moe=s=>s&&isMoeSec(s);
  const [fa,fb]=pair(A&&sa?ffnParts(A,S):null,B&&sb?ffnParts(B,S):null),[ea,eb]=pair(A&&moe(sa)?expertParts(A,S):null,B&&moe(sb)?expertParts(B,S):null);
  const cap=(m,s)=>!s?'':moe(s)?P(m,'moe_active_experts')+' of '+P(m,'moe_num_experts')+' experts per token'+(P(m,'moe_shared_experts')?' + '+P(m,'moe_shared_experts')+' shared':''):'One dense feed-forward';
  pic='<div class="sdpic'+(B?'':' one')+'">'+(A?fig(A,(fa||'')+(ea||''),cap(A,sa)):'')+(B?fig(B,(fb||'')+(eb||''),cap(B,sb)):'')+'</div>'}
 const fa=A&&sa?secFacts(A,sa):[],fb=B&&sb?secFacts(B,sb):[],labels=[];for(const [l] of [...fa,...fb])if(!labels.includes(l))labels.push(l);
 const v=(f,l)=>{const x=f.find(y=>y[0]===l);return x?x[1]:null};
 const rows=labels.map(l=>{const va=v(fa,l),vb=v(fb,l),d=A&&B&&va!==vb;if(onlyDiff&&A&&B&&!d)return '';
  return '<div class="sdrow'+(A&&B&&!d?' same':'')+'"><span>'+esc(l)+'</span><b>'+(va==null?'—':esc(va))+'</b>'+(B?'<b>'+(vb==null?'—':esc(vb))+'</b>':'')+'</div>'}).join('');
 return pic+(rows?'<div class="sdfacts'+(B?'':' one')+'">'+rows+'</div>':'')}

let tab='overview',custOpen=false;
function tabs(){const T=[['overview','Overview'],['architecture','Architecture'],['memory','Memory'],['customize','Customize']];if(!T.some(t=>t[0]===tab))tab='overview';
 return '<div class="tabs" role="tablist">'+T.map(([k,t])=>'<button role="tab" aria-selected="'+(tab===k)+'" class="'+(tab===k?'on':'')+'" onclick="tab=\''+k+'\';openSec=null;custOpen=false;render()">'+t+'</button>').join('')+
  (A&&B&&A.id!==B.id?'<label class="donly"><input type="checkbox" '+(onlyDiff?'checked':'')+' onchange="onlyDiff=this.checked;render()"><span class="sw"></span>Differences only</label>':'')+'</div>'}
function concise(){if(!(A&&B)||A.id===B.id)return '';const s=summaryParts();if(!s)return '';const more=s.d.slice(3);
 return '<div class="concise">'+s.s1+(s.d.length?'<ul class="diffs">'+s.d.slice(0,3).map(x=>'<li>'+esc(x)+'</li>').join('')+(more.length?'<li class="more"><details><summary>'+more.length+' more difference'+(more.length>1?'s':'')+'</summary><ul>'+more.map(x=>'<li>'+esc(x)+'</li>').join('')+'</ul></details></li>':'')+'</ul>':'')+'</div>'}
function memoryTab(){const ctxs=[4096,32768,131072].filter(t=>t<maxCtx());ctxs.push(maxCtx());if(!ctxs.includes(tok))tok=ctxs[0];
 const present=[A,B].filter(Boolean),scaleMax=Math.max(...present.map(m=>memAt(m,tok)));
 const bar=m=>{if(!m)return '';const w=m.params.total*bitsFor(m)/8,c=cacheAt(m,Math.min(tok,m.context)),over=tok>m.context;
  return '<div class="mbar"><span class="mname">'+esc(m.title)+'</span><b>'+gib(w+c)+'</b><div class="track"><i class="w" style="width:'+(w/scaleMax*100)+'%"></i><i class="c" style="width:'+(c/scaleMax*100)+'%"></i></div>'+
   '<span class="detail">'+gib(w)+' weights ('+bitsFor(m)+'-bit'+(bits==='rel'&&fmtName(m)?', '+fmtName(m)+' as released':'')+') · '+gib(c)+' cache'+(over?' · its context ends at '+fmt(m.context):'')+'</span></div>'};
 const s=A&&B?summaryParts():null;
 return '<div class="mem"><span class="seg">'+['rel',16,8,4].map(b=>'<button class="'+(b===bits?'on':'')+'" onclick="bits='+(b==='rel'?'\'rel\'':b)+';render()">'+(b==='rel'?'As released':b+'-bit')+'</button>').join('')+'</span>'+
  '<span class="seg">'+ctxs.map(t=>'<button class="'+(t===tok?'on':'')+'" onclick="tok='+t+';render()">'+(t>=1e6?(t/2**20).toFixed(0)+'M':Math.round(t/1024)+'k')+' tokens</button>').join('')+'</span></div>'+
  '<div class="legend"><span><i class="w"></i>Weights</span><span><i class="c"></i>Cache</span></div><div class="mbars">'+present.map(bar).join('')+'</div>'+(s&&s.why?s.why:'')}
function customizeTab(){const both=A&&B,vis=f=>relevant(f)&&(!factQ||f.t.toLowerCase().includes(factQ.toLowerCase())),groups=[...new Set(FACTS.map(f=>f.g))];
 const pick=FACTS.filter(f=>facts.includes(f.id));
 const rows=pick.map(f=>{const va=A?f.get(A):null,vb=B?f.get(B):null,d=both&&va!==vb;if(onlyDiff&&both&&!d)return '';
  const c=v=>v==null?'<span class="muted">—</span>':esc(f.f(v));return '<div class="crow'+(both&&!d?' same':'')+'"><div class="ck">'+f.t+'</div><div class="cv">'+c(va)+'</div>'+(B?'<div class="cv">'+c(vb)+'</div>':'')+'</div>'}).join('');
 const pr=Object.keys(PRESETS).map(k=>'<button class="'+(PRESETS[k].join()===facts.join()?'on':'')+'" onclick="facts=PRESETS[\''+k+'\'].slice();render()">'+k+'</button>').join('');
 const panel=custOpen?'<div class="cpop" role="dialog" aria-label="Choose properties"><div class="cpop-top"><input type="search" placeholder="Search properties" value="'+esc(factQ)+'" oninput="factQ=this.value;render();const i=document.querySelector(\'.cpop input\');i.focus();i.setSelectionRange(i.value.length,i.value.length)"><button class="lnk" onclick="custOpen=false;render()">Done</button></div><div class="cpop-list">'+
  groups.filter(g=>FACTS.some(f=>f.g===g&&vis(f))).map(g=>{const fs=FACTS.filter(f=>f.g===g&&vis(f)),n=fs.filter(f=>facts.includes(f.id)).length;
   return '<details'+(factQ?' open':'')+'><summary>'+g+'<span>'+n+' of '+fs.length+'</span></summary>'+fs.map(f=>'<label class="fck"><input type="checkbox" '+(facts.includes(f.id)?'checked':'')+' onchange="toggleFact2(\''+f.id+'\')">'+f.t+'</label>').join('')+'</details>'}).join('')+
  '</div><div class="cpop-foot"><button class="lnk" onclick="facts=[];render()">Clear all</button></div></div>':'';
 return '<div class="cust"><div class="cbar"><span class="seg presets">'+pr+'</span><div class="cwrap"><button class="pill" onclick="custOpen=!custOpen;render()" aria-expanded="'+custOpen+'">Choose properties ('+pick.length+') ▾</button>'+panel+'</div></div>'+
  '<div class="cust-res"><div class="crow chead"><div class="ck"></div><div class="cv">'+esc(A?A.title:'')+'</div>'+(B?'<div class="cv">'+esc(B.title)+'</div>':'')+'</div>'+(rows||'<p class="nobranch">Choose properties to compare.</p>')+'</div></div>'}
function toggleFact2(id){const i=facts.indexOf(id);i>=0?facts.splice(i,1):facts.push(id);facts=FACTS.map(f=>f.id).filter(x=>facts.includes(x));render()}

let solo=null;
function overviewHTML(m){const gs=groupsOf(m),E=P(m,'moe_num_experts');
 const kinds=[...new Set(m.layers)];const desc=[m.layers.length+' layers'+(gs.length>1?': '+gs.map(g=>g.n+' × '+blockName(g)).join(', '):''),
  P(m,'attention_type')?P(m,'attention_type')+' attention':null,E?P(m,'moe_active_experts')+' of '+E+' experts per token':null,fmt(P(m,'hidden_size'))+'-wide'].filter(Boolean).join(' · ');
 return '<div class="ov-h">'+logo(m)+'<div><h1>'+esc(m.title)+'</h1><p class="sub">'+esc(m.publisher)+' · '+scale(m.params.total)+(active(m)?' ('+scale(active(m))+' active)':'')+' · context '+fmt(m.context)+'</p></div>'+
  '<div class="ov-act"><button class="pill" onclick="choose(\'m\')">Change model</button><button class="pill" onclick="A=solo;B=null;solo=null;tab=\'architecture\';choose(\'b\')">Compare with…</button><a class="pill primary" href="'+readerHref(m)+'" target="_blank" rel="noopener">Interactive Reader ↗</a></div></div>'+
  '<p class="ov-desc">'+esc(desc)+'</p><div class="levels"><span class="on">1 · Architecture</span><span class="'+(openSec?'on':'')+'">2 · Mechanism</span><span class="'+(selStep?'on':'')+'">3 · Operation</span></div>'}

let facts=PRESETS['Quick look'].slice();
let factQ='';
const relevant=f=>!(A&&B)||f.get(A)!=null||f.get(B)!=null;
function slot(s,m){const S=SIDE[s];
 if(!m)return '<button class="slot vacant" style="--c:'+S.c+'" onclick="choose(\''+s+'\')"><svg viewBox="-30 -30 60 54">'+tile(0,10,22,8,pal)+tile(0,0,22,8,pal)+tile(0,-10,22,8,ice)+'</svg>Add model '+S.name+'</button>';
 return '<div class="slot" style="--c:'+S.c+'" role="button" tabindex="0" onclick="choose(\''+s+'\')">'+logo(m)+'<span class="t"><b>'+esc(m.title)+'</b><small class="sub">Model '+S.name+' · '+esc(m.publisher)+' · '+scale(m.params.total)+'</small>'+'<a class="rlink" href="'+overviewHref(m)+'" onclick="event.stopPropagation();openOverview(\''+m.id+'\');return false">Overview</a>'+'</span><button class="x" aria-label="Remove '+esc(m.title)+'" title="Remove" onclick="event.stopPropagation();clearSide(\''+s+'\')">✕</button></div>'}
function row(label,hint,cells,differs){if(onlyDiff&&!differs)return '';return '<div class="row3'+(differs?' diff':'')+'"><div class="k"><b>'+label+'</b>'+(hint||'')+'</div>'+cells.map(c=>'<div class="v">'+c+'</div>').join('')+'</div>'}
function section(title,sub,rows){const body=rows.join('');
 return '<section class="sec"><h2>'+title+'</h2>'+(sub?'<p class="sub">'+sub+'</p>':'')+(body||'<div class="row3"><div class="k"></div><div class="v nobranch" style="grid-column:2/-1">These two models do not differ here.</div></div>')+'</section>'}
const empty='<span class="muted">—</span>',pending='<span class="muted">Add a model</span>';

// IDs from a link that are not in the catalog (for example a removed model): named plainly, never substituted.
let missing=[];
const missingNotice=()=>missing.length?'<div class="notice" role="status">This link names '+missing.map(esc).join(' and ')+(missing.length>1?', which are':', which is')+' not in the ArchWatch catalog.</div>':'';
function render(){save();const app=$('app');$('navm').classList.toggle('current',!!solo);$('navc').classList.toggle('current',!solo);
 if(solo){const m=solo,keepA=A,keepB=B;A=m;B=null;
  let html=missingNotice()+overviewHTML(m)+blueprint();A=keepA;B=keepB;
  app.innerHTML=html;return}
 let html='<h1>Compare</h1><div class="slots">'+slot('a',A)+slot('b',B)+(A&&B?'<button class="swap" onclick="swap()" aria-label="Swap models" title="Swap">⇄</button>':'')+'</div>';
 html+=missingNotice();
 if(!A&&!B){app.innerHTML=html+emptyState();return}
 const same=A&&B&&A.id===B.id;
 if(same)html+='<div class="notice">Both sides show the same checkpoint, so nothing differs. <button onclick="choose(\'b\')">Choose another model for B</button></div>';
 if(!A||!B){const have=A||B,miss=A?'b':'a';html+='<div class="notice" style="background:#f3f6ff;border-color:#cfdaf8;color:#2b3a63">Add a second model to compare against '+esc(have.title)+'. Similar models:</div><div class="sugg">'+similar(have).map(m=>'<button onclick="setSide(\''+miss+'\',\''+m.id+'\')">'+logo(m)+esc(m.title)+' <span class="sub">'+scale(m.params.total)+'</span></button>').join('')+'</div>'}
 html+=tabs();
 const V=tab==='overview'?visuals():null;
 const body=tab==='overview'?concise()+'<div class="ovis">'+V.size+V.heads+V.ffn+V.experts+'</div>':tab==='architecture'?blueprint():tab==='memory'?memoryTab():customizeTab();
 html+='<div class="workspace">'+body+'</div>';
 app.innerHTML=html}
const order=k=>k.startsWith('Attention')?(/reuse/.test(k)?2:/global|full|mla/.test(k)?1:0):k==='Feed-forward'?3:4;
const maxCtx=()=>Math.max(A?.context||1,B?.context||1,2);
const PAIRS=[['google/gemma-4-31B-it','google/gemma-4-26B-A4B-it'],['deepseek-ai/DeepSeek-V3','moonshotai/Kimi-K2-Instruct'],['Qwen/Qwen3-30B-A3B','Qwen/Qwen3-235B-A22B'],
 ['google/gemma-4-E2B-it','google/gemma-4-E4B-it'],['google/gemma-3-27b-it','google/gemma-4-31B-it'],['meta-llama/Meta-Llama-3-8B-Instruct','mistralai/Mistral-Small-3.1-24B-Instruct-2503'],['openai/gpt-oss-20b','Qwen/Qwen3-30B-A3B']].filter(([a,b])=>byId[a]&&byId[b]);
function emptyState(){
 const ghost='<svg viewBox="-150 -110 300 210">'+arr(8,i=>tile(-62,60-i*14,40,12,i===5?ice:pal))+arr(5,i=>tile(62,60-i*20,40,18,i===2?teal:pal))+
  '<text x="0" y="96" text-anchor="middle" font-family="Plex" font-size="11" fill="#9a9c94">A · B</text></svg>';
 return '<div class="empty-state"><div><h2>Two architectures, side by side</h2><p>Pick any two of the '+MS.length+' models. Every number, layer, component and the memory each one needs lines up row by row, with what differs marked.</p>'+
  '<div class="row" style="gap:10px;margin-top:16px"><button class="pill primary" onclick="choose(\'a\')">Choose the first model</button></div>'+
  '<div class="sub" style="margin-top:22px">Or start from a comparison</div><div class="pairs">'+PAIRS.map(([a,b])=>'<button onclick="setPair(\''+a+'\',\''+b+'\')">'+logo(byId[a])+esc(byId[a].title)+' <span class="vs">vs</span> '+logo(byId[b])+esc(byId[b].title)+'</button>').join('')+'</div></div><div class="ghost">'+ghost+'</div></div>'}
function similar(m){return MS.filter(x=>x.id!==m.id).sort((x,y)=>Math.abs(Math.log(x.params.total/m.params.total))-Math.abs(Math.log(y.params.total/m.params.total))).slice(0,5)}

function stateUrl(q){return location.pathname+(q?(location.protocol==='file:'?'#':'?')+q:'')}
function save(){if(solo){history.replaceState(null,'',stateUrl('model='+encodeURIComponent(solo.id)+(openSec?'&mech='+encodeURIComponent(openSec):'')));return}
 const q=[A&&'a='+encodeURIComponent(A.id),B&&'b='+encodeURIComponent(B.id),(A||B)&&tab!=='overview'&&'tab='+tab,(A||B)&&tab==='customize'&&'facts='+facts.join(','),onlyDiff&&'diff=1'].filter(Boolean).join('&');history.replaceState(null,'',stateUrl(q))}
function openOverview(id){missing=[];solo=byId[id];openSec=null;selStep=null;render();scrollTo(0,0)}
function setSide(s,id){missing=[];if(s==='m'){solo=byId[id];openSec=null;selStep=null}else if(s==='a')A=byId[id];else B=byId[id];render()}
function setPair(a,b){missing=[];A=byId[a];B=byId[b];render()}
function clearSide(s){if(s==='a')A=null;else B=null;if(!A&&B){A=B;B=null}render()}
function swap(){[A,B]=[B,A];render()}
function choose(side){const d=$('dlg');
 d.innerHTML='<div class="row between"><h2>Choose model '+side.toUpperCase()+'</h2><button onclick="this.closest(\'dialog\').close()" aria-label="Close">✕</button></div><input type="search" placeholder="Search '+MS.length+' models or publishers" oninput="filterModels(this.value,\''+side+'\')" aria-label="Search models"><div class="list" id="matches"></div>';
 filterModels('',side);d.showModal();d.querySelector('input').focus()}
function filterModels(q,side){const ql=q.toLowerCase().trim(),hits=MS.filter(m=>(m.title+' '+m.publisher+' '+m.id).toLowerCase().includes(ql)).sort((x,y)=>{const r=m=>m.id===A?.id?0:m.id===B?.id?1:2;return r(x)-r(y)});
 $('matches').innerHTML=hits.length?hits.map(m=>{const tag=[A?.id===m.id&&'A',B?.id===m.id&&'B'].filter(Boolean),mine=(side==='a'?A:B)?.id===m.id;
  return '<button class="item'+(tag.length?' picked':'')+'"'+(mine?' aria-current="true"':'')+' onclick="$(\'dlg\').close();setSide(\''+side+'\',\''+m.id+'\')">'+logo(m)+'<span class="nm">'+esc(m.title)+'</span>'+(tag.length?'<small class="tag">✓ Comparing as '+tag.join(' and ')+'</small>':'<small>'+esc(m.publisher)+' · '+scale(m.params.total)+'</small>')+'</button>'}).join('')
  :'<div class="nores">No model matches “'+esc(q)+'”. Try a publisher name or a size such as 8B.</div>'}
const h=new URLSearchParams(location.hash.slice(1)||location.search);missing=['a','b','model'].map(k=>h.get(k)).filter(x=>x&&!byId[x]);A=byId[h.get('a')]||null;B=byId[h.get('b')]||null;if(!A&&B){A=B;B=null}
if(h.get('tab'))tab=h.get('tab');if(h.has('facts'))facts=h.get('facts').split(',').filter(x=>FACTS.some(f=>f.id===x));if(h.get('diff')==='1')onlyDiff=true;
if(h.get('model')&&byId[h.get('model')]){solo=byId[h.get('model')];if(h.get('mech'))openSec=h.get('mech')}
render();
