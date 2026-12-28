// Architecture model shared by Compare and the Reader overview: layer groups, block facts, the fact catalogue and
// number formatting. Pure functions of a model record; they read only the page data D (layer-kind names).
const fmt=n=>n==null?'—':n.toLocaleString('en-US'),esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('"','&quot;');
const scale=n=>n>=1e12?+(n/1e12).toFixed(2)+'T':n>=1e9?+(n/1e9).toFixed(1)+'B':+(n/1e6).toFixed(0)+'M';
const gib=n=>(n/2**30).toFixed(n<2**33?2:1)+' GiB';
const P=(m,k)=>m?.pub?.[k];

const active=m=>m.params.active||P(m,'params_active')||null;
const perTok=m=>{const c=m.cache||{};return (c.grow||0)+(c.window?c.window_full/c.window:0)};
const cacheAt=(m,t)=>{const c=m.cache||{};return (c.fixed||0)+(c.grow||0)*t+(c.window?c.window_full*Math.min(1,t/c.window):0)};
const friendlyKind=(m,k)=>{const at=P(m,'attention_type')||'attention';return ({linear_attention:'Gated DeltaNet',short_conv:'ShortConv',sliding_attention:'Sliding '+at,full_attention:m.pub.model_type==='qwen3_5'||/Gated DeltaNet/.test(at)?'Gated GQA':(m.layers.includes('sliding_attention')?'Global ':'')+at,kda_linear:'Kimi Delta Attention',mamba2:'Mamba-2',mlp:'MLP',gated_dsa_mla:'Gated DSA',full_attention_mla:P(m,'attention_output_gate')?'Gated MLA':'MLA'})[k]||D.kinds[k]||k};
const hasGlobal=m=>!!(P(m,'num_global_kv_heads')||P(m,'global_head_dim')&&P(m,'global_head_dim')!==P(m,'head_dim'));
const KNOWN_ICON=new Set(['sliding_attention','full_attention','full_attention_mla','linear_attention','kda_linear','mlp','gated_dsa_mla','window_attention']);
const bitsOf=m=>({fp8:8,bf16:16,fp16:16,fp32:32,mxfp4:4,int4:4,nf4:4,int8:8}[String(P(m,'released_weights_format')||'').toLowerCase()]||16);
const fmtName=m=>{const f=P(m,'released_weights_format');return f?String(f).toUpperCase():null};
function ranges(ix){const r=[];let s=ix[0],p=ix[0];for(const i of ix.slice(1)){if(i===p+1){p=i;continue}r.push([s,p]);s=p=i}r.push([s,p]);return r}
function rangeText(ix,total){const r=ranges(ix);if(r.length===1)return r[0][0]===r[0][1]?'Layer '+(r[0][0]+1):'Layers '+(r[0][0]+1)+'–'+(r[0][1]+1);
 const gaps=ix.slice(1).map((v,i)=>v-ix[i]);if(gaps.every(g=>g===gaps[0]))return 'Every '+gaps[0]+(gaps[0]===2?'nd':gaps[0]===3?'rd':'th')+' layer, from '+(ix[0]+1);
 return ix.length+' of '+total+' layers'}
const isMoeSec=s=>s&&(s.nodes||[]).some(n=>/^Router|^Experts$/.test(n.n));
function secFacts(m,s){const out=[],k=s.kind,lt=s.layer_type;
 if(k==='attention'){const mla=/mla/.test(lt||''),glob=/full|global/.test(lt||'')&&hasGlobal(m),lin=/linear|mamba|kda|delta|short_conv/.test(lt||'');
  if(lin){if(P(m,'linear_attn_num_heads'))out.push(['Heads',fmt(P(m,'linear_attn_num_heads'))]);if(P(m,'mamba_num_heads'))out.push(['Heads',fmt(P(m,'mamba_num_heads'))]);if(P(m,'mamba_state_size'))out.push(['State',fmt(P(m,'mamba_state_size'))]);return out}
  out.push(['Query heads',fmt(P(m,'num_attention_heads'))]);
  if(mla)out.push(['Cached latent',fmt(P(m,'mla_kv_lora_rank'))+(P(m,'mla_qk_rope_head_dim')?' + '+P(m,'mla_qk_rope_head_dim'):'')]);
  else out.push(['KV heads',fmt(glob&&P(m,'num_global_kv_heads')||P(m,'num_kv_heads'))]);
  out.push(['Head width',fmt(glob&&P(m,'global_head_dim')||P(m,'head_dim'))]);
  if(/sliding|window/.test(lt||'')&&P(m,'sliding_window'))out.push(['Window',fmt(P(m,'sliding_window'))]);
  if(s._kv)out.push(['Keys, values',s._kv]);
  const rope=(s.nodes||[]).map(n=>/RoPE/.test(n.n)&&(n.s||'').match(/θ ([\d,]+)/)).find(Boolean);if(rope)out.push(['RoPE base',rope[1]]);
  return out}
 if(k==='ffn'){if(isMoeSec(s)){const E=P(m,'moe_num_experts'),K=P(m,'moe_active_experts');out.push(['Experts',K+' of '+E]);out.push(['Expert width',fmt(P(m,'moe_expert_intermediate'))]);
   if(P(m,'moe_shared_experts'))out.push(['Shared',String(P(m,'moe_shared_experts'))]);
   const g=(s.nodes||[]).map(n=>/^Top-/.test(n.n)&&(n.s||'').match(/(\d+) group/)).find(Boolean);if(g)out.push(['Expert groups',g[1]]);
   if(P(m,'moe_parallel_block'))out.push(['Dense MLP beside',fmt(P(m,'dense_ffn_intermediate'))]);return out}
  const w=P(m,'moe_num_experts')?P(m,'dense_ffn_intermediate'):P(m,'ffn_intermediate');if(w)out.push(['Width',fmt(w)]);
  const act=(s.nodes||[]).find(n=>/SiLU|GELU|ReLU/i.test(n.n));if(act)out.push(['Activation',act.n.replace(/\s*\(.*\)/,'')]);return out}
 if(k==='per_layer'&&P(m,'per_layer_input_size'))out.push(['Input per layer',fmt(P(m,'per_layer_input_size'))]);
 return out}
function secIcon(s){if(s.kind==='ffn')return isMoeSec(s)?'moe':'ff';if(s.kind==='per_layer')return 'gate';return KNOWN_ICON.has(s.layer_type)?s.layer_type:'full_attention'}
function secName(s){if(s.friendly)return s.label;if(s.kind==='ffn')return isMoeSec(s)?'Mixture of experts':'Dense feed-forward';if(s.kind==='per_layer')return 'Per-layer input';
 return (D.kinds[s.layer_type]||s.label||'Attention')}
function groupsOf(m){const g=m.graph,total=m.layers.length,out=[];
 if(g){const bySig=new Map();const semSig=k=>{const x=g.sections[k]||{};return [x.kind,x.layer_type,x.kind==='ffn'?(isMoeSec(x)?'moe':'dense'):''].join('~')};
 g.layers.forEach((row,i)=>{const sig=row.map(semSig).join('|');if(!bySig.has(sig)){const secs=row.map(k=>({key:k,...g.sections[k]})).filter(s=>s.kind);bySig.set(sig,{sig,secs,ix:[]});out.push(bySig.get(sig))}bySig.get(sig).ix.push(i)})}
 else{const dl=P(m,'dense_layers')||0,moe=!!P(m,'moe_num_experts'),by=new Map();
  // hybrids that list MLP as its own layer kind run one operation per layer: mixer layers get no feed-forward, MLP layers only one
  const single=m.layers.includes('mlp');
  m.layers.forEach((lt,i)=>{const cat=moe&&i>=dl?'moe':'dense',sig=lt+'|'+cat;if(!by.has(sig)){const ff={kind:'ffn',label:cat,nodes:cat==='moe'?[{n:'Router'},{n:'Experts'}]:[]};
   const att={kind:'attention',layer_type:lt,label:friendlyKind(m,lt),friendly:true,nodes:[],features:[]};
   by.set(sig,{sig,secs:single?(lt==='mlp'?[ff]:[att]):[att,ff],ix:[],record:true});out.push(by.get(sig))}by.get(sig).ix.push(i)})}
 if(g)for(const gr of out){const at=gr.secs.find(x=>x.kind==='attention');if(!at)continue;let ru=0,st=0;
  for(const i of gr.ix){const row=g.layers[i]||[],sec=row.map(k=>g.sections[k]).find(x=>x&&x.kind==='attention');const f=sec&&sec.features||[];if(f.includes('kv_reuse'))ru++;else if(f.includes('kv_store'))st++}
  const t=[];if(ru)t.push(ru===gr.ix.length?'reused from an earlier layer':ru+' of '+gr.ix.length+' layers reuse an earlier layer’s');if(st)t.push(st+' kept for later layers');at._kv=t.join('; ')||null}
 const seen={};for(const gr of out){const att=gr.secs.find(s=>s.kind==='attention'),ff=gr.secs.find(s=>s.kind==='ffn');
  const base=(att?att.layer_type:'none');seen[base]=(seen[base]||0)+1;gr.align=base+'#'+seen[base];gr.range=rangeText(gr.ix,total);gr.n=gr.ix.length;gr.lt=att?att.layer_type:(ff?'mlp':'other')}
 return out}
const blockName=g=>{const ff=g.secs.find(s=>s.kind==='ffn'),at=g.secs.find(s=>s.kind==='attention');if(!at&&ff)return 'Feed-forward layer';if(at&&!ff)return secName(at)+' layer';const an=secName(at).replace(/ \(full\)/,'');return an+' + '+(ff&&isMoeSec(ff)?'MoE':'dense FFN')};
const ropeBase=m=>{if(!m.graph)return null;for(const s of Object.values(m.graph.sections))for(const n of s.nodes||[]){const r=/RoPE/.test(n.n)&&(n.s||'').match(/θ ([\d,]+)/);if(r)return +r[1].replace(/,/g,'')}return null};
const groupsN=m=>{if(!m.graph)return null;for(const s of Object.values(m.graph.sections))for(const n of s.nodes||[]){const r=/^Top-/.test(n.n)&&(n.s||'').match(/(\d+) group/);if(r)return +r[1]}return P(m,'moe_num_experts')?null:null};
const FACTS=[
 ['Size','params','Parameters',m=>m.params.total,scale],['Size','active','Active per token',m=>active(m)||m.params.total,scale],['Size','layers','Layers',m=>m.layers.length,fmt],
 ['Size','hidden','Hidden width',m=>P(m,'hidden_size'),fmt],['Size','vocab','Vocabulary',m=>P(m,'vocab_size'),fmt],['Size','context','Context',m=>m.context,fmt],['Size','format','Released weights',m=>fmtName(m),String],
 ['Attention','atype','Attention type',m=>P(m,'attention_type'),String],['Attention','q','Query heads',m=>P(m,'num_attention_heads'),fmt],['Attention','kv','Key-value heads',m=>P(m,'attention_type')==='MLA'?null:P(m,'num_kv_heads'),fmt],
 ['Attention','hd','Head width',m=>P(m,'head_dim'),fmt],['Attention','gkv','Global-layer KV heads',m=>P(m,'num_global_kv_heads'),fmt],['Attention','ghd','Global-layer head width',m=>P(m,'global_head_dim'),fmt],
 ['Attention','win','Sliding window',m=>P(m,'sliding_window'),fmt],['Attention','rope','RoPE base',ropeBase,fmt],['Attention','latent','MLA cached latent',m=>P(m,'mla_kv_lora_rank'),fmt],['Attention','qkn','Query and key norm',m=>P(m,'qk_norm')?'Yes':null,String],
 ['Feed-forward','dl','Dense layers',m=>P(m,'moe_num_experts')?(P(m,'dense_layers')||0):m.layers.length,fmt],['Feed-forward','dw','Dense width',m=>P(m,'moe_num_experts')?P(m,'dense_ffn_intermediate'):P(m,'ffn_intermediate'),fmt],
 ['Feed-forward','E','Experts stored',m=>P(m,'moe_num_experts'),fmt],['Feed-forward','K','Experts per token',m=>P(m,'moe_active_experts'),fmt],['Feed-forward','ew','Expert width',m=>P(m,'moe_expert_intermediate'),fmt],
 ['Feed-forward','sh','Shared experts',m=>P(m,'moe_shared_experts'),fmt],['Feed-forward','grp','Expert groups',groupsN,fmt],['Feed-forward','score','Router scoring',m=>P(m,'moe_scoring'),String],
 ['Attention','ql','Query compression',m=>P(m,'mla_q_lora_rank'),fmt],['Attention','vhd','Value head width',m=>P(m,'v_head_dim'),fmt],
 ['Feed-forward','rscale','Routing scale',m=>{const s=m.graph&&Object.values(m.graph.sections).flatMap(x=>x.nodes).find(n=>n.id==='scale');return s&&s.attrs?s.attrs.factor:null},v=>'× '+v],
 ['Feed-forward','gsel','Group selection',m=>{const s=m.graph&&Object.values(m.graph.sections).flatMap(x=>x.nodes).find(n=>n.id==='groups');return s?s.s:null},String],
 ['Other','mtp','Multi-token prediction',m=>P(m,'num_mtp_layers')||null,v=>v+' module'+(v>1?'s':'')],['Other','ple','Per-layer input',m=>P(m,'per_layer_input_size'),fmt],['Other','kvs','Layers reusing K, V',m=>P(m,'kv_shared_layer_count'),fmt],['Other','vis','Vision encoder layers',m=>P(m,'vision_encoder_layers'),fmt],
 ['Memory','xkv','Expanded K, V per token',m=>{const r=(m.cache.runtimes||[]).find(r=>r.representation==='expanded_kv');return r?r.grow:null},v=>(v/2**20).toFixed(2)+' MiB'],
 ['Memory','wmem','Weights as released',m=>m.params.total*bitsOf(m)/8,gib],['Memory','cpt','Cache per token',m=>perTok(m),v=>v>=2**20?(v/2**20).toFixed(2)+' MiB':Math.round(v/1024)+' KiB'],
 ['Memory','c32','Cache at 32k tokens',m=>cacheAt(m,Math.min(32768,m.context)),gib]].map(([g,id,t,get,f])=>({g,id,t,get,f}));
const PRESETS={'Quick look':['params','active','layers','hidden','context','atype','E'],'Inference cost':['active','format','wmem','cpt','c32','kv','context'],
 'Attention':['atype','q','kv','hd','ql','latent','vhd','gkv','ghd','win','rope','qkn'],'Experts':['E','K','ew','sh','grp','rscale','gsel','dl','dw','score']};
function period(ls){const n=ls.length;for(let p=1;p<=n/2;p++)if(ls.every((k,i)=>k===ls[i%p]))return p;return n}
const kname=k=>(D.kinds[k]||k).toLowerCase();
function runs(ls){const r=[];for(const k of ls){if(r.length&&r[r.length-1][0]===k)r[r.length-1][1]++;else r.push([k,1])}return r}
function schedOf(ls){const p=period(ls),r=runs(ls.slice(0,p));return p===ls.length&&r.length>4?'mixed:'+ls.join():r.map(([k,c])=>c+k).join('+')}
function schedText(m){const ls=m.layers,p=period(ls),r=runs(ls.slice(0,p));return p===ls.length&&r.length>4?'no repeating block':r.map(([k,c])=>c+' '+kname(k)).join(' + ')+(p<ls.length?' per block':'')}
