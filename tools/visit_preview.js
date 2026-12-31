(() => {
 const {trace:t,model:m,vision:v,drafter:d,correction:c,visit_graph:g}=candidate;
 const el=document.querySelector('#visit'), num=n=>n.toLocaleString('en-US');
 const esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
 const css=document.createElement('style');
 css.textContent=`
 #visit{max-width:1060px;margin:auto;padding:4vw;color:#1d302f;font:16px/1.5 system-ui;overflow-wrap:anywhere}
 #visit h1{font-size:clamp(26px,5vw,54px);margin:.3em 0;letter-spacing:-.04em}
 #visit small{letter-spacing:.08em;color:#216f67;font-weight:600}
 #visit .rail{display:flex;flex-wrap:wrap;gap:6px;margin:16px 0}
 #visit button,#visit details{border:1px solid #d4dad5;background:white;border-radius:9px;padding:9px;color:inherit;cursor:pointer}
 #visit button{font:inherit}#visit button[aria-pressed=true]{background:#135e59;color:white}
 #visit .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(82px,1fr));gap:5px}
 #visit .grid button{font-size:13px}#visit .grid button.full{border-bottom:4px solid #bb7833}
 #visit article{background:#ebf3f0;padding:18px;border-radius:12px;margin:16px 0}
 #visit .flow{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:12px 0}
 #visit .flow span{border:1px solid #accac4;border-radius:8px;padding:10px;background:white}
 #visit details{margin:5px 0;padding:14px}#visit summary{font-weight:600}
 #visit code{white-space:pre-wrap;font-size:13px}#visit input{max-width:100%}
 `;document.head.append(css);
 const tabs=['Visits','Vision','Draft head','Memory','Evidence'];
 el.innerHTML=`<small>LOCAL RESEARCH PREVIEW · ${esc(m.publisher)}</small><h1>${esc(m.title)}</h1>
 ${m.layers.length} physical layers · ${g.length} execution visits · ${num(m.params.total)} main parameters
 <div class="rail">${tabs.map(x=>'<button>'+x+'</button>').join('')}</div><div id="surface"></div>`;
 const surface=el.querySelector('#surface');
 const flow=items=>'<div class="flow">'+items.map(x=>'<span>'+esc(x)+'</span>').join(' → ')+'</div>';
 const citation=line=>'<a href="'+encodeURI(candidate.decoder_url)+'#L'+Number(line)+'" rel="noreferrer" target="_blank">L'+Number(line)+'</a>';
 const traced=path=>{
 const module=candidate.flow.modules[path];
 const ordered=[],seen=new Set(),index=new Map(module.nodes.map(n=>[n.id,n]));
 function add(n){
 if(seen.has(n.id))return;
 seen.add(n.id);
 for(const x of n.inputs)if(x.node)add(index.get(x.node));
 ordered.push(n)
 }
 module.nodes.forEach(add);
 const link=node=>'<a href="#'+encodeURIComponent(path+'/'+node)+'">'+esc(node)+'</a>';
 return '<details><summary>'+esc(path)+' · '+ordered.length+' traced steps</summary><p>Static branches are shown together. Select an input to inspect the producer.</p>'+ordered.map(n=>{
 const label=[n.kind,n.label,n.shape?.join(' × ')].filter(Boolean).join(' · ');
 const sources=n.inputs.map(x=>(x.node?link(x.node):esc(x.name||'external'))+(x.port==null?'':' ['+esc(x.port)+']'));
 return '<div style="padding:12px 0;border-bottom:1px solid #c6d7d1;scroll-margin:100px" id="'+esc(path+'/'+n.id)+'"><b>'+esc(label)+'</b><br><small>'+esc(n.source)+' L'+n.lines.join('–')+'</small> '+esc(n.scope.at(-1)||'')+(n.guards.length?'<br>When '+esc(n.guards.join(' and ')):'')+(n.expression?'<br><code>'+esc(n.expression)+'</code>':'')+(n.helpers?.length?'<br>Calls '+esc(n.helpers.join(', ')):'')+'<br>Inputs ← '+(sources.join(' · ')||'no traced tensor input')+'</div>'
 }).join('')+'</details>'
 };
 const internals=labels=>{
 const groups=new Map();
 for(const x of candidate.source_index){
 if(!labels.includes(x.source))continue;
 const key=x.source+' · '+x.scope;
 if(!groups.has(key))groups.set(key,[]);
 groups.get(key).push(x)
 }
 return '<details><summary>Inspect source operations</summary>Static assignments by function. Branches are listed together. Arrows show earlier local definitions, not runtime execution.'+[...groups].map(([name,rows])=>'<details><summary>'+esc(name)+'</summary>'+rows.map(x=>'<p><small>'+esc(x.kinds.join(' · '))+' L'+x.line+'–'+x.end+(x.dependencies.length?' ← L'+x.dependencies.join(', L'):'')+'</small><br><code>'+esc(x.target+' = '+x.expression)+'</code></p>').join('')+'</details>').join('')+'</details>'
 };
 const proposals=labels=>internals(labels)+'<p>Proposed operations · unverified text from the correction</p>'+c.merged_nodes.filter(n=>labels.includes(n.source)).map(n=>{
 const refs=candidate.source_index.filter(a=>a.source===n.source&&a.line<=n.end_line&&a.end>=n.start_line);
 return `<details><summary>${esc(n.component)} · ${esc(n.output_shape)}</summary><p>${esc(n.operation)}</p><small>${esc(n.source)} L${n.start_line}–${n.end_line}</small><br><code>${refs.map(a=>esc(a.scope+' L'+a.line+' · '+a.target+' ← '+a.calls.join(', '))).join('\n')}</code></details>`}).join('');
 let selected=0;
 function visits(){
 surface.innerHTML='<p>Visit and layer numbers start at zero. Gold marks full attention.</p><div class="grid">'+t.visits.map(r=>`<button class="${t.cache.layers[r.layer].kv.limit?'':'full'}">V${r.visit} · L${r.layer}<br>Pass ${r.ordinal}</button>`).join('')+'</div><article></article>'+proposals(['decoder','activation']);
 const buttons=[...surface.querySelectorAll('button')];
 function pick(i){
 selected=i;buttons.forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
 const r=t.visits[i],a=g[i],kv=t.cache.layers[r.layer].kv;
 const link=j=>typeof j==='number'?`<button data-j="${j}">Visit ${j}</button>`:esc(j);
 const panel=surface.querySelector('article');
 panel.innerHTML=`<small>VISIT ${i} · CACHE SLOT ${r.cache}</small><h2>Layer ${r.layer} · ${kv.limit?'Sliding':'Full'} attention</h2>
 <p>Decoder ${citation(r.line)} ${r.message?citation(r.message.line):""}</p>Hidden input ← ${link(a.hidden)}<p>Attention history ← ${a.attention_history.map(link).join(' ')||'empty'}</p>
 ${Object.entries(a.messages).map(([gate,ids])=>'<p>'+esc(gate.replace('self.',''))+' ← '+ids.map(link).join(' ')+'</p>').join('')}
 ${flow([a.attention_history.length?'Block attention residual':'Direct input',kv.heads+' KV heads × '+kv.dim,'Attention','Residual convolution'])}
 MLP history ← ${a.mlp_history.map(link).join(' ')}
 ${flow(['Block attention residual',m.pub.moe_active_experts+' of '+m.pub.moe_num_experts+' experts','Residual convolution','Visit '+i+' output'])}${traced(candidate.flow.layers[r.layer])}`;
 panel.querySelectorAll('button').forEach(b=>b.onclick=()=>pick(+b.dataset.j));
 }buttons.forEach((b,i)=>b.onclick=()=>pick(i));pick(selected)
 }
 function open(i){
 el.querySelectorAll('.rail button').forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
 if(!i)return visits();
 if(i===1)surface.innerHTML=flow([v.native_patch_size+' px patches',v.num_hidden_layers+' vision layers · '+v.num_attention_heads+' heads',v.adapter_merge_size+' × '+v.adapter_merge_size+' merge',v.text_hidden_size+' channels'])+Object.keys(candidate.flow.modules).filter(k=>candidate.flow.modules[k].source==='vision').map(traced).join('')+proposals(['vision','processor','image']);
 if(i===2)surface.innerHTML='<p>Optional · '+num(m.params.mtp)+' stored parameters. Tap indexing and intra-block masking remain uncertain. Draft memory is separate.</p>'+flow(['Configured taps '+d.target_layer_ids.join(', '),d.num_hidden_layers+' layers · block '+d.block_size,d.markov_head_type+' · rank '+d.markov_rank])+'<p>Static method traces · call sites and local assignments only</p>'+Object.keys(candidate.flow.modules).filter(k=>candidate.flow.modules[k].source==='drafter').map(traced).join('')+proposals(['drafter','draft_base','draft_mixin','kernels']);
 if(i===3){
 surface.innerHTML=`<h2>Decoder cache</h2>BF16 keys and values · FP32 convolution states · one sequence<p>Tokens <input type=number min=1 max=${m.context} value=${m.context}></p><article></article>`;
 const input=surface.querySelector('input');input.oninput=()=>{const n=Math.min(m.context,Math.max(1,Math.floor(+input.value))),a=m.cache;
 const total=a.fixed+a.grow*n+a.window_full*Math.min(1,n/a.window);
 surface.querySelector('article').textContent=num(n)+' tokens · '+num(Math.round(total))+' bytes · '+(total/2**30).toFixed(3)+' GiB'};input.oninput()}
 if(i===4)surface.innerHTML='<h2>Offline evaluation</h2>'+Object.entries(candidate.assessment).map(([key,x])=>'<details><summary>'+esc(key)+' · '+esc(x.status)+'</summary>'+esc(x.rule)+'</details>').join('')+'<h2>Schedule sources</h2>'+candidate.schedule_evidence.map(citation).join(' · ')+'<h2>Raw draft findings</h2>'+[...c.issues,...c.unknowns].map(x=>'<p>'+esc(x)+'</p>').join('')+'<p>Checkpoint '+esc(candidate.checkpoint)+'</p>';
 }
 el.querySelectorAll('.rail button').forEach((b,i)=>b.onclick=()=>open(i));open(0);
})();
