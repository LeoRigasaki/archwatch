const M=D.models,$=id=>document.getElementById(id),main=$('main'),modal=$('dialog'),fmt=n=>n.toLocaleString('en-US'),esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('"','&quot;'),gib=n=>+(n/2**30).toFixed(2)+' GiB',scale=n=>n>1e12?+(n/1e12).toFixed(2)+'T':+(n/1e9).toFixed(2)+'B';
const paths={search:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0zm-2 5 6 6',settings:'M3 7h3m5 0h10M3 17h10m5 0h3M11 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0M18 17a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0',down:'m6 9 6 6 6-6',send:'M12 20V4m-7 7 7-7 7 7',back:'M20 12H4m7-7-7 7 7 7',out:'M6 18 18 6M6 6h12v12',close:'M5 5l14 14M19 5 5 19',arrow:'M4 12h16m-6-6 6 6-6 6',book:'M12 6Q8 3 2 5v14q6-2 10 1 4-3 10-1V5q-6-2-10 1v14',spark:'M10 3Q9 11 2 12q7 1 8 9 1-8 8-9-7-1-8-9ZM19 2v6m-3-3h6',clock:'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 7v5l4 2'};
const ic=k=>'<svg class="ic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+paths[k]+'"/></svg>',btn=(t,fn,c='control')=>'<button class="'+c+'" onclick="'+fn+'">'+t+'</button>',link=(url,t)=>'<a href="'+esc(url)+'" target="_blank" rel="noopener">'+esc(t)+' ↗</a>',sources=arr=>'<div class="sources row">'+ic('book')+arr.map(([t,url])=>link(url,t)).join('')+'</div>',cite=(u,n=1)=>'<a class="cite" href="'+esc(u)+'" target="_blank" rel="noopener">['+n+']</a>';
const iconMap={'Thinking Machines Lab':'thinkingmachines',Meta:'meta',OpenAI:'openai',DeepSeek:'deepseek','Moonshot AI':'kimi',Google:'google','Alibaba Qwen':'qwen',Microsoft:'microsoft',NVIDIA:'nvidia','Mistral AI':'mistral','Liquid AI':'liquid','Z.ai':'zai',baidu:'baidu'};
const gptIndex=M.findIndex(m=>m.id==='openai/gpt-oss-20b'),homeIndex=Math.max(0,gptIndex);
const logo=m=>iconMap[m.publisher]?'<img src="'+D.icons[iconMap[m.publisher]]+'" alt="">':'',order=M.map((_,i)=>i).sort((a,b)=>(M[a].menu_rank??Infinity)-(M[b].menu_rank??Infinity)),efforts=['Low','Medium','High'],tasks=[...new Set(Object.keys(D.scores).map(x=>x.split(' (no tools)')[0].split(' (with tools)')[0]))];
let boardMode=0,id=homeIndex,tab='Overview',page='read',historyItems=[],pending=null,ai=null,provisional='',sort='second',shown=10;
const m=()=>M[id],pick=(ar,selected,change,title)=>'<label>'+title+'<select onchange="'+change+'">'+ar.map((t,i)=>'<option value="'+i+'" '+(i===selected?'selected':'')+'>'+esc(t)+'</option>').join('')+'</select></label>';
function illustration(model,token=0,large=false){
 const e=model.pub.moe_num_experts,h=model.pub.moe_active_experts||0,n=e?Math.min(e,32):24,hot=e?Math.min(h,32):0;
 const on=Array.from({length:hot},(_,j)=>(j*7+3+token*9)%n);
 let z='<svg viewBox="0 0 390 262" role="img" aria-label="'+(e?'Illustration of expert routing, showing up to 32 experts':'Decorative illustration of attention')+'"><defs><pattern id="hatch" width="3" height="3" patternUnits="userSpaceOnUse" patternTransform="rotate(28)"><path d="M0 0v3" stroke="#4f5b72" stroke-width="1"/></pattern><pattern id="blue" width="3" height="3" patternUnits="userSpaceOnUse"><path d="M0 0v3" stroke="#dfe7ff" stroke-width="1"/></pattern></defs>';
 const line=(d,c='#212c44',w=.85,rest='')=>'<path d="'+d+'" fill="none" stroke="'+c+'" stroke-width="'+w+'" '+rest+'/>',pos=i=>[137+(i%8-Math.floor(i/8))*26,73+(i%8+Math.floor(i/8))*11.3],blue='#174cf0';
 const box=(x,y,w,h,col)=>{let v=w*.435;return '<g transform="translate('+x+' '+y+')" stroke="'+(col?blue:'#25334c')+'" stroke-width=".9" stroke-linejoin="round"><path d="M-'+w+' 0v'+h+'l'+w+' '+v+' '+w+' -'+v+'V0Z" fill="'+(col?blue:'#fbfaf5')+'"/><path d="M0 '+v+'v'+h+'l'+w+' -'+v+'V0Z" fill="'+(col?'url(#blue)':'url(#hatch)')+'"/><path d="M-'+w+' 0 0 -'+v+' '+w+' 0 0 '+v+'Z" fill="'+(col?'#698aff':'#fcfcf8')+'"/></g>'};
 for(let i=0;i<n;i++){let [x,y]=pos(i);z+=line('M'+x+' '+(y+30)+'v21l74 -32','#9ca3b1',.65,'stroke-dasharray="2 3"')}
 for(let i=0;i<n;i++){let [x,y]=pos(i);z+='<g class="'+(on.includes(i)?'marked':'')+'">'+box(x,y-3,22,26,on.includes(i))+'</g>'}
 for(let j=0;j<n;j++){let i=(j+token*3)%n,[x,y]=pos(i),live=on.includes(i);if(!live)z+=line('M'+x+' '+(y-3)+' C'+x+' '+(y-65)+' 204 90 204 42','#7b849b',.65,'opacity=".55"')}
 for(let i of on){let [x,y]=pos(i);z+=line('M'+x+' '+(y-3)+'C'+x+' '+(y-79)+' 204 102 204 42',blue,1.8)+'<circle cx="'+x+'" cy="'+(y-3)+'" r="3.2" fill="'+blue+'"/>'}
 z+=box(204,29,29,15,true);z+=line('M236 29h49','#5f6b82',.8,'stroke-dasharray="2 2"')+'<text x="291" y="33" font-family="Plex" font-size="11" fill="#4c5670">'+(e?'Router':model.pub.model_type==='qwen3_5'?'Hybrid':model.pub.model_type==='muse_glimmer'?'GQA':model.pub.attention_type)+'</text>';
 if(e)z+=line('M273 195l28 15h26','#465170',.8)+'<text x="334" y="214" font-family="Plex" fill="#334267" font-size="11">'+h+' / '+e+'</text>';
 return z+'</svg>'
}
function shell(){
 if(page!=='read'||pending)showArchitecture(false);
/*@site*/ if(location.protocol!=='file:')document.querySelector('.brand').onclick=()=>location.href='/';
 $('nav').innerHTML=btn('Models',"location.href='/models'",page!=='rank'?'current':'')+btn('Rankings',"location.href='/rankings'",page==='rank'?'current':'')+btn('Compare',"location.href='/compare?a='+encodeURIComponent(m().id)");
/*@classic: $('nav').innerHTML=btn('Models','indexDialog()',page!=='rank'?'current':'')+btn('Rankings','rankPage()',page==='rank'?'current':'');
@end*/ $('lookup').innerHTML=ic('search')+'<span>Search</span><kbd>⌘ K</kbd>';$('settings').innerHTML=ic('settings');$('submit').innerHTML=ic(pending?'close':'send');
 $('q').placeholder=page==='rank'?'Ask about these rankings…':'Ask about '+m().title+'…';
 $('hint').innerHTML=btn(ic('spark')+(ai?esc(ai.v)+' · '+esc(ai.model):'Offline guide')+ic('down'),'setup()','')+btn(ic('clock')+'History','historyDialog()','');
 $('context').innerHTML=page==='answers'?btn(logo(m())+esc(m().title)+ic('down'),'indexDialog()','back'):''
}
function dialog(t,body){modal.innerHTML='<div class="row between"><h2>'+esc(t)+'</h2>'+btn(ic('close'),'modal.close()','ico')+'</div>'+body;if(!modal.open)modal.showModal()}
function indexDialog(){/*@site*/ if(location.protocol!=='file:'){location.href='/models';return}
/*@classic:@end*/dialog('Find a model','<input id="search" type="search" placeholder="Search '+M.length+' models or publishers" aria-label="Search models" oninput="listMatches(this.value)"><div class="list" id="matches"></div>');listMatches('');$('search').focus()}
function listMatches(q){$('matches').innerHTML=order.filter(i=>[M[i].title,M[i].id,M[i].publisher].join(' ').toLowerCase().includes(q.toLowerCase())).map(i=>btn(logo(M[i])+esc(M[i].title)+'<small>'+esc(M[i].publisher)+'</small>',"openModel("+i+",page==='read'?tab:'Overview')",'item' )).join('')||'<p>No matching model in this snapshot.</p>'}
function openModel(i,t='Overview'){cancel();id=i;page='read';tab=t;modal.close();shell();main.innerHTML='<div class="hero"><div><div class="byline row">'+logo(m())+esc(m().publisher)+'<span class="sep">/</span><span class="extra">'+(m().reference?'Reference':'Open weights')+'</span></div>'+btn('<h1>'+esc(m().title)+'</h1>'+ic('down'),'indexDialog()','title')+'<p class="intro">'+esc(m().profile.intro)+'</p></div><button class="art" onclick="readTab(2)" aria-label="Explore architecture">'+illustration(m())+'</button><button class="askAbout" onclick="openQuestion()" aria-expanded="false"></button></div><div class="tabs row" id="tabs"></div><article id="article" class="article"></article>';readTab(['Overview','Benchmarks','Architecture','Limitations'].indexOf(t));if(t==='Overview')window.scrollTo(0,0)}
function readTab(i){
 let fromMap=document.body.classList.contains('inArchitecture');
 let ts=['Overview','Benchmarks','Architecture','Limitations'];tab=ts[i];$('tabs').innerHTML=ts.map((n,j)=>btn(n,'readTab('+j+')',i===j?'sel':'')).join('');
 $('article').hidden=i===2;
 $('article').innerHTML=i===2?'':[overview,benchmarks,null,limits][i]();
 showArchitecture(i===2);
 if(i===1&&id===gptIndex)mountTest('trial');
 document.querySelectorAll('#tabs button').forEach((b,j)=>b.setAttribute('aria-current',j===i?'page':'false'));

 if(i===0||i===2||fromMap)window.scrollTo(0,0);
 else if($('tabs').getBoundingClientRect().top>180||$('tabs').getBoundingClientRect().top<0)$('tabs').scrollIntoView({block:'start'})
}
function faq(rows){return '<div class="faq">'+rows.map(([q,a])=>'<details name="examples"><summary>'+q+'</summary><p>'+a+'</p></details>').join('')+'</div>'}
function feature(x,key){let v=x.profile[key];return v||'The exact checkpoint’s reviewed evidence does not confirm '+(key==='reason'?'a switch for reasoning effort':'a native tool-call interface')+'. Check the publisher’s instructions before relying on it.'}
function overview(){
 let x=m(),p=x.profile;return '<h2>What can it do?</h2><p>'+esc(p.use)+(id===gptIndex?' Use a runtime that supports OpenAI’s Harmony chat format.':'')+cite(x.card)+'</p>'+faq([['Can it think before answering?',feature(x,'reason')+(id===gptIndex?' '+btn('Compare reasoning levels →','readTab(1)','inline'):'')],['Can it call tools or browse the web?',feature(x,'tools')+(p.tools?' '+btn('Walk through a tool call →',"send('Show me how a tool call works')",'inline'):'')],['What inputs does it accept?',p.input+(id===gptIndex?'. For PDFs, first extract the text or run OCR on scanned pages.':'.')],['What should I watch out for?',esc(p.risk)+' '+btn('Read limitations →','readTab(3)','inline')]])+sources([['Model card',x.card],['Pinned files',x.source_url]])
}
function limits(){return '<h2>Where it can fail</h2><p>'+esc(m().profile.risk)+cite(id===gptIndex?D.report.replace('page=10','page=16'):m().card)+'</p>'+(id===gptIndex?'<p>SimpleQA tests short factual questions. Its score does not tell you how often this model will make mistakes on your documents.</p><h3 class="block">Before you use it</h3><p>Test it with questions whose answers are missing from the supplied documents. A useful assistant should say when it cannot find enough evidence. For code, run tests before accepting a change.</p>':'<p>Try representative inputs from your use case. Include one with missing information and one where an incorrect answer would be costly.</p>')+sources(id===gptIndex?[['Table 9 · SimpleQA',D.report.replace('page=10','page=16')],['Model card',m().card]]:[['Model card',m().card]])}
const say=n=>['zero','one','two','three','four','five','six','seven','eight','nine','ten'][n]??String(n),ordinal=n=>['zeroth','first','second','third','fourth','fifth','sixth','seventh','eighth','ninth','tenth'][n]??n+'th';
function archText(x){/*@hybrid*/if(x.diagram?.graph?.sections?.linear_attention||x.diagram?.graph?.sections?.kda_linear)return esc(x.profile.intro);/*@classic:@end*/let p=x.pub;if(p.model_type==='muse_glimmer'){const c=p.layer_type_counts,local=c.sliding_attention/c.full_attention,v=x.diagram.vision.p;return 'Across '+c.full_attention+' groups, '+say(local)+' local layers look at up to '+fmt(p.sliding_window)+' positions with rotary encoding. The '+ordinal(local+1)+' sees the full prefix without rotation. Each '+(p.num_kv_heads===2?'pair':'set of '+p.num_kv_heads)+' of key and value heads serves '+p.num_attention_heads+' queries in '+say(p.num_kv_heads)+' groups of '+p.num_attention_heads/p.num_kv_heads+'. A sigmoid gate filters the attention result before projection. Each layer also has a SwiGLU block. For images and video, the vision encoder packs '+say(v.merge_size**2)+' patches into each vector and projects it into a decoder slot.'}if(p.model_type==='qwen3_5'){const c=p.layer_type_counts,lin=c.linear_attention/c.full_attention;return 'Each '+say(lin+1)+'-layer group starts with '+say(lin)+' Gated DeltaNet layers. Each updates '+p.linear_num_value_heads+' memory matrices. The '+ordinal(lin+1)+' uses gated attention with '+say(p.num_attention_heads)+' query heads sharing '+say(p.num_kv_heads)+' key/value heads. All '+p.num_layers+' layers use dense SwiGLU. The diagram follows text only. The checkpoint also contains vision and multi-token prediction weights.'}return (p.moe_num_experts?'In a routed block, the model selects '+p.moe_active_experts+' of '+p.moe_num_experts+' experts for each token. The other routed experts sit out that step, though their weights still need storage. ':'The decoder has '+p.num_layers+' layers. ')+(x.cache.window?'A local layer reads only its most recent '+fmt(x.cache.window)+' positions. '+(x.cache.grow?'Global layers preserve direct access to earlier text.':'That caps how much context one layer can inspect directly.'):p.attention_type==='MLA'?'Attention stores a compressed representation of each position to reduce the size of the cache.':p.num_kv_heads&&p.num_kv_heads<p.num_attention_heads?'Each group of '+p.num_attention_heads/p.num_kv_heads+' query heads shares one set of keys and values, reducing cache storage.':'Earlier tokens contribute information to later predictions.')}
function table(headers,rows){return '<table><thead><tr>'+headers.map(t=>'<th>'+esc(t)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(t=>'<td>'+esc(t)+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
function benchmarks(){if(id===gptIndex)return '<h2>Does more thinking help?</h2><div id="trial"></div>';
 let rows=m().bench;return '<h2>Publisher evaluations</h2>'+(rows.length?table(['Benchmark','Score','Setting'],rows)+'<div class="note">Each row has its own scoring rules. Compare results only within a matching test setup.</div>':'<p>This edition has no checked scores for this exact release. The model card may list results for other variants.</p>')+sources([['Model card',m().card]])}
const tests={};
function mountTest(key,task='AIME 2025',effort=2,tools=0){tests[key]={task,effort,tools};redraw(key)}
function trialData(t){let has=!!D.scores[t.task+' (no tools)'],key=has?t.task+(t.tools?' (with tools)':' (no tools)'):t.task,r=D.scores[key],a=r[t.effort+3],b=r[t.effort];return {has,key,a,b,leader:a>b?'gpt-oss-20b':'gpt-oss-120b',gap:Math.abs(a-b).toFixed(1)}}
function redraw(key){let t=tests[key];if(key==='demo'&&current)current.args=Object.values(t);let {has,a,b,leader,gap}=trialData(t),change="tests['"+key+"'].",end=";redraw('"+key+"')";
 const meaning={'AIME 2024':'Competition math problems','AIME 2025':'Competition math problems','GPQA Diamond':'Advanced science questions','HLE':'Expert-level questions across disciplines','MMLU':'Multiple-choice questions across subjects','SWE-Bench Verified':'Fixes for real issues in software repositories','Tau-Bench Retail':'Retail customer service tasks','Tau-Bench Airline':'Airline customer service tasks','Aider Polyglot':'Coding exercises across languages','MMMLU (Average)':'Subject knowledge across languages'};
 let lead='<div class="result"><strong>'+leader+'</strong> leads by '+gap+' percentage points on '+esc(t.task)+'.</div>';
 $(key).innerHTML=lead+'<div class="toolbar">'+pick(tasks,tasks.indexOf(t.task),change+'task=tasks[+this.value]'+end,'Benchmark')+pick(efforts,t.effort,change+'effort=+this.value'+end,'Reasoning effort')+(has?pick(['Without tools','With tools'],t.tools,change+'tools=+this.value'+end,'Tool access'):'')+'</div>'+table(['Model','Reported accuracy'],[['gpt-oss-20b',a.toFixed(1)+'%'],['gpt-oss-120b',b.toFixed(1)+'%']])+'<div class="note">'+meaning[t.task]+'. '+(t.task==='AIME 2025'&&t.effort===2?'The lead changes when you switch tool access. A small gap in reported scores does not establish a reliable overall advantage.':t.task==='SWE-Bench Verified'?'OpenAI used a fixed subset of 477 tasks. Results on a different set need separate treatment.':'These are publisher results for two checkpoints under the selected conditions.')+'</div>'+sources([['OpenAI model card · Table 3',D.report]])}
function rankPage(mode=0){cancel();page='rank';boardMode=mode;shown=10;shell();
 const nav='<div class="tabs row">'+btn('Coding · Aider','rankPage(0)',!mode?'sel':'')+btn('Head to head · gpt-oss','rankPage(1)',mode?'sel':'')+'</div>';
 if(mode){main.innerHTML='<div class="reading"><h1 class="indexTitle">Which size performs better?</h1>'+nav+'<div id="pair"></div></div>';mountTest('pair');window.scrollTo(0,0);return}
 main.innerHTML='<div class="reading"><h1 class="indexTitle">Who leads on coding?</h1>'+nav+'<p class="block">These are Aider Polyglot runs on 225 coding exercises. Each entry includes the tested configuration. The latest run in this snapshot is from October 3, 2025.</p><div id="board" class="block"></div></div>';board();window.scrollTo(0,0)}
function ranking(which){return [...D.aider].sort((a,b)=>b[which]-a[which])}
function board(){let rows=ranking(sort);$('board').innerHTML=pick(['First attempt','After a second attempt'],sort==='second'?1:0,"sort=+this.value?'second':'first';board()",'Scoring rule')+'<div class="block">'+table(['Rank','Model configuration','Pass rate'],rows.slice(0,shown).map((r,i)=>[rows.findIndex(t=>t[sort]===r[sort])+1,r.name,r[sort].toFixed(1)+'%']))+'</div><div class="row between block">'+btn(shown===10?'Show all '+rows.length+' runs':'Show top 10','shown=shown===10?69:10;board()','link')+link(D.board,'Aider leaderboard')+'</div><p class="note">Historical comparison only. Providers, prompts, model versions and edit formats vary. This cannot identify today’s overall best model.</p>'}


function traceTool(step=0,a=427,b=39){
 let stages=['Ask the model','Inspect the request','Run the function','Return the answer'];
 let html=['<p>Change either whole number. The model needs an exact product.</p><div class="row">'+[a,b].map((v,i)=>'<input id="operand'+i+'" type="number" aria-label="Factor '+(i+1)+'" value="'+v+'" min="1" max="9999" required>').join(' × ')+'</div>',
 '<p>The model proposes a call. Your app checks the name and validates both numbers before allowing it.</p><code>multiply({"a": '+a+', "b": '+b+'})</code>',
 '<p>The browser multiplies the numbers locally and sends the result back to the model.</p><code>function_response → '+(a*b)+'</code>',
 '<p>With that result the model can reply in plain language.</p><strong>'+fmt(a)+' × '+fmt(b)+' = '+fmt(a*b)+'</strong>'][step];
 $('demo').innerHTML='<div class="call"><div class="row trace">'+stages.map((_,j)=>'<div class="step '+(j<=step?'active':'')+'"></div>').join('')+'</div><strong>'+(step+1)+' / 4　'+stages[step]+'</strong>'+html+'<div class="row between">'+(step?btn('Back','traceTool('+(step-1)+','+a+','+b+')','link'):'<span></span>')+btn(stages[step+1]||'Try again',step===0?'operands()':'traceTool('+((step+1)%4)+','+a+','+b+')')+'</div></div><div class="note">Illustrative conversation. The calculation runs here. No code from an AI is executed.</div>'
}
function operands(){let inputs=[$('operand0'),$('operand1')];if(inputs.every(x=>x.reportValidity()))traceTool(1,...inputs.map(x=>x.valueAsNumber))}
function route(i=0){
 let words=['The','bank','approved','it'];
 $('demo').innerHTML='<div class="replay row">'+words.map((w,j)=>btn(w,'route('+j+')','control '+(i===j?'on':''))).join('')+'</div><div class="routing">'+illustration(M[homeIndex],i)+'</div><p>For “'+words[i]+'”, the router sends work to experts '+Array.from({length:4},(_,j)=>(j*7+3+i*9)%32+1).join(', ')+'. Their outputs are weighted and combined.</p><div class="note">Pick another word. The four-of-32 rule comes from the configuration. The words and expert choices are illustrative, without a tokenizer or live model trace.</div>'
}
function memory(bits=4,n=4096){
 let x=m(),c=x.cache,t=Math.max(1,Math.min(n,x.context)),w=x.params.total*bits/8,kv=c.fixed+c.grow*t+(c.window?c.window_full*Math.min(1,t/c.window):0);
 $('demo').innerHTML='<div class="toolbar">'+pick(['4 bit','8 bit','16 bit'],[4,8,16].indexOf(bits),'memory([4,8,16][+this.value],'+t+')','Weight precision')+'<label>Tokens in use<input type="number" min="1" max="'+x.context+'" value="'+t+'" onchange="if(this.reportValidity())memory('+bits+',this.valueAsNumber)" required></label></div><div class="result"><strong>'+gib(w+kv)+'</strong> estimated for one sequence</div><p>'+gib(w)+' of weights'+(x.params.mtp?' (main model; the '+fmt(x.params.mtp)+'-parameter MTP module is not included)':'')+' + '+gib(kv)+(/*@hybrid*/(x.layers.includes('linear_attention')||x.layers.includes('kda_linear'))/*@classic:x.layers.includes('linear_attention')@end*/?' of text state (32-bit recurrent matrices, 16-bit convolution and KV cache) at ':' of 16-bit cache at ')+fmt(t)+' tokens.</p><div class="note">This assumes uniform packing, up to '+fmt(x.context)+' tokens. Allow extra space for quantization metadata, runtime and scratch buffers. Actual device fit depends on the runtime.</div>'
}
const simple=s=>s.toLowerCase().replace(/[^a-z0-9]/g,'');
function findModels(q){let s=simple(q);return order.filter(i=>s.includes(simple(M[i].title))||s.includes(simple(M[i].id.split('/')[1]))||M[i].id==="openai/gpt-oss-20b"&&s.includes('gptoss')||M[i].id==="deepseek-ai/DeepSeek-V2-Lite"&&s.includes('deepseekv2lite')||M[i].id==="meta-llama/Llama-3.1-8B"&&s.includes('llama31')||M[i].id==="moonshotai/Kimi-K3.1-Pro"&&s.includes('kimik31')).filter(i=>M[i].id!=="moonshotai/Kimi-K3"||!s.includes('kimik31')).filter(i=>M[i].id!=="LiquidAI/LFM3-1.7B"||!s.includes('lfm317bbase'))}
function local(q,prev){
 let x=m(),p=x.profile,s=q.toLowerCase(),f=simple(q),matches=findModels(q),other=matches.find(i=>i!==id),card=[['Model card',x.card]],conf=[['Configuration',x.config]],out=(answer,links=card,widget='',args=[])=>({answer,links,widget,args});
 const askedRank=/leaderboard|rank|top\b|best|leads?|winner|highest|number one|wins?/.test(s);
 if(/which models|list models|what models/.test(s)&&/tool|reason|think|image|vision|video/.test(s)){
 let field=/tool/.test(s)?'tools':/think|reason/.test(s)?'reason':'input';
 let found=M.filter(z=>field==='input'?z.profile.input.toLowerCase().includes(s.includes('video')?'video':'image'):z.profile[field]);
 return out('Here is what the checked cards document. A test with a feature does not guarantee a user-facing switch. Other models may lack evidence in this snapshot.\n\n'+found.map(z=>z.title+' — '+z.profile[field]).join('\n\n'),found.map(z=>[z.title,z.card]))
 }
 if(/llama.*instruct|v2.*lite.*chat|gemma.*1b.*it\b/.test(s)&&["deepseek-ai/DeepSeek-V2-Lite", "google/gemma-3-1b-pt", "meta-llama/Llama-3.1-8B"].includes(x.id))return out('The profile here covers '+x.id+'. This is a different checkpoint from the chat or instruction-tuned variant you asked for. I can’t transfer its scores.');
 if(/aider|polyglot/.test(s)&&!f.includes('gptoss')||askedRank&&/cod(e|ing)|programming/.test(s)&&!f.includes('swebench')||prev?.widget==='rank'&&/attempt|try|first|second/.test(s)||prev?.widget==='choices'&&/coding/.test(s)){
 let k=/first|one try/.test(s)?'first':'second',r=ranking(k)[0];return out(r.name+' led this Aider Polyglot snapshot at '+r[k].toFixed(1)+'% across 225 exercises '+(k==='first'?'on the first attempt':'after up to two attempts')+'. The latest entry is from October 3, 2025. This ranks tested setups, and can’t establish today’s leader.',[['Aider Polyglot',D.board]],'rank',[k])}
 let named=tasks.slice().sort((a,b)=>b.length-a.length).find(t=>f.includes(simple(t).replace('average',''))||f.includes(simple(t.split(' ')[0]))&&/SWE|GPQA/.test(t));
 let prior=prev?.widget==='test'?{task:prev.args[0],effort:prev.args[1],tools:prev.args[2]}:null;
 if((/aime/.test(s)||prev?.widget==='choices'&&/math/.test(s))&&!named)named='AIME 2025';
 if(!matches.length&&/claude|gemini|gpt[ -]?[345]|llama[ -]?4|deepseek[ -]?[rv][ -]?[134]|qwen[ -]?3[.][58]/.test(s)&&!askedRank)return out('I couldn’t match that checkpoint in this '+M.length+'-model snapshot. Use Models to see the exact releases covered.',[]);
 if(id===gptIndex&&/mmlu.pro|humaneval|gsm8k|healthbench|livebench|codeforces|arc.challenge/.test(s))return out('That benchmark is outside the gpt-oss comparison here. See the original evaluation for additional results.',[['OpenAI report',D.report]]);
 if(f.includes('gptoss120b')&&!named&&!/benchmark|score|compare|vs|versus/.test(s))return out('This reader covers the 120b release in the paired evaluations. Its capabilities and deployment requirements need its own model card.',[['120b card','https://huggingface.co/openai/gpt-oss-120b']]);
 if(id===gptIndex&&/simpleqa/.test(s))return out(p.risk,[['OpenAI · Table 9',D.report.replace('page=10','page=16')]]);
 if((id===gptIndex||f.includes('gptoss'))&&(named||/benchmark|scores?|120b/.test(s)||prior&&/with tools|without|effort|low|medium|high|enable tools|disable tools/.test(s))||askedRank&&named&&!matches.length){
 let task=named||prior?.task||'AIME 2025',level=efforts.findIndex(e=>s.includes(e.toLowerCase())),e=level>=0?level:prior?.effort??2,t=/without|no tools|disable/.test(s)?0:/with tools|enable/.test(s)?1:prior?.tools??0;
 return out('OpenAI tested both sizes at three reasoning levels. The comparison below uses the same conditions for both models.',[],'test',[task,e,t])}
 if(other!==undefined&&/compar|versus|vs|better|difference/.test(s)){
 let y=M[other];return out([x,y].map(z=>z.title+' has '+scale(z.params.total)+' parameters and a '+fmt(z.context)+' token context limit. '+z.profile.use).join('\n\n')+'\n\nThose specifications alone can’t establish a performance winner.',[... [x,y].map(z=>[z.title,z.card])])}
 if(/benchmark|score|mmlu|gpqa|swe.bench|aime|humaneval/.test(s)||named||x.bench.some(r=>f.includes(simple(r[0])))){
 let match=x.bench.filter(r=>f.includes(simple(r[0])));let rows=match.length?match:named||/humaneval|swe.bench|aime|gpqa|mmlu/.test(s)?[]:x.bench;return out(rows.length?'The publisher reports the following for '+x.id+'.\n\n'+rows.map(r=>r.join(' · ')).join('\n'):'This snapshot has no matching score for '+x.id+'. Missing results don’t imply zero performance.')}
 if(askedRank||prev?.widget==='choices'&&/math/.test(s))return out('Which test matters for your task? The coding leaderboard covers many runs. The math comparison covers two gpt-oss models under matching conditions. Neither identifies an overall winner.',[],'choices');
 if(/memory|vram|ram\b|fit\b|gb\b|gib|quantiz/.test(s))return out('All the weights need storage, even when a token uses only some of them. The cache also takes space as the conversation grows.',conf,'memory',[+(s.match(/\b(4|8|16)[ -]?bit/)?.[1]||4),+(s.match(/(\d+)\s*tokens/)?.[1]||4096)]);
 if(/risk|limitations?|hallucin|issue|problem|fail|weak|drawback|danger|watch out|simpleqa|reliable/.test(s))return out(p.risk,id===gptIndex?[['OpenAI · Table 9',D.report.replace('page=10','page=16')]]:card);
 if(/tool|function call|brows|internet|web search/.test(s))return out(feature(x,'tools'),card,/walk|how|demo|example|show|visual/.test(s)?'call':'');
 if(/think|reason|effort|chain of thought/.test(s))return out(feature(x,'reason'),card,id===gptIndex?'more':'');
 if(/image|audio|video|input|pdf|vision|multimodal/.test(s))return out('Reviewed input support for '+x.title+' — '+p.input+'.');
 if(/context|parameters|architecture|diagram|layer|attention|moe|experts?|rout/.test(s))return out(archText(x)+'\n\n'+fmt(x.params.total)+' parameters · '+fmt(x.context)+' token context · '+x.pub.num_layers+' layers.',conf,id===gptIndex&&/expert|moe|rout/.test(s)?'routing':'diagram');
 if(/what can|capab|use|good|support|about|explain|what is|^hi\b/.test(s)||matches.length)return out(p.intro+' '+p.use+'\n\n'+p.input+'. '+feature(x,'reason')+'\n\n'+p.risk,id===gptIndex?[...card,['OpenAI · SimpleQA',D.report.replace('page=10','page=16')]]:card);
 return out('The offline guide couldn’t match this question. Try asking what '+x.title+' can do, which benchmarks are available, or where it fails. For open-ended follow-ups, connect a provider in Assistant settings.',[])
}


let current=null;
function display(r){
 current=r;id=r.id;page='answers';modal.close();shell();
 main.innerHTML='<div class="answer">'+btn(ic('back')+(r.tab==='Architecture'?'Back to architecture · ':'Read ')+esc(m().title),"openModel(current.id,current.tab||'Overview')",'back')+'<h1 class="question">'+esc(r.q)+'</h1>'+(r.widget==='test'&&!r.used?'':'<p class="lead">'+esc(r.answer)+'</p>')+'<div id="demo" aria-live="polite"></div>'+(r.links.length?sources(r.links):'')+(r.used?'<div class="note">AI answer · Check the evidence. Tools used — '+esc(r.used.join(', '))+'</div>':'')+'</div>';
 const go=(s,t)=>btn(s,"send('"+t+"')"),d=$('demo'),args=r.args||[];
 delete tests.demo;
 if(r.widget==='test')mountTest('demo',...args);
 if(r.widget==='routing')route();
 if(r.widget==='diagram'||r.used?.includes('architecture'))d.innerHTML=btn('Explore the diagram →',"openModel(current.id,'Architecture')",'link');
 if(r.widget==='call')traceTool();
 if(r.widget==='memory')memory(...args);
 if(r.widget==='more')d.innerHTML=go('Try different reasoning levels →','Compare AIME 2025 scores');
 if(r.widget==='rank'){sort=args[0];d.innerHTML=btn('Explore all runs →','rankPage()')}
 if(r.widget==='choices')d.innerHTML='<div class="row toolbar">'+go('Coding · Aider','Who leads Aider?')+go('Math · AIME','Compare gpt-oss on AIME 2025')+'</div>';
 if(r.widget==='failed')d.innerHTML=btn('Try offline','send(current.q,true)');
 window.scrollTo(0,0)
}
function historyDialog(){dialog('Questions this session',historyItems.length?'<div class="list readerlist">'+historyItems.map((r,i)=>btn(logo(M[r.id])+esc(r.q),'cancel();display(historyItems['+i+'])','item')).join('')+'</div>'+btn('Clear questions','historyItems=[];current=null;openModel(M.indexOf(m()))','link hr'):'<p>Your questions appear here until you reload this page.</p>')}
function cancel(){if(pending){pending.abort();pending=null;openModel(id)}}
async function send(question,offline=false){
 if(pending)return cancel();
 let q=(question||$('q').value).trim();if(!q)return;
 let prev=page==='answers'?current:page==='rank'&&boardMode?{widget:'test',args:Object.values(tests.pair),q:'gpt-oss pair comparison'}:page==='rank'?{widget:'rank',q:'Aider coding rankings',answer:'Scoring by '+sort+' attempt'}:null;
 if(page==='read')returnTab=tab;else if(page!=='answers')returnTab='Overview';
 if(page==='rank'&&boardMode)id=homeIndex;
 let found=findModels(q);if(found.length===1&&found[0]!==id&&/compare (it|this)|compare (with|to)|versus|vs |difference from/i.test(q))q=q+' ('+m().title+')';else if(found.length)id=found[0];
 if(prev?.id!==undefined&&prev.id!==id)prev=null;
 if(prev?.widget==='test'&&tests.demo)prev.args=Object.values(tests.demo);
 if(page==='read'&&tab==='Benchmarks'&&id===gptIndex&&tests.trial)prev={widget:'test',args:Object.values(tests.trial)};
 $('q').value='';$('q').style.height='';let r;
 const selected=page==='read'&&tab==='Architecture'?viewer?.describeSelection(m().id):null;
 if(!ai||offline)r=explainSelection(q,selected)||local(q,prev);
 else{
 let ctl=pending=new AbortController();shell();
 main.innerHTML='<div class="answer"><h1 class="question">'+esc(q)+'</h1><p class="busy">Checking the evidence…</p></div>';window.scrollTo(0,0);
 try{r=await rpc('ask',{id:ai.id,model:ai.model,context:{q,id,selectedComponent:selected?.title,view:page==='read'?tab:page,previous:prev&&{question:prev.q,answer:prev.answer,settings:prev.args},controls:tests.trial&&page==='read'&&tab==='Benchmarks'?tests.trial:null}},ctl.signal)}
 catch(e){if(ctl.signal.aborted)return;r={answer:e.message,links:[],widget:'failed'}}
 if(ctl!==pending)return;pending=null
 }
 let result={...r,id,q,tab:returnTab};historyItems.unshift(result);display(result)
}
const token='__TOKEN__',connected=location.hostname==='127.0.0.1'&&location.protocol==='http:'&&token.length>30;
async function rpc(path,body,signal){
 let r=await fetch('/'+path,{method:'POST',headers:{'Content-Type':'application/json','X-Studio':token},body:JSON.stringify(body),signal,cache:'no-store'});let data=await r.json();if(!r.ok)throw Error(data.error||'Unable to reach the local helper.');return data
}
function forget(s){if(s&&connected)rpc('forget',{id:s}).catch(()=>{})}
function setup(){
 let body=ai?'<p>'+esc(ai.v)+' · '+esc(ai.model)+'</p>'+btn('Disconnect and forget key','forget(ai.id);ai=null;modal.close();shell()'):connected?'<p>Use a function-calling model. Your key stays in helper memory for up to 30 minutes. The provider receives your question, the previous turn and relevant records. Each answer can use two API requests. Charges may apply.</p><label>Provider<select id="vendor" onchange="$(\'secret\').value=\'\'"><option>Gemini</option><option>OpenAI</option></select></label><label>API key<input id="secret" type="password" autocomplete="off" spellcheck="false"></label><div id="connect">'+btn('Find models','available(this)')+'</div><p role="status" id="status"></p>':'<p>This offline guide answers common questions from saved evidence. For open-ended questions with your own Gemini or OpenAI key, run <b>Launch Reader V4.command</b> in the Reader folder. It opens a local page with a connection form.</p>';
 dialog('Assistant settings',body+'<div class="note hr">Keys are optional. Offline mode uses local matching, with no calls to an AI service.</div>')
}
let generation=0;
modal.addEventListener('close',()=>{generation++;if($('secret'))$('secret').value='';forget(provisional);provisional=''});
async function available(b){
 let key=$('secret').value.trim(),v=$('vendor').value,gen=++generation;
 if(!key)return $('status').textContent='Enter your API key.';
 $('secret').value='';$('vendor').disabled=b.disabled=true;$('status').textContent='Loading models…';
 try{let data=await rpc('models',{v,key});if(gen!==generation||!modal.open)return forget(data.id);
 provisional=data.id;$('status').textContent='';$('connect').innerHTML='<label>Assistant<select id="engine">'+data.models.map(x=>'<option>'+esc(x)+'</option>').join('')+'</select></label>'+btn('Connect','connectNow()')}
 catch(e){if(gen===generation){$('status').textContent=e.message;$('vendor').disabled=b.disabled=false}}
}
function connectNow(){ai={v:$('vendor').value,id:provisional,model:$('engine').value};provisional='';modal.close();shell()}
document.addEventListener('keydown',e=>{if(!document.body.classList.contains('fullDiagram')&&(e.ctrlKey||e.metaKey)&&e.key==='k'&&!modal.open){e.preventDefault();indexDialog()}});
$('q').onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();if(!pending)send()}};
$('q').oninput=function(){this.style.height='auto';this.style.height=Math.min(105,this.scrollHeight)+'px'};
/*@publishers*/startReader();
