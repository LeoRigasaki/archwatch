// The Reader owns navigation. The diagram retains its own camera and branch state.
let viewer,returnTab='Overview';
function fullDiagram(full){
 document.body.classList.toggle('fullDiagram',full);
 for(const el of document.querySelectorAll('body>header,.dock,#main,#details'))el.inert=full;
}
function showArchitecture(on){
 const section=$('architecture');
 if(!on)viewer?.suspend();
 closeQuestion();
 document.body.classList.toggle('inArchitecture',on);
 section.hidden=!on;
 if(!on)return;
 viewer??=createDiagram($('diagram'),token,fullDiagram,D);
 viewer.loadModel(m());
 $('details').innerHTML=architecture();
 document.querySelector('.askAbout').innerHTML=ic('spark')+'Ask';
}
function openQuestion(){
 document.body.classList.add('asking');
 const focus=viewer.describeSelection(m().id);
 $('q').placeholder='Ask about '+(focus?.title||m().title)+'…';
 document.querySelector('.askAbout').ariaExpanded='true';
 $('q').focus({preventScroll:true})
}
function closeQuestion(){
 document.body.classList.remove('asking');
 document.querySelector('.askAbout')?.setAttribute('aria-expanded','false')
}
document.addEventListener('keydown',e=>{
 if(e.key==='Escape'&&!modal.open&&document.body.classList.contains('asking'))closeQuestion()
});
// Technical specification rows derived from the YAML entry. Each model lists the rows it shows in reader.spec;
// every value is computed from verified fields, so the catalog is the only place a number is written.
const kib=b=>fmt(b/1024)+' KiB';
const SPEC={
 'local-global':x=>['Local / global',x.pub.layer_type_counts.sliding_attention+' / '+x.pub.layer_type_counts.full_attention],
 'per-head':x=>['Per head',fmt(x.pub.head_dim)+' values'],
 'attention-gate':x=>['Attention gate',fmt(x.pub.num_attention_heads*x.pub.head_dim)+' coordinates'],
 'ffn':x=>['Feed-forward width',fmt(x.pub.ffn_intermediate)],
 'vision-encoder':x=>{const v=x.diagram.vision.p;return ['Vision encoder',v.num_layers+' layers of width '+fmt(v.hidden_size)]},
 'vision-schedule':x=>{const c=x.diagram.vision.p.layer_type_counts;return ['Vision windows / full',c.window_attention+' / '+c.full_attention]},
 'vision-adapter':x=>['Vision adapter',x.diagram.vision.p.adapter_widths.map(fmt).join(' → ')],
 'vocabulary':x=>['Vocabulary',fmt(x.pub.vocab_size)+' entries, '+(x.pub.tied_embeddings?'tied':'untied')],
 'embedding':x=>['Embedding and output',fmt(x.pub.vocab_size)+(x.pub.tied_embeddings?' tied rows':' rows, untied')],
 'cache':x=>{const c=x.cache;return ['Cache at 16 bits',kib(c.grow+c.window_full/c.window)+' per token until '+fmt(c.window)+', then '+kib(c.grow)+' per additional token']},
 'text-params':x=>['Language model parameters',fmt(x.params.total-x.pub.params_vision)],
 'vision-params':x=>['Vision encoder parameters',fmt(x.pub.params_vision)],
 'mtp-params':x=>['Auxiliary MTP parameters',fmt(x.params.mtp)+', not in the total above'],
 'stored-params':x=>['Complete stored checkpoint',fmt(x.pub.params_stored)+' (main model + MTP)']
};
function specRows(x){return (x.spec||[]).map(k=>SPEC[k](x))}
function architecture(){
 const x=m(),p=x.pub,different=x.diagram_commit!==x.source_commit;
 const rows=[[x.params.mtp?'Main model parameters':'Total parameters',fmt(x.params.total)],['Context limit',fmt(x.context)+' tokens'],['Layers',p.num_layers],['Hidden width',fmt(p.hidden_size)],['Attention',p.attention_type||'See configuration'],['Weight format',p.released_weights_format||'Unconfirmed']];
 rows.push(...specRows(x));
 const rev=different?'<p class="note">The diagram uses revision '+x.diagram_commit.slice(0,8)+'. The profile uses '+x.source_commit.slice(0,8)+'. Their layer order and shared architecture fields agree.</p>':'';
 return '<h2>How it works</h2><p>'+archText(x)+cite(x.config)+'</p>'+
 '<div class="row wrap actions">'+btn('Estimate memory '+ic('arrow'),"send('How much memory does this model need?',true)",'link')+
 (id===gptIndex?btn('Follow the router '+ic('arrow'),"send('Show how the router selects experts',true)",'link'):'')+'</div>'+
 '<details class="hr"><summary>Technical specifications</summary>'+table(['Field','Value'],rows)+'</details>'+rev+(x.spec_note?'<p class="note">'+esc(x.spec_note.replace('{params_total}',fmt(x.params.total)).replace('{weight_files}',x.weight_files).replace('{card_params}',(x.card_params/1e9).toFixed(1)+'B'))+'</p>':'')+sources([['Profile configuration',x.config],['Model card',x.card],...(x.implementation?[['Decoder source',x.implementation+'#L349-L393'],['Vision source',x.implementation+'#L781-L872']]:[])])
}
function startReader(){
 const params=new URLSearchParams(location.hash.slice(1)),i=M.findIndex(x=>x.id===params.get('model'));
/*@site*/ if(params.has('rank')||location.pathname==='/rankings')return rankPage();
 if(location.pathname.startsWith('/models/')){
  const key=location.pathname.slice(8).toLowerCase(), n=M.findIndex(x=>x.id.toLowerCase()===key);
  if(n<0){main.textContent='Model unavailable';return}
  document.title=M[n].title+' · ArchWatch';
  return openModel(n,params.get('view')==='overview'?'Overview':'Architecture')
 }
 if(i>=0&&location.protocol!=='file:'){
  history.replaceState(null,'','/models/'+M[i].id.toLowerCase()+(params.get('view')==='architecture'?'':'#view=overview'))
 }
/*@classic:@end*/ if(!location.hash)openModel(D.startModel?M.findIndex(x=>x.id===D.startModel):homeIndex,'Architecture');else openModel(i<0?homeIndex:i,params.get('view')==='architecture'?'Architecture':'Overview')/*@site*/
 if(params.get('model')&&i<0)main.insertAdjacentHTML('afterbegin','<p class="note missing" role="status">This link names '+esc(params.get('model'))+', which is not in the ArchWatch catalog. Showing '+esc(M[homeIndex].title)+' instead.</p>')/*@classic:@end*/
}

function explainSelection(question,selection){
 if(!selection||!/\b(this|here|it|selected|these|current)\b/i.test(question))return;
 if(!/\b(layer|component|operation|block|step|part|work|works|do|does|explain)\b/i.test(question))return;
 if(/\b(benchmark|score|memory|fit|tool|think|support|capable|compare|limitations?|risk)\b/i.test(question)||/layer\s*\d/i.test(question))return;
 return {answer:selection.title+'\n\n'+selection.explanation,links:[['Diagram configuration',selection.source]],widget:'diagram'}
}

window.addEventListener('hashchange',startReader);
