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
 viewer??=createDiagram($('diagram'),token,fullDiagram);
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
function architecture(){
 const x=m(),p=x.pub,different=x.diagram_commit!==x.source_commit;
 const rows=[['Total parameters',fmt(x.params.total)],['Context limit',fmt(x.context)+' tokens'],['Layers',p.num_layers],['Hidden width',fmt(p.hidden_size)],['Attention',p.attention_type||'See configuration'],['Weight format',p.released_weights_format||'Unconfirmed']];
 if(p.model_type==='muse_glimmer')rows.push(['Local / global','39 / 13'],['Per head','128 values'],['Attention gate','4,096 coordinates'],['Feed-forward width','19,968'],['Vision encoder','50 layers of width 1,536'],['Vision windows / full','37 / 13'],['Vision adapter','6,144 → 4,096 → 4,096 → 6,656'],['Vocabulary','202,048 entries, untied'],['Cache at 16 bits','52 KiB per token until 2,048, then 13 KiB per additional token']);
 if(p.model_type==='qwen3_5')rows.push(['Main text parameters','752,393,024'],['Vision parameters','100,592,896'],['Auxiliary MTP parameters','20,452,864'],['Embedding and output','248,320 tied rows'],['Feed-forward width','3,584']);
 const rev=different?'<p class="note">The diagram uses revision '+x.diagram_commit.slice(0,8)+'. The profile uses '+x.source_commit.slice(0,8)+'. Their layer order and shared architecture fields agree.</p>':'';
 return '<h2>How it works</h2><p>'+archText(x)+cite(x.config)+'</p>'+
 '<div class="row wrap actions">'+btn('Estimate memory '+ic('arrow'),"send('How much memory does this model need?',true)",'link')+
 (id===6?btn('Follow the router '+ic('arrow'),"send('Show how the router selects experts',true)",'link'):'')+'</div>'+
 '<details class="hr"><summary>Technical specifications</summary>'+table(['Field','Value'],rows)+'</details>'+rev+(p.model_type==='muse_glimmer'?'<p class="note">The BF16 headers contain 29,776,626,688 parameters across 12 files. The model card estimates 29.6B. Memory estimates use the header count. All examples use sample values.</p>':'')+sources([['Profile configuration',x.config],['Model card',x.card],...(x.implementation?[['Decoder source',x.implementation+'#L349-L393'],['Vision source',x.implementation+'#L781-L872']]:[])])
}
function startReader(){
 const params=new URLSearchParams(location.hash.slice(1)),i=M.findIndex(x=>x.id===params.get('model'));
 if(!location.hash)openModel(M.length-1,'Architecture');else openModel(i<0?6:i,params.get('view')==='architecture'?'Architecture':'Overview')
}

function explainSelection(question,selection){
 if(!selection||!/\b(this|here|it|selected|these|current)\b/i.test(question))return;
 if(!/\b(layer|component|operation|block|step|part|work|works|do|does|explain)\b/i.test(question))return;
 if(/\b(benchmark|score|memory|fit|tool|think|support|capable|compare|limitations?|risk)\b/i.test(question)||/layer\s*\d/i.test(question))return;
 return {answer:selection.title+'\n\n'+selection.explanation,links:[['Diagram configuration',selection.source]],widget:'diagram'}
}

window.addEventListener('hashchange',startReader);
