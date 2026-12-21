// The overview and the detailed explorer use the same layer inventory and drawing primitives.
const atlas = host.ownerDocument.createElement('section');
atlas.id = 'atlas';
const explorer = document.querySelector('main');
document.prepend(atlas);

function installAtlas(model) {
 const spec = p, seq = spec.layer_types, count = spec.layer_type_counts, muse = mgText();
 const width = fmt(spec.hidden_size), vocab = fmt(spec.vocab_size);
 const lengths = Object.keys(count), hasLocal = seq.includes(S), limit = model.context;
 const vector = (kind, label='') => '<svg aria-hidden="true" viewBox="-68 -50 136 100">'+icon(kind,label)+'</svg>';
 const dim = s => s ? '<span class="measure">'+s+'</span>' : '';
 const node = (action,kind,label,note,shape) =>
  '<button class="unit" data-open="'+action+'">'+vector(kind)+'<span>'+label+'<small>'+note+'</small>'+dim(shape)+'</span></button>';
 const tileKey = k => color(k)[2];
 const local = fmt(spec.sliding_window);
 const input = node('embed','embed','Token embedding',muse?'Scaleless RMSNorm':'Input tokens',vocab+' × '+width);
 const vision = node('vision','ff','Image / video','14 × 14 patches → 50 layers → 2×2 merge → adapter','1,176 → 1,536 → 6,144 → 4,096 → 4,096 → '+width);
 const attention = (kind,label,desc,index)=>attentionUnit(kind,label,desc,index,vector);
 const mixer = muse ?
  attention(S,'3 × Local GQA','RoPE · '+local+' positions',0)+'<span class="to">→</span>'+
  attention(A,'1 × Global GQA','NoPE · full history',3) :
  lengths.map(k=>attention(k,fmt(count[k])+' × '+esc(name(k)),k===S?local+' positions':'First at L'+(seq.indexOf(k)+1),seq.indexOf(k))).join('');
 const heads=fmt(spec.num_attention_heads)+' Q / '+fmt(spec.num_kv_heads)+' KV heads';
 const projections=projectionSummary(spec);
 const feedTypes=[...new Set(seq.flatMap((_,i)=>hasFF(i)?[feed(i)]:[]))];
 const qwen=spec.model_type==='qwen3';
 const blocks = muse||qwen ?
  '<div class="inside">Each layer · '+heads+(muse?' · sigmoid gate':' · QK norm')+
  dim(projections+' · head width '+fmt(spec.head_dim))+
  '<div class="skips">'+residualUnit(muse?'mg-gqa':'gqa','Attention')+' → '+residualUnit(muse?'mg-ff':'silu','SwiGLU FFN')+'</div>'+
  dim(ffnSummary(spec))+
  (muse?'Pre- and post-RMSNorm on both paths · ':'')+'⊕ adds the skip</div>' :
  '<div class="inside">'+esc(feedTypes.join(' / '))+' · '+width+' hidden values'+dim(projections)+dim(ffnSummary(spec))+'</div>';
 const intro = muse ? 'How does Muse handle a million tokens?' :
  hasLocal ? 'How far can a layer see?' : lengths.length>1 ? 'What changes between layers?' : 'What repeats across the stack?';
 const why = muse ? 'Three layers look back at most 2,048 positions each. Every fourth layer sees the entire prefix. Drag the slider to compare their reach at the last token.' :
  lengths.map(k=>fmt(count[k])+' '+esc(name(k))+' layers').join(' · ')+'. '+(hasLocal?'Local attention is limited to '+local+' positions. ':'')+'Select a layer to inspect its operations.';
 const strip = seq.map((k,i)=>'<button data-open="'+i+'" title="Layer '+(i+1)+' · '+esc(name(k))+'" aria-label="Open layer '+(i+1)+'" style="--bar:'+color(k)[1]+'"></button>').join('');
 const tags = Object.keys(rec.tags).map(k=>'<button data-open="'+esc(k)+'">'+esc(tagName(k))+'</button>').join('');
 const reach = (k,text) => '<div class="reading" style="--tone:'+tileKey(k)+'"><span>'+count[k]+' '+text+' layers</span><output id="reach-'+k+'"></output></div><div class="track"><i id="bar-'+k+'" style="background:'+color(k)[1]+'"></i></div>';
 atlas.innerHTML = `
 <div class="switcher">
  <button id="mapTab" aria-pressed="true"><span>Architecture<span class="longLabel"> map</span></span></button><button id="deepTab" aria-pressed="false"><span>Layer<span class="longLabel"> explorer</span><span class="shortLabel">s</span></span></button>
  <button id="dims" aria-pressed="false">Dimensions</button><button id="topics" aria-expanded="false">Concepts</button>
 </div>
 <div id="conceptList" hidden>${tags}</div>
 <div id="mapGrid">
  <div class="sheet">
   <div class="inputs">${input}${muse?vision:''}</div>
   ${muse?'<div class="join"></div><button class="merge" data-open="merge">Visual features replace placeholder tokens</button>':''}
   <div class="arrow"></div>
   <div class="groupBox">
    <div class="groupLabel"><b>${muse?'13 × Decoder group':'Decoder inventory'}</b><button data-open="stack">${seq.length} layers ↗</button></div>
    <div class="mixers">${mixer}</div>${blocks}
   </div>
   <div class="arrow"></div>
   <div class="outputs">${muse?node('head','norm','Final RMSNorm','Learned gain',width)+'<span class="to">→</span>':''}
    ${node('head','out','Output head',vocab+' scores',width+' → '+vocab)}
    ${muse?'<span class="to">→</span>'+node('out','gate','Scale & cap','Soft cap · 20','× 0.196116…'):''}
   </div>
  </div>
  <div class="study">
   <span class="kicker">Context experiment</span><h2>${intro}</h2><p>${why}</p>
   <label for="contextN">Context length <output id="readN"></output></label>
   <input id="contextN" type="range" min="0" max="${Math.log2(limit)}" step="any" value="${Math.log2(Math.min(131072,limit))}">
   <div class="ends"><span>1 token</span><span>${fmt(limit)}</span></div>
   ${hasLocal?reach(S,'local'):''}${seq.includes(A)?reach(A,hasLocal?'global':'full attention'):''}
   <div class="cacheLine">Estimated cache · BF16 <output id="cacheRead"></output></div>
   <div class="kicker">Explore a layer</div><div class="strip">${strip}</div>
   <div class="ends"><span>L1</span><span>L${seq.length}</span></div>
   <button class="explore" data-open="stack">Explore the stack →</button>
  </div>
 </div>`;
 function update() {
  const n = Math.min(limit, Math.round(2**Number($('contextN').value)));
  $('readN').textContent = fmt(n);
  $('contextN').setAttribute('aria-valuetext',fmt(n)+' tokens');
  for(const kind of [S,A]) {
   if(!count[kind])continue;
   const visible = kind===S?Math.min(n,spec.sliding_window):n;
   $('reach-'+kind).textContent=fmt(visible)+(visible===1?' position':' positions');
   $('bar-'+kind).style.width=(100*visible/n)+'%';
  }
  atlas.classList.toggle('bounded',hasLocal&&n>spec.sliding_window);
  const bytes=cacheBytes(model.cache,n);
  $('cacheRead').textContent=bytes>=2**30?(bytes/2**30).toFixed(2)+' GiB':(bytes/2**20).toFixed(2)+' MiB';
 }
 function mode(deep){
  $('mapGrid').hidden=deep;
  explorer.style.display=deep?'':'none';
  $('mapTab').ariaPressed=String(!deep);
  $('deepTab').ariaPressed=String(deep);
  $('dims').hidden=deep;
  $('topics').hidden=deep;
  $('conceptList').hidden=deep||$('topics').ariaExpanded!=='true';
  if(deep)resizeView();
  else if(timer){pause();panel()}
 }
 atlas.className='';
 $('contextN').oninput=update;
 update();
 mode(false);
 atlas.onclick=e=>{
  const b=e.target.closest('button');
  if(!b)return;
  if(b.id==='mapTab'||b.id==='deepTab')return mode(b.id==='deepTab');
  if(b.id==='dims'){b.ariaPressed=String(atlas.classList.toggle('dimensions'));return}
  if(b.id==='topics'){b.ariaExpanded=String($('conceptList').hidden);$('conceptList').hidden=!$('conceptList').hidden;return}
  const dest=b.dataset.open;
  mode(true);
  init(D.models.findIndex(d=>d.id===model.id),dest==='vision'||dest==='merge');
  if(/^\d+$/.test(dest))jump(Number(dest));
  else if(dest==='merge')toggle('out');
  else if(['embed','head','out'].includes(dest))toggle(dest);
  else if(Object.hasOwn(rec.tags,dest)){showConcepts();concept(dest)}
  $('deepTab').focus({preventScroll:true});
  if(atlas.getBoundingClientRect().top<0)atlas.scrollIntoView({block:'start'});
 };
}
