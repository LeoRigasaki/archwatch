const localKey=readerToken,live=location.hostname==='127.0.0.1'&&localKey.length>24,current=()=>custom||rec.traces?.[preset];
const paper='#fbfaf6',dash='stroke-dasharray="3 4"';
let layer=0,section=1;
const mono=(x,y,s,c=faint,anchor='middle',sz=12)=>txt(x,y,s,sz,c,anchor,true);
const scaleAt=(x,y,k,s)=>group(x,y,'<g transform="scale('+k+')">'+s+'</g>');
const wire=(d,c=ink,width=1.4)=>path(d,c,width,'marker-end="url(#'+(c===blue?'arrB':'arrN')+')"');
function hit(id,label,action,s){
 return '<g tabindex="0" role="button" aria-label="'+esc(label)+'" data-id="'+id+'" onclick="this.getRootNode().host.api.'+action+'" onkeydown="if(event.key===&quot;Enter&quot;||event.key===&quot; &quot;){event.preventDefault();this.onclick()}">'+s+'</g>'
}
function control(x,y,on){
 return group(x,y,'<circle class="control" r="12" fill="'+(on?blue:paper)+'" stroke="'+blue+'" stroke-width="1.4"/>'+path('M-5 0H5'+(on?'':'M0 -5V5'),on?'white':blue,1.9))
}
function icon(k,label=''){
 let a='',c=color(k)[3];
 if(label==='RoPE'){
  for(let j=0;j<3;j++)a+=group(j*31-31,0,'<ellipse rx="14" ry="24" fill="#e4edff" stroke="'+blue+'"/>'+path('M0 0L'+(12*Math.cos(j+.4))+' '+(-21*Math.sin(j+.4)),blue,2)+dot(0,0,2));
 }else if(label==='SiLU'||label==='GELU'){
  a=path('M-42 11H42M0 -35V30',faint)+path('M-42 12C-21 13 -15 24 0 11S28 -20 40 -35',blue,3)+dot(15,-5,4)
 }else if(k==='add'){
  a=dot(0,0,16,ink)+dot(0,0,14.6,paper)+path('M-7 0H7M0 -7V7',ink,2)
 }else if(k==='norm'){
  a=tile(0,16,49,8,pal)+arr(11,j=>path('M'+(-42+j*3.9)+' '+(-2+j*1.443)+'l41 -15.17',faint,.95))
 }else if(k==='embed'){
  a=arr(3,j=>block(-4+j*21,23-j*7.77,45,19,12,j===0?lapis:pal,3)+arr(5,u=>path('M'+(-8+j*21-u*8)+' '+(20-j*7.77-u*2.96)+'l14 -5.2',j?'#8d9ab2':'white',1)))
 }else if(k==='out'){
  a=arr(3,j=>tile(0,20-j*11,43,10,j===2?ice:pal))
 }else if(k==='gate'){
  a=tile(-26,0,19,20,teal)+tile(26,0,19,20,ice)+path('M-17 -12L0 -26L17 -12',blue,1.6)+dot(0,-26,11,blue)+txt(0,-21,'×',16,'white')
 }else if(k==='moe'||k===G||k===S&&label==='Sliding window'){
  a=arr(6,i=>arr(6,j=>{let on=k===S?i>=j&&i-j<3:[1,10,12,19,22,27,31].includes(i*6+j);return tile((i-j)*10,(i+j)*3.7-12-(on?8:0),9,10,on?lapis:k===S?ochre:pal)}))
 }else if(k===QD&&label==='Decay'){
  a=tile(0,23,48,6,pal)+arr(5,j=>tile((j-2)*18,6,9,34*Math.exp(-.48*j),j?teal:lapis))+
    path('M-36 -33Q-11 -8 34 -5l-6 -5m6 5-7 3',mint,2)
 }else if(k===QD&&label==='State read'){
  a=arr(4,i=>arr(4,j=>tile((i-j)*9-10,(i+j)*3.33+5,8,9,j===1?lapis:teal)))+
    path('M-9 -5Q8 -34 31 -18l-2 -7m2 7-7 1',blue,2)+arr(4,j=>tile(40-j*10,-3+j*3.7,9,7,ice))
 }else if(k===QD){
  a=tile(-6,24,43,6,pal)+arr(4,i=>arr(4,j=>{
   const h=[7,13,4,9,10,4,16,6,4,12,8,13,8,5,12,6][4*i+j];
   return tile(-6+(i-j)*10,(i+j)*3.7+1,9,h,h>11?lapis:teal)
  }))+path('M36 18Q63 -11 24 -24l8 -2m-8 2 4 8',mint,2.4)
 }else if(k===B||k===K||k===M){
  a=arr(4,i=>tile(0,22-i*11,38-i*3,8,i===3?lapis:c))+(k===M?'':path('M40 23q34 -36 -8 -48l7 -3m-7 3 4 7',mint,2.6))
 }else if(k==='ff'||k===F){
  a=tile(0,29,57,9,pal)+arr(3,i=>path('M'+(i*33-33)+' -8Q0 -43 0 -27',blue,1.5))+arr(3,i=>tile(i*32-32,i===1?9:2,19,19,i===1?ice:teal))
 }else if(k===C){
  let count=Math.min(9,p.short_conv_kernel||p.linear_attn_conv_kernel||p.mamba_conv_kernel||5);
  a=tile(0,27,58,8,pal)+arr(count,j=>{let x=(j-(count-1)/2)*97/(count-1),y=6+Math.sin(j*.95)*5;return path('M'+x+' '+y+'Q0 -39 0 -22',mint,1.2)+tile(x,y,7,15,j===count-1?lapis:teal)})+tile(0,-22,12,10,lapis)
 }else{
  let ratio=mgText()||globalKV(k)?16:Math.max(1,Math.min(4,Math.round(p.num_attention_heads/p.num_kv_heads)||2)),h=mgVision()?16:unified()&&k===S?kvCount(k):Math.min(4,kvCount(k)||4),q=h*ratio;
  a=tile(0,27,59,7,pal)+arr(q,j=>{let x=(j+.5)*106/q-53,y=(Math.floor(j/ratio)+.5)*106/h-53;
  return path('M'+x+' 10Q'+x+' -12 '+y+' -20',j<ratio?blue:faint,1.2)+tile(x,9,Math.min(10,49/q),12,j<ratio?lapis:pal)})+arr(h,j=>tile((j+.5)*106/h-53,-19,12,12,j?c:lapis))
 }
 return a
}
function stack(start,n,max=4){
 let m=Math.min(n,max),a='',pitch=Math.min(11,39/m);
 for(let j=0;j<m;j++)a+=tile(0,15+((m-1)/2-j)*pitch,53,pitch-1,color(p.layer_types[start+j])[3]);
 return a
}
const compact=s=>mg()?s:({'Gated DeltaNet':'DeltaNet','Kimi Delta Attention':'KDA','Sliding GQA':'SWA · GQA','Sliding MQA':'SWA · MQA','Global GQA':'GQA','Global MQA':'MQA','Gated DSA':'Gated DSA'}[s]||s);
const match=i=>focusTag&&ops(i).flat().includes(focusTag);
const range=(a,b)=>'L'+(a+1)+(b>a+1?'–'+b:'');
function slots(){return [mix(layer)?1:null,hasFF(layer)?2:null].filter(Boolean)}
function sectionType(){return slots().flatMap(a=>p.sandwich_norm?[0,a,0,0]:[0,a,0])[section]}
function detailList(){
 if(mg())return mgParts(layer,section);
 let list=parts(layer,sectionType());
 if(sectionType()===0){
  let w=fmt(p.hidden_size),add=section%(p.sandwich_norm?4:3)===(p.sandwich_norm?3:2);
  if(add)return [
   {n:'Branch update',s:w+' values',d:'The branch returns an update of the same width as its input.',ic:'embed',tags:[]},
   ...list.filter(v=>v.n==='Depth mix'||v.n==='Residual add'),
   ...(unified()&&section===7?[{n:'Layer scalar',s:'1 per layer',d:'Scale the residual sum by a single stored coefficient before the next layer.',ic:'out',tags:[]}]:[{n:'Updated stream',s:w+' values',d:'The next operation receives the sum of the skip path and the update.',ic:'out',tags:[]}])
  ];
  if(rec.tags.rmsnorm)return [
   {n:'Mean square',s:w+' values',d:'Square each value and average across the hidden width of one token.',ic:'embed',tags:[]},
   {n:'Root',s:'√(mean + ε)',d:'Take the square root after adding a small constant for stability.',ic:'out',tags:[]},
   {n:'RMSNorm',s:'Divide and scale',d:'Divide the input by its root mean square with epsilon. Multiply each coordinate by its learned gain.',ic:'norm',tags:['rmsnorm']}
  ];
  return list.filter(v=>v.n==='Normalization')
 }
 let cache=list.findIndex(v=>v.n==='KV cache');
 if(cache>=0){let [v]=list.splice(cache,1);list.splice(list.findIndex(x=>x.n==='Sliding window'||x.n==='Causal attention'),0,v)}
 return list
}



const openings=new Set();
let selection=null,trailKey=null;
const hasRepeat=q=>q.n>1&&q.period>1;
const owner=i=>groups.findIndex(q=>i>=q.start&&i<q.end);
const nth=(q,i)=>Math.floor((i-q.start)/q.period);
const span=(i,n)=>n===1?'L'+(i+1):(i+1)+'–'+(i+n);
const chosen=i=>trace&&t===i+1;
const mark=(i,n)=>Array.from({length:n},(_,j)=>match(i+j)||chosen(i+j)).some(Boolean);
const target=(x,y,w,h)=>'<rect class="target" x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="7" fill="transparent"/>';
const pen=(x,y,r,on=false)=>'<ellipse cx="'+x+'" cy="'+y+'" rx="'+r+'" ry="'+r*.65+'" fill="#124bed08" stroke="'+blue+'" stroke-width="'+(on?1.7:1.2)+'" stroke-dasharray="3 4"/>';
const endpointNames={input:'Input tokens',embed:'Embedding',head:'Output head',out:'Next token'};
const endpoints={
 input:[['Text','The tokenizer splits the input into pieces.','embed'],['Token IDs','Each piece has an integer vocabulary index.','out'],['Lookup','Each index selects a row in the embedding table.','norm']],
 embed:[['Token ID','The token stays at its position as its representation changes.','out'],['Lookup','Fetch the learned vector for this index.','embed'],['Vector','A vector for each position enters the decoder.','norm']],
 head:[['Final norm','Rescale the representation before scoring the vocabulary.','norm'],['Projection','Map the final vector to the vocabulary.','embed'],['Logits','A logit is a raw score for a possible continuation.','out']],
 out:[['Logits','The output head supplies scores for the vocabulary.','out'],['Softmax','Convert scores to probabilities that add up to one.','norm'],['Decode','Select the next token, then append it to continue.','embed']]
};
const defaultOut=endpoints.out;
function endPic(id){
 if(id==='input')return arr(3,j=>tile(42*(j-1),3,20,14,j===1?lapis:pal));
 if(id==='out')return arr(5,j=>tile(25*(j-2),0,12,10,j===2?lapis:pal));
 return scaleAt(0,0,1.28,icon(id==='head'?'out':'embed'))
}
function collapsed(id){
 let q=groups[id],major=q&&q.end-q.start===Math.max(...groups.map(g=>g.end-g.start)),hot=q?mark(q.start,q.end-q.start):trace&&traceEnd()===id;
 let side=(q?major||id%2!==0:id==='out'||id==='embed')?1:-1;
 let s=1.21,offset=109,c=hot||major?blue:ink;
 let title=q?q.n+'×':endpointNames[id],desc=q?range(q.start,q.end):'';
 if(mgVision()&&q?.start===48){title='2 layers';desc='L49–50'}
 let glyph=q?stack(q.start,q.end-q.start,Math.max(q.period,4)):endPic(id);
 if(trace&&current()&&!q){
  if(id==='input')desc='ID '+current().ids[token];
  if(id==='out'&&t===p.num_layers+2)desc=JSON.stringify(current().predictions[token][0].text).slice(0,12)
 }
 let caption=txt(side*(offset+13),desc?-2:5,esc(title),q&&(!mg()||title.length<7)?23:16,c,side>0?'start':'end',false,650);
 if(desc)caption+=mono(side*(offset+13),19,esc(desc),hot?blue:'#536780',side>0?'start':'end',12);
 let controlX=offset;
 let drawing=path('M'+side*(q?53:52)*s+' 0H'+side*offset,c,1.2,dash)+dot(side*offset,0,2.6,c);
 let action="toggle('"+id+"')";
 let plus=control(-side*controlX,0,false);
 if(major||hot)plus=group(-side*controlX,0,dot(0,0,15,blue)+path('M-6 0H6M0 -6V6','white',2));
 return hit('slot-'+id,q?'Expand '+title+' '+desc:'Expand '+title,action,
 target(-216,-42,432,84)+drawing+caption+plus+
 (hot?pen(0,0,s*64,true):'')+'<g class="glyph">'+scaleAt(0,0,s,glyph)+'</g>')
}
function operationList(i){
 layer=i;
 let items=[],residual=[];
 function push(label,k,a,accent){
  let j=items.length;
  items.push({label,pic:icon(k),kind:k,hot:accent,id:'op'+i+'-'+j,detail:label})
 }
 for(let a of slots()){
  let start=items.length,norm=mgVision()?'LayerNorm':mgText()||rec.tags.rmsnorm?'RMSNorm':'Norm';
  push(norm,'norm',0,focusTag==='rmsnorm');
  push(a===1?compact(name(p.layer_types[i])):feed(i),a===1?p.layer_types[i]:isMoE(i)?'moe':'ff',a,ops(i)[a].includes(focusTag));
  if(p.sandwich_norm)push(norm,'norm',0,focusTag==='rmsnorm');
  residual.push([start,items.length]);push('Add','add',0,focusTag==='attention-residuals'||focusTag==='mg-skip')
 }
 return {items,residual}
}
function describe(state){
 layer=state.i;section=state.j;
 return detailList()
}
function ioNodes(id){
 if(!groups[id]){
  let list=endpoints[id].map(([label,d,k],j)=>({label,pic:icon(k),id:id+j,leaf:true,hot:false}));
  if(trace&&current()){
   let run=current();
   if(id==='out')list[2].label=JSON.stringify(run.predictions[token][0].text).slice(0,12);
   if(id==='embed')list[0].label='ID '+run.ids[token]
  }
  return {list,caption:endpointNames[id]}
 }
}

function traceEnd(){return t===0?'embed':t===p.num_layers+1?'head':t===p.num_layers+2?'out':''}
function activate(key){
 const node=scene.points.get(key);
 if(!node)return;
 const {v,parents}=node;
 if(trace&&timer){pause();panel()}
 selectedLayer=v.i??-1;
 trailKey=key;
 selection=null;
 if(v.entry){
  selection={key,entry:v.entry,i:v.i};
  activeExamples.set(parents.at(-1),key)
 }
 else if(openings.has(key)){
  openings.delete(key);
  // Collapse descendants on hidden pages too.
  for(let id of openings)if(routeFor(id).includes(key))openings.delete(id);
  trailKey=parents.at(-1);
 }else openings.add(key);
 draw(key)
}
function toggle(id){activate(slot(id))}
function openPath(keys){for(let k of keys)openings.add(k);trailKey=keys.at(-1)}
function trail(){
 let node=scene.points.get(trailKey);
 let keys=node?[...node.parents,...(node.v.expanded?[trailKey]:[])]:[];
 $('trail').innerHTML=keys.length?keys.map(k=>{
  let v=scene.points.get(k).v,name=v.title.split(' · ')[0];
  if(surface.clientWidth<580)name=name.replace('Repeat ','R').replace('Layer ','L');
  return '<span>'+btn(esc(name),"fitRegion('"+k+"')",'','aria-label="Focus on '+esc(v.title)+'" title="Focus on '+esc(v.title)+'"')+btn('−',"activate('"+k+"')",'fold','aria-label="Fold '+esc(v.title)+'"')+'</span>'
 }).join(''):'<span class="tip">Select + to explore</span>';
 $('trail').scrollLeft=$('trail').scrollWidth;
}
let selectedLayer=-1;
function stopTrace(){if(trace){pause();task++;trace=false;panel()}}
function clearFocus(){stopTrace();selection=null;focusTag='';selectedLayer=-1}
function draw(anchor,focus){
 let active=document.activeElement?.dataset.id,keepFocus=document.activeElement?.matches(':focus-visible');
 $('tagline').innerHTML=focusTag?'<b>'+esc(D.tags[focusTag].title)+'</b><span>'+esc(D.tags[focusTag].summary)+'</span>'+btn(locations(focusTag).length+' layers · Next →',"concept('"+focusTag+"',true)")+'<details><summary>Evidence</summary>'+esc(rec.tags[focusTag].scope)+'<small>'+esc(rec.tags[focusTag].status+' · '+rec.tags[focusTag].fields.join(', '))+'</small></details>':'';
 renderMap(anchor,focus);trail();
 if(active&&keepFocus){
  restoring=true;
  document.querySelector('[data-id="'+active+'"]')?.focus({preventScroll:true});
  restoring=false
 }
 $('jumpLabel').textContent=selectedLayer>=0?'Layer '+(selectedLayer+1):'Go to layer';
 $('layers').value=selectedLayer;
 for(let btn of $('concepts').children){let on=btn.dataset.key===focusTag;btn.classList.toggle('on',on);btn.setAttribute('aria-pressed',String(on))}

}
function showConcepts(){
 let visible=$('search').hidden;
 $('search').hidden=!visible;$('conceptBtn').setAttribute('aria-expanded',String(visible));
 if(!visible){focusTag='';draw()}
}
function jump(i){
 if(i<0)return;
 clearFocus();selectedLayer=i;openPath([...ancestry(i),layerKey(i)]);
 draw(null,layerKey(i))
}
function concept(k,next=false){
 let at=selectedLayer,prior=focusTag;clearFocus();
 if(prior===k&&!next){draw();return}
 focusTag=k;let all=locations(k),n=all.indexOf(at),i=all[n<0?0:(n+Number(next))%all.length];
 if(i==null){focusTag='';draw();return}
 selectedLayer=i;layer=i;let a=ops(i).findIndex(v=>v.includes(k));
 let j=k==='attention-residuals'||k==='mg-skip'?(p.sandwich_norm?3:2):a===0?0:slots().indexOf(a)*(p.sandwich_norm?4:3)+1;
 let list=describe({i,j}),op=list.findIndex(v=>v.tags.includes(k));
 let keys=[...ancestry(i),layerKey(i)],focus=opKey(i,j);
 if(op!==-1){
  keys.push(focus);focus=partKey(i,j,op);
  selection={key:focus,entry:list[op],i};activeExamples.set(opKey(i,j),focus)
 }
 openPath(keys);draw(null,focus)
}
function syncTrace(){
 focusTag='';selection=null;selectedLayer=-1;
 if(traceEnd()){openPath([slot(traceEnd())]);return slot(traceEnd())}
 let i=t-1;selectedLayer=i;openPath(ancestry(i));return layerKey(i)
}
function pause(){clearInterval(timer);timer=null}
function go(n,manual=true){
 if(manual)pause();t=Math.min(p.num_layers+2,Math.max(0,n));
 if(t===p.num_layers+2)pause();let focus=syncTrace();panel();draw(null,focus)
}
function play(){
 if(timer){pause();panel();return}
 if(t>=p.num_layers+2)go(0);timer=setInterval(()=>go(t+1,false),1100);panel()
}
function toggleTrace(){
 if(trace){resetView();return}
 trace=true;token=(current()?.ids.length||1)-1;go(0)
}
function appendNext(){let r=current();$('prompt').value=r.prompt+r.predictions[token][0].text;ownPrompt()}
function resetView(){
 clearFocus();windowsById.clear();openings.clear();activeExamples.clear();values.clear();trailKey=null;draw('reset')
}
function init(i,vision=false){
 pause();task++;mgSetup(i,vision);
 groups=mgVision()?[{start:0,end:48,n:12,period:4},{start:48,end:50,n:1,period:2}]:unified()?g12.groups():chunking();
 endpoints.head[1][1]=qwen35()?'Reuse the '+fmt(p.vocab_size)+' × '+fmt(p.hidden_size)+' embedding weights to score every vocabulary row.':'Map the final vector to the vocabulary.';
 endpointNames.out=unified()?'Scores':'Next token';
 endpoints.out=unified()?[['Raw logit','The tied projection produces one raw score per vocabulary entry.','out'],['Soft cap','Map a raw logit to 30 × tanh(logit / 30).','ff'],['Scores','The capped scores can be passed to a decoder. No real output was calculated.','out']]:defaultOut;
 if(mg())mgIO();
 trace=false;preset=0;t=0;token=0;custom=null;
 $('layers').innerHTML='<option value="-1" disabled>Go to layer</option>'+arr(p.num_layers,j=>'<option value="'+j+'">Layer '+(j+1)+' · '+esc(name(p.layer_types[j]))+'</option>');
 $('search').hidden=true;$('conceptBtn').setAttribute('aria-expanded','false');
 $('concepts').innerHTML=Object.keys(rec.tags).map(k=>btn(tagName(k),"concept('"+k+"')",'','data-key="'+k+'"')).join('');
 $('key').innerHTML=Object.keys(p.layer_type_counts).map(k=>'<span><i style="background:'+color(k)[1]+';color:'+color(k)[2]+'"></i>'+name(k)+' × '+p.layer_type_counts[k]+'</span>').join('');
 $('source').innerHTML='<a target="_blank" rel="noopener" href="'+url(p.config_file)+'">Config ↗</a>　<a target="_blank" rel="noopener" href="'+url('README.md')+'">Model card ↗</a>';
 panel();resetView()
}
