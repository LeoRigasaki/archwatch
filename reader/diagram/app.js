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
// @include glyph-icon.js
function stack(start,n,max=4){
 let m=Math.min(n,max),a='',pitch=Math.min(11,39/m);
/*@site*/ for(let j=0;j<m;j++)a+=tile(0,15+((m-1)/2-j)*pitch,53,pitch-1,mgVision()?color(p.layer_types[start+j])[3]:modelPalette[rec.id]);
/*@classic: for(let j=0;j<m;j++)a+=tile(0,15+((m-1)/2-j)*pitch,53,pitch-1,color(p.layer_types[start+j])[3]);
@end*/ return a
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
/*@site*/ let s=1.21,offset=109,c=q&&!mgVision()?modelPalette[rec.id][3]:hot||major?blue:ink;
/*@classic: let s=1.21,offset=109,c=hot||major?blue:ink;
@end*/ let title=q?q.n+'×':endpointNames[id],desc=q?range(q.start,q.end):'';
 if(mgVision()&&q?.start===48){title='2 layers';desc='L49–50'}
 let glyph=q?stack(q.start,q.end-q.start,Math.max(q.period,4)):endPic(id);
 if(trace&&current()&&!q){
  if(id==='input')desc='ID '+current().ids[token];
  if(id==='out'&&t===p.num_layers+2)desc=JSON.stringify(current().predictions[token][0].text).slice(0,12)
 }
/*@site*/ if(q&&!mgVision()){
 title=q.period===1?(q.n+(isMoE(q.start)?'× MoE':q.n===1?' layer':' layers')):q.n+' × '+q.period;
 desc=range(q.start,q.end)+(q.period===1?' · '+compact(name(p.layer_types[q.start])):' · '+q.period+' layers')
 }else if(!q&&!trace&&!mgVision()&&p.vocab_size&&['head','embed'].includes(id))desc=(id==='head'?[p.hidden_size,p.unpadded_vocab_size??p.vocab_size]:[p.vocab_size,p.hidden_size]).map(fmt).join(' → ');
 let caption=txt(side*(offset+13),desc?-2:5,esc(title),q&&(!mg()||title.length<7)?17:16,c,side>0?'start':'end',false,650);
/*@classic: let caption=txt(side*(offset+13),desc?-2:5,esc(title),q&&(!mg()||title.length<7)?23:16,c,side>0?'start':'end',false,650);
@end*/ if(desc)caption+=mono(side*(offset+13),19,esc(desc),hot?blue:'#536780',side>0?'start':'end',12);
/*@site*/ if(q&&!numbered()&&!mgVision()){
 const tx=-side*85,align=side>0?'end':'start';
 const seq=runs(p.layer_types.slice(q.start,q.start+q.period).map(k=>compact(name(k))));
 let labels=q.period===1?[fmt(p.hidden_size)+' wide',feed(q.start)]:seq.map(([label,n])=>(n>1?n+'× ':'')+label);
 if(labels.length>3)labels=[q.period+' layers',fmt(p.hidden_size)+' wide'];
 labels.forEach((l,j)=>caption+=txt(tx,5+(j-(labels.length-1)/2)*16,esc(l),Math.min(13,190/l.length),c,align,false,550))
 }
 if(q&&numbered()){
 const dense=q.start<p.dense_layers,facts=blockFacts(p);
 const side2=side>0?'start':'end';
 caption+=mono(side*(offset+13),35,p.num_attention_heads+' heads',blue,side2,12);
 const tx=-side*85,align=side>0?'end':'start';
 caption+=txt(tx,-9,dense?feed(q.start).replace(/ FFN$/,''):facts.routing,14,ink,align,false,600)
 +mono(tx,10,dense?facts.dense+' wide':facts.shared,blue,align,12)
 +mono(tx,27,dense?'':facts.expert+' wide',blue,align,12)
 }
/*@classic:@end*/ let controlX=offset;
 let drawing=path('M'+side*(q?53:52)*s+' 0H'+side*offset,c,1.2,dash)+dot(side*offset,0,2.6,c);
 let action="toggle('"+id+"')";
 let plus=control(-side*controlX,0,false);
 if(major||hot)plus=group(-side*controlX,0,dot(0,0,15,blue)+path('M-6 0H6M0 -6V6','white',2));
 return hit('slot-'+id,q?'Expand '+title+' '+desc:'Expand '+title,action,
/*@site*/ target(-216,-42,432,84)+drawing+caption+(q&&!mgVision()?group(-side*105,0,plus):plus)+
/*@classic: target(-216,-42,432,84)+drawing+caption+plus+
@end*/ (hot?pen(0,0,s*64,true):'')+'<g class="glyph">'+scaleAt(0,0,s,glyph)+'</g>')
}
function operationList(i){
 layer=i;
 let items=[],residual=[];
 function push(label,k,a,accent){
  let j=items.length;
/*@site*/  items.push({label,sub:numbered()?operationCaption(p,a,k,isMoE(i)):'',pic:icon(k),kind:k,hot:accent,id:'op'+i+'-'+j,detail:label})
/*@classic:  items.push({label,pic:icon(k),kind:k,hot:accent,id:'op'+i+'-'+j,detail:label})
@end*/ }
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
/*@site*/ if(scene.points.get(key)?.v.root!=null){
 const q=groups[scene.points.get(key).v.root];
 if(q&&q.n>1&&!openings.has(key)){if(hasRepeat(q)){openPath([key,repKey(q.start)]);draw(null,repKey(q.start))}else jump(q.start);return}
 }
/*@classic:@end*/ const node=scene.points.get(key);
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
/*@site*/ clearFocus();openings.clear();selectedLayer=i;openPath([...ancestry(i),layerKey(i)]);
/*@classic: clearFocus();selectedLayer=i;openPath([...ancestry(i),layerKey(i)]);
@end*/ draw(null,layerKey(i))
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
/*@site*/ host.dataset.groups=JSON.stringify(groups);
/*@classic:@end*/ panel();resetView()
}
