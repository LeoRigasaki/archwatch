// Tiny, explicit calculations. Only dimensions and architectural choices come from the record.
const activeExamples=new Map(),values=new Map();
const roundTo=(x,n=2)=>String(+x.toFixed(n)),sigmoid=x=>1/(1+Math.exp(-x));
const softmax=xs=>{const z=xs.map(Math.exp),sum=z.reduce((a,b)=>a+b,0);return z.map(x=>x/sum)};
const worldLabel=(x,y,s,c=ink,size=14)=>txt(x,y,esc(s),size,c,'middle',true);
function prepareExample(v){
 const children=v.nodes,find=n=>children.find(a=>a.label===n);
 const preferred=mg()?(find('GQA')||find('MHA')||find('RMSNorm')||find('LayerNorm')||find('Soft cap')||find('Pack 2 × 2')):qwen35()?find('Delta rule')||find('GQA'):unified()?children.find(v=>v.label==='GQA'||v.label==='MQA'||v.label==='GELU'):null;
 const item=children.find(n=>n.id===activeExamples.get(v.id))||preferred||
  ['ShortConv','RMSNorm','Residual add','Experts','SiLU','Selective state','Delta rule','Sliding window','GQA','MQA','MHA','DSA indexer','Latent KV','Causal attention','Sparse read','Token IDs','Lookup','Softmax','Logits'].map(find).find(Boolean)||children[0];
 item.active=true;
 const w=Math.min(552,Math.max(316,surface.clientWidth-30));
 return {w,h:w<421?325:310,item,parent:v.id,index:children.indexOf(item),siblings:children}
}
function transformPair(a,b,head='Input',tail='Output'){
 return [a,b].map((vec,j)=>{
  const dx=162/vec.length;
  return txt(102+216*j,18,j?tail:head,14,ink,'middle',false,650)+vec.map((v,i)=>{
   const x=102+216*j+(i-(vec.length-1)/2)*dx;
   const h=4+Math.min(39,Math.abs(v)*6);
   return tile(x,73-h,Math.min(dx*.44,21),h,v<0?ochre:j?teal:ice)+worldLabel(x,97,roundTo(v),ink,13)
  }).join('')
 }).join('')+path('M191 56h36m-7 -7 7 7-7 7',blue,2)
}
function calculation(d,raw){
 const {item}=d,n=item.label,i=item.i,k=p.layer_types[i];
 let label='Input',min=-4,max=4,step=.25,start=2;
 function rangeControl(text,a,b,c,initial){label=text;min=a;max=b;step=c;start=initial}
 if(n==='Decay')rangeControl('Decay input',-4,4,.25,0);
 else if(n==='State read')rangeControl('Query angle',0,90,5,45);
 else if(n==='SiLU gate')rangeControl('Gate input',-3,3,.25,1);
 else if(['ShortConv','Local convolution','Local Q, K, V'].includes(n))rangeControl('Token position',1,12,1,8);
 else if(['RMSNorm','Normalization','QK-Norm','Mean square','Root','Final norm'].includes(n))rangeControl('First value',-6,6,.5,3);
 else if(n==='RoPE'||n==='NoPE')rangeControl('Position',0,12,1,2);
 else if(['GQA','MHA','MQA'].includes(n))rangeControl('Query head',1,p.num_attention_heads,1,1);
 else if(unified()&&n==='KV cache')rangeControl('Position',1,4096,1,16);
 else if(unified()&&['Soft cap','Scores','Raw logit'].includes(n))rangeControl('Raw logit',-90,90,1,30);
 else if(n==='Layer scalar')rangeControl('Sample scale',0,2,.05,1);
 else if(n==='KV cache')rangeControl('Cached tokens',1,128,1,16);
 else if(['Causal attention','Sparse read','Sliding window','DSA indexer'].includes(n))rangeControl('Query position',1,8,1,6);
 else if(['Experts','Router','Shared branch'].includes(n))rangeControl('Expert A score',-2,4,.25,1.5);
 else if(['Token ID','Lookup','Vector','Token IDs','Text','Embedding'].includes(n))rangeControl('Token position',1,4,1,2);
 else if(n==='Softmax'||n==='Logits'||n==='Decode')rangeControl('Score for “blue”',-3,5,.25,2);
 else if(n==='Input gate'||n==='Output gate'||n==='Gated read')rangeControl(k===C?'Gate multiplier':'Gate logit',-3,3,.25,1);
 else if(['Depth mix','Selective state'].includes(n))rangeControl('Previous share',0,1,.05,.75);
 else if(n==='Delta rule')rangeControl('Update rate',0,1,.05,.5);
 else if(['Residual add','Branch update','Updated stream'].includes(n))rangeControl('Update',-4,4,.25,-1);
 const x=raw??start,f=roundTo;
 function result(desc,svg,answer){
  return {desc,svg:fig(420,107,n+' worked example',svg),answer,label,min,max,step,x}
 }
 if(mg()){
  const customExample=mgExample(d,raw,result);
  if(customExample)return customExample
 }
 if(['RMSNorm','Normalization','QK-Norm','Mean square','Root','Final norm'].includes(n)){
  const a=[x,1,-2,2],sq=a.map(t=>t*t),m=sq.reduce((u,v)=>u+v,0)/4,r=Math.sqrt(m);
  if(n==='Mean square')return result('Square each value, then average the four squares. Negative values also contribute.',transformPair(a,sq,'Input','Squares'),'('+sq.map(t=>f(t)).join(' + ')+') ÷ 4 = '+f(m));
  if(n==='Root')return result('Take the square root of the mean square. Real implementations add a small ε for stability.',transformPair([m],[r],'Mean square','RMS'),'√'+f(m)+' ≈ '+f(r,3));
  let desc=n==='QK-Norm'?'Example on one query head. Scaling its coordinates changes the scores it can give to keys.':n==='RMSNorm'?'Change one coordinate. All four share a divisor, so the others change too. Here the gain is 1 and ε is 0.':'Illustrative RMS scaling. Divide each value by the root mean square of all four coordinates.';
  return result(desc,transformPair(a,a.map(t=>t/r),'One vector','After scaling'),'RMS = √'+f(m)+' ≈ '+f(r,3)+'   ·   '+x+' ÷ '+f(r,3)+' ≈ '+f(x/r,3))
 }
 if(['ShortConv','Local convolution','Local Q, K, V'].includes(n)){
  const size=k===K||k===QD?p.linear_attn_conv_kernel:k===B?p.mamba_conv_kernel:p.short_conv_kernel;
  const weights=Array.from({length:size},(_,j)=>j===size-1?2:j%2?-1:1);
  const a=[3,1,4,1,5,2,1,6,2,7,3,5];
  let sum=0;
  let art=arr(12,j=>{
   const xx=22+j*34,slot=j-x+size,used=slot>=0&&slot<size;
   if(used)sum+=a[j]*weights[slot];
   return worldLabel(xx,20,a[j],used?ink:faint)+tile(xx,47,15,12,j===x-1?lapis:used?teal:pal)+
    (used?worldLabel(xx,82,'×'+weights[slot],mint,13):'')
  })+path('M'+(22+(x-1)*34)+' 92v9',blue,3);
  if(k===QD)return result('One of '+fmt(2*p.linear_num_key_heads*p.linear_key_head_dim+p.linear_num_value_heads*p.linear_value_head_dim)+' channels. Sum '+numWord(p.linear_attn_conv_kernel)+' weighted inputs, padding the left edge with zeros, then apply SiLU.',art,'Sum = '+sum+'   ·   SiLU = '+f(sum*sigmoid(sum),3));
  return result('Slide the window. Multiply the highlighted inputs by the weights below them, then add. Earlier missing values count as zero.',art,'At token '+x+'   ·   weighted sum = '+sum)
 }
 if(['GQA','MHA','MQA'].includes(n)){
  const q=p.num_attention_heads,h=kvCount(k),r=q/h,kv=Math.floor((x-1)/r);
  const pos=(j,N)=>24+(j+.5)*372/N;
  let art=arr(q,j=>{
   let u=pos(j,q),v=pos(Math.floor(j/r),h),on=Math.floor(j/r)===kv;
   return path('M'+u+' 77L'+v+' 31',on?blue:'#cdd9ed',j===x-1?2.7:1)+tile(u,77,Math.min(9,168/q),8,j===x-1?lapis:on?teal:pal)
  })+arr(h,j=>tile(pos(j,h),33,Math.min(17,167/h),10,j===kv?lapis:ice))+
   worldLabel(210,12,h+(h===1?' key/value head':' key/value heads'),ink,12)+worldLabel(210,103,q+' query heads',ink,12);
  return result(globalKV(k)?'All 16 queries share one head of width 512. Keys and values start from the same projection and then take different paths.':r===1?'Each query has its own key and value head. Select one to follow its connection.':r+' query heads share each key/value pair. Move between queries to see when the shared pair changes.',art,'Query '+x+' → KV '+(kv+1)+'   ·   '+r+' per group')
 }
 if(n==='Layer scalar')return result('A single coefficient multiplies every value in the layer output. Try a sample scale on this three-value vector.',transformPair([2,-1,3],[2*x,-x,3*x],'Residual sum','Scaled output'),'3 × '+x+' = '+f(3*x));
 if(unified()&&['Soft cap','Scores','Raw logit'].includes(n)){
  const cap=p.softcap,limit=t=>cap*Math.tanh(t/cap);
  const art=path('M40 53h340M210 3v100',faint)+path(arr(181,j=>(j?'L':'M')+(48+1.8*j)+' '+(53-1.5*limit(j-90))+' '),blue,2.5)+dot(210+1.8*x,53-1.5*limit(x),5,blue);
  return result('Try a sample score. The soft cap keeps extreme logits close to ±30. This is a teaching example with no model inference.',art,'30 × tanh('+x+' / 30) = '+f(limit(x),3))
 }
 if(unified()&&n==='KV cache'){
  const {visible,kept,logical,bytes,global}=g12.state(i,x);
  let art=arr(16,j=>tile(32+j*23,52,15,14,j<Math.ceil(16*kept/x)?lapis:pal))+
    worldLabel(210,15,visible+' visible at position '+x,ink,14)+worldLabel(210,95,'Stored fraction of prefix · '+kept+' / '+x,ink,13);
  return result('BF16 uses '+bytes+' bytes per position in this layer. '+(global?'Global attention retains the entire prefix.':'The dynamic cache keeps up to 1,023 past positions, leaving room for the next token.'),art,kept+' retained · '+f(logical/1024)+' KiB')
 }
 if(n==='KV cache'){
  const bytes=kvCount(k)*headWidth(k)*4,total=x*bytes;
  return result('Keep keys and values for reuse. This one-layer estimate uses 16 bits per value and ignores storage overhead.',transformPair([x],[total/1024],'Positions','KiB in this layer'),x+' × '+fmt(bytes)+' bytes = '+f(total/1024)+' KiB')
 }
 if(n==='RoPE'||n==='NoPE'){
  const angle=n==='RoPE'?x*.65:0;
  let art=arr(2,j=>{
   const xx=96+228*j,t=j?angle:0,u=xx+36*Math.cos(t),v=45-36*Math.sin(t);
   return '<circle cx="'+xx+'" cy="45" r="37" fill="#f2f7ff" stroke="#c1cee3"/>'+path('M'+(xx-42)+' 45h84M'+xx+' 4v82',faint,.75)+path('M'+xx+' 45L'+u+' '+v,blue,2.6)+dot(u,v,4)+worldLabel(xx,103,j?'Position '+x:'Position 0',ink,12)
  })+path('M177 46h66m-7 -7 7 7-7 7',blue,2);
  return result(globalKV(k)?'Only 128 of 512 coordinates rotate. This sample pair turns by 0.65 radians per step.':n==='RoPE'?'A pair rotates with position while its length stays fixed. This example uses 0.65 radians per step.':'No rotary step here. Moving the position leaves this example pair unchanged.',art,'[1, 0] → ['+f(Math.cos(angle))+', '+f(Math.sin(angle))+']')
 }
 if(['Causal attention','Sparse read','Sliding window','DSA indexer'].includes(n)){
  let sparse=n==='Sparse read'||n==='DSA indexer',windowed=n==='Sliding window';
  const scores=[1,3,2,4,0,2,1,3],v=[4,1,3,6,2,5,8,7];
  let visible=Array.from({length:x},(_,j)=>j);
  if(sparse)visible.sort((a,b)=>scores[b]-scores[a]).splice(2);
  if(windowed)visible=visible.slice(-3);
  let prob=softmax(visible.map(j=>scores[j])),out=visible.reduce((a,j,u)=>a+v[j]*prob[u],0);
  let art=arr(8,j=>{
   let on=visible.includes(j),xx=28+52*j;
   return worldLabel(xx,18,j+1,on?ink:faint,12)+tile(xx,52,21,13,on?j===x-1?lapis:teal:pal)+worldLabel(xx,89,on?(n==='DSA indexer'?scores[j]:f(100*prob[visible.indexOf(j)],0)+'%'):'–',on?ink:faint,12)
  });
  return result(sparse?'From visible positions, keep the two highest example scores. Later tokens stay masked.':windowed?'This miniature window allows the latest three positions. The real window is '+fmt(p.sliding_window)+'.':'Only current and earlier tokens participate. The percentages show how much each contributes.',art,n==='DSA indexer'?'Selected positions   '+visible.map(t=>t+1).join(', '):'Values '+visible.map(j=>v[j]).join(', ')+'   →   weighted mix '+f(out))
 }
 if(['Experts','Router','Shared branch'].includes(n)){
  const scores=[x,1,.5,-1],top=[0,1,2,3].sort((a,b)=>scores[b]-scores[a]).slice(0,2),weights=softmax(top.map(j=>scores[j]));
  const out=top.reduce((a,j,u)=>a+[3,1,5,2][j]*weights[u],0);
  let art=arr(4,j=>worldLabel(60+100*j,16,'ABCD'[j]+'   '+scores[j],ink,13)+tile(60+100*j,53,27,15,top.includes(j)?lapis:pal)+worldLabel(60+100*j,96,top.includes(j)?f(100*weights[top.indexOf(j)],0)+'%':'–',ink,13));
  return result(n==='Shared branch'?'A shared expert always adds 2 in this example, even when the router chooses different experts.':'Rank four experts and blend the top two by their scores. Their sample outputs are 3, 1, 5 and 2.',art,'Route '+top.map(j=>'ABCD'[j]).join(' + ')+' → '+f(out)+(n==='Shared branch'?' + 2 = '+f(out+2):''))
 }


 if(['Token ID','Lookup','Vector','Token IDs','Text'].includes(n)){
  const words=['The','sky','is','blue'],ids=[7,2,4,9],vec=[[1,0,2],[2,-1,3],[0,2,-1],[3,1,2]][x-1];
  let art=arr(4,j=>{
   let xx=60+j*100;
   return txt(xx,19,words[j],15,j===x-1?blue:ink)+tile(xx,57,32,13,j===x-1?lapis:pal)+worldLabel(xx,98,'ID '+ids[j],ink,13)
  });
  return result('Pick a word. This tiny vocabulary assigns it an ID, which selects one row from an embedding table.',art,words[x-1]+' → ID '+ids[x-1]+' → ['+vec.join(', ')+']')
 }
 if(['Softmax','Logits','Decode'].includes(n)){
  const scores=[x,1,-.5],probs=softmax(scores),names=['blue','clear','green'];
  return result('Change one vocabulary score. Softmax updates all three probabilities and greedy decoding picks the highest.',transformPair(scores,probs,'Raw scores','Probabilities'),names.map((word,j)=>word+' '+f(probs[j]*100,1)+'%').join(' · '))
 }
 if(['Branch update','Residual add','Updated stream'].includes(n)){
  return result('The skip path keeps the input [2, 1, −1]. Add an update [x, 1, 2] to it one coordinate at a time.',transformPair([2,1,-1],[2+x,2,1],'Skip path','After addition'),'First value   2 + ('+x+') = '+f(2+x))
 }
 if(n==='Pack QKV')return result('One input feeds three sample projections with weights 2, 1 and −1. The real projection packs '+fmt(p.linear_num_key_heads*p.linear_key_head_dim)+' values for each branch.',transformPair([x],[2*x,x,-x],'Input','Q, K, V'),'Q = '+2*x+'   ·   K = '+x+'   ·   V = '+(-x));
 if(n==='Unit QK'){
  const len=Math.sqrt(x*x+4+1e-6);
  return result('Scale a sample key by its length. Queries also get a factor of 1/√128 before reading the state.',transformPair([x,2],[x/len,2/len],'Key','Normalized key'),'Length ≈ '+f(len,3)+'   ·   First value ≈ '+f(x/len,3))
 }
 if(n==='Decay'){
  const keep=Math.exp(-Math.log1p(Math.exp(x)));
  return result('With sample A_log and bias both zero, retention is exp(−softplus(input)). Watch one old state entry decay.',transformPair([4],[4*keep],'Prior state','Retained state'),'4 × '+f(keep,3)+' ≈ '+f(4*keep,3))
 }
 if(n==='Delta rule'&&k===QD){
  label='Write rate β';
  const after=2+x*(5-2);
  return result('With key 1, the decayed state predicts 2. The target is 5. Choose how much of the error to write back.',transformPair([2,5],[after,5],'Old, target','Updated, target'),'2 + '+x+' × (5 − 2) = '+f(after))
 }
 if(n==='State read'){
  const angle=x*Math.PI/180,a=Math.cos(angle),b=Math.sin(angle),y=(2*a+4*b)/Math.sqrt(128);
  return result('A unit query reads a sample column [2, 4] of the updated state. Other coordinates are zero. Keep the real head scale.',transformPair([a,b],[y],'Unit query','Readout'),'(2 × '+f(a)+' + 4 × '+f(b)+') / √128 ≈ '+f(y,3))
 }
 if(n==='SiLU gate'){
  const gate=x*sigmoid(x);
  return result('Multiply one normalized read by SiLU of its gate input. A negative gate can reverse the sign.',transformPair([1.5],[1.5*gate],'After RMSNorm','Gated read'),'1.5 × SiLU('+x+') ≈ '+f(1.5*gate,3))
 }
 if(['Depth mix','Selective state','Delta rule','Read state'].includes(n)){
  if(n==='Delta rule')return result('A scalar memory predicts 2. The target is 5. Change how much of the error is written back.',transformPair([2],[2+3*x],'Memory','Corrected memory'),'2 + '+x+' × (5 − 2) = '+f(2+3*x));
  if(n==='Read state')return result('A readout projects the current state onto an output direction. Change its first coordinate.',transformPair([x,2],[2*x-2],'State','Readout'),'2 × '+x+' − 2 = '+f(2*x-2));
  return result(n==='Depth mix'?'Vary the weight given to an earlier summary versus the current vector.':'A simple state update blends stored information with a new input. Raise retention to preserve more of the old state.',transformPair([2,6],[2*x+6*(1-x)],'Earlier / new','Mix'),x+' × 2 + '+f(1-x)+' × 6 = '+f(2*x+6*(1-x)))
 }
 if(['SiLU','GELU','gelu_new','gelu_pytorch_tanh','SiTU-GLU','relu2','Activation'].includes(n)){
  const fn=t=>n==='SiLU'?t*sigmoid(t):n.toLowerCase().startsWith('gelu')?.5*t*(1+Math.tanh(Math.sqrt(2/Math.PI)*(t+.044715*t*t*t))):n==='SiTU-GLU'?Math.tanh(t)*sigmoid(t)*2:n==='relu2'?Math.max(0,t)**2:Math.max(0,t);
  let sy=t=>83-t*(n==='relu2'?4.5:16);
  let art=path('M40 83h340M210 4v95',faint)+path(Array.from({length:81},(_,j)=>(j?'L':'M')+(50+4*j)+' '+sy(fn(j/10-4))).join(''),blue,2.5)+dot(210+x*40,sy(fn(x)),6,blue)+worldLabel(28,87,'−4')+worldLabel(392,87,'4');
  let desc=n==='GELU'?'Move the gate input. GELU keeps most large positive values and softens negative ones. The model uses the tanh approximation.':n==='SiLU'?'SiLU multiplies a value by its sigmoid. Negative inputs can still pass through in small amounts.':n==='SiTU-GLU'?'With β = 1 and feature 2, the gate uses tanh(x) × sigmoid(x) to scale the feature.':n==='Activation'?'Illustrative ReLU. The activation name is unavailable for this model.':n==='relu2'?'Squared ReLU clips negative inputs to zero, then squares the result.':'GELU smoothly scales the input. This example uses the tanh approximation.';
  return result(desc,art,(n==='SiLU'?x+' × '+f(sigmoid(x),3):'Input '+x)+' → '+f(fn(x),3))
 }
 if(['Input gate','Output gate','Gated read','Multiply'].includes(n)){
  let gate=k===C||n==='Multiply'?x:sigmoid(x),feature=n==='Output gate'?4:3;
  return result(n==='Multiply'?'Each feature is multiplied by its matching activated gate. Here the feature stays at 3.':k===C?'Change the gate to scale one channel. Zero blocks the signal and a negative gate flips its sign.':'A sigmoid maps the control signal to a multiplier between zero and one.',transformPair([feature],[feature*gate],'Before gate','After gate'),feature+' × '+f(gate,3)+' = '+f(feature*gate,3))
 }
 if(n==='Split B, C, X')return result('Three projections of one input produce two gates and a candidate. Try weights 2, −1 and 0.5.',transformPair([x],[2*x,-x,x*.5],'Input','B, C, X'),'B = '+f(2*x)+' · C = '+f(-x)+' · X = '+f(x*.5));
 if(['Compress','Latent KV'].includes(n))return result('A smaller vector stores combinations of the input. Here we keep a sum and a difference.',transformPair([x,1,3],[x+1,x-3],'3 coordinates','2 coordinates'),'['+x+' + 1, '+x+' − 3] = ['+f(x+1)+', '+f(x-3)+']');
 if(['Projection','Project back','Feature branch'].includes(n))return result('Each output is a weighted sum of the inputs. One uses weights [2, 1], the other [1, −1].',transformPair([x,2],[2*x+2,x-2],'Input','Projection'),'[2x + 2, x − 2] → ['+f(2*x+2)+', '+f(x-2)+']');
 throw Error('Missing example for '+n)
}
function exampleMarkup(d){
 const {item,parent,w,h,index,siblings}=d;
 const c=calculation(d,values.get(item.id));
 const name=({gelu_new:'GELU',gelu_pytorch_tanh:'GELU',relu2:'Squared ReLU'})[item.label]||item.label;
 const button=(delta,title)=>'<button aria-label="'+title+'" onclick="this.getRootNode().host.api.moveExample(\''+parent+'\','+delta+')">'+(delta<0?'‹':'›')+'</button>';
 const nav=siblings.length>1?'<div class="pager">'+button(-1,'Previous operation')+'<span>'+(index+1)+' / '+siblings.length+'</span>'+button(1,'Next operation')+'</div>':'';
 return '<section class="demo" data-gemma-part="'+(unified()?esc(item.label):'')+'" id="demo-'+parent+'" aria-label="'+esc(item.label)+' interactive example" style="width:'+w+'px;height:'+h+'px">'+
  '<div class="demoTitle"><div><small>WORKED EXAMPLE</small><strong>'+esc(name)+'</strong></div><div class="nav"><button class="facts" aria-expanded="false" onclick="this.getRootNode().host.api.detailsFor(this)">Details</button>'+nav+'</div></div><p>'+esc(c.desc)+'</p>'+
  '<div class="graphic">'+c.svg+'</div><output aria-live="polite">'+esc(c.answer)+'</output>'+
  '<label>'+esc(c.label)+'<input type="range" aria-label="'+esc(c.label)+'" min="'+c.min+'" max="'+c.max+'" step="'+c.step+'" value="'+c.x+'" oninput="this.getRootNode().host.api.updateExample(\''+parent+'\',this)"><b>'+c.x+'</b></label>'+evidence(d)+'</section>'
}
function updateExample(key,slider){
 const d=scene.examples.get(key),box=slider.closest('.demo'),c=calculation(d,slider.valueAsNumber);
 values.set(d.item.id,c.x);
 box.querySelector('.graphic').innerHTML=c.svg;
 box.querySelector('output').textContent=c.answer;
 box.querySelector('b').textContent=c.x
}
function moveExample(key,step){
 const {siblings,index}=scene.examples.get(key);
 activate(siblings[(index+step+siblings.length)%siblings.length].id)
}


function evidence({item}){
 const i=item.i,shapes=p.block_shapes;
 const w=i==null?{}:{...shapes?.mixers?.[p.layer_types[i]]?.tensors,...shapes?.ffns?.find(v=>v.layer_ranges.some(([a,b])=>i>=a&&i<=b))?.tensors};
 return '<div class="record"><p>'+esc(item.entry.d)+'</p>'+
 (item.sub?'<strong>'+esc(item.sub)+'</strong>':'')+
 '<small>Sample inputs and weights illustrate the math. Actual dimensions come from the model record.</small>'+
 (Object.keys(w).length?'<h3>Layer '+(i+1)+' tensor shapes</h3>'+Object.entries(w).map(([k,v])=>'<code>'+esc(k)+'　'+v.join(' × ')+'</code>').join(''):'')+'</div>'
}
function detailsFor(el){
 const on=el.closest('.demo').classList.toggle('reading');
 el.textContent=on?'Try it':'Details';el.setAttribute('aria-expanded',String(on))
}
