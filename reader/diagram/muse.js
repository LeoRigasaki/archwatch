// The two Muse stacks share the native V10 scene, camera and example store.
const mgText=()=>p?.model_type==='muse_glimmer',mgVision=()=>p?.model_type==='muse_glimmer_vision',mg=()=>mgText()||mgVision();
const defaultIO=structuredClone(endpoints),defaultTitles={...endpointNames};
const mgNames=k=>mgVision()?(k===A?'Full MHA':'Window MHA'):(k===S?'Local GQA':'Global GQA');
function mgSetup(i,vision){
 const model=D.models[i];
 rec=vision?{...model,...model.vision}:model;
 p=rec.p;
 Object.assign(endpoints,structuredClone(defaultIO));Object.assign(endpointNames,defaultTitles);
 $('mgSwitch')?.remove();
 if(!mg())return;
 const control=host.ownerDocument.createElement('div');
 control.id='mgSwitch';control.setAttribute('role','group');control.setAttribute('aria-label','Muse architecture');
 const button=(title,target)=>btn(title,'museStack('+target+')','','aria-pressed="'+(vision===target)+'"');
 control.innerHTML=button('Decoder · 52',false)+button('Vision · 50',true);
 document.querySelector('.modelBar').before(control);
}
function museStack(vision){
 if(!mg()||vision===mgVision())return;
 init(D.models.findIndex(d=>d.id===rec.id),vision);
}
function mgIO(){
 if(mgText()){
  endpointNames.out='Scores';
  endpoints.embed=[['Lookup','Read one of 202,048 rows from the input embedding table.','embed'],['Input RMS','Normalize the 6,656 values of each text embedding without a learned gain.','norm'],['Token slots','Replace image or video placeholder slots with normalized visual vectors when media is supplied.','embed']];
  endpoints.head=[['Final norm','After layer 52 apply RMS normalization with a learned gain, ε = 10⁻⁵. This final gain is used directly.','norm'],['Projection','A separate 202,048 × 6,656 vocabulary matrix scores the final token vector. Input and output weights are untied.','embed'],['Raw logit','A row of the output matrix produces one score before scaling and capping.','out']];
  endpoints.out=[['Scale','Multiply the vocabulary scores by 0.19611613513818404.','out'],['Soft cap','Apply 20 × tanh(scaled score / 20) to each score.','ff'],['Scores','The capped logits are the input to a decoding policy. No tokens are sampled here.','out']];
 }else{
  Object.assign(endpointNames,{input:'Pixels',embed:'Patches',head:'Merge',out:'To decoder'});
  endpoints.input=[['RGB patch','Each temporal patch packs two RGB slices of 14 × 14 pixels.','embed'],['Flatten','2 × 3 × 14 × 14 = 1,176 values per patch.','out'],['Projection','A bias-free projection transforms 1,176 input values into 1,536 features.','embed']];
  endpoints.embed=[['Position grid','Bilinearly resample a learned 32 × 32 table to the patch grid.','embed'],['Add position','Combine patch and position vectors at the same spatial location.','add'],['LayerNorm','Normalize each patch before entering the 50 encoder layers.','norm']];
  endpoints.head=[['Restore order','Undo the spatial window permutation to restore patch order.','embed'],['LayerNorm','Normalize the final patch vectors across 1,536 coordinates.','norm'],['Pack 2 × 2','Concatenate four neighboring 1,536-wide patches. One spatial group becomes a 6,144-wide vector.','embed']];
  endpoints.out=[['Adapter','Apply two linear maps, each followed by GELU. Widths go from 6,144 to 4,096 to 4,096.','ff'],['Projection','A bias-free matrix maps 4,096 channels to the decoder width of 6,656.','embed'],['Insert slots','Use gain-free RMS normalization and insert the results at image or video placeholders before decoder layer 1.','norm']];
 }
}
function mgOps(i){
 const k=p.layer_types[i];
 return mgVision()?[['mg-ln'],['mg-mha','mg-grid',k===A?'mg-full':'mg-window'],['mg-gelu']]:
 [['mg-norm','mg-skip'],['mg-gqa','mg-qk','mg-kv','mg-gate',...(k===S?['mg-rope','mg-local']:['mg-nope','mg-global'])],['mg-ff']];
}
function mgParts(i,j){
 const vision=mgVision(),local=p.layer_types[i]===S,wide=fmt(p.hidden_size),which=sectionType();
 const details=[];
 const add=(n,s,d,tag='',ic='out')=>details.push({n,s,d,tags:tag?[tag]:[],ic});
 if(which===0){
  if(j%(vision?3:4)===(vision?2:3)){
   add('Branch update',wide+' values',vision?'Use the projected branch result.':'Use the branch after its post-normalization.','','embed');
   add('Residual add',wide+' values','Add the update to the input that bypassed the entire branch.',vision?'':'mg-skip','add');
   add('Updated stream',wide+' values','The resulting vector is the input to the next branch.');
  }else if(vision){
   add('Center','1,536 values','Subtract the mean of the patch channels.','','norm');
   add('Variance','ε = 10⁻⁵','Average the squared deviations from that mean.');
   add('LayerNorm','Scale and shift','Divide by the stabilized standard deviation and apply a learned gain and bias.','mg-ln','norm');
  }else{
   const post=j%4===2;
   add('Mean square','6,656 values','Compute the mean of the squared coordinates without subtracting their mean.','','embed');
   add('Root',post?'ε = 10⁻⁸':'ε = 10⁻⁵','Use the '+(post?'post-branch':'pre-branch')+' epsilon inside the square root.');
   add('RMSNorm','Gain = 1 + w','Divide by the stabilized root mean square and multiply by one plus the learned offset. Centering refers to the gain.','mg-norm','norm');
  }
 }else if(which===2){
  if(vision){
   add('Expand','1,536 → 8,960','Project a patch into a wider feature space with a learned bias.','','ff');
   add('GELU','8,960 values','GELU multiplies each value x by the standard normal cumulative probability at x.','mg-gelu','ff');
   add('Project back','8,960 → 1,536','Reduce the width with a second biased linear map.');
  }else{
   add('Feature branch','6,656 → 19,968','The up projection produces features alongside a separate gate projection. Both use the same normalized input.','','ff');
   add('SiLU','6,656 → 19,968','Apply SiLU to the separate gate projection. Each gate becomes x × sigmoid(x).','mg-ff','ff');
   add('Multiply','19,968 products','Multiply each feature by its corresponding activated gate.','','gate');
   add('Project back','19,968 → 6,656','The down projection returns to the residual width.');
  }
 }else if(vision){
  const full=p.layer_types[i]===A;
  add('MHA','16 heads × 96','Separate biased projections produce queries, keys and values. Each query head uses a distinct key and value head.','mg-mha',A);
  add('Grid RoPE','Two spatial axes','Rotate queries and keys using the spatial grid coordinates. Values stay unrotated.','mg-grid',A);
  add(full?'Full grid':'Window',full?'Whole grid':'32 × 32 patches','Scale scores by 1/√96. A patch can read both directions '+(full?'in its spatial grid.':'inside its window.'),full?'mg-full':'mg-window',full?A:S);
  add('Project back','1,536 → 1,536','Join all heads, then apply a learned projection and bias.');
 }else{
  add('GQA','32 Q / 2 KV × 128','Project to 32 query heads and two key/value heads, all 128 wide. A separate 4,096-wide gate projection uses the same branch input.','mg-gqa',p.layer_types[i]);
  add('QK-Norm','128 per head','Normalize Q and K per head with no learned scale. Multiply Q alone by 3.87. Values bypass this step.','mg-qk','norm');
  add(local?'RoPE':'NoPE',local?'128 · θ 500,000':'θ entry = 0',local?'Rotate all query and key pairs according to position. Values do not rotate.':'Omit rotary encoding. The mask still blocks future tokens.',local?'mg-rope':'mg-nope',A);
  add('KV cache','2 × 128 per K or V','Count two heads each for K and V at two bytes per coordinate. '+(local?'Bound the logical window at 2,048 positions.':'Keep the entire visible prefix.'),'mg-kv','embed');
  add(local?'Sliding window':'Causal attention',local?'2,048 positions':'Full prefix','Scale dot products by 1/√128, mask '+(local?'future and out-of-window':'future')+' positions and use softmax to blend visible values.',local?'mg-local':'mg-global',p.layer_types[i]);
  add('Output gate','4,096 coordinates','From the normalized branch input, project a separate logit per attention output coordinate. Multiply the mixed values by the sigmoid of those logits.','mg-gate','gate');
  add('Project back','4,096 → 6,656','Project the joined, gated heads to residual width before post-normalization.');
 }
 return details
}
function mgReadout(){
 const v=mgVision(),n=p.num_layers;
 $('position').textContent=t===0?(v?'Patch vectors':'Token embeddings'):t===n+1?(v?'Spatial merge':'Final norm and head'):t===n+2?endpointNames.out:'Layer '+t+' · '+mgNames(p.layer_types[t-1]);
 $('progress').value=t;
 const desc=t===0?(v?'Project 1,176 inputs, add positions and normalize.':'Normalize each lookup. Insert projected visual features at media slots.'):
 t===n+1?(v?'Restore order, normalize and pack 2 × 2 patches.':'Normalize 6,656 channels and project to 202,048 raw scores.'):
 t===n+2?(v?'Apply the adapter, project and normalize for the text decoder.':'Scale scores and apply the tanh cap. No output was computed.'):
 v?'1,536 wide · spatial RoPE · MHA and GELU · two residual adds':
 '6,656 wide · '+(t%4?'2,048 window · RoPE':'full prefix · NoPE')+' · sigmoid gate · SwiGLU';
 $('values').innerHTML='<small>'+desc+'</small>';
}

// Numbers here are teaching inputs. The real widths, gains and limits come from the record.
function mgExample(d,raw,result){
 const n=d.item.label,i=d.item.i,k=p.layer_types[i],f=roundTo;
 const sample=(desc,art,answer,label='Input',min=-4,max=4,step=.25,start=2)=>({...result(desc,art,answer),label,min,max,step,x:raw??start});
 const pair=transformPair;
 if(['Scale','Soft cap','Scores','Raw logit'].includes(n)){
  const x=raw??100,g=p.output_multiplier,c=p.softcap,cap=z=>c*Math.tanh(z*g/c);
  const curve=path('M38 53h344M210 3v100',faint)+path(arr(161,j=>(j?'L':'M')+(50+2*j)+' '+(53-2.1*cap(5*j-400))+' '),blue,2.4)+dot(210+.4*x,53-2.1*cap(x),5,blue)+worldLabel(65,14,'+20',faint,11)+worldLabel(355,99,'−20',faint,11);
  return sample('Scale one sample logit by 0.196116, then apply 20 × tanh(scaled / 20). The curve approaches ±20.',curve,x+' → '+f(g*x,3)+' → '+f(cap(x),3),'Raw logit',-400,400,5,100)
 }
 if(n==='KV cache'){
  const x=raw??3072,used=k===S?Math.min(x,2048):x;
  const art=[x,used].map((z,j)=>worldLabel(78,29+j*48,j?'In scope':'Prefix',ink,14)+path('M149 '+(24+48*j)+'h'+(248*z/8192),j?mint:blue,16)).join('');
  return sample('Each position uses 1 KiB of BF16 keys and values in this layer. '+(k===S?'Only the last 2,048 positions are in scope.':'All positions stay in scope.'),art,fmt(used)+' positions · '+fmt(used)+' KiB','Prefix length',1,8192,1,3072)
 }
 if(['RMSNorm','Root','Input RMS','QK-Norm','Final norm','Insert slots'].includes(n)){
  const x=raw??3,a=[x,1,-2,2],m=(x*x+9)/4,post=n==='RMSNorm'||n==='Root'?d.parent.endsWith('-2')||d.parent.endsWith('-6'):false;
  const eps=post?1e-8:1e-5,r=Math.sqrt(m+eps);
  if(n==='Root')return sample('Use ε = '+(post?'10⁻⁸ after':'10⁻⁵ before')+' the branch. Add ε to the mean square before taking its square root.',pair([m],[r],'Mean square','Divisor'),'√('+f(m)+' + ε) ≈ '+f(r,4),'First value',-6,6,.5,3);
  const q=n==='QK-Norm',b=n==='RMSNorm',gain=q?3.87:b?1.25:1;
  const desc=q?'Both heads divide by RMS. Only the query gets a 3.87 multiplier. Use the same sample for Q and K.':b?'A sample offset of 0.25 gives a gain of 1.25. Divide by RMS, then apply the centered gain.':n==='Final norm'?'Divide by the stabilized RMS. Here the learned final gain is 1.':'Divide by RMS without a learned scale. These four sample values stand in for 6,656.';
  return sample(desc,pair(a,a.map(t=>gain*t/r),'Input',q?'Scaled query':'Normalized'),q?'First Q ≈ '+f(gain*x/r,3)+' · K ≈ '+f(x/r,3):'First value ≈ '+f(gain*x/r,3),'First value',-6,6,.5,3)
 }
 if(n==='RoPE'||n==='Grid RoPE'){
  const x=raw??2;
  const art=arr(2,j=>{let u=95+j*230,a=j?x:0;return '<circle cx="'+u+'" cy="52" r="42" fill="#f2f7ff" stroke="#c1cee3"/>'+path('M'+(u-43)+' 52h86M'+u+' 9v86',faint)+path('M'+u+' 52L'+(u+39*Math.cos(a))+' '+(52-39*Math.sin(a)),blue,2.5)})+path('M180 52h60m-8 -8 8 8-8 8',ink,2);
  return sample(n==='RoPE'?'Follow the first rotary pair. It turns by one radian per position. Higher frequency indices turn more slowly.':'Track one rotary pair along a single grid axis. Move by one radian per step in this example.',art,'[1, 0] → ['+f(Math.cos(x),3)+', '+f(Math.sin(x),3)+']','Offset',0,12,1,2)
 }
 if(['Center','Variance','LayerNorm'].includes(n)){
  const x=raw??3,a=[x,1,-2,2],m=(x+1)/4,b=a.map(y=>y-m),v=b.reduce((z,y)=>z+y*y,0)/4,c=b.map(y=>y/Math.sqrt(v+1e-5));
  return sample('Subtract the channel mean, then divide by √(variance + ε). Try unit gain and zero bias.',pair(a,n==='Center'?b:c,'Patch',n==='Center'?'Centered':'Normalized'),'Mean '+f(m)+' · Variance '+f(v,3),'First value',-6,6,.5,3)
 }
 if(n==='Window'||n==='Full grid'){
  const x=raw??2,w=n==='Window';
  const art=arr(16,j=>{const a=j%4,b=j>>2,ok=!w||((a>>1)===((x-1)%4>>1)&&(b>>1)===((x-1)>>3));return tile(153+a*38,17+b*24,15,10,j===x-1?lapis:ok?teal:pal)});
  return sample(w?'Choose a blue patch. A toy 2 × 2 window permits all four patches to interact. Real windows span up to 32 × 32.':'All 16 patches in this miniature grid can contribute to the blue one, regardless of their order.',art,'Patch '+x+' · '+(w?'4 of 16':'16 of 16')+' visible','Patch',1,16,1,2)
 }
 if(n==='GELU'||n==='Adapter'){
  const x=raw??2;
  // Numerical integral of the Gaussian density for the illustrative GELU curve.
  function gelu(z){let c=0;for(let j=0;j<100;j++)c+=Math.exp(-.5*((j+.5)*z/100)**2);return z*(.5+z*c/(100*Math.sqrt(2*Math.PI)))}
  const curve=path('M40 80h340M210 5v92',faint)+path(arr(81,j=>(j?'L':'M')+(50+4*j)+' '+(80-17*gelu(j/10-4))+' '),blue,2.2)+dot(210+40*x,80-17*gelu(x),5,blue);
  return sample(n==='Adapter'?'Two linear maps each feed a GELU. Use unit scalar weights here to isolate the two activations.':'Multiply the input by the standard normal probability below it. The plot uses numerical integration.',curve,x+' → '+f(gelu(x),3)+(n==='Adapter'?' → '+f(gelu(gelu(x)),3):''))
 }
 if(n==='Pack 2 × 2'||n==='Restore order'){
  const x=raw??1;
  const art=arr(4,j=>tile(83+j%2*46,35+40*(j>>1),19,16,j===x-1?lapis:pal)+tile(250+36*j,54,16,13,j===x-1?lapis:pal))+path('M161 49h49m-8 -8 8 8-8 8',blue,2);
  return sample('Follow a patch within a 2 × 2 neighborhood. Four vectors are concatenated, preserving their channels.',art,'4 × 1,536 = 6,144 channels','Patch',1,4,1,1)
 }
 if(n==='Flatten'||n==='RGB patch'){
  const x=raw??2;
  return sample('A 14 × 14 RGB slice contributes 588 values. Each patch packs two slices. Vary the number of patches.',pair([x],[2*x],'Patches','RGB slices'),x+' × 1,176 = '+fmt(1176*x)+' values','Patches',1,8,1,2)
 }
 if(n==='Position grid'||n==='Add position'){
  const x=raw??.5,z=1+2*x;
  return sample('Interpolate between adjacent sample positions 1 and 3 along one axis. Add the result to a patch feature of 2.',pair([1,3],[z,2+z],'Neighbors','Position, sum'),'2 + '+f(z)+' = '+f(2+z),'Fraction',0,1,.05,.5)
 }
 if(n==='Token slots'){
  const x=raw??2;
  return sample('Choose a placeholder. A projected image or video vector replaces that slot while text slots keep their embeddings.',arr(4,j=>tile(78+j*88,45,33,23,x===j+1?teal:ice)+worldLabel(78+j*88,94,x===j+1?'Visual':'Text')), 'Slot '+x+' · 6,656 values','Slot',1,4,1,2)
 }
 if(n==='Expand'){
  const x=raw??2;
  return sample('Two sample units use different weights and biases. The actual expansion has 8,960 outputs.',pair([x],[2*x+1,x-1],'Patch feature','Two units'),'[2x + 1, x − 1] → ['+f(2*x+1)+', '+f(x-1)+']')
 }
}
