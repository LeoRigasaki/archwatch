const $=id=>document.getElementById(id),arr=(n,f)=>Array.from({length:n},(_,i)=>f(i)).join(''),fmt=n=>n==null?'—':n.toLocaleString('en-US'),esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('"','&quot;'),btn=(t,action,c='',at='')=>'<button class="'+c+'" onclick="this.getRootNode().host.api.'+action+'" '+at+'>'+t+'</button>',arrow='<div class="arrow"></div>',num=n=>n>=1e12?+(n/1e12).toFixed(2)+'T':n>=1e9?+(n/1e9).toFixed(2)+'B':Math.round(n/1e6)+'M';
const QD='linear_attention',qwen35=()=>p.model_type==='qwen3_5';
// [[count, period], ...]: leading single layers, then the repeating period re-phased to start at `anchor`,
// then any remainder. LFM3 draws each repeat from its full-attention layer.
function alignedGroups(L,anchor){
 const start=L.indexOf(anchor),rest=L.length-start;
 if(start<0)throw Error('No '+anchor+' layer to align groups');
 const period=[...Array(rest).keys()].map(q=>q+1).find(q=>L.slice(start).every((k,i)=>k===L[start+i%q]));
 return [...(start?[[start,1]]:[]),[Math.floor(rest/period),period],...(rest%period?[[1,rest%period]]:[])];
}
const numWord=n=>['zero','one','two','three','four','five','six','seven','eight','nine','ten'][n]??String(n);
const capWord=n=>{const w=numWord(n);return w[0].toUpperCase()+w.slice(1)};
const fraction=f=>({0.25:'quarter',0.5:'half'})[f]??fmt(f*100)+'%';
const C='short_conv',A='full_attention',S='sliding_attention',M='full_attention_mla',K='kda_linear',B='mamba2',F='mlp',G='gated_dsa_mla';
const shade={green:['#e0f4eb','#a0d9c4','#105851',teal],blue:['#e6eeff','#adc3f6','#2148a3',ice],gold:['#fff0d9','#eec88d','#884313',ochre],rose:['#fce6ed','#edbbce','#8a3054',['#fff1f7','#f6b4d2','#d36296','#93245b']]};
const color=k=>shade[k===QD||k===C||k===K||k===B?'green':k===S||k==='window_attention'||k===F?'gold':k===G||k===M?'rose':'blue'];
const tagName=k=>({'short-convolution':'ShortConv','sliding-window':'SWA'}[k]||D.tags[k].short);
let rec,p,groups,focusTag='',trace=false,t=0,token=0,preset=0,timer,custom,task=0;
function chunking(){
 const seq=p.layer_types.map((k,i)=>k+isMoE(i));
 let plans=Array(seq.length+1);plans[seq.length]={cost:0,list:[]};
 for(let i=seq.length-1;i>=0;i--){
  let best={cost:Infinity};
  for(let period=1;period<=Math.min(8,seq.length-i);period++){
   for(let n=1;i+n*period<=seq.length;n++){
    if(n>1&&seq.slice(i,i+period).some((k,j)=>seq[i+(n-1)*period+j]!==k))break;
    let end=i+n*period,rest=plans[end],cost=rest.cost+2+period+(n===1&&period>4?3:0);
    if(cost<best.cost)best={cost,list:[{start:i,end,n,period},...rest.list]};
   }
  }
  plans[i]=best
 }
 const raw=p.model_type==='lfm3'?alignedGroups(p.layer_types,'full_attention'):plans[0].list.map(g=>[g.n,g.period]);
 let i=0;return raw.map(([n,period])=>{let start=i;i+=n*period;return {start,end:i,n,period}})
}
const isMoE=i=>!!p.moe_num_experts&&i>=rec.dense;
const hasFF=i=>!p.mamba_num_heads||p.layer_types[i]===F;
const mix=i=>p.layer_types[i]!==F;
// Gemma Unified uses separate head configurations for local and global layers.
const unified=()=>p.model_type==='gemma4_unified'&&p.shared_kv_projection;
const globalKV=k=>unified()&&k===A;
const kvCount=k=>globalKV(k)?p.num_global_kv_heads:p.num_kv_heads;
const headWidth=k=>globalKV(k)?p.global_head_dim:p.head_dim;
const attName=k=>globalKV(k)?'MQA':p.attention_type;
const name=k=>mg()?mgNames(k):({[QD]:'Gated DeltaNet',[C]:'ShortConv',[S]:'Sliding '+p.attention_type,[A]:qwen35()?'Gated GQA':(p.layer_types.includes(S)?'Global ':'')+attName(k),[K]:'Kimi Delta Attention',[B]:'Mamba-2',[F]:'MLP',[G]:'Gated DSA',[M]:p.attention_output_gate?'Gated MLA':'MLA'})[k];
function feed(i){if(mgVision())return 'GELU MLP';if(unified())return 'Gated FFN';return isMoE(i)?p.moe_latent_dim?'LatentMoE':'MoE':p.ffn_gated&&p.activation==='silu'?'SwiGLU FFN':p.activation_card_name||'FFN'}
const url=file=>'https://huggingface.co/'+rec.id+'/blob/'+rec.sha+'/'+file;
function ops(i){
 if(mg())return mgOps(i);
 let k=p.layer_types[i],a=[[],[],[]],moe=isMoE(i);
 for(let key of Object.keys(rec.tags)){
  if(['rmsnorm','attention-residuals'].includes(key))a[0].push(key);
  if(key==='gelu'&&unified()||key==='silu'&&hasFF(i)||['moe','latent-moe'].includes(key)&&moe)a[2].push(key);
  let att=[S,A,G,M].includes(k);
  if(({mqa:globalKV(k),gqa:[A,S].includes(k)&&!globalKV(k),mha:k===A,'kv-cache':att,'short-convolution':k===C||k===K||k===QD,'gated-attention':att||k===K||k===QD,'hybrid-attention':mix(i),'linear-attention':k===K||k===QD,'delta-rule':k===QD,'sliding-window':k===S,'qk-norm':att,rope:att&&!p.mla_use_nope,nope:[G,M].includes(k),mla:[M,G].includes(k),dsa:k===G,'sparse-attention':k===G,mamba2:k===B})[key])a[1].push(key)
 }
 return a
}
const locations=k=>p.layer_types.map((_,i)=>i).filter(i=>ops(i).flat().includes(k));
function parts(i,a){
 let k=p.layer_types[i],w=fmt(p.hidden_size),kv=kvCount(k),heads=p.num_attention_heads,dim=headWidth(k),moe=isMoE(i),title=[],keys=ops(i)[a],has=x=>keys.includes(x);
 function node(n,s,d,tags='',ic='out'){title.push({n,s,d,tags:tags.split(' '),ic})}
 if(a===0){
  if(has('attention-residuals'))node('Depth mix',p.attn_res_block_size+' per group','Earlier layer summaries and the current representation are combined across depth.','attention-residuals');
  node(has('rmsnorm')?'RMSNorm':'Normalization',w+' wide','The branch receives a rescaled representation. '+(p.sandwich_norm?'Normalization also follows each branch before addition.':''),'rmsnorm','norm');
  node('Residual add',w+' values','The model adds a branch update to the running representation. The two vectors have matching widths.');
 }else if(a===2){
  let width=fmt(moe?p.moe_expert_intermediate:p.ffn_intermediate||p.dense_ffn_intermediate);
  if(moe){
   node('Router',p.moe_num_experts+' scores','A router chooses which experts process this token.','moe','moe');
   if(has('latent-moe'))node('Compress',w+' → '+fmt(p.moe_latent_dim),'The routed path uses a smaller representation than the main decoder.','latent-moe');
   node('Experts',p.moe_active_experts+' selected','Selected outputs are combined using routing weights. The selection can differ by token.','moe','moe')
  }
  if(p.ffn_gated===true)node('Feature branch',width+' wide','The feature and gate projections act on the same input. Their outputs meet in an elementwise product.','','ff');
  let act=unified()?'GELU':has('silu')?'SiLU':p.activation_card_name||p.activation||'Activation';
  node(act,width+' wide',unified()?'The gate projection passes through GELU with the tanh approximation. Its result scales the feature branch coordinate by coordinate.':has('silu')?'SiLU(x) = x × sigmoid(x). The activated values modulate which features pass through.':'A nonlinear transformation lets the layer form new features.',unified()?'gelu':'silu','ff');
  if(p.ffn_gated)node('Multiply','gate × features','Multiply the two branches one coordinate at a time.');
  if(moe&&p.moe_shared_experts)node('Shared branch',p.moe_shared_experts+' shared','These experts contribute independently of the routed shortlist.','moe','moe');
  node('Project back',w+' values','Return to the residual width.'+(moe?' Combine contributions from the expert branches.':''),has('latent-moe')?'latent-moe':'');
 }else if(k===C){
  node('Split B, C, X',w+' → '+fmt(3*p.hidden_size),'Three projections form an input gate, an output gate and candidate features.','','embed');
  node('Input gate','B × X','Scale each channel before it enters the filter.');
  node('ShortConv',p.short_conv_kernel+' positions','Each channel combines the current value and up to '+(p.short_conv_kernel-1)+' earlier values. Later positions cannot influence this output.','short-convolution',C);
  node('Output gate','C × filtered','Apply the other gate to the result and project back to the decoder width.','','out')
 }else if(k===QD){
  const kh=p.linear_num_key_heads,vh=p.linear_num_value_heads,kd=p.linear_key_head_dim,vd=p.linear_value_head_dim,ck=p.linear_attn_conv_kernel,conv=2*kh*kd+vh*vd;
  node('Pack QKV',fmt(p.hidden_size)+' → '+fmt(conv),'Project the normalized input to Q, K and V together. Separate projections supply decay, write and output gates from that same input.','hybrid-attention','embed');
  node('ShortConv',ck+' taps · '+fmt(conv)+' channels','Each channel uses its own '+numWord(ck)+' weights over this token and up to '+numWord(ck-1)+' earlier tokens. Apply SiLU, then split Q, K and V into '+vh+' heads of width '+vd+'.','short-convolution',C);
  node('Unit QK',kh+' heads × '+kd,'Scale queries and keys to unit length with a small stability term. Scale the query again by 1/√'+kd+' for the read.','','norm');
  node('Decay',vh+' retention factors','Each head keeps exp(g) of its previous matrix. Here g = −exp(A_log) × softplus(a + dt_bias), with a projected from this token.','',QD);
  node('Delta rule',vh+' × '+kd+' × '+vd,'For each head, read the decayed matrix with the key. Subtract that prediction from the value. Add the outer product of the key and this error scaled by β = sigmoid(b).','delta-rule',QD);
  node('State read',vh+' heads × '+vd,'Multiply the scaled query by the updated matrix to get a '+vd+'-coordinate output per head. The matrix has a fixed size as the prefix grows.','linear-attention',QD);
  node('SiLU gate',fmt(vh*vd)+' coordinates','Apply RMSNorm to each read, then multiply by SiLU(z) coordinate by coordinate. The z projection comes directly from the branch input.','gated-attention','gate');
  node('Project back',fmt(vh*vd)+' → '+fmt(p.hidden_size),'Merge the '+vh+' gated heads and project back to the residual width.');
 }else if(k===A&&qwen35()){
  const q=p.num_attention_heads,kv=p.num_kv_heads,hd=p.head_dim,rot=p.rope.partial_rotary_factor??1;
  node('GQA',q+' Q / '+kv+' KV · width '+hd,'The '+fmt(2*q*hd)+' projected coordinates split per head into query and gate. '+capWord(q/kv)+' queries share each pair of key and value heads.','gqa hybrid-attention',A);
  node('QK-Norm',hd+' per head','Apply separate learned RMS normalization to queries and keys before rotating them.','qk-norm','norm');
  node('RoPE',Math.round(rot*hd)+' of '+hd+' · θ '+fmt(p.rope.rope_theta),'Rotate the first '+fraction(rot)+' of each query and key. On the text path the three position axes coincide. Values stay unrotated.','rope',A);
  node('KV cache',kv*hd+' per K or V','Store rotated keys and unrotated values. At 16 bits each this costs '+fmt(2*kv*hd*2)+' bytes per token per full layer.','kv-cache','embed');
  node('Causal attention',q+' heads','Divide dot products by √'+hd+'. Mask future positions and use softmax weights to mix visible values.','',A);
  node('Output gate',fmt(q*hd)+' coordinates','The sigmoid of the gate from the query projection scales each head output coordinate before the final projection.','gated-attention','gate');
  node('Project back',fmt(q*hd)+' → '+fmt(p.hidden_size),'Combine all '+numWord(q)+' gated heads and return to the residual width.');
 }else if(k===B){
  node('Local convolution','width '+p.mamba_conv_kernel,'Mix nearby positions before updating the state.','',C);
  node('Selective state',p.mamba_num_heads+' heads','The input controls how much information to retain and write. State size is '+p.mamba_state_size+'.','mamba2',B);
  node('Read state',w+' values','Project the state-dependent output into the residual stream.')
 }else if(k===K){
  node('Local Q, K, V','kernel '+p.linear_attn_conv_kernel,'Short convolutions on the three projections mix neighboring positions.','short-convolution',C);
  node('Delta rule',p.linear_attn_num_heads+' heads','A learned gate controls decay and a correction updates the running matrix.','linear-attention',K);
  node('Gated read',w+' values','Read the state with the query, gate the result and project it.','gated-attention')
 }else{
  if([M,G].includes(k)){
   if(k===G)node('DSA indexer','top '+fmt(p.dsa_index_topk),'Shortlist positions using '+p.dsa_index_num_heads+' index heads. These are positions in the text, separate from the expert selection.','dsa sparse-attention',G);
   node('Latent KV',fmt(p.mla_kv_lora_rank)+' latent','Compress key and value information into a smaller representation.','mla kv-cache',M);
   if(has('nope'))node('NoPE','No rotary step','This attention path omits rotary position encoding.','nope')
  }else{
   node(attName(k),heads+' Q / '+kv+' KV'+(unified()?' · width '+dim:''),globalKV(k)?'All 16 query heads share one KV head. Keys and values use the same projection. Their normalization differs and only the keys get rotary position encoding.':heads===kv?'Each query has a separate key and value head.':(heads/kv)+' query heads share each pair of key and value heads.',globalKV(k)?'mqa':'gqa mha',k);
   node('KV cache',fmt(kv*dim)+' per K or V','For this attention layer one token contributes '+fmt(kv*dim*4)+' bytes at 16 bits per value, before runtime overhead.','kv-cache','embed')
  }
  if(has('qk-norm'))node('QK-Norm',dim+' per head',unified()?'Normalize each query and key head with learned gains. Values use RMS normalization without a learned gain.':'Normalize queries and keys before scoring. This differs from normalizing the whole residual stream.','qk-norm','norm');
  if(has('rope'))node('RoPE',unified()?(globalKV(k)?fmt(p.rope.full_attention.partial_rotary_factor*100)+'% · θ '+fmt(p.rope.full_attention.rope_theta):'Full head · θ '+fmt(p.rope.sliding_attention.rope_theta)):p.model_type==='lfm3'&&k===A?'Half head':'Position rotation',globalKV(k)?'Rotate '+Math.round(p.rope.full_attention.partial_rotary_factor*p.global_head_dim)+' of '+p.global_head_dim+' coordinates in each query and key. Values stay unrotated.':'Rotate pairs of query and key coordinates according to position. Their dot products become sensitive to relative distance.','rope',A);
  node(k===S?'Sliding window':k===G?'Sparse read':'Causal attention',k===S?fmt(p.sliding_window)+' positions':heads+' heads',k===S?'Limit direct access to recent positions. Earlier layers can still carry older information forward.':'A query scores visible keys. Softmax converts scores into weights for a sum of values.',k===S?'sliding-window':k===G?'sparse-attention':'',k);
  if(has('gated-attention'))node('Output gate',p.model_type==='lfm3'?heads+' head gates':'Gated output','A learned gate controls how much of the attention result passes through.','gated-attention');
  node('Project back',w+' values','Combine the heads and restore the model width.')
 }
 return title
}
function updateReadout(){
 if(mg())return mgReadout();
 let run=current(),s=run?.states[t]?.[token],out=t===p.num_layers+2,pos=t===0?'Embedding':out?endpointNames.out:t===p.num_layers+1?'Final norm':'Layer '+t+' · '+name(p.layer_types[t-1]);
 $('position').textContent=pos;$('progress').value=t;
 let html='';
 if(s)html='<div class="vector">'+s.values.map(x=>'<span style="background:rgba('+(x>0?'32,109,248':'228,113,22')+','+Math.min(.38,.05+.15*Math.abs(x)/(s.rms||1))+')">'+x.toPrecision(3)+'</span>').join('')+'</div><small>First 8 of '+fmt(p.hidden_size)+' values · RMS '+s.rms.toPrecision(4)+' · token ID '+run.ids[token]+'</small><small class="help"> The ID stays fixed. Each layer updates its vector. RMS measures the size of that vector, not confidence.</small>';
 else if(out&&run)html='<p class="answer">'+esc(run.pieces.slice(0,token+1).join(''))+'<strong>'+esc(run.predictions[token][0].text)+'</strong></p><div class="pred">'+run.predictions[token].slice(0,3).map(x=>'<strong>'+esc(JSON.stringify(x.text))+'</strong> '+(x.prob*100).toFixed(2)+'%').join('　')+'</div><small>Next token after the selected prefix · top 3 probabilities</small>'+(live&&token===run.ids.length-1&&token<47?btn('Append & run again','appendNext()','border'):'');
 else html='<small>'+(out?(unified()?'Capped vocabulary scores. No output was computed for this model.':'Vocabulary scores → sampling. No output was computed for this model.'):t===0?'An ID selects a learned vector of '+fmt(p.hidden_size)+' values.':t>p.num_layers?'Normalize the final vector before projecting to the vocabulary.':'Width '+fmt(p.hidden_size)+' · '+(mix(t-1)?name(p.layer_types[t-1]):'')+(hasFF(t-1)?' '+feed(t-1):'')+' · same token position')+'</small>';
 $('values').innerHTML=html
}
function panel(){
 let run=current();
 $('run').innerHTML=trace?'× &nbsp; End trace':run?'▷ &nbsp; Trace':'▷ &nbsp; Trace';
 if(!trace){$('timeline').innerHTML='';return}
 $('timeline').innerHTML='<div class="flex"><span class="eyebrow">'+(run?(custom?'Local inference':'Recorded inference'):mg()?'Structural trace · '+(mgVision()?'vision':'decoder')+' · no inference':'Architecture only · no weights')+'</span>'+(run?'<select aria-label="Example prompt" onchange="this.getRootNode().host.api.selectPreset(+this.value)">'+(custom?'<option selected disabled>Custom prompt</option>':'')+rec.traces.map((r,i)=>'<option value="'+i+'" '+(!custom&&preset===i?'selected':'')+'>'+esc(r.prompt)+'</option>').join('')+'</select>':'')+'</div>'+
 (run?customForm()+'<div class="actions">'+run.pieces.map((text,i)=>btn(esc(text.replaceAll(' ','␣')),'selectToken('+i+')','token '+(i===token?'on':''),'title="ID '+run.ids[i]+'"')).join('')+'</div>':'')+
 '<div class="actions">'+btn('←','step(-1)','border','aria-label="Previous step"')+btn(timer?'Pause':'Play','play()','border')+btn('→','step(1)','border','aria-label="Next step"')+'<input type="range" min="0" max="'+(p.num_layers+2)+'" id="progress" aria-label="Trace position" oninput="this.getRootNode().host.api.scrub(+this.value)" onchange="this.getRootNode().host.api.panel()">'+btn('Output ↑','output()','border')+'</div><b id="position"></b><div id="values"></div>';
 updateReadout()
}
function scrub(n){pause();t=n;draw(null,syncTrace());updateReadout()}
async function ownPrompt(){
 const field=$('prompt'),text=field.value,gen=++task;pause();
 $('goPrompt').disabled=true;$('message').textContent='Computing on this Mac…';
 try{
 const res=await fetch('/trace',{method:'POST',headers:{'Content-Type':'application/json','X-Studio':localKey},body:JSON.stringify({id:rec.id,text})});
 const data=await res.json();if(gen!==task||!trace)return;
 if(!res.ok)throw Error(data.error||'Local request failed');
 custom=data;token=data.ids.length-1;go(0)
 }catch(e){if(gen===task&&$('message'))$('message').textContent=e.message}
 finally{if($('goPrompt'))$('goPrompt').disabled=false}
}
function customForm(){
 return live?'<div class="actions"><input id="prompt" type="text" maxlength="500" aria-label="Your prompt" placeholder="Try a short prompt…" value="'+esc(custom?.prompt||'')+'" onkeydown="if(event.key===\'Enter\')this.getRootNode().host.api.ownPrompt()"><button id="goPrompt" class="border" onclick="this.getRootNode().host.api.ownPrompt()">Run locally</button><small id="message"></small></div>':'<small>For your own prompt, open Launch Reader V4.command.</small>'
}
