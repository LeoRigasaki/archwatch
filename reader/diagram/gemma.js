// The Gemma 4 Unified text decoder: every sixth layer is a global MQA layer with its own head layout.
function gemma12(r) {
  const id=r.id,sha=r.sha,p=r.p, L=p.layer_types, S='sliding_attention', G='full_attention';
  const n=v=>v.toLocaleString('en-US');
  const words=['zero','one','two','three','four','five','six','seven','eight'];
  const period=L.indexOf(G)+1;
  // Structural assumptions of this renderer, checked against the YAML rather than restated as numbers.
  if(period<2||L.length!==p.num_layers||L.length%period||!L.every((v,i)=>v===((i+1)%period===0?G:S))||
     p.layer_type_counts[S]!==L.length-L.length/period||p.layer_type_counts[G]!==L.length/period||
     !p.sandwich_norm||!p.tied_embeddings||p.activation!=='gelu_pytorch_tanh'||!p.rope?.[G]||!p.rope?.[S]||
     ![p.num_attention_heads,p.num_kv_heads,p.head_dim,p.num_global_kv_heads,p.global_head_dim,p.hidden_size,
       p.ffn_intermediate,p.sliding_window,p.context_length,p.rms_norm_eps].every(v=>typeof v==='number'&&v>0))
    throw Error('Gemma 4 Unified renderer does not apply to '+id);
  const group=p.num_attention_heads/p.num_kv_heads, globalRows=p.num_global_kv_heads*p.global_head_dim;
  const rotated=Math.round((p.rope[G].partial_rotary_factor??1)*p.global_head_dim);
  const defs={},tags={};
  function tag(k,title,summary,...fields){
    defs[k]={title,summary};
    tags[k]={scope:summary,status:'Checkpoint and implementation',fields};
  }
  tag('gqa','Grouped queries',words[group][0].toUpperCase()+words[group].slice(1)+' query heads use each KV head in sliding layers.','num_attention_heads','num_kv_heads');
  tag('mqa','Multi-query attention','All '+p.num_attention_heads+' queries use '+words[p.num_global_kv_heads]+' KV head in global layers.','num_global_kv_heads','global_head_dim');
  tag('rope','RoPE','Position rotates queries and keys. Global layers use partial rotation.','rope');
  tag('sliding-window','Sliding window','A text position can use up to '+n(p.sliding_window)+' positions including itself.','sliding_window');
  tag('kv-cache','KV cache','Store separate key and value states for each layer.','layer_types','num_kv_heads','num_global_kv_heads');
  tag('rmsnorm','RMSNorm','Both branches normalize their input and their update before addition.','sandwich_norm');
  tag('geglu','Gated GELU','Multiply the GELU gate by a separate up projection.','activation','ffn_intermediate');
  const rec={id,sha,p,tags,traces:[]};
  const ops=i=>[['rmsnorm'],[...(L[i]===G?['mqa']:['gqa','sliding-window']),'rope','kv-cache'],['geglu']];
  const name=k=>k===G?'Global MQA':'Sliding GQA';
  const locations=k=>L.flatMap((_,i)=>ops(i).flat().includes(k)?[i]:[]);
  function state(i,pos=2048){
    if(!Number.isInteger(i)||!L[i]||!Number.isInteger(pos)||pos<1||pos>p.context_length)throw RangeError('layer or position');
    const global=L[i]===G, q=p.num_attention_heads,kv=global?p.num_global_kv_heads:p.num_kv_heads;
    const dim=global?p.global_head_dim:p.head_dim;
    const visible=global?pos:Math.min(pos,p.sliding_window);
    const kept=global?pos:Math.min(pos,p.sliding_window-1);
    const bytes=2*2*kv*dim; // two BF16 states, batch one, before KV expansion
    return {global,q,kv,dim,visible,first:pos-visible+1,kept,bytes,logical:kept*bytes};
  }
  // detailList() returns this array directly for Gemma, in flow order.
  function details(i,j,pos=2048){
    const {global:g,q,kv,dim,first,visible,bytes,kept,logical}=state(i,pos);
    const part=(n,s,d,ic,...tags)=>({n,s,d,ic,tags,gemma:true});
    const rope=p.rope[L[i]],a=g?'mqa':'gqa';
    if(j===1)return [
      part(g?'MQA':'GQA',q+' Q / '+kv+' KV','Each head has '+dim+' dimensions. Queries use '+q*dim+' rows. '+(g?'One '+globalRows+'-row projection supplies both K and V before normalization.':'Separate key and value projections each use '+p.num_kv_heads*p.head_dim+' rows.'),L[i],a),
      part('QK norm','RMS per head','Q and K have learned gains. V uses RMS normalization without a learned gain.','norm'),
      part('RoPE',g?rotated+' of '+p.global_head_dim:p.head_dim+' of '+p.head_dim,'Rotate Q and K only. Theta is '+rope.rope_theta+'. V stays unrotated.',L[i],'rope'),
      part('KV cache',bytes+' B / token','BF16 K and V take '+bytes+' bytes together per position. After token '+pos+', dynamic cache retains '+kept+' positions ('+logical+' logical bytes).', 'out','kv-cache'),
      part(g?'Causal attention':'Sliding window',visible+' positions','Text position '+pos+' sees '+first+'–'+pos+', inclusive. The attention score multiplier is 1.0. Apply the causal mask and softmax.',L[i],...(g?[]:['sliding-window'])),
      part('Output',q*dim+' → '+p.hidden_size,'Each query mixes its own weighted values. Concatenate the heads and project to the residual width.','out')
    ];
    if(j===5)return [
      part('Gate and up',p.hidden_size+' → '+p.ffn_intermediate,'Two projections each produce '+p.ffn_intermediate+' entries from the same input.','ff'),
      part('GELU','tanh variant','Apply tanh-approximated GELU to the gate projection.','gate','geglu'),
      part('Multiply',p.ffn_intermediate+' pairs','Multiply each activated gate coordinate by its matching up coordinate.','gate'),
      part('Down',p.ffn_intermediate+' → '+p.hidden_size,'Project back to the residual width.','out')
    ];
    if(j===3||j===7)return [
      part('Residual add',p.hidden_size+' values','Add the normalized update to the input of this branch.','add'),
      ...(j===7?[part('Layer scalar','1 per layer','Multiply the sum by the stored layer scalar before passing it on.','out')]:[])
    ];
    return [
      part('Mean square',p.hidden_size+' values','Average the squared coordinates of one token.','embed'),
      part('Root','ε = '+p.rms_norm_eps,'Take the square root of the mean square plus epsilon.','out'),
      part('RMSNorm','Divide and scale','Divide each coordinate by that root and apply its learned gain.','norm','rmsnorm')
    ];
  }
  return {rec,defs,state,details,ops,locations,name,groups:()=>[{start:0,end:L.length,n:L.length/period,period}]};
}


// Built from this model's YAML entry (one catalog). The structural checks in gemma12() decide whether the
// specialized Gemma 4 Unified renderer applies; absent or different models leave g12 null.
const g12Record=D.models.find(r=>r.p?.model_type==='gemma4_unified'),g12=g12Record?gemma12(g12Record):null;
