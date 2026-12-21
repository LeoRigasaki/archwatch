// Map unambiguous tensor pairs to the same units shown in the interactive examples.
// Leave fused QKV, compressed projections and alternate head widths to their own explorer.
function projectionSummary(spec){
 const byKind=spec.block_shapes?.mixers||{};
 const seen=new Set();
 for(const [kind,block] of Object.entries(byKind)){
  const tensors=block.tensors;
  const shape=k=>tensors?.['self_attn.'+k+'_proj.weight'];
  if(![A,S].includes(kind)||!shape('q')||!shape('k')||!shape('v'))continue;
  const [q,w]=shape('q'),[k]=shape('k');
  if(shape('v')[0]!==k||shape('k')[1]!==w||shape('v')[1]!==w)continue;
  const title=shape('gate')?.[0]===q?'Q & gate':'Q';
  seen.add(title+' '+fmt(w)+' → '+fmt(q)+' · K & V '+fmt(w)+' → '+fmt(k)+' each');
 }
 return seen.size===1?[...seen][0]:'';
}
function ffnSummary(spec){
 const w=fmt(spec.hidden_size),f=fmt(spec.ffn_intermediate);
 if(!spec.ffn_intermediate||spec.moe_num_experts)return '';
 return (spec.ffn_gated?'Gate & up ':'Up ')+w+' → '+f+' · down '+f+' → '+w;
}
function attentionUnit(kind, label, desc, index, picture){
 return '<button data-open="'+index+'" class="attn" style="--tone:'+color(kind)[2]+';--tint:'+color(kind)[0]+'">'+
  picture(kind,kind===S?'Sliding window':'')+'<span>'+label+'<small>'+desc+'</small></span></button>';
}
function residualUnit(key,title){
 return '<button data-open="'+key+'"><span>'+title+'</span><span aria-label="plus residual">⊕</span></button>';
}
function cacheBytes(c,n){
 return c.fixed+c.grow*n+(c.window?c.window_full*Math.min(1,n/c.window):0);
}
