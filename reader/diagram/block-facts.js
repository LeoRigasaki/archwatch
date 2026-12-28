// Both pages format the same verified fields. Keep the compact thumbnail's
// four-head cap distinct from the Reader's expanded global and vision views.
function iconHeads(p,k,compact){
 const unified=p.model_type==='gemma4_unified'&&p.shared_kv_projection;
 const global=unified&&k==='full_attention';
 const kv=compact?p.num_kv_heads:global?p.num_global_kv_heads:p.num_kv_heads;
 const ratio=!compact&&(p.model_type==='muse_glimmer'||global)?16:
   Math.max(1,Math.min(4,Math.round(p.num_attention_heads/kv)||2));
 const h=!compact&&p.model_type==='muse_glimmer_vision'?16:
   !compact&&unified&&k==='sliding_attention'?kv:Math.min(4,kv||4);
 return {ratio,h,q:h*ratio}
}
function blockFacts(p){
 const dense=p.moe_num_experts?p.dense_ffn_intermediate:p.ffn_intermediate;
 const shared=p.moe_shared_experts?'+ '+p.moe_shared_experts+' shared':'';
 return {
  dense:dense?fmt(dense):'',
  routing:p.moe_active_experts+' of '+p.moe_num_experts,
  active:[p.moe_active_experts,shared].filter(Boolean).join(' '),
  expert:fmt(p.moe_expert_intermediate),shared
 }
}
function operationCaption(p,slot,kind,moe){
 if(slot===1)return p.num_attention_heads+' heads';
 if(slot===2){const values=blockFacts(p);return moe?values.active:values.dense}
 return kind==='norm'?fmt(p.hidden_size):''
}

// Consecutive runs retain the layer order in both the stack and schedule text.
function runs(ls){const r=[];for(const k of ls){if(r.length&&r[r.length-1][0]===k)r[r.length-1][1]++;else r.push([k,1])}return r}
