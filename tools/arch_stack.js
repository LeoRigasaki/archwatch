// Preview-only renderer addition for generated repeated-stack entries (tools/arch_stack.py). Appended after
// graph.js by tools/arch_preview.py --renderer; the reviewed Reader sources and approved builds are unchanged.
// A branch declared {residual:'explicit'} carries its residual path inside its own section (for example block
// attention residuals that read a history of earlier outputs), so the Reader draws no extra Add or residual arc.
(()=>{
 const explicit=b=>!!b&&b.residual==='explicit';
 const declared=()=>{const b=graphOf()&&graphBranches();return b&&b.some(explicit)?b:null};
 sectionType=(base=>function(){
  const b=declared();if(!b)return base();
  return b.flatMap((x,j)=>[...(x.pre_norm?[0]:[]),j+1,...(x.post_norm?[0]:[]),...(explicit(x)?[]:[0])])[section]
 })(sectionType);
 operationList=(base=>function(i){
  const r=base(i),b=declared();if(!b)return r;
  const items=[],residual=[];let k=0,start=0;
  r.items.forEach(it=>{
   if(it.kind==='add'){
    if(!explicit(b[k]))residual.push([start,items.length]),items.push(it);
    k++;start=items.length;return
   }
   items.push(it)
  });
  items.forEach((it,j)=>{it.id='op'+i+'-'+j});
  return {items,residual,taps:graphTaps(i,items)}
 })(operationList);
})();
// Captions for generated repeated-stack entries (graph.execution present). A group whose layers all run on several
// passes (from the static visit trace) says so in place of its period ("L7–18 · 3 passes"); a single layer's caption
// keeps the first word of its kind, as approved captions do ("L19 · Sliding"), and the legend keeps the full kind.
(()=>{
 const esc_=t=>String(t).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
 collapsed=(base=>function(id){
  const s=base(id),q=groups[id],e=graphOf()?.execution;
  if(!q||!e||!e.visits)return s;
  const r=range(q.start,q.end);
  if(q.period===1){
   if(!String(p.layer_types[q.start]).includes('__'))return s;  // approved kinds keep their captions
   const full=compact(name(p.layer_types[q.start])),short=full.split(' · ')[0];
   return full===short?s:s.split('>'+esc_(r+' · '+full)+'<').join('>'+esc_(r+' · '+short)+'<')
  }
  const n={};e.visits.forEach(v=>{n[v.layer]=Math.max(n[v.layer]||0,v.pass||1)});
  const passes=Math.min(...arr(q.end-q.start,j=>n[q.start+j]||1));
  if(passes<2)return s;
  return s.split('>'+esc_(r+' · '+q.period+' layers')+'<').join('>'+esc_(r+' · '+passes+' passes')+'<')
 })(collapsed);
})();
