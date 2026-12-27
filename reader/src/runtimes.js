// Runtime-dependent values for graph-described models. Included by build.py when a model lists cache.runtimes
// (compiled from its graph: one entry per cache representation a runtime may use), so the approved Reader is
// unchanged. Every number comes from the model record; nothing here derives architecture values.
//
// Context: three values that are not interchangeable. The configured maximum is what the configuration allows
// (positions); the advertised context is the publisher's own wording, quoted with its card line; a runtime example
// is a value a published serving command uses. The memory calculator states its assumptions and labels its result
// a theoretical estimate.
const ctxLine=(lines)=>lines?' (model card '+lines+')':'';
// Bytes per token of one runtime cache: unbounded layers grow with every token; sliding-window layers (window,
// windowed) stop growing once they hold their last `window` positions.
const cacheAt=(r,t)=>r.grow*t+(r.window?r.windowed*Math.min(t,r.window):0);
const cacheSay=r=>fmt(r.grow)+' bytes per token'+(r.window?' for global layers, plus '+fmt(r.windowed)+' bytes per token for the last '+fmt(r.window)+' positions of sliding-window layers':'');
const ctxRows=x=>{
 const c=x.context_detail,r=[['Configured maximum context',fmt(c.configured)+' positions (configuration)']];
 r.push(['Publisher-advertised context',c.advertised?c.advertised.wording+ctxLine(c.advertised.lines):'Not stated on the model card']);
 if(c.runtime_example)r.push(['Runtime example',fmt(c.runtime_example.tokens)+' tokens, '+c.runtime_example.runtime+ctxLine(c.runtime_example.lines)]);
 return r
};
architecture=(base=>function(){
 const x=m(),s=base();
 if(!x.context_detail)return s;
 const row='<tr><td>Context limit</td><td>'+esc(fmt(x.context)+' tokens')+'</td></tr>';
 if(!s.includes(row))throw Error('Context row not found');
 const note=x.context_detail.note?'<p class="note">'+esc(x.context_detail.note)+'</p>':'';
 return s.replace(row,ctxRows(x).map(r=>'<tr>'+r.map(t=>'<td>'+esc(t)+'</td>').join('')+'</tr>').join('')).replace('</details>','</details>'+note)
})(architecture);
memory=(base=>function(bits=4,n=4096,rt=0){
 const x=m(),runs=x.cache.runtimes;
 if(!runs)return base(bits,n);
 const c=x.context_detail,t=Math.max(1,Math.min(n,x.context)),r=runs[rt]||runs[0],w=x.params.total*bits/8,kv=cacheAt(r,t);
 const ctx=c?'Tokens are limited to the configured maximum, '+fmt(c.configured)+' positions'+(c.advertised?'; the publisher advertises '+esc(c.advertised.wording)+ctxLine(c.advertised.lines):'')+(c.runtime_example?'; '+esc(c.runtime_example.runtime)+' example: '+fmt(c.runtime_example.tokens)+ctxLine(c.runtime_example.lines):'')+'. ':'This assumes up to '+fmt(x.context)+' tokens. ';
 $('demo').innerHTML='<div class="toolbar">'+pick(['4 bit','8 bit','16 bit'],[4,8,16].indexOf(bits),'memory([4,8,16][+this.value],'+t+','+rt+')','Weight precision')+
  pick(runs.map(z=>z.name),runs.indexOf(r),'memory('+bits+','+t+',+this.value)','Runtime cache')+
  '<label>Tokens in use<input type="number" min="1" max="'+x.context+'" value="'+t+'" onchange="if(this.reportValidity())memory('+bits+',this.valueAsNumber,'+rt+')" required></label></div>'+
  '<div class="result"><strong>'+gib(w+kv)+'</strong> theoretical estimate for one sequence</div><p>'+gib(w)+' of weights'+(x.params.mtp?' (main model; the '+fmt(x.params.mtp)+'-parameter MTP module is not included)':'')+' + '+gib(kv)+' of 16-bit cache at '+fmt(t)+' tokens: '+cacheSay(r)+', '+esc(r.name)+'.</p>'+
  '<div class="note">Assumptions: one sequence (batch 1); every weight stored at the selected precision; cache values at 16 bits; '+(x.params.mtp?'no MTP draft cache; ':'')+'no quantization metadata, activations, runtime or scratch buffers. The cache depends on the runtime: '+runs.map(z=>esc(z.name)+' '+cacheSay(z)).join('; ')+'. '+ctx+'Actual device fit depends on the runtime.</div>'
})(memory);
// Offline answers (local() in app.js): where they state a model's context, a model with context_detail gets the
// labelled values instead: the configured maximum, the publisher's own wording and any serving example, labelled
// as an example. Only paragraphs about such a model change; other answers are returned untouched.
const ctxPhrase=c=>'a configured maximum of '+fmt(c.configured)+' positions ('+(c.advertised?'publisher-advertised: “'+c.advertised.wording+'”'+ctxLine(c.advertised.lines):'no context stated on the model card')+(c.runtime_example?'; serving example: '+fmt(c.runtime_example.tokens)+' tokens with '+c.runtime_example.runtime+ctxLine(c.runtime_example.lines):'')+')';
local=(base=>function(q,prev){
 const r=base(q,prev);
 if(!r||typeof r.answer!=='string')return r;
 const paras=r.answer.split('\n\n').map(par=>{
  const z=M.find(y=>y.context_detail&&par.startsWith(y.title+' has '));
  if(z)return par.replace(' and a '+fmt(z.context)+' token context limit.',' and '+ctxPhrase(z.context_detail)+'.');
  const x=m();
  if(x.context_detail&&par.includes(' parameters · '+fmt(x.context)+' token context · '))return par.replace(' parameters · '+fmt(x.context)+' token context · ',' parameters · '+ctxPhrase(x.context_detail)+' · ');
  return par
 });
 return {...r,answer:paras.join('\n\n')}
})(local);
