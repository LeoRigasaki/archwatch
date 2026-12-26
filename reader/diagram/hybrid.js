// Scalar illustrations use a single state cell or two illustrative logits.
graphExamples.hybrid_step=(c,a,item)=>{
 const {op,kind,kimi}=a;
 let f=x=>2*x+1, label='One projection row with weights [2, 1] applied to [x, 1].';
 const use=(desc,fn)=>{label=desc;f=fn};
 if(['causal_conv'].includes(op))use('Two taps of the causal filter with prior input 1 and weights [0.5, 1], then SiLU.',x=>(.5+x)*sigmoid(.5+x));
 if(['log_decay','per_channel_log_decay'].includes(op))use('Unit decay rate and zero bias. Retention = exp(−softplus(x)).',x=>sigmoid(-x));
 if(['sigmoid_beta','gate'].includes(op))use('Gate strength σ(x).',sigmoid);
 if(op==='delta_rule')use('One state cell. Decayed state 0.5, key and query 1, update strength 0.75. Write the value error.',x=>.5+.75*(x-.5));
 if(op==='gated_rmsnorm')use(kimi?'Normalized output 2 multiplied by σ(x).':'Normalized output 2 multiplied by SiLU(x).',x=>2*sigmoid(x)*(kimi?1:x));
 if(op==='l2_norm')use('First component of the unit vector for [x, 1].',x=>x/Math.hypot(x,1));
 if(['qn','kn','norm'].includes(op))use('First component of RMSNorm([x, 1]) with unit scale.',x=>x/Math.sqrt((x*x+1)/2+1e-6));
 if(['qr','kr'].includes(op))use('First coordinate after rotating [x, 1] by 0.5 radians.',x=>x*Math.cos(.5)-Math.sin(.5));
 if(op==='att')use('Two visible positions with scaled scores [x, 0] and values [3, 1].',x=>1+2*sigmoid(x));
 if(op==='cache')use('Stored key and value entries per head after appending one token.',x=>x+1);
 if(op==='add')use('Add shared output 1 to routed output x.',x=>x+1);
 if(op==='p')use(kimi?'Sigmoid score with a correction of 0.1.':'First softmax probability from logits [x, 0].',x=>sigmoid(x)+(kimi?.1:0));
 if(op==='top')use('Top score in a two-candidate selection with scores [x, 0.4].',x=>Math.max(.4,x));
 if(op==='w')use('Normalize the first of two selected weights [x, 0.5] and apply routing scale.',x=>x/(x+.5)*a.scale);
 if(op==='sum')use('Two expert outputs [x, 1] with coefficients [0.75, 0.25].',x=>x*.75+.25);
 if(op==='s')use('SiLU(x) = x × σ(x).',x=>x*sigmoid(x));
 if(['mul','m'].includes(op))use('Multiply x by a gate value of 0.75.',x=>.75*x);
 if(['join','shared','split'].includes(op)&&kind==='nope_mla')use('The shared channel is copied unchanged into each head.',x=>x);
 if(op==='split'||op==='fused_qkvz'||op==='fused_ba')use('Read one channel from the packed projection without changing its value.',x=>x);
 if(op==='e'||(op==='shared'&&kind==='experts'))use('Scalar SwiGLU expert with unit projection weights.',x=>x*x*sigmoid(x));
 const pos=['cache','top','w'].includes(op);
 return c.out(item.entry.d+' '+label,x=>transformPair([x],[f(x)],'Example input','Result'),x=>'x = '+x+'  →  '+c.f(f(x),4),op==='cache'?'Prior positions':'Input',pos?0:-3,op==='cache'?16:pos?1:3,op==='cache'?1:.05,op==='cache'?4:.5)
};
