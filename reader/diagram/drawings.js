// Isometric drawings shared by Compare and the Reader overview, built from the Reader's own block() and icon().
// Each returns its extent so two models can share one scale.
function glyph(m,k,label,w=56,h=42){p={...m.pub,layer_types:m.layers};return '<svg viewBox="-62 -48 124 92" style="width:'+w+'px;height:'+h+'px">'+icon(k,label)+'</svg>'}

const R=.37;
function draw(parts){let x0=1e9,x1=-1e9,y0=1e9,y1=-1e9,body='';
 for(const q of parts){body+=q.svg;x0=Math.min(x0,q.x0);x1=Math.max(x1,q.x1);y0=Math.min(y0,q.y0);y1=Math.max(y1,q.y1)}return {x0,x1,y0,y1,body}}
const box=(x,y,a,b,h,c,sw=.8)=>({svg:block(x,y,a,b,h,c,0,sw),x0:x-a,x1:x+b,y0:y-R*(a+b),y1:y+h});
function pileParts(m,S){const tot=m.params.total,act=active(m)||tot,n=Math.max(1,Math.round(tot/S.unit)),lit=Math.max(1,Math.round(act/S.unit)),
  side=S.side,per=side*side,s=11,h=9,out=[];
 const cells=[];for(let i=0;i<n;i++){const z=Math.floor(i/per),k=i%per,r=Math.floor(k/side),c=k%side;cells.push([c,r,z,i<lit])}
 cells.sort((p,q)=>p[2]-q[2]||(q[0]+q[1])-(p[0]+p[1]));
 for(const [c,r,z,on] of cells)out.push(box(c*s-r*s,-(c+r)*s*R-z*h,s*.92,s*.92,h,on?lapis:pal,.5));
 return draw(out)}
function headParts(m,o={}){const q=P(m,'num_attention_heads')||0,kv=o.kv||P(m,'num_kv_heads')||q,mla=P(m,'attention_type')==='MLA',s=9,h=4,pitch=6.5,out=[];
 if(!q)return null;
 if(mla){const per=16,rows=Math.ceil(q/per);
  out.push(box(0,0,per*s*.62,s*1.6,7,ochre));
  for(let r=rows-1;r>=0;r--)for(let c=per-1;c>=0;c--){const i=r*per+c;if(i>=q)continue;out.push(box(-c*s*.62+r*s*.9, -16-r*s*.33-c*s*.62*R+ (r*s*.9)*-R ,s*.5,s*.5,h,ice,.5))}
  return draw(out)}
 const g=Math.max(1,Math.round(q/kv)),perRow=Math.min(kv,16),rows=Math.ceil(kv/perRow),dx=s*2.3,rowH=g*pitch+20;
 for(let r=0;r<rows;r++)for(let c=perRow-1;c>=0;c--){const j=r*perRow+c;if(j>=kv)continue;const x=c*dx,y=r*rowH;
  out.push(box(x,y,s,s,h+1,teal));for(let k=0;k<g;k++)out.push(box(x,y-(k+1)*pitch-2,s,s,h,ice,.6))}
 return draw(out)}
function ffnParts(m,S){const E=P(m,'moe_num_experts'),out=[],H=12,D=12;
 const segs=[];
 if(!E){const w=P(m,'ffn_intermediate');if(!w)return null;segs.push([w,teal])}
 else{const ew=P(m,'moe_expert_intermediate')||0,K=P(m,'moe_active_experts')||0;
  for(let k=0;k<K;k++)segs.push([ew,lapis]);
  const sh=P(m,'moe_shared_experts')||0,sw=P(m,'moe_shared_expert_intermediate')||ew;for(let k=0;k<sh;k++)segs.push([sw,ochre]);
  if(P(m,'moe_parallel_block')&&P(m,'dense_ffn_intermediate'))segs.push([P(m,'dense_ffn_intermediate'),teal])}
 // the bar runs along the right-hand isometric axis
 let at=0;for(const [w,c] of segs){const len=Math.max(1.5,S.width(w));out.push(box(at,-at*R,D,len,H,c,.6));at+=len+1.2}
 return draw(out)}
function expertParts(m,S){const E=P(m,'moe_num_experts');if(!E)return null;const out=[],s=8,cols=S.cols,K=P(m,'moe_active_experts')||0,cells=[];
 for(let i=0;i<E;i++)cells.push([i%cols,Math.floor(i/cols),i<K]);
 cells.sort((p,q)=>(q[0]+q[1])-(p[0]+p[1]));
 for(const [c,r,on] of cells)out.push(box(c*s-r*s,-(c+r)*s*R-(on?3:0),s*.8,s*.8,on?7:4,on?lapis:pal,.4));
 return draw(out)}
function pair(fa,fb,pad=8){const d=[fa,fb].filter(Boolean);if(!d.length)return [null,null];
 const W=Math.max(...d.map(q=>q.x1-q.x0))+pad*2,H=Math.max(...d.map(q=>q.y1-q.y0))+pad*2;
 const svg=q=>q?'<svg viewBox="'+(((q.x0+q.x1)/2)-W/2)+' '+(q.y1+pad-H)+' '+W+' '+H+'" preserveAspectRatio="xMidYMax meet">'+q.body+'</svg>':null;
 return [svg(fa),svg(fb)]}
