// Geometry is in model coordinates. Only the camera knows the screen size.
const frames=[
 ['#4673d9','#f4f7ff','#244fa9'],
 ['#6298ba','#f0f8fc','#1f607f'],
 ['#449c93','#f2fbf7','#106960'],
 ['#9080cc','#f8f6ff','#604b9c']
];
const slot=id=>'slot-'+id;
const repKey=i=>'repeat'+i,layerKey=i=>'layer'+i,opKey=(i,j)=>'op'+i+'-'+j;
const partKey=(i,j,k)=>'part'+i+'-'+j+'-'+k;
function ancestry(i){
 let g=owner(i),q=groups[g],path=[slot(g)];
 if(hasRepeat(q))path.push(repKey(q.start+nth(q,i)*q.period));
 return path
}
function layerNode(i){
 let k=p.layer_types[i];
 return {id:layerKey(i),label:compact(name(k)),title:'Layer '+(i+1)+' · '+compact(name(k)),sub:'L'+(i+1),
  tier:2,pic:icon(k),hot:mark(i,1),i,children(){
   let {items,residual}=operationList(i);
   return {residual,nodes:items.map((item,j)=>({...item,tier:3,i,j,
    title:item.label+' · L'+(i+1)+(item.kind==='norm'?(items[j+1]?.kind==='add'?' post':' pre'):''),children(){
     return {parts:true,nodes:describe({i,j}).map((entry,k)=>{
      const symbol=entry.n.includes('gate')||entry.n==='Multiply'?'gate':entry.n==='Residual add'?'add':entry.ic;
      return {id:partKey(i,j,k),pic:icon(symbol,entry.n),kind:symbol,label:entry.n,sub:entry.s,i,entry,
       hot:!!focusTag&&entry.tags.includes(focusTag)}
     })}
    }
   }))}
  }}
}
function rootNode(id){
 const q=groups[id];
 if(!q)return {id:slot(id),root:id,tier:0,title:endpointNames[id],children(){
  return {nodes:ioNodes(id).list.map((item,j)=>({...item,entry:{n:endpoints[id][j][0],d:endpoints[id][j][1]}}))}
 }};
 const list=(start,n)=>Array.from({length:n},(_,j)=>layerNode(start+j));
 return {id:slot(id),root:id,tier:0,title:q.n+'× · Layers '+(q.start+1)+'–'+q.end,children(){
  if(!hasRepeat(q))return {nodes:list(q.start,q.end-q.start)};
  return {nodes:Array.from({length:q.n},(_,j)=>{
   let i=q.start+j*q.period;
   return {id:repKey(i),tier:1,title:(rec?.graph?.execution?'Block ':'Repeat ')+(j+1)+' · '+range(i,i+q.period),label:range(i,i+q.period),
    pic:stack(i,q.period,8),hot:mark(i,q.period),children:()=>({nodes:list(i,q.period)})}
  })}
 }}
}

// A row keeps a fixed number of places. Opening a child adds depth, never columns.
const windowsById=new Map();
function pageRow(id,dir){
 const v=scene.points.get(id).v;
 windowsById.set(id,v.start+v.count*dir);
 trailKey=id;selectedLayer=-1;selection=null;
 draw(id);
 const updated=scene.points.get(id).v;
 $('rangeStatus').textContent=(updated.nodes[0].tier===1?'Repeats ':'Layers in this group ')+(updated.start+1)+' to '+(updated.start+updated.nodes.length)+' of '+updated.total;
 if(!document.activeElement){
  const next=document.querySelector('[data-id="page'+dir+'-'+id+'"]')||document.querySelector('[data-id="page'+(-dir)+'-'+id+'"]');
  next?.focus({preventScroll:true})
 }
}
function measureNode(v,limit=1080,route=[]){
 v.w=limit;v.above=49;v.below=49;
 v.expanded=!!v.children&&openings.has(v.id);
 if(!v.expanded)return v;
 let {nodes,residual=[],parts}=v.children();
 const slim=limit<560,pad=slim?4:16;
 v.total=nodes.length;
 const pageable=v.tier<2&&!nodes[0].entry;
/*@site*/ if(pageable&&v.tier===0&&groups[v.root]?.n>1){
 const q=groups[v.root],n=nodes.find(a=>route.includes(a.id))||nodes.find(a=>openings.has(a.id))||nodes[0];
 const visits=rec?.graph?.execution?.visits;
 const passes=visits?.filter(v=>v.layer===q.start).length;
 v.title=range(q.start,q.end)+' · '+(passes>1?passes+' passes':q.n+'×')+' · '+(hasRepeat(q)?n.label:'Layer '+(n.i+1));
 nodes=[n];v.total=1
 }
/*@classic:@end*/ v.count=pageable?Math.max(5,Math.min(8,Math.floor(limit/127))):nodes.length;
 v.paged=v.total>v.count;
 const targetIndex=nodes.findIndex(n=>route.includes(n.id));
 let start=targetIndex>=0?targetIndex:windowsById.get(v.id)||0;
 v.start=v.paged?Math.floor(Math.min(v.total-1,Math.max(0,start))/v.count)*v.count:0;
 if(pageable)windowsById.set(v.id,v.start);
 nodes=nodes.slice(v.start,v.start+v.count);
 const expanded=nodes.filter(n=>openings.has(n.id));
 const pair=v.tier===2&&expanded.length>=2&&limit>=990;
 const room=pair?(limit-2*pad-16)/2:limit-2*pad;
 v.nodes=nodes.map(n=>measureNode(n,room,route));
 if(nodes.every(n=>n.entry)){
  v.example=prepareExample(v);
  v.example.w=Math.min(544,limit-2*pad);
  v.example.h=v.example.w<340?348:v.example.w<440?330:305
 }
 let rows=[nodes];
 if(residual.length>1&&nodes.length*100>limit)rows=residual.map(([a,b])=>nodes.slice(a,b+1));
 if(parts&&nodes.length*85>limit){
  const count=Math.max(4,Math.floor((limit-12)/85));
  const n=Math.ceil(nodes.length/Math.ceil(nodes.length/count));
  rows=[];for(let i=0;i<nodes.length;i+=n)rows.push(nodes.slice(i,i+n))
 }
 v.w=Math.min(limit,Math.max(pair?limit:326,v.paged?483:0,v.example?v.example.w+2*pad:0,
  ...nodes.filter(n=>n.expanded).map(n=>n.w+2*pad),
  ...rows.map(row=>row.length*(parts?156:146)+2*pad)));
 const margin=slim?7:18;
 let y=v.paged&&v.w<452?83:44;
 v.rows=rows.map((row,index)=>{
  const dx=Math.min(166,(v.w-2*margin)/row.length),s=Math.min(1,(dx-12)/115);
  const skips=residual.filter(([a,b])=>row.includes(nodes[a])&&row.includes(nodes[b])).map(([a,b])=>[nodes[a],nodes[b]]);
  const upper=skips.length||parts?68:48;
  y+=upper;
  const at=y;
  for(let [j,c] of row.entries()){
   c.dx=dx;c.x=dx*(j-(row.length-1)/2);c.y=y;
   c.s=c.kind==='add'?Math.max(.78,s):s;
   c.socket=(c.kind==='add'?17:54)*c.s;
   c.labelY=Math.round(27*s+21);
  }
  y+=row[0].labelY+(row.some(c=>c.sub&&!c.entry)?33:27);
  return {nodes:row,y:at,skips,parts}
 });
 v.rowBottom=y;
 if(v.example){
/*@site*/  const d=v.example;d.x=-d.w/2;d.y=y+4;
/*@classic:  const d=v.example;d.x=-d.w/2;d.y=y+4;y+=d.h+6
@end*/ }
 for(let j=0;j<expanded.length;j+=pair?2:1){
  const a=expanded[j],b=pair&&expanded[j+1];
  a.top=y+10;a.shift=b?-(room+16)/2:0;
  if(b){b.top=a.top;b.shift=-a.shift}
  y=a.top+Math.max(a.h,b?b.h:0)
 }
 v.h=y+pad+3;
 v.above=v.rows[0].y;v.below=v.h-v.above;
 return v
}
function rowArt(v,row,index){
 const c=row.nodes;
 let a='',skip=new Set();
 const left=n=>n.x-n.socket,right=n=>n.x+n.socket;
 const fork=(start,end,h,tip)=>{
  a+=dot(start,0,2,ink)+wire('M'+start+' 0V'+h+'H'+end.x+'V'+tip,ink,1.15)
 };
 for(let [n,m] of row.skips)fork(left(n)-6,m,-53,-18);
 if(row.parts){
  let shared=c.findIndex(n=>n.label==='Shared branch'),feature=c.findIndex(n=>n.label==='Feature branch');
  let j=shared>0?shared:feature>=0?feature+1:-1;
  if(j>0&&j+1<c.length){
   skip.add(j);fork(left(c[shared>0?0:feature])-6,c[j],-54,-33*c[j].s);
   a+=wire('M'+c[j-1].x+' '+19*c[j-1].s+'V'+32*c[j].s+'H'+c[j+1].x+'V'+21*c[j+1].s,ink,1.1)
  }
  if(['Split B, C, X','Mean square'].includes(c[0].label)&&c.length===v.nodes.length)fork(left(c[0])-6,c.at(-1),-53,-28*c.at(-1).s)
 }
 let edge=v.w/2-(v.w<560?3:8);
 let first=index===0,last=index===v.rows.length-1;
 a+=wire('M'+(first?-v.w/2:-edge)+' 0H'+(left(c[0])-1),ink,1.2);
 for(let j=1;j<c.length;j++)if(!skip.has(j))a+=wire('M'+right(c[j-1])+' 0H'+(left(c[j])-1),ink,1.3);
 a+=path('M'+right(c.at(-1))+' 0H'+(last?v.w/2:edge),ink,1.2);
 if(!last){
  let gap=v.rows[index+1].y-row.y;
  a+=path('M'+edge+' 0V'+(gap-63)+'H'+(-edge)+'V'+gap,ink,1.15)
 }
 if(v.paged){
  const more=(x)=>dot(x,0,7,blue)+[-3,0,3].map(k=>dot(x+k,0,.95,'white')).join('');
  if(v.start)a+=more(-v.w/2);
  if(v.start+c.length<v.total)a+=more(v.w/2)
 }
 return group(0,row.y,a)
}
function nodeButton(v,label,art){
 return hit(v.id,label,"activate('"+v.id+"')",'<title>'+esc(label)+'</title>'+art)
  .replace('role="button"','role="button"'+(v.children?' aria-expanded="'+v.expanded+'"':' aria-pressed="'+!!v.active+'"'))
}
function glyphButton(v){
 let on=v.active||v.expanded||selection?.key===v.id||v.hot;
 let caption=v.label,sz=v.dx<95?11:v.dx<120?12:14;
 if(v.dx<94)caption=caption.replace('Sliding ','S').replace('SWA · ','S·').replace('SwiGLU FFN','SwiGLU');
 let lines=[caption];
 if(caption.length*sz*.56>v.dx-5&&caption.includes(' ')){
  let words=caption.split(' '),at=Math.ceil(words.length/2);lines=[words.slice(0,at).join(' '),words.slice(at).join(' ')]
 }
 let el=target(-v.dx/2+1,-43,v.dx-2, v.labelY+65);
 if(on)el+=pen(0,0,Math.min(v.dx/2-2,61),true);
 el+='<g class="glyph">'+scaleAt(0,0,v.s,v.pic)+'</g>';
 if(v.children)el+=scaleAt(Math.min(v.dx/2-12,55),-30,v.dx<88?.82:1,control(0,0,v.expanded));
 lines.forEach((s,i)=>{
  let label=txt(0,v.labelY+i*13,esc(s),sz,on?blue:ink,'middle',false,650);
  if(s.length*sz*.57>v.dx-4)label=label.replace('<text ','<text textLength="'+(v.dx-5)+'" lengthAdjust="spacingAndGlyphs" ');
  el+=label
 });
 if(v.sub&&!v.entry)el+=mono(0,v.labelY+16+(lines.length-1)*12,esc(v.sub),faint,'middle',11);
 return nodeButton(v,(v.children?v.expanded?'Collapse ':'Expand ':'Inspect ')+(v.title||v.label),el)
}
function headerArt(v){
 const col=frames[v.tier][2],half=v.w/2;
 const close=target(-21,-20,42,40)+control(0,0,true);
 let s=group(-half+23,22,v.root!==undefined?nodeButton(v,'Collapse '+v.title,close):hit('fold-'+v.id,'Collapse '+v.title,"activate('"+v.id+"')",close));
 let title=v.title;
 let maxWidth=v.w-(v.paged&&v.w>=452?205:64);
 let size=Math.min(15,maxWidth/(title.length*.57));
 s+=group(-half+44,22,hit('fit-'+v.id,'Focus on '+title,"fitRegion('"+v.id+"')",'<title>Focus on '+esc(title)+'</title>'+target(0,-20,maxWidth,40)+txt(0,5,esc(title),size,col,'start',false,700)));
 if(v.paged){
  let center=v.w<452?0:half-81,end=v.start+v.nodes.length;
  let nav=mono(0,4,(v.start+1)+'–'+end+' / '+v.total,col,'middle',12);
  for(let dir of [-1,1]){
   const enabled=dir<0?v.start>0:end<v.total;
   const arrow=path('M'+(-dir*3)+' -6L'+(dir*3)+' 0L'+(-dir*3)+' 6',enabled?blue:'#b3bfd2',2);
   nav+=group(56*dir,0,enabled?hit('page'+dir+'-'+v.id,(dir<0?'Previous ':'Next ')+(v.nodes[0].tier===1?'repeats':'layers'),"pageRow('"+v.id+"',"+dir+")",target(-19,-20,38,40)+arrow):arrow)
  }
  s+=group(center,v.w<452?60:22,nav)
 }
 return s
}
function drawRegion(v,top,parents,scene,cx=0){
 const [stroke,fill]=frames[v.tier];
 let body='<rect class="region" data-region="'+v.id+'" x="'+(-v.w/2)+'" width="'+v.w+'" height="'+v.h+'" rx="14" fill="'+fill+'" stroke="'+stroke+'" stroke-width="1.25"/>'+headerArt(v);
 const children=[...parents,v.id];
 for(let [idx,row] of v.rows.entries()){
  body+=rowArt(v,row,idx);
  for(let n of row.nodes){
   scene.points.set(n.id,{x:cx+n.x,y:top+n.y,parents:children,v:n});
   body+=group(n.x,n.y,glyphButton(n))
  }
 }
 if(v.example){
  const d=v.example,px=d.item.x;
/*@site*//*@classic:  if(d.item.y===v.rows.at(-1).y&&Math.abs(px)<d.w/2)body+=path('M'+px+' '+(d.item.y+d.item.labelY+17)+'V'+d.y,'#7051bf',1.5)+dot(px,d.y,3,'#7051bf');
@end*/  scene.examples.set(v.id,{...d,x:cx+d.x,y:top+d.y})
 }
 for(let n of v.nodes)if(n.expanded){
  const pt=scene.points.get(n.id);pt.top=top+n.top;pt.cx=cx+n.shift;
  if(n.top===v.rowBottom+10&&n.y===v.rows.at(-1).y){
   let px=Math.max(-n.w/2+20,Math.min(n.w/2-20,n.x-n.shift))+n.shift;
   body+=path('M'+n.x+' '+(n.y+n.labelY+(n.sub?21:8))+'L'+px+' '+n.top,frames[n.tier][0],1.5,dash)
  }
  body+=group(n.shift,n.top,drawRegion(n,pt.top,children,scene,pt.cx))
 }
 return '<g data-branch="'+v.id+'">'+body+'</g>'
}

function makeScene(route=[]){
 let defs='<defs>'+[ink,blue].map((c,j)=>'<marker id="arr'+(j?'B':'N')+'" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M1 1L7 4L1 7" fill="none" stroke="'+c+'" stroke-width="1.4"/></marker>').join('')+'</defs>';
 const scene={defs,examples:new Map(),points:new Map(),art:''};
 const order=['out','head',...groups.map((_,j)=>j).reverse(),'embed','input'];
 const width=Math.min(1220,Math.max(surface.clientWidth-6,360)),gutter=width<560?10:24;
 // Fit only the closed stack to the initial viewport. Expanded text and controls
 // stay at reading size, and the camera stays unchanged when a branch opens.
 const gap=surface.clientHeight<680?3:9;
/*@site*/ const size=Math.min(1,width/495,Math.max(.69,((surface.clientHeight-20)/order.length-gap)/98));
/*@classic: const size=Math.min(1,width/460,Math.max(.69,((surface.clientHeight-20)/order.length-gap)/98));
@end*/ let height=0,radius=230*size,art='',lines='',prior=null;
 for(let id of order){
  let v=measureNode(rootNode(id),width-gutter*2,route);
  let top=height+23,y=v.expanded?top+v.above:height+49*size;
  let entry=v.expanded?height:y;
  if(prior!==null){
   lines+=path('M0 '+entry+'V'+prior,ink,1.5)+group(0,(prior+entry)/2,path('M-4 3L0 -2L4 3',ink,1.55))
  }
  scene.points.set(v.id,{x:0,y,v,parents:[],top:v.expanded?top:y-49*size});
  if(v.expanded){
   radius=Math.max(radius,v.w/2+gutter);
   let edge=v.w/2+gutter-2,bottom=top+v.h+12;
   lines+=wire('M0 '+(bottom+11)+'V'+bottom+'H'+(-edge)+'V'+y+'H'+(-v.w/2),blue,1.4)+
    path('M'+v.w/2+' '+(top+v.rows.at(-1).y)+'H'+edge+'V'+(top-12)+'H0V'+height,blue,1.4);
   art+=group(0,top,drawRegion(v,top,[],scene));prior=bottom+11;height=prior+15
  }else{
   art+=scaleAt(0,y,size,collapsed(id).replace('role="button"','role="button" aria-expanded="false"'));
   prior=y;height=y+49*size+gap
  }
 }
 scene.bounds={left:-radius,right:radius,height:height-gap};
 scene.art=lines+art;return scene
}
