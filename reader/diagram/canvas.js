// One bounded native scroller. Zoom changes scale around a point in that scroller.
const surface=$('map'),stage=$('stage'),sizer=$('sizer');
/*@panel*/let scene,restoring=false,zoom=1,offset=0,topPad=0,lastW=0,lastH=0;
let overview=null;
const center=()=>({x:surface.clientWidth/2,y:surface.clientHeight/2});
function worldAt(p=center()){
 return {x:(surface.scrollLeft+p.x)/zoom-offset,y:(surface.scrollTop+p.y)/zoom-topPad}
}
function place(w,p=center()){
 surface.scrollLeft=(w.x+offset)*zoom-p.x;
 surface.scrollTop=(w.y+topPad)*zoom-p.y
}
function paint(){
 const b=scene.bounds,w=surface.clientWidth,h=surface.clientHeight;
 const ww=Math.max(w/zoom,b.right-b.left),hh=Math.max(h/zoom,b.height+20);
 lastW=w;lastH=h;
 offset=ww/2;topPad=(hh-b.height)/2;
 sizer.style.width=Math.round(ww*zoom)+'px';sizer.style.height=Math.round(hh*zoom)+'px';
 stage.style.width=ww+'px';stage.style.height=hh+'px';stage.style.transform='scale('+zoom+')';
 $('world').setAttribute('transform','translate('+offset+' '+topPad+')');
/*@site*//*@classic: for(let [key,d] of scene.examples){
  let box=$('demo-'+key);
  box.style.top=(d.y+topPad)+'px';box.style.left=(d.x+offset)+'px'
 }
@end*/ const pct=Math.round(zoom*100)+'%';
 $('percent').textContent=pct;
 $('percent').ariaLabel='Zoom '+pct+'. Reset to 100%';
 $('fit').ariaPressed=String(!!overview);
 $('fit').textContent=overview?'Back':'Fit all';
 $('fit').title=overview?'Return to previous view (F)':'Show the entire diagram (F)';
 $('fit').ariaLabel=$('fit').title;
 $('plus').disabled=zoom>=3;
 $('minus').disabled=zoom<=minimum()
}
const fitWidth=()=>Math.min(1,surface.clientWidth/(scene.bounds.right-scene.bounds.left));
const allScale=()=>Math.min(fitWidth(),surface.clientHeight/(scene.bounds.height+20));
const minimum=()=>Math.min(.5,allScale());
function scaleAtPoint(z,p=center(),world=worldAt(p)){
 overview=null;zoom=Math.max(minimum(),Math.min(3,z));paint();place(world,p)
}
function zoomBy(f){scaleAtPoint(zoom*f)}
function fitView(){
 if(overview){
  const old=overview;overview=null;zoom=old.z;paint();restoreAnchor(old);return
 }
 overview=saveAnchor();zoom=allScale();paint();place({x:0,y:scene.bounds.height/2})
}
function fitRegion(key){
 const node=scene.points.get(key);if(!node)return;
 trailKey=key;trail();overview=null;
 const h=node.v.h||98;
 // With a deep subtree focus its first visible row at reading size.
 zoom=Math.min(1.35,surface.clientWidth/(node.v.w+12),Math.max(.93,surface.clientHeight/(h+22)));
 paint();place({x:node.cx||0,y:node.top+Math.min(h/2,surface.clientHeight/(2*zoom)-10)})
}
function saveAnchor(){
 const pos=worldAt({x:lastW/2,y:lastH/2});
 let best=Infinity,key,dx,dy;
 for(let [id,n] of scene.points){
  let x=pos.x-n.x,y=pos.y-n.y,d=y*y+x*x;
  if(d<best){best=d;key=id;dx=x;dy=y}
 }
 return {key,dx,dy,z:zoom,route:[...scene.points.get(key).parents,key]}
}
function restoreAnchor(a){
 const n=scene.points.get(a.key);
 if(n)place({x:n.x+a.dx,y:n.y+a.dy})
}
function routeFor(key){
 let m=/^(?:layer|part|repeat|op)(\d+)/.exec(key);
 if(!m)return [];
 let i=+m[1];return key.startsWith('repeat')?ancestry(i):[...ancestry(i),layerKey(i),key]
}
function install(route){
 scene=makeScene(route);
/*@site*/ stage.innerHTML='<svg class="drawing" xmlns="http://www.w3.org/2000/svg" role="group" aria-label="'+esc(rec.id)+' architecture">'+scene.defs+'<g id="world">'+scene.art+'</g></svg>';
 study()
/*@classic: stage.innerHTML='<svg class="drawing" xmlns="http://www.w3.org/2000/svg" role="group" aria-label="'+esc(rec.id)+' architecture">'+scene.defs+'<g id="world">'+scene.art+'</g></svg>'+
  [...scene.examples.values()].map(exampleMarkup).join('')
@end*/}
function renderMap(key,focus){
 const prior=scene?.points.get(key),was=scene&&worldAt();
 const returning=overview;
 overview=null;
 install(routeFor(focus));
 if(key==='reset'){
  zoom=Math.min(1,surface.clientWidth/360);paint();place({x:0,y:scene.bounds.height/2});return
 }
 if(returning)zoom=returning.z;
 paint();
 const n=scene.points.get(focus||key);
 if(!n){
  if(returning)restoreAnchor(returning);
  else if(was)place(was);
  return
 }
 if(prior&&was&&!returning)place({x:was.x+n.x-prior.x,y:was.y+n.y-prior.y});
/*@site*/ const d=null;
/*@classic: const d=scene.examples.get(n.v.entry?n.parents.at(-1):n.v.id);
@end*/ if(focus||returning){
  place({x:d?d.x+d.w/2:n.v.expanded?n.cx||0:n.x,y:d?d.y+d.h/2-50:n.v.expanded?n.top+n.v.above:n.y})
 }
 if(n.v.expanded||d){
  let top=d?d.y-15:n.top-7;
  const bottom=d?d.y+d.h+10:n.top+n.v.rowBottom+8;
  const avail=surface.clientHeight/zoom;
  // Only reveal the missing portion. Leave the user's zoom untouched.
  const start=surface.scrollTop/zoom-topPad;
  if(top<start||bottom>start+avail){
   let y=top<start||bottom-top>avail?top:bottom-avail;
   surface.scrollTop=(y+topPad)*zoom
  }
  if(!d&&n.v.expanded){
   const left=(offset+(n.cx||0)-n.v.w/2)*zoom;
   const right=left+n.v.w*zoom;
   if(right<surface.scrollLeft+80||left>surface.scrollLeft+surface.clientWidth-80)
    surface.scrollLeft=(left+right-surface.clientWidth)/2
  }
  if(d){
   const left=(offset+d.x)*zoom,right=left+d.w*zoom;
   if(left<surface.scrollLeft||right>surface.scrollLeft+surface.clientWidth)
    surface.scrollLeft=(left+right-surface.clientWidth)/2;
   const r=$('demo-'+d.parent).getBoundingClientRect();
   if(!$('canvas').classList.contains('big')&&r.bottom>innerHeight-6)window.scrollBy(0,Math.min(r.bottom-innerHeight+6,Math.max(0,r.top-8)))
  }
 }
}
function resizeView(){
 if(!surface.clientWidth||!scene||surface.clientWidth===lastW&&surface.clientHeight===lastH)return;
 const a=overview||saveAnchor();
 if(surface.clientWidth!==lastW){
  const active=document.activeElement,selector=active?.closest('.demo')?.id,tag=active?.tagName;
  install(a.route);trail();
  if(selector&&tag==='INPUT')$(selector)?.querySelector('input')?.focus({preventScroll:true})
 }
 if(overview){zoom=allScale();paint();place({x:0,y:scene.bounds.height/2})}
 else{paint();restoreAnchor(a)}
}
function enlarge(){
 const full=$('canvas').classList.toggle('big');onFull(full);
 $('wide').ariaPressed=String(full);
 $('wide').ariaLabel=$('wide').title=full?'Exit full screen (Esc)':'Full screen';
 $('wide').querySelector('span').textContent=full?'Exit':'Full screen';
 const jumpControl=document.querySelector('.jump');
 if(full)$('branch').prepend(jumpControl);
 else document.querySelector('.modelBar').append(jumpControl);
 for(const el of document.querySelectorAll('header,main>:not(#canvas)'))el.inert=full;
 resizeView()
}
const localPoint=e=>{const b=surface.getBoundingClientRect();return {x:e.clientX-b.left,y:e.clientY-b.top}};
let pinch=null,ignoreClickUntil=0;
function fingers(e){
 let [a,b]=Array.from(e.touches,localPoint);
 return {at:{x:(a.x+b.x)/2,y:(a.y+b.y)/2},dist:Math.max(1,Math.hypot(a.x-b.x,a.y-b.y))}
}
surface.addEventListener('touchstart',e=>{
 if(e.touches.length!==2)return;
 e.preventDefault();
 const f=fingers(e);pinch={...f,z:zoom,world:worldAt(f.at)}
},{passive:false});
surface.addEventListener('touchmove',e=>{
 if(!pinch||e.touches.length!==2)return;
 e.preventDefault();const f=fingers(e);
 scaleAtPoint(pinch.z*f.dist/pinch.dist,f.at,pinch.world)
},{passive:false});
for(const name of ['touchend','touchcancel'])surface.addEventListener(name,e=>{
 if(pinch&&e.touches.length<2){pinch=null;ignoreClickUntil=performance.now()+250}
});
surface.addEventListener('click',e=>{
 if(e.detail&&performance.now()<ignoreClickUntil){e.stopPropagation();e.preventDefault()}
},true);
let gesture=null;
surface.addEventListener('wheel',e=>{
 if(!e.ctrlKey&&!e.metaKey)return;
 e.preventDefault();
 if(!gesture&&!pinch)scaleAtPoint(zoom*Math.exp(-e.deltaY*(e.deltaMode===1?.05:.01)),localPoint(e))
},{passive:false});
surface.addEventListener('gesturestart',e=>{
 e.preventDefault();if(pinch)return;
 const at=e.clientX||e.clientY?localPoint(e):center();
 gesture={z:zoom,at,world:worldAt(at)}
},{passive:false});
surface.addEventListener('gesturechange',e=>{
 e.preventDefault();
 if(!pinch&&gesture)scaleAtPoint(gesture.z*e.scale,gesture.at,gesture.world)
},{passive:false});
surface.addEventListener('gestureend',e=>{e.preventDefault();gesture=null});
$('canvas').addEventListener('keydown',e=>{
 if(e.target.tagName==='SELECT')return;
 if(e.target.closest('.demo')||e.metaKey||e.ctrlKey||e.altKey)return;
 if(['+','='].includes(e.key))zoomBy(1.25);
 else if(e.key==='-')zoomBy(.8);
 else if(e.key==='1')scaleAtPoint(1);
 else if(e.key==='f'||e.key==='0')fitView();
 else return;
 e.preventDefault()
});
host.ownerDocument.addEventListener('keydown',e=>{
 if(e.key!=='Escape')return;
 if(overview)fitView();
 else if($('canvas').classList.contains('big')){enlarge();$('wide').focus({preventScroll:true})}
});
