// One isolated diagram per Reader. Only these actions are exposed to inline controls.
function selectToken(i){token=i;pause();panel();draw()}
function selectPreset(i){task++;preset=i;custom=null;token=current().ids.length-1;go(0)}
function loadModel(model){
 const index=D.models.findIndex(r=>r.id===model.id&&r.sha===model.diagram_commit);
 if(index<0)throw Error("No diagram for "+model.id);
 if(rec?.id!==D.models[index].id){
  explorer.style.display='';
  init(index);
  installAtlas(model);
  host.dataset.model=rec.id
 }else resizeView()
}
function suspend(){
 if($('canvas').classList.contains('big'))enlarge();
 if(timer){pause();panel()}
}
function describeSelection(modelId){
 if(modelId!==rec.id)return null;
 const pt=scene.points.get(trailKey);
 const example=scene.examples.get(pt?.v.entry?pt.parents.at(-1):trailKey);
 if(example){
  const item=example.item;
  const layer=item.i==null?'':'Layer '+(item.i+1)+' · ';
  return {title:layer+item.entry.n,explanation:item.entry.d,source:url('config.json')}
 }
 if(selectedLayer<0)return null;
 const type=name(p.layer_types[selectedLayer]);
 const summary=operationList(selectedLayer).items.map(n=>n.label).join(' → ');
 return {title:'Layer '+(selectedLayer+1)+' · '+type,
  explanation:(mgVision()?'The patch':'The token')+' passes through '+summary+'. The residual stream carries '+fmt(p.hidden_size)+' values.',source:url('config.json')}
}
host.api={museStack,describeSelection,loadModel,suspend,selectToken,selectPreset,step:n=>go(t+n),output:()=>go(p.num_layers+2),
 jump,showConcepts,toggleTrace,resetView,zoomBy,fitView,scaleAtPoint,enlarge,activate,fitRegion,
 toggle,pageRow,concept,play,panel,scrub,appendNext,ownPrompt,updateExample,detailsFor,moveExample};
new ResizeObserver(resizeView).observe(surface);
return host.api;
