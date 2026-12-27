function numbered(){return ['deepseek-ai/DeepSeek-R1','moonshotai/Kimi-K2-Base'].includes(rec.id)}
sheet.textContent+=`
#learn[hidden]{display:none!important}
#learn .demo .graphic svg{max-width:100%}
#learn .demo input{min-width:0}
#learn .demoTitle .nav{flex-wrap:wrap}
#learn .back{min-height:36px}
@media(max-width:820px){
#learn{padding:0;max-height:none;overflow:hidden}
#learn summary{position:static;padding:12px 16px;touch-action:manipulation}
#learn .inside{padding:4px 14px 16px;max-height:clamp(170px,34svh,350px);overflow:auto;overscroll-behavior:contain}
#canvas:not(.big){height:max(400px,calc(100svh - 235px))}
}`
host.ownerDocument.defaultView.matchMedia('(max-width:820px)').addEventListener('change',()=>{if(scene)study()})
function study(){
 const phone=host.ownerDocument.defaultView.innerWidth<=820
 const ds=[...scene.examples.values()],ex=ds.find(a=>a.item.id===trailKey||a.parent===trailKey)||ds.at(-1)
 dock.hidden=!ex
 dock.replaceChildren()
 if(!ex)return
 const body='<div class="inside"><button class="back">Close example ×</button>'+exampleMarkup(ex)+'</div>'
 dock.innerHTML=phone?'<details open><summary>'+esc(ex.item.label)+' · Example</summary>'+body+'</details>':body
 dock.scrollTop=0
 dock.querySelector('.back').onclick=()=>activate(ex.parent)
}
