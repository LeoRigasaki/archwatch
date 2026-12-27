const dock=host.ownerDocument.createElement('aside'),space=host.ownerDocument.createElement('div')
space.id='workbench';dock.id='learn';surface.before(space);space.append(surface,dock)
const sheet=host.ownerDocument.createElement('style')
sheet.textContent=`
#workbench{display:flex;min-height:0;flex:1 1 0}
#map{min-width:0;min-height:0;flex:1 1 0}
#learn{width:clamp(330px,33%,430px);border-left:1px solid #deded9;overflow:auto;padding:20px;background:#fffefa;font-size:14px;line-height:1.45;color:#203555}
#learn h2{font:normal 26px Georgia;margin:0 0 8px;color:#16191f}
#learn summary{cursor:pointer;font-weight:600;color:#164fd7}
#learn .demo{position:static;width:100%!important;height:auto!important;padding:12px 0;border:0;background:none;gap:12px;grid-template-rows:auto}
#learn .demoTitle{flex-wrap:wrap;gap:8px}
#learn .record{max-height:260px}
#learn .recipe{margin:18px 0}
#learn .recipe b{display:flex;justify-content:space-between;border-bottom:1px solid #e2e6ed;padding-bottom:6px}
#learn .recipe button{display:flex;width:100%;justify-content:flex-start;text-align:left;gap:10px;padding:6px;color:#173358;border-radius:9px;min-height:42px}
#learn .recipe button:hover,#learn .here{background:#edf2ff}
#learn .recipe svg{width:46px;height:36px;overflow:visible;flex:none}
#learn small{display:block;color:#5b6d87;font-size:12px}
#learn .recipe button span{flex:1}
#learn .strip{display:flex;gap:2px;margin:14px 0}
#learn .strip i{height:25px;flex:1;border-radius:2px}
#learn .back{color:#114bed;font-size:13px;margin-bottom:8px}
@media(max-width:820px){
#workbench{flex-direction:column}
#learn{width:100%;flex:none;max-height:43%;border:0;border-top:1px solid #ccd4e4;padding:11px 15px}
#learn summary{position:sticky;top:-11px;background:#fffefa;padding:8px 0;z-index:2}
#learn .strip{margin:8px 0}#learn .strip i{height:12px}
#learn h2{font-size:21px}
#canvas{height:max(430px,calc(100svh - 246px))}
}`
document.append(sheet)
