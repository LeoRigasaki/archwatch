function icon(k,label=''){
 let a='',c=color(k)[3];
 if(label==='RoPE'){
  for(let j=0;j<3;j++)a+=group(j*31-31,0,'<ellipse rx="14" ry="24" fill="#e4edff" stroke="'+blue+'"/>'+path('M0 0L'+(12*Math.cos(j+.4))+' '+(-21*Math.sin(j+.4)),blue,2)+dot(0,0,2));
 }else if(label==='SiLU'||label==='GELU'){
  a=path('M-42 11H42M0 -35V30',faint)+path('M-42 12C-21 13 -15 24 0 11S28 -20 40 -35',blue,3)+dot(15,-5,4)
 }else if(k==='add'){
  a=dot(0,0,16,ink)+dot(0,0,14.6,paper)+path('M-7 0H7M0 -7V7',ink,2)
 }else if(k==='norm'){
  a=tile(0,16,49,8,pal)+arr(11,j=>path('M'+(-42+j*3.9)+' '+(-2+j*1.443)+'l41 -15.17',faint,.95))
 }else if(k==='embed'){
  a=arr(3,j=>block(-4+j*21,23-j*7.77,45,19,12,j===0?lapis:pal,3)+arr(5,u=>path('M'+(-8+j*21-u*8)+' '+(20-j*7.77-u*2.96)+'l14 -5.2',j?'#8d9ab2':'white',1)))
 }else if(k==='out'){
  a=arr(3,j=>tile(0,20-j*11,43,10,j===2?ice:pal))
 }else if(k==='gate'){
  a=tile(-26,0,19,20,teal)+tile(26,0,19,20,ice)+path('M-17 -12L0 -26L17 -12',blue,1.6)+dot(0,-26,11,blue)+txt(0,-21,'×',16,'white')
 }else if(k==='moe'||k===G||k===S&&label==='Sliding window'){
  a=arr(6,i=>arr(6,j=>{let on=k===S?i>=j&&i-j<3:[1,10,12,19,22,27,31].includes(i*6+j);return tile((i-j)*10,(i+j)*3.7-12-(on?8:0),9,10,on?lapis:k===S?ochre:pal)}))
 }else if(k===QD&&label==='Decay'){
  a=tile(0,23,48,6,pal)+arr(5,j=>tile((j-2)*18,6,9,34*Math.exp(-.48*j),j?teal:lapis))+
    path('M-36 -33Q-11 -8 34 -5l-6 -5m6 5-7 3',mint,2)
 }else if(k===QD&&label==='State read'){
  a=arr(4,i=>arr(4,j=>tile((i-j)*9-10,(i+j)*3.33+5,8,9,j===1?lapis:teal)))+
    path('M-9 -5Q8 -34 31 -18l-2 -7m2 7-7 1',blue,2)+arr(4,j=>tile(40-j*10,-3+j*3.7,9,7,ice))
 }else if(k===QD){
  a=tile(-6,24,43,6,pal)+arr(4,i=>arr(4,j=>{
   const h=[7,13,4,9,10,4,16,6,4,12,8,13,8,5,12,6][4*i+j];
   return tile(-6+(i-j)*10,(i+j)*3.7+1,9,h,h>11?lapis:teal)
  }))+path('M36 18Q63 -11 24 -24l8 -2m-8 2 4 8',mint,2.4)
 }else if(k===B||k===K||k===M){
  a=arr(4,i=>tile(0,22-i*11,38-i*3,8,i===3?lapis:c))+(k===M?'':path('M40 23q34 -36 -8 -48l7 -3m-7 3 4 7',mint,2.6))
 }else if(k==='ff'||k===F){
  a=tile(0,29,57,9,pal)+arr(3,i=>path('M'+(i*33-33)+' -8Q0 -43 0 -27',blue,1.5))+arr(3,i=>tile(i*32-32,i===1?9:2,19,19,i===1?ice:teal))
 }else if(k===C){
  let count=Math.min(9,p.short_conv_kernel||p.linear_attn_conv_kernel||p.mamba_conv_kernel||5);
  a=tile(0,27,58,8,pal)+arr(count,j=>{let x=(j-(count-1)/2)*97/(count-1),y=6+Math.sin(j*.95)*5;return path('M'+x+' '+y+'Q0 -39 0 -22',mint,1.2)+tile(x,y,7,15,j===count-1?lapis:teal)})+tile(0,-22,12,10,lapis)
 }else{
/*@site*/  const {ratio,h,q}=iconHeads(p,k,compactIcon);/*@classic:  let ratio=mgText()||globalKV(k)?16:Math.max(1,Math.min(4,Math.round(p.num_attention_heads/p.num_kv_heads)||2)),h=mgVision()?16:unified()&&k===S?kvCount(k):Math.min(4,kvCount(k)||4),q=h*ratio;@end*/
  a=tile(0,27,59,7,pal)+arr(q,j=>{let x=(j+.5)*106/q-53,y=(Math.floor(j/ratio)+.5)*106/h-53;
  return path('M'+x+' 10Q'+x+' -12 '+y+' -20',j<ratio?blue:faint,1.2)+tile(x,9,Math.min(10,49/q),12,j<ratio?lapis:pal)})+arr(h,j=>tile((j+.5)*106/h-53,-19,12,12,j?c:lapis))
 }
 return a
}
