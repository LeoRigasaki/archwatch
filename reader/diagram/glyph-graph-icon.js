icon=(base=>function(k,label=''){
 if(k!=='replace')return base(k,label);
 return '<g data-glyph="replace">'+arr(4,j=>tile(-33+22*j,14,9,9,j===1||j===2?ice:pal))+arr(2,j=>tile(-11+22*j,-22,9,9,lapis))+arr(2,j=>path('M'+(-11+22*j)+' -10V4',blue,1.6,'marker-end="url(#arrB)"'))+'</g>'
})(icon);
