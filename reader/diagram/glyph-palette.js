const C='short_conv',A='full_attention',S='sliding_attention',M='full_attention_mla',K='kda_linear',B='mamba2',F='mlp',G='gated_dsa_mla';
const shade={green:['#e0f4eb','#a0d9c4','#105851',teal],blue:['#e6eeff','#adc3f6','#2148a3',ice],gold:['#fff0d9','#eec88d','#884313',ochre],rose:['#fce6ed','#edbbce','#8a3054',['#fff1f7','#f6b4d2','#d36296','#93245b']]};
const color=k=>shade[k===QD||k===C||k===K||k===B?'green':k===S||k==='window_attention'||k===F?'gold':k===G||k===M?'rose':'blue'];
