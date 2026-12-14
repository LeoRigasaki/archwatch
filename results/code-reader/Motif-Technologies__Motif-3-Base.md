# Motif-Technologies/Motif-3-Base

Commit `7f7531c7f2b0259b527477c72715ed1805dd95ce`. Code: repo.

| Field | Value | Verdict | Model | Cited lines | Problems |
|---|---|---|---|---|---|
| num_layers | `53` | verified | gemini-3.8-flash | modeling_motif.py:1313-1315 | none |
| hidden_size | `4096` | review | gemini-3.8-flash | modeling_motif.py:1059-1059 | the cited lines build no module that reaches the model's state dict |
| vocab_size | `220160` | verified | gemini-3.8-flash | modeling_motif.py:1312-1312 | none |
| context_length | `262144` | verified | gemini-3.8-flash | modeling_motif.py:319-319 | none |
| num_attention_heads | `80` | review | gemini-3.8-flash | modeling_motif.py:548-548 | no heads x head_dim check against the projection rows was possible |
| num_kv_heads | `16` | review | gemini-3.8-flash | modeling_motif.py:549-549 | no heads x head_dim check against the projection rows was possible |
| head_dim | `192` | review | gemini-3.8-flash | modeling_motif.py:550-550 | no heads x head_dim check against the projection rows was possible |
| v_head_dim | `128` | review | gemini-3.8-flash | modeling_motif.py:564-564 | the cited lines build no module that reaches the model's state dict |
| mla_q_lora_rank | `1024` | review | gemini-3.8-flash | modeling_motif.py:560-560 | the cited lines build no module that reaches the model's state dict |
| mla_kv_lora_rank | `512` | review | gemini-3.8-flash | modeling_motif.py:561-561 | the cited lines build no module that reaches the model's state dict |
| mla_qk_rope_head_dim | `64` | verified | gemini-3.8-flash | modeling_motif.py:562-562 | none |
| moe_num_experts | `384` | review | gemini-3.8-flash | modeling_motif.py:893-893 | the cited lines build no module that reaches the model's state dict |
| moe_active_experts | `8` | verified | gemini-3.8-flash | modeling_motif.py:959-959 | none |
| moe_shared_experts | `1` | review | gemini-3.8-flash | modeling_motif.py:974-977 | quote does not equal the cited lines |
| moe_expert_intermediate | `1280` | review | gemini-3.8-flash | modeling_motif.py:895-896 | the cited lines build no module that reaches the model's state dict |
| ffn_intermediate | `12288` | review | gemini-3.8-flash | modeling_motif.py:477-477 | the cited lines build no module that reaches the model's state dict |
| activation | `"poly_norm"` | verified | gemini-3.8-flash | modeling_motif.py:482-485 | none |
| normalization_type | `"RMSNorm"` | verified | gemini-3.8-flash | modeling_motif.py:1317-1318 | none |
| tied_embeddings | `false` | verified | gemini-3.8-flash | modeling_motif.py:1601-1602 | none |

Field decisions:

- activation: **verified** "poly_norm" (verified)
- context_length: **verified** 262144 (verified)
- ffn_intermediate: **review**  (failed a check or conflicts)
- head_dim: **review**  (failed a check or conflicts)
- hidden_size: **review**  (failed a check or conflicts)
- mla_kv_lora_rank: **review**  (failed a check or conflicts)
- mla_q_lora_rank: **review**  (failed a check or conflicts)
- mla_qk_rope_head_dim: **verified** 64 (verified)
- moe_active_experts: **verified** 8 (verified)
- moe_expert_intermediate: **review**  (failed a check or conflicts)
- moe_num_experts: **review**  (failed a check or conflicts)
- moe_shared_experts: **review**  (failed a check or conflicts)
- normalization_type: **verified** "RMSNorm" (verified)
- num_attention_heads: **review**  (failed a check or conflicts)
- num_kv_heads: **review**  (failed a check or conflicts)
- num_layers: **verified** 53 (verified)
- tied_embeddings: **verified** false (verified)
- v_head_dim: **review**  (failed a check or conflicts)
- vocab_size: **verified** 220160 (verified)
