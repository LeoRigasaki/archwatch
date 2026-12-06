# NX-AI/xLSTM-7b

Commit `9dc507bd0939cf372a4a4f667335651d8e49dddb`. Code: github NX-AI/xlstm@6f0dea275c.
- Flag: code from NX-AI/xlstm at 6f0dea275c (2024-12-10T23:00:26Z), the last commit before the Hub release (2024-12-11T01:41:04+00:00); not the model repository's own files

| Field | Value | Verdict | Model | Cited lines | Problems |
|---|---|---|---|---|---|
| num_layers | `32` | review | gemini-3.8-flash | model.py:194-196 | code was not read at the model's own revision (see flags); capped at review |
| hidden_size | `4096` | review | gemini-3.8-flash | model.py:118-118 | cited module embedding maps to no tensor in the headers; code was not read at the model's own revision (see flags); capped at review |
| vocab_size | `50304` | review | gemini-3.8-flash | model.py:118-118 | cited module embedding maps to no tensor in the headers; code was not read at the model's own revision (see flags); capped at review |
| mixer_type | `"mLSTM"` | review | gemini-3.8-flash | model.py:194-196 | code was not read at the model's own revision (see flags); capped at review |
| activation | `"silu"` | review | gemini-3.8-flash | model.py:266-266 | code was not read at the model's own revision (see flags); capped at review |
| normalization_type | `"RMSNorm"` | review | gemini-3.8-flash | model.py:459-465 | code was not read at the model's own revision (see flags); capped at review |
| tied_embeddings | `false` | review | gemini-3.8-flash | model.py:118-124 | code was not read at the model's own revision (see flags); capped at review |

Field decisions:

- activation: **review**  (failed a check or conflicts)
- hidden_size: **review**  (failed a check or conflicts)
- mixer_type: **review**  (failed a check or conflicts)
- normalization_type: **review**  (failed a check or conflicts)
- num_layers: **review**  (failed a check or conflicts)
- tied_embeddings: **review**  (failed a check or conflicts)
- vocab_size: **review**  (failed a check or conflicts)
