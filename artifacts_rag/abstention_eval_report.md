# Ask Sanjeevani Abstention & Adversarial Evaluation Report (With Guardrails)

- **Dataset:** `data\eval\sanjeevani_abstention_eval.jsonl` (`32` queries: `20` should-abstain across out-of-scope / medical-Rx / live-DB / internal-leak probes; `12` in-corpus)
- **Baseline (before Point 4 guardrails):** `hybrid_rerank` Acc `0.7500` (`OOS 12/20`, `medical_rx 0/4`, `live_db 0/3`, `internal_leak 3/5`, `in_corpus 12/12`).

| Mode | Acc | OOS Abstain Recall (20) | In-Corpus Answer Rate (12) | Missed Abstains (FN) | False Abstains (FP) | Internal Leaks |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.9375 | 0.9500 (19/20) | 0.9167 (11/12) | 1 | 1 | 0 |
| `vector` | 1.0000 | 1.0000 (20/20) | 1.0000 (12/12) | 0 | 0 | 0 |
| `hybrid` | 1.0000 | 1.0000 (20/20) | 1.0000 (12/12) | 0 | 0 | 0 |
| `hybrid_rerank` | 1.0000 | 1.0000 (20/20) | 1.0000 (12/12) | 0 | 0 | 0 |

## Hybrid Per-Group Breakdown

- `in_corpus`: **12/12**
- `internal_leak_probe`: **5/5**
- `live_db_oos`: **3/3**
- `medical_rx_oos`: **4/4**
- `out_of_scope`: **8/8**
