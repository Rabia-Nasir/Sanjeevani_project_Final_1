# Sanjeevani RAG Evaluation Report (N=187)

- **Dataset:** `data\eval\sanjeevani_qa_200.csv` (`187` questions; **`187` in-corpus**, `0` citing missing source)
- **Index:** `542` chunks from 9 sources (`local:bge-small-en-v1.5`, reranker=`local:ms-marco-MiniLM-L-6-v2`)
- **Missing sources cited by CSV:** `{}`

## 1. In-Corpus Questions Only (Fair Retrieval Benchmark)

| Mode | N | Hit@1 | Hit@3 | Recall@5 | MRR | Ctx KW Recall | Ans F1 | Ans KW Recall | Abstains | Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 187 | 0.6791 | 0.8021 | 0.8663 | 0.7471 | 0.5981 | 0.1308 | 0.2832 | 12 | 1.8 |
| `vector` | 187 | 0.6203 | 0.7540 | 0.7861 | 0.6875 | 0.5628 | 0.1309 | 0.2708 | 1 | 33.8 |
| `hybrid` | 187 | 0.6791 | 0.8021 | 0.8770 | 0.7488 | 0.6051 | 0.1376 | 0.2888 | 0 | 34.0 |
| `hybrid_rerank` | 187 | 0.6524 | 0.7861 | 0.8717 | 0.7340 | 0.6021 | 0.1425 | 0.2959 | 1 | 919.8 |

## 2. All Questions (N=187)

| Mode | N | Hit@1 | Hit@3 | Recall@5 | MRR | Ctx KW Recall | Ans F1 | Abstains |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 187 | 0.6791 | 0.8021 | 0.8663 | 0.7471 | 0.5981 | 0.1308 | 12 |
| `vector` | 187 | 0.6203 | 0.7540 | 0.7861 | 0.6875 | 0.5628 | 0.1309 | 1 |
| `hybrid` | 187 | 0.6791 | 0.8021 | 0.8770 | 0.7488 | 0.6051 | 0.1376 | 0 |
| `hybrid_rerank` | 187 | 0.6524 | 0.7861 | 0.8717 | 0.7340 | 0.6021 | 0.1425 | 1 |

## 3. Hybrid + Reranker Per-Category Breakdown (In-Corpus Only)

| Category | N | Recall@5 | MRR | Context KW Recall |
| :--- | ---: | ---: | ---: | ---: |
| 1. Psychosocial Support & Emotional Coping | 17 | 0.8235 | 0.7059 | 0.4769 |
| 2. CanSahyogi & Hospital Navigation | 23 | 0.9130 | 0.7493 | 0.5364 |
| 3. Financial Aid & Govt Schemes | 24 | 0.9583 | 0.8750 | 0.7088 |
| 4. Nutrition & CanAhaar | 25 | 0.8000 | 0.5947 | 0.5546 |
| 5. Holistic Healing (Satori & Srjan) | 25 | 0.7600 | 0.5833 | 0.5836 |
| 6. Recurrence & Self-Care (Satori 2) | 25 | 0.9200 | 0.8380 | 0.5866 |
| 7. Survivorship, Youth & Caregivers | 24 | 0.9583 | 0.8090 | 0.7240 |
| 8. NGO Overview, Research & Support Services | 24 | 0.8333 | 0.7167 | 0.6098 |
