# Ask Sanjeevani Point 1 & Point 2 — Controlled Retrieval Ablation (`N=187`)

Measured on `data/eval/sanjeevani_qa_200.csv` (`187` in-corpus questions, PDF-filename gold labels).

| Index / Chunker | Mode | Hit@1 | Hit@3 | Recall@5 | MRR | Ans F1 | Avg Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sliding_window_v1` (8 PDFs, 558 chunks, no OCR) | `hybrid` (RRF) | 0.7112 | 0.8396 | **0.8930** | 0.7779 | 0.1408 | 49.5 |
| `sliding_window_v1` (8 PDFs, 558 chunks, no OCR) | `hybrid + CE` (`rerank_k=12`) | **0.7380** | **0.8449** | 0.8770 | **0.7915** | **0.1450** | 1012.0 |
| `heading_paragraph_v2 + OCR` (PDF-only, 528 chunks) | `hybrid` (RRF) | 0.7166 | 0.8182 | 0.8877 | 0.7718 | — | — |
| `heading_paragraph_v2 + OCR` (PDF-only, 528 chunks) | `hybrid + CE (w=0.0)` | 0.7166 | 0.8075 | 0.8824 | 0.7726 | — | — |
| `heading_paragraph_v2 + OCR` (PDF-only, 528 chunks) | `hybrid + CE (w=0.35)` | 0.7166 | 0.8235 | 0.8717 | 0.7665 | — | — |
| `heading_paragraph_v2 + OCR + 14 KB cards` (542 chunks) | `hybrid` (RRF) | 0.6791 | 0.8021 | 0.8770 | 0.7488 | 0.1376 | 34.0 |
| `heading_paragraph_v2 + OCR + 14 KB cards` (542 chunks) | `hybrid + CE` | 0.6524 | 0.7861 | 0.8717 | 0.7340 | 0.1425 | 919.8 |

**Key takeaway:** Adding the 14 `sanjeevani_kb.json` program cards improved real-world program eligibility/contact answering, but caused those concise cards to outrank the PDFs on **19 queries** under strict PDF-filename matching (`Hit@1` `0.7166 → 0.6524`). Meanwhile, RapidOCR recovered **18 low-text pages** (eliminating skipped pages in 6 of 8 PDFs and extracting pie-chart marital-status percentages and impact stats).
