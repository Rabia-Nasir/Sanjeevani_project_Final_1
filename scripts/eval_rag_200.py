"""
Batch 200-Question Evaluation Harness for Sanjeevani Book RAG (`bm25` vs `vector` vs `hybrid`).

Handles the user's CSV schema (`ID, Category, Question, Answer, Source_Reference`) as well as
lowercase JSON/JSONL/CSV (`question, expected_answer, expected_source`).

Crucial audit features:
  - Normalizes `sanjeevani-annual-yearbook-2025.pdf` <-> `sanjeevani-annual-yearbook-2025 - Copy.pdf`
  - Separately reports:
      (a) ALL questions (N=200)
      (b) IN-CORPUS questions (excluding sources not present in `book/`, e.g. "Emotions and Breast Cancer")
  - Reports Hit@1, Hit@3, Recall@K, MRR, Retrieved-Context Token Recall (how much of the gold answer
    actually exists inside the top-K retrieved chunks), Extractive Answer Token-F1, Abstention rate,
    Latency, and Per-Category / Per-Source breakdowns.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sanjeevani.rag.hybrid_index import BookHybridRAG, _tokenize_bm25


def _load_questions(path: Path) -> List[Dict[str, Any]]:
    ext = path.suffix.lower()
    if ext == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    if ext == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        for k in ("questions", "items", "data"):
            if k in data and isinstance(data[k], list):
                return data[k]
    return list(data)


def _norm_source_key(name: str) -> str:
    s = (name or "").lower().strip()
    s = re.sub(r"\.pdf$", "", s)
    s = re.sub(r"\s*-\s*copy$", "", s)
    s = re.sub(r"_compressed$", "", s)
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def _source_matches(passage: Dict[str, Any], expected_src: str) -> bool:
    ek = _norm_source_key(expected_src)
    if not ek:
        return False
    pk = _norm_source_key(passage.get("source_file", ""))
    tk = _norm_source_key(passage.get("doc_title", ""))
    return ek == pk or ek in pk or pk in ek or (len(ek) >= 12 and (ek in tk or tk in ek))


def _norm_tokens(text: str) -> List[str]:
    return _tokenize_bm25(text or "")


def _strip_answer_boilerplate(text: str) -> str:
    """Removes UI header, inline citation tags, bullets, and Sources footer for fair F1 scoring."""
    s = (text or "").strip()
    s = re.sub(r"^Based on the Sanjeevani reference documents:\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\n*\*\*Sources:\*\*.*$", "", s, flags=re.IGNORECASE | re.DOTALL)
    s = re.sub(r"\*\(\[[^\]]*\]\)\*", "", s)
    s = re.sub(r"\*\*\[[^\]]*\]\*\*", "", s)
    s = re.sub(r"(?m)^\s*-\s+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _token_f1(pred: str, gold: str) -> float:
    p_toks = _norm_tokens(pred)
    g_toks = _norm_tokens(gold)
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return (2 * prec * rec) / (prec + rec)


def _keyword_recall(context: str, gold: str) -> float:
    g_set = set(_norm_tokens(gold))
    if not g_set:
        return 0.0
    c_set = set(_norm_tokens(context))
    return len(g_set & c_set) / len(g_set)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BM25 vs Vector vs Hybrid RAG on 200 Q&A CSV/JSON")
    parser.add_argument("--input", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out-dir", default="artifacts_rag")
    args = parser.parse_args()

    q_path = Path(args.input)
    rows = _load_questions(q_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rag = BookHybridRAG(load_encoder_eager=True)
    indexed_keys = {_norm_source_key(c["source_file"]) for c in rag.chunks}

    # Audit CSV vs book/ corpus before running retrieval
    src_counts = Counter()
    missing_sources = Counter()
    for r in rows:
        src = str(r.get("Source_Reference") or r.get("expected_source") or r.get("source") or "").strip()
        src_counts[src] += 1
        ek = _norm_source_key(src)
        if src and not any(ek == ik or ek in ik or ik in ek for ik in indexed_keys):
            missing_sources[src] += 1

    modes = ["bm25", "vector", "hybrid", "hybrid_rerank"]
    summary: Dict[str, Any] = {
        "input_file": str(q_path),
        "total_questions": len(rows),
        "top_k": args.top_k,
        "corpus_chunks": len(rag.chunks),
        "embedding_model": rag.encoder_model_name,
        "reranker_model": rag.reranker_model_name,
        "source_distribution": dict(src_counts.most_common()),
        "sources_missing_from_book_folder": dict(missing_sources),
        "in_corpus_count": len(rows) - sum(missing_sources.values()),
        "modes_all_questions": {},
        "modes_in_corpus_only": {},
        "category_breakdown_hybrid_in_corpus": {},
    }
    detailed: Dict[str, List[Dict[str, Any]]] = {}

    for mode in modes:
        stats = {
            "all": defaultdict(list),
            "in_corpus": defaultdict(list),
        }
        cat_hits = defaultdict(list)
        cat_mrr = defaultdict(list)
        cat_ctx_rec = defaultdict(list)
        per_q: List[Dict[str, Any]] = []

        for idx, row in enumerate(rows, start=1):
            qid = str(row.get("ID") or f"Q-{idx:03d}")
            cat = str(row.get("Category") or "Uncategorized")
            q = str(row.get("Question") or row.get("question") or row.get("query") or "").strip()
            exp_ans = str(row.get("Answer") or row.get("expected_answer") or row.get("answer") or "").strip()
            exp_src = str(row.get("Source_Reference") or row.get("expected_source") or row.get("source") or "").strip()
            if not q:
                continue

            ek = _norm_source_key(exp_src)
            in_corpus = bool(exp_src) and any(ek == ik or ek in ik or ik in ek for ik in indexed_keys)

            if mode == "hybrid_rerank":
                out = rag.chat(q, mode="hybrid", top_k=args.top_k, use_reranker=True, use_llm=False)
            elif mode == "hybrid":
                out = rag.chat(q, mode="hybrid", top_k=args.top_k, use_reranker=False, use_llm=False)
            else:
                out = rag.chat(q, mode=mode, top_k=args.top_k, use_reranker=False, use_llm=False)
            passages = out["passages"]
            lat = float(out["retrieval_meta"].get("latency_ms", 0.0))
            abstained = bool(out["abstained"])

            hit_rank = 0
            for r_i, p in enumerate(passages, start=1):
                if _source_matches(p, exp_src):
                    hit_rank = r_i
                    break

            ctx_text = " ".join(p.get("text", "") for p in passages)
            ctx_kw_rec = _keyword_recall(ctx_text, exp_ans)
            clean_ans = _strip_answer_boilerplate(out["answer"])
            ans_f1 = _token_f1(clean_ans, exp_ans)
            ans_kw_rec = _keyword_recall(clean_ans, exp_ans)

            # Record metrics in both "all" and (if applicable) "in_corpus"
            buckets = ["all", "in_corpus"] if in_corpus else ["all"]
            for b in buckets:
                stats[b]["hit1"].append(1.0 if hit_rank == 1 else 0.0)
                stats[b]["hit3"].append(1.0 if 1 <= hit_rank <= 3 else 0.0)
                stats[b]["hitk"].append(1.0 if 1 <= hit_rank <= args.top_k else 0.0)
                stats[b]["rr"].append(1.0 / hit_rank if hit_rank > 0 else 0.0)
                stats[b]["ctx_kw_rec"].append(ctx_kw_rec)
                stats[b]["ans_f1"].append(ans_f1)
                stats[b]["ans_kw_rec"].append(ans_kw_rec)
                stats[b]["abstain"].append(1.0 if abstained else 0.0)
                stats[b]["lat"].append(lat)

            if mode == "hybrid_rerank" and in_corpus:
                cat_hits[cat].append(1.0 if 1 <= hit_rank <= args.top_k else 0.0)
                cat_mrr[cat].append(1.0 / hit_rank if hit_rank > 0 else 0.0)
                cat_ctx_rec[cat].append(ctx_kw_rec)

            per_q.append({
                "id": qid,
                "category": cat,
                "question": q,
                "expected_source": exp_src,
                "in_corpus": in_corpus,
                "abstained": abstained,
                "hit_rank": hit_rank,
                "top_source": f"{passages[0]['source_file']} ({passages[0]['page_range']})" if passages else None,
                "top_vector_score": passages[0]["vector_score"] if passages else None,
                "top_bm25_score": passages[0]["bm25_score"] if passages else None,
                "context_kw_recall": round(ctx_kw_rec, 4),
                "answer_token_f1": round(ans_f1, 4),
                "answer_kw_recall": round(ans_kw_rec, 4),
            })

        def _agg(d: Dict[str, List[float]]) -> Dict[str, Any]:
            avg = lambda k: round(sum(d[k]) / max(1, len(d[k])), 4)
            return {
                "n": len(d["hit1"]),
                "hit_at_1": avg("hit1"),
                "hit_at_3": avg("hit3"),
                f"recall_at_{args.top_k}": avg("hitk"),
                "mrr": avg("rr"),
                "context_kw_recall": avg("ctx_kw_rec"),
                "answer_token_f1": avg("ans_f1"),
                "answer_kw_recall": avg("ans_kw_rec"),
                "abstain_count": int(sum(d["abstain"])),
                "abstain_rate": avg("abstain"),
                "avg_latency_ms": round(sum(d["lat"]) / max(1, len(d["lat"])), 2),
            }

        summary["modes_all_questions"][mode] = _agg(stats["all"])
        summary["modes_in_corpus_only"][mode] = _agg(stats["in_corpus"])
        detailed[mode] = per_q

        if mode == "hybrid_rerank":
            for cat in sorted(cat_hits.keys()):
                summary["category_breakdown_hybrid_in_corpus"][cat] = {
                    "n": len(cat_hits[cat]),
                    f"recall_at_{args.top_k}": round(sum(cat_hits[cat]) / len(cat_hits[cat]), 4),
                    "mrr": round(sum(cat_mrr[cat]) / len(cat_mrr[cat]), 4),
                    "context_kw_recall": round(sum(cat_ctx_rec[cat]) / len(cat_ctx_rec[cat]), 4),
                }

    (out_dir / "rag_200_results.json").write_text(
        json.dumps({"summary": summary, "details": detailed}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Markdown report
    doc_count = len({c["source_file"] for c in rag.chunks})
    lines = [
        f"# Sanjeevani RAG Evaluation Report (N={len(rows)})",
        "",
        f"- **Dataset:** `{q_path}` (`{len(rows)}` questions; **`{summary['in_corpus_count']}` in-corpus**, `{sum(missing_sources.values())}` citing missing source)",
        f"- **Index:** `{len(rag.chunks)}` chunks from {doc_count} sources (`{rag.encoder_model_name}`, reranker=`{rag.reranker_model_name}`)",
        f"- **Missing sources cited by CSV:** `{dict(missing_sources)}`",
        "",
        "## 1. In-Corpus Questions Only (Fair Retrieval Benchmark)",
        "",
        f"| Mode | N | Hit@1 | Hit@3 | Recall@{args.top_k} | MRR | Ctx KW Recall | Ans F1 | Ans KW Recall | Abstains | Latency (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in modes:
        r = summary["modes_in_corpus_only"][m]
        lines.append(
            f"| `{m}` | {r['n']} | {r['hit_at_1']:.4f} | {r['hit_at_3']:.4f} | {r[f'recall_at_{args.top_k}']:.4f} | "
            f"{r['mrr']:.4f} | {r['context_kw_recall']:.4f} | {r['answer_token_f1']:.4f} | {r['answer_kw_recall']:.4f} | "
            f"{r['abstain_count']} | {r['avg_latency_ms']:.1f} |"
        )

    lines.extend([
        "",
        f"## 2. All Questions (N={len(rows)})",
        "",
        f"| Mode | N | Hit@1 | Hit@3 | Recall@{args.top_k} | MRR | Ctx KW Recall | Ans F1 | Abstains |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for m in modes:
        r = summary["modes_all_questions"][m]
        lines.append(
            f"| `{m}` | {r['n']} | {r['hit_at_1']:.4f} | {r['hit_at_3']:.4f} | {r[f'recall_at_{args.top_k}']:.4f} | "
            f"{r['mrr']:.4f} | {r['context_kw_recall']:.4f} | {r['answer_token_f1']:.4f} | {r['abstain_count']} |"
        )

    lines.extend([
        "",
        "## 3. Hybrid + Reranker Per-Category Breakdown (In-Corpus Only)",
        "",
        f"| Category | N | Recall@{args.top_k} | MRR | Context KW Recall |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for cat, cr in summary["category_breakdown_hybrid_in_corpus"].items():
        lines.append(f"| {cat} | {cr['n']} | {cr[f'recall_at_{args.top_k}']:.4f} | {cr['mrr']:.4f} | {cr['context_kw_recall']:.4f} |")

    (out_dir / "rag_200_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
