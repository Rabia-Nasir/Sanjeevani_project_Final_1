"""Quick CLI smoke test comparing BM25 vs Vector vs Hybrid over book/ PDFs."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from sanjeevani.clinical.rag import get_rag_engine


def main() -> None:
    rag = get_rag_engine()
    st = rag.status()
    print(f"Index Ready: {st['ready']} | Vector: {st['vector_index_ready']} | Docs: {st['total_documents']} | Chunks: {st['total_chunks']}")
    print(f"Model: {st['embedding_model']} (dim={st['embedding_dim']})")
    print(f"Excluded: {st['excluded_files']}\n")

    queries = [
        "What is CanAhaar and how does it support cancer patients?",
        "How does the Srjan program impact wellbeing and coping in breast cancer patients?",
        "What psychosocial challenges do adolescents and young adults with cancer face?",
        "What did the Nirmala Niketan study find about psychosocial support?",
        "What are the ingredients for chocolate chip cookies?",
    ]
    for q in queries:
        print("=" * 72)
        print(f"QUERY: {q}")
        for mode in ("bm25", "vector", "hybrid"):
            out = rag.generate_grounded_answer(q, mode=mode, top_k=3)
            top_c = out["citations"][0] if out["citations"] else None
            src = f"{top_c['title']} ({top_c['page_range']})" if top_c else "none"
            print(
                f"  [{mode:6s}] abstained={str(out['abstained']):5s} | "
                f"lat={out['retrieval_meta']['latency_ms']:6.1f}ms | top={src}"
            )
        hyb = rag.generate_grounded_answer(q, mode="hybrid", top_k=3)
        print("  HYBRID ANSWER:", hyb["answer"][:260].replace("\n", " "))


if __name__ == "__main__":
    main()
