"""
Sanjeevani Standalone Book RAG Engine.

Replaces the legacy TF-IDF retriever completely:
  - Uses BM25Okapi + Dense Vector Search (SentenceTransformers) + Hybrid RRF over `book/` PDFs.
  - Excludes internal project files (Affective_computing_draft1.pdf, CanSupport_AI_SRS.pdf).
  - Decoupled from EDS scoring, triage escalation, and external LLMs.
"""

from typing import Any, Dict, List, Optional

from sanjeevani.rag.hybrid_index import BookHybridRAG, get_book_rag


class SanjeevaniRAGEngine:
    """Thin facade around BookHybridRAG."""

    def __init__(self) -> None:
        self.retriever: BookHybridRAG = get_book_rag()

    def status(self) -> Dict[str, Any]:
        return self.retriever.status()

    def reload(self) -> Dict[str, Any]:
        return self.retriever.reload()

    def retrieve_passages(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        use_reranker: bool = True,
        doc_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        passages, _ = self.retriever.retrieve(
            query,
            top_k=top_k,
            mode=mode,
            use_reranker=use_reranker,
            doc_filter=doc_filter,
        )
        return passages

    def generate_grounded_answer(
        self,
        query: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        mode: str = "hybrid",
        top_k: int = 5,
        use_reranker: bool = True,
        use_llm: Optional[bool] = None,
        doc_filter: Optional[str] = None,
        emotion_hint: Optional[str] = None,
        retrieval_query: Optional[str] = None,
        reply_language: str = "en",
    ) -> Dict[str, Any]:
        return self.retriever.chat(
            query=query,
            mode=mode,
            top_k=top_k,
            history=conversation_history,
            use_reranker=use_reranker,
            use_llm=use_llm,
            doc_filter=doc_filter,
            emotion_hint=emotion_hint,
            retrieval_query=retrieval_query,
            reply_language=reply_language,
        )


_rag_engine_instance: Optional[SanjeevaniRAGEngine] = None


def get_rag_engine() -> SanjeevaniRAGEngine:
    global _rag_engine_instance
    if _rag_engine_instance is None:
        _rag_engine_instance = SanjeevaniRAGEngine()
    return _rag_engine_instance
