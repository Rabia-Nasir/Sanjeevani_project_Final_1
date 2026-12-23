"""Pure BM25 + Dense Vector + Hybrid (RRF) RAG over book/ PDFs."""

from sanjeevani.rag.hybrid_index import (
    DEFAULT_EMBED_MODEL,
    EXCLUDED_BOOK_FILES,
    BookHybridRAG,
    build_book_index,
    get_book_rag,
)

__all__ = [
    "DEFAULT_EMBED_MODEL",
    "EXCLUDED_BOOK_FILES",
    "BookHybridRAG",
    "build_book_index",
    "get_book_rag",
]
