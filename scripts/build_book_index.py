"""
Build the BM25 + Dense Vector index from all non-internal PDFs in `book/`.

Usage:
    python scripts/build_book_index.py
    python scripts/build_book_index.py --model sentence-transformers/all-MiniLM-L6-v2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sanjeevani.rag.hybrid_index import DEFAULT_EMBED_MODEL, build_book_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Build BM25 + Vector RAG index from book/ PDFs")
    parser.add_argument("--model", default=DEFAULT_EMBED_MODEL, help="SentenceTransformer model ID")
    parser.add_argument("--target-words", type=int, default=215)
    parser.add_argument("--overlap-words", type=int, default=40)
    parser.add_argument("--no-ocr", action="store_true", help="Disable RapidOCR fallback on low-text PDF pages")
    parser.add_argument("--no-kb-programs", action="store_true", help="Skip indexing sanjeevani_kb.json 14 program cards")
    parser.add_argument("--no-website", action="store_true", help="Skip indexing crawled sanjeevani-lifebeyondcancer.com pages")
    args = parser.parse_args()

    meta = build_book_index(
        embed_model_name=args.model,
        target_words=args.target_words,
        overlap_words=args.overlap_words,
        use_ocr=not args.no_ocr,
        include_kb_programs=not args.no_kb_programs,
        include_website_pages=not args.no_website,
    )
    print("=================================================================")
    print("BOOK HYBRID RAG INDEX BUILT SUCCESSFULLY")
    print("=================================================================")
    print(f"Chunker         : {meta.get('chunker')}")
    print(f"Embedding Model : {meta['embedding_model']} (dim={meta['embedding_dim']})")
    print(
        f"Documents       : {meta['total_documents']} PDFs + {meta.get('program_catalog_entries', 0)} KB program cards "
        f"+ {meta.get('website_pages_indexed', 0)} website pages ({meta.get('website_chunks', 0)} chunks)"
    )
    print(f"OCR Pages Used  : {meta.get('total_ocr_pages', 0)} (ocr_enabled={meta.get('ocr_enabled')})")
    print(f"Total Chunks    : {meta['total_chunks']}")
    print(f"Excluded Files  : {meta['excluded_files']}")
    print("\nPer-Document Stats:")
    for d in meta["documents"]:
        print(
            f"  - {d['doc_title'][:50]:50s} | "
            f"pages={d['indexed_pages']:3d}/{d['total_pages']:3d} "
            f"(ocr={d.get('ocr_pages', 0):2d}, skip={d['skipped_low_text_pages']:2d}) | chunks={d['chunks']:3d}"
        )


if __name__ == "__main__":
    main()
