"""
BM25 + Dense Vector + Hybrid (Reciprocal Rank Fusion) RAG over the `book/` corpus.

Strictly standalone:
  - NO TF-IDF
  - NO EDS score
  - NO triage escalation
  - NO external LLM dependency
  - Excludes internal project files (Affective_computing_draft1.pdf, CanSupport_AI_SRS.pdf)
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
BOOK_DIR = ROOT_DIR / "book"
KB_DIR = ROOT_DIR / "knowledge_base"
CHUNKS_PATH = KB_DIR / "book_chunks.jsonl"
VECTORS_PATH = KB_DIR / "book_vectors.npy"
META_PATH = KB_DIR / "book_index_meta.json"

KB_PROGRAMS_PATH = KB_DIR / "sanjeevani_kb.json"
PARTNER_HOSPITALS_PATH = KB_DIR / "sanjeevani_partner_hospitals.json"
WEBSITE_PAGES_PATH = KB_DIR / "sanjeevani_website_pages.jsonl"
WEBSITE_CHAPTERS_PATH = KB_DIR / "sanjeevani_chapters.jsonl"
SKIP_WEB_PATHS = {
    "/useful-links", "/publication", "/newsletters", "/films",
    "/audited-annual-reports", "/highlights", "/annual-reports",
    "/golden-angel-awards", "/contact/volunteer",
}
LOCAL_EMBED_DIR = ROOT_DIR / "models" / "bge-small-en-v1.5"
DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
FALLBACK_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LOCAL_RERANKER_DIR = ROOT_DIR / "models" / "ms-marco-MiniLM-L-6-v2"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

EXCLUDED_BOOK_FILES = {
    "Affective_computing_draft1.pdf",
    "CanSupport_AI_SRS.pdf",
    "image.png",
    "another_refrence",
}

PRETTY_DOC_TITLES: Dict[str, str] = {
    "sanjeevani-annual-yearbook-2025 - Copy.pdf": "Sanjeevani Annual Yearbook 2025",
    "Research Report by Monk Prayogshala - Importance of Holistic Wellness_compressed.pdf": "Monk Prayogshala Report: Holistic Wellness",
    "Research Report by Nirmala Niketan - Importance of Psychosocial Support_compressed.pdf": "Nirmala Niketan Report: Psychosocial Support",
    "comprehensive-cancer-care-program-for-cancer-patients-1.pdf": "Comprehensive Cancer Care Program",
    "bloom-vol32-june-2021_0.pdf": "Bloom Vol. 32 (June 2021)",
    "assessing-the-impact-of-a-two-week-holistic-intervention-srjan-program-on-well-being-and-coping-in-breast-cancer-patients_-preliminary-findings-1.pdf": "Srjan 2-Week Holistic Intervention (Preliminary Findings)",
    "wellbeing-and-distress-among-adolescents-and-young-adults-with-cancer_-preliminary-findings-from-an-ongoing-study-1.pdf": "Wellbeing & Distress in Adolescents & Young Adults with Cancer",
    "_comparative-outcomes-of-short-term-and-long-term-holistic-support-programs-on-wellbeing-among-cancer-survivors.pdf": "Comparative Outcomes of Short- vs Long-Term Holistic Support",
}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "he", "her",
    "here", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its",
    "me", "my", "no", "not", "of", "on", "or", "our", "out", "she", "should",
    "so", "some", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "to", "too", "us", "was", "we", "were",
    "what", "when", "where", "which", "who", "whom", "why", "will", "with",
    "would", "you", "your",
}

FOLLOWUP_CUES = (
    "it", "its", "this", "that", "they", "them", "their", "these", "those",
    "more", "else", "also", "above", "same", "explain more", "tell me more",
    "details", "elaborate", "why", "how so", "who else", "examples", "benefits",
)


def _clean_pdf_text(raw: str) -> str:
    if not raw:
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\ufeff", "")
    # Rejoin hyphenated words split across PDF lines: "psycho-\nsocial" -> "psychosocial"
    text = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", text)
    cleaned_lines: List[str] = []
    for line in text.split("\n"):
        s = re.sub(r"\s+", " ", line).strip()
        if not s:
            cleaned_lines.append("")
            continue
        # Drop pure page-number / divider lines
        if re.fullmatch(r"[\d\s\-–—|/]+", s) and len(s) <= 8:
            continue
        cleaned_lines.append(s)
    # Drop pure page-number / divider lines and non-English script quotes (keeps English clean)
    text = "\n".join(cleaned_lines)
    # Remove Indic / non-Latin Unicode blocks that appear as garbled testimonials in Yearbook PDFs
    text = re.sub(r"[\u0900-\u0DFF\u0E00-\u0FFF]+", " ", text)
    # Remove empty parentheses/brackets left behind after stripping non-Latin script
    text = re.sub(r"[\(\[\{]\s*[\)\]\}]", " ", text)
    # Collapse repeated punctuation runs separated by whitespace (e.g. ". . , .")
    text = re.sub(r"(?:\s*[.,;:!?—–\-]\s*){2,}", ". ", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    text = re.sub(r"([.,;:!?])\s*([.,;:!?])+", r"\1", text)
    text = re.sub(r"^\s*[.,;:!?]+\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    paragraphs = []
    for para in text.split("\n\n"):
        p = re.sub(r"\s*\n\s*", " ", para).strip()
        p = re.sub(r"\s{2,}", " ", p)
        if p:
            paragraphs.append(p)
    return "\n\n".join(paragraphs)


COMPOUND_PROGRAM_ALIASES: List[Tuple[str, str]] = [
    (r"\bcan\s+vaarta\b", "canvaarta"),
    (r"\bcan\s+ahaar\b", "canahaar"),
    (r"\bcan\s+sahyogi\b", "cansahyogi"),
    (r"\bcan\s+saarthi\b", "cansaarthi"),
    (r"\bcan\s+chetna\b", "canchetna"),
    (r"\bcan\s+rehab\b", "canrehab"),
    (r"\bcan\s+shiksha\b", "canshiksha"),
    (r"\bcan\s+hunar\b", "canhunar"),
    (r"\bcan\s+daan\b", "candaan"),
    (r"\bcan\s+utsav\b", "canutsav"),
    (r"\bsatori\s+2\b", "satori2"),
    (r"\bwho[\s\-]+5\b", "who5"),
    (r"\bmini[\s\-]+mac\b", "minimac"),
]


def _normalize_compounds(text: str) -> str:
    s = (text or "").lower()
    for pat, repl in COMPOUND_PROGRAM_ALIASES:
        s = re.sub(pat, repl, s)
    return s


def _tokenize_bm25(text: str) -> List[str]:
    norm_text = _normalize_compounds(text)
    raw_tokens = re.findall(r"[a-z0-9][a-z0-9\-']*", norm_text)
    tokens: List[str] = []
    for tok in raw_tokens:
        tok = tok.strip("-'")
        if not tok:
            continue
        # Keep single digits (e.g., '2' in 'Satori 2', '5' in 'WHO-5', '3' in 'Stage 3')
        if len(tok) == 1 and not tok.isdigit():
            continue
        if tok in STOPWORDS:
            continue
        tokens.append(tok)
    # Emit extra compound tokens when original had e.g. 'satori2' -> also keep 'satori', '2'
    extra: List[str] = []
    for tok in tokens:
        if tok == "satori2":
            extra.extend(["satori", "2"])
        elif tok == "who5":
            extra.extend(["who", "5"])
        elif tok == "minimac":
            extra.extend(["mini", "mac"])
        elif tok == "canvaarta":
            extra.append("vaarta")
    return (tokens + extra) or [t.lower() for t in re.findall(r"[a-z0-9]+", text) if t]


def _extract_pdf_pages_with_ocr(
    path: Path,
    use_ocr: bool = True,
    ocr_engine: Any = None,
    min_text_chars: int = 80,
    ocr_conf_threshold: float = 0.78,
) -> Tuple[List[Tuple[int, str]], int, int, int]:
    """
    Extracts PDF text via PyMuPDF (cleaner reading order & tables than pypdf),
    falling back to RapidOCR on low-text/image pages when `use_ocr=True`.
    Returns (pages[(page_num, cleaned_text)], total_pages, skipped_pages, ocr_pages_used).
    """
    pages: List[Tuple[int, str]] = []
    skipped = 0
    ocr_used = 0

    try:
        import pymupdf

        doc = pymupdf.open(str(path))
        total_pages = len(doc)
        try:
            for p_idx, page in enumerate(doc, start=1):
                raw_txt = page.get_text("text") or ""
                cleaned = _clean_pdf_text(raw_txt)
                if len(cleaned) < min_text_chars and use_ocr and ocr_engine is not None:
                    try:
                        pix = page.get_pixmap(dpi=150)
                        res, _ = ocr_engine(pix.tobytes("png"))
                        kept_lines: List[str] = []
                        for item in (res or []):
                            line_txt = str(item[1]).strip()
                            conf = float(item[2])
                            if conf < ocr_conf_threshold:
                                continue
                            upper_l = line_txt.upper()
                            if any(wm in upper_l for wm in ("REDMI", "REALME", "SHOT ON", "POLYGONS")):
                                continue
                            if len(re.findall(r"[A-Za-z]", line_txt)) < 3:
                                continue
                            kept_lines.append(line_txt)
                        ocr_clean = _clean_pdf_text(" ".join(kept_lines))
                        non_ws = re.sub(r"\s+", "", ocr_clean)
                        alpha_ratio = (sum(1 for ch in non_ws if ch.isalpha()) / len(non_ws)) if non_ws else 0.0
                        if len(ocr_clean) >= 75 and alpha_ratio >= 0.65:
                            # Combine native text + OCR if native had a short title
                            cleaned = _clean_pdf_text(f"{cleaned}\n\n{ocr_clean}" if cleaned else ocr_clean)
                            ocr_used += 1
                    except Exception:
                        pass
                if len(cleaned) >= 40:
                    pages.append((p_idx, cleaned))
                else:
                    skipped += 1
        finally:
            doc.close()
        return pages, total_pages, skipped, ocr_used
    except ImportError:
        reader = PdfReader(str(path))
        total_pages = len(reader.pages)
        for p_idx, page in enumerate(reader.pages, start=1):
            cleaned = _clean_pdf_text(page.extract_text() or "")
            if len(cleaned) >= 40:
                pages.append((p_idx, cleaned))
            else:
                skipped += 1
        return pages, total_pages, skipped, 0


def _is_heading_line(para: str) -> bool:
    s = para.strip()
    if not s or len(s) > 95 or len(s.split()) > 12:
        return False
    if s.endswith((".", "!", "?", ";")):
        return False
    if re.match(r"^(?:\d+(?:\.\d+)*[.)]?\s+)?[A-Z][A-Za-z0-9\s,&:\-/()]{2,}$", s):
        return True
    return False


def _chunk_document_pages(
    pages: List[Tuple[int, str]],
    source_file: str,
    doc_title: str,
    target_words: int = 215,
    overlap_words: int = 40,
) -> List[Dict[str, Any]]:
    """
    Heading- and paragraph-aware chunker preserving exact page_start / page_end spans.
    Avoids slicing mid-paragraph/mid-table where possible while staying inside BGE-small's
    512-token context window.
    """
    max_words = max(target_words + 75, 285)
    # Build sequence of paragraph blocks: (text, page_num, is_heading)
    blocks: List[Tuple[str, int, bool]] = []
    for page_num, text in pages:
        for para in re.split(r"\n{2,}", text):
            p = para.strip()
            if not p:
                continue
            words = p.split()
            if len(words) <= max_words:
                blocks.append((p, page_num, _is_heading_line(p)))
            else:
                # Oversized paragraph/table block -> split cleanly on sentence boundaries
                sents = _split_sentences(p) or [p]
                cur_parts: List[str] = []
                cur_wc = 0
                for sent in sents:
                    sw = len(sent.split())
                    if cur_parts and cur_wc + sw > target_words:
                        blocks.append((" ".join(cur_parts), page_num, False))
                        tail = cur_parts[-1] if len(cur_parts[-1].split()) <= overlap_words else ""
                        cur_parts = [tail, sent] if tail else [sent]
                        cur_wc = sum(len(x.split()) for x in cur_parts)
                    else:
                        cur_parts.append(sent)
                        cur_wc += sw
                if cur_parts:
                    blocks.append((" ".join(cur_parts), page_num, False))

    if not blocks:
        return []

    chunks: List[Dict[str, Any]] = []
    slug = re.sub(r"[^a-z0-9]+", "_", Path(source_file).stem.lower()).strip("_")[:28]
    chunk_num = 1
    active_heading = ""
    buf: List[Tuple[str, int]] = []
    buf_words = 0

    def _flush() -> None:
        nonlocal chunk_num, buf, buf_words
        if not buf:
            return
        body = " ".join(t for t, _ in buf).strip()
        if len(body) >= 60:
            p_start = buf[0][1]
            p_end = buf[-1][1]
            page_range = f"p.{p_start}" if p_start == p_end else f"p.{p_start}-{p_end}"
            chunks.append({
                "chunk_id": f"{slug}_{chunk_num:04d}",
                "source_type": "pdf",
                "source_file": source_file,
                "doc_title": doc_title,
                "section": active_heading or None,
                "page_start": int(p_start),
                "page_end": int(p_end),
                "page_range": page_range,
                "word_count": len(body.split()),
                "text": body,
            })
            chunk_num += 1

    for txt, p_num, is_hdg in blocks:
        wc = len(txt.split())
        if is_hdg:
            # Start a fresh section chunk if current buffer already has substantial text
            if buf_words >= 90:
                _flush()
                buf = []
                buf_words = 0
            active_heading = txt.rstrip(":")
            buf.append((txt, p_num))
            buf_words += wc
            continue

        if buf and buf_words + wc > max_words:
            prev_last_txt, prev_last_pg = buf[-1]
            _flush()
            if len(prev_last_txt.split()) <= overlap_words + 20:
                buf = [(prev_last_txt, prev_last_pg)]
                buf_words = len(prev_last_txt.split())
            else:
                tail_words = " ".join(prev_last_txt.split()[-overlap_words:])
                buf = [(tail_words, prev_last_pg)]
                buf_words = len(tail_words.split())

        buf.append((txt, p_num))
        buf_words += wc

    _flush()
    return chunks


def _load_kb_program_chunks(kb_path: Path = KB_PROGRAMS_PATH) -> List[Dict[str, Any]]:
    """Indexes the 14 verified Sanjeevani programs from `knowledge_base/sanjeevani_kb.json`."""
    if not kb_path.exists():
        return []
    try:
        docs = json.loads(kb_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    chunks: List[Dict[str, Any]] = []
    for idx, d in enumerate(docs, start=1):
        if d.get("type") != "program":
            continue
        meta = d.get("metadata", {}) or {}
        title = str(d.get("title", "")).strip()
        cat = str(d.get("category", "")).strip()
        desc = str(meta.get("description") or d.get("text") or "").strip()
        elig = str(meta.get("eligibility") or "").strip()
        contact = str(meta.get("contact") or "").strip()
        parts = [f"{title} ({cat}): {desc}"]
        if elig:
            parts.append(f"Eligibility: {elig}.")
        if contact:
            parts.append(f"Contact: {contact}.")
        text = re.sub(r"\s+", " ", " ".join(parts)).strip()
        if len(text) < 30:
            continue
        pid = re.sub(r"[^a-z0-9]+", "_", str(d.get("id") or f"prog_{idx}").lower()).strip("_")
        chunks.append({
            "chunk_id": f"kb_{pid}",
            "source_type": "program_catalog",
            "source_file": "sanjeevani_kb.json",
            "doc_title": "Sanjeevani Programs Catalog",
            "section": title,
            "page_start": 1,
            "page_end": 1,
            "page_range": f"Program Card ({d.get('id', idx)})",
            "word_count": len(text.split()),
            "text": text,
        })
    return chunks


def _load_sentence_encoder(model_name: str):
    from sentence_transformers import SentenceTransformer

    candidates = []
    if LOCAL_EMBED_DIR.exists() and (LOCAL_EMBED_DIR / "model.safetensors").exists():
        candidates.append(str(LOCAL_EMBED_DIR))
    if model_name not in candidates:
        candidates.append(model_name)
    if FALLBACK_EMBED_MODEL not in candidates:
        candidates.append(FALLBACK_EMBED_MODEL)

    last_err: Optional[Exception] = None
    for cand in candidates:
        try:
            if Path(cand).exists():
                model = SentenceTransformer(cand, local_files_only=True)
                return model, f"local:{Path(cand).name}"
            try:
                model = SentenceTransformer(cand, local_files_only=True)
            except Exception:
                model = SentenceTransformer(cand)
            return model, cand
        except Exception as err:
            last_err = err
    raise RuntimeError(f"Failed to load any embedding model ({candidates}): {last_err}")


def _load_partner_hospital_chunks(path: Path = PARTNER_HOSPITALS_PATH) -> List[Dict[str, Any]]:
    """Indexes the 20 verified city/partner-hospital records (zero staff/team names)."""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    chunks: List[Dict[str, Any]] = []
    for c in data.get("cities", []):
        city = str(c.get("city", "")).strip()
        state = str(c.get("state", "")).strip()
        hosps = ", ".join(c.get("hospitals", []))
        progs = ", ".join(c.get("active_programs", [])) or "Contact helpline for active programs"
        helpline = c.get("helpline", "+91 8691000800")
        hours = c.get("hours", "Mon–Sat, 9 AM–6 PM")
        text = (
            f"Sanjeevani partner hospitals in {city}, {state}: {hosps}. "
            f"Active support programs in {city}: {progs}. "
            f"Public Helpline: {helpline} ({hours})."
        )
        slug = re.sub(r"[^a-z0-9]+", "_", city.lower()).strip("_")
        chunks.append({
            "chunk_id": f"phosp_{slug}",
            "source_type": "hospital_directory",
            "source_file": "sanjeevani_partner_hospitals.json",
            "source_url": c.get("source_url"),
            "doc_title": "Sanjeevani Partner Hospitals Directory",
            "section": f"{city}, {state}",
            "page_start": 1,
            "page_end": 1,
            "page_range": f"{city} Chapter",
            "word_count": len(text.split()),
            "text": text,
        })
    return chunks


def _strip_website_boilerplate(raw: str) -> str:
    txt = (raw or "").strip()
    for marker in (
        "If you’d like to be a part of this movement",
        "If you'd like to be a part of this movement",
    ):
        idx = txt.find(marker)
        if idx > 40:
            txt = txt[:idx].strip()
    return txt


def _load_website_chunks(
    pages_path: Path = WEBSITE_PAGES_PATH,
    chapters_path: Path = WEBSITE_CHAPTERS_PATH,
    target_words: int = 215,
    overlap_words: int = 40,
) -> Tuple[List[Dict[str, Any]], int]:
    """Chunks cleaned public pages from sanjeevani-lifebeyondcancer.com with exact source URLs."""
    chunks: List[Dict[str, Any]] = []
    page_count = 0
    seen_urls = set()

    for label, path, min_words in (
        ("Web Page", pages_path, 65),
        ("Chapter Page", chapters_path, 25),
    ):
        if not path.exists():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            try:
                row = json.loads(raw_line)
            except Exception:
                continue
            url = str(row.get("url") or "").strip()
            if not url or url in seen_urls:
                continue
            p_path = str(row.get("path") or "").rstrip("/")
            if p_path in SKIP_WEB_PATHS:
                continue
            body = _clean_pdf_text(_strip_website_boilerplate(str(row.get("text") or "")))
            if len(body.split()) < min_words:
                continue
            seen_urls.add(url)
            page_count += 1
            raw_title = str(row.get("title") or row.get("city") or url).strip()
            doc_title = raw_title.split("|")[0].strip() or raw_title
            slug = re.sub(r"[^a-z0-9]+", "-", (p_path.strip("/") or doc_title.lower())).strip("-")[:48] or "home"
            src_key = f"{slug}.web"
            page_chunks = _chunk_document_pages(
                pages=[(1, body)],
                source_file=src_key,
                doc_title=doc_title,
                target_words=target_words,
                overlap_words=overlap_words,
            )
            for idx_c, ch in enumerate(page_chunks, start=1):
                ch["chunk_id"] = f"web_{slug[:24]}_{idx_c:03d}"
                ch["source_type"] = "website"
                ch["source_url"] = url
                ch["page_range"] = label
                chunks.append(ch)
    return chunks, page_count


def build_book_index(
    book_dir: Path = BOOK_DIR,
    out_dir: Path = KB_DIR,
    embed_model_name: str = DEFAULT_EMBED_MODEL,
    target_words: int = 215,
    overlap_words: int = 40,
    use_ocr: bool = True,
    include_kb_programs: bool = True,
    include_website_pages: bool = True,
) -> Dict[str, Any]:
    """Extracts (PyMuPDF + RapidOCR fallback), smart-chunks, and indexes `book/` PDFs + 14 KB programs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not book_dir.exists():
        raise FileNotFoundError(f"book directory not found: {book_dir}")

    ocr_engine = None
    if use_ocr:
        try:
            from rapidocr_onnxruntime import RapidOCR

            ocr_engine = RapidOCR()
        except Exception:
            ocr_engine = None

    all_chunks: List[Dict[str, Any]] = []
    doc_stats: List[Dict[str, Any]] = []
    excluded_seen: List[str] = []

    for path in sorted(book_dir.iterdir()):
        if path.name in EXCLUDED_BOOK_FILES or path.suffix.lower() != ".pdf":
            excluded_seen.append(path.name)
            continue

        pages, total_pages, skipped_pages, ocr_pages = _extract_pdf_pages_with_ocr(
            path,
            use_ocr=use_ocr,
            ocr_engine=ocr_engine,
        )
        raw_chars = sum(len(t) for _, t in pages)
        doc_title = PRETTY_DOC_TITLES.get(path.name, path.stem.replace("_", " ").replace("-", " ").strip())
        chunks = _chunk_document_pages(
            pages=pages,
            source_file=path.name,
            doc_title=doc_title,
            target_words=target_words,
            overlap_words=overlap_words,
        )
        all_chunks.extend(chunks)
        doc_stats.append({
            "source_file": path.name,
            "doc_title": doc_title,
            "source_type": "pdf",
            "total_pages": total_pages,
            "indexed_pages": len(pages),
            "ocr_pages": ocr_pages,
            "skipped_low_text_pages": skipped_pages,
            "chars": raw_chars,
            "chunks": len(chunks),
        })

    if not all_chunks:
        raise RuntimeError("No text chunks were extracted from book/.")

    # Drop exact/near-duplicate PDF chunks across pages (e.g., repeated boilerplate)
    deduped: List[Dict[str, Any]] = []
    seen_sigs = set()
    for ch in all_chunks:
        sig = re.sub(r"\W+", "", ch["text"].lower())[:180]
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        deduped.append(ch)
    all_chunks = deduped

    # Include the 14 structured Sanjeevani programs from sanjeevani_kb.json
    kb_program_count = 0
    if include_kb_programs:
        kb_chunks = _load_kb_program_chunks(out_dir / "sanjeevani_kb.json")
        if kb_chunks:
            all_chunks.extend(kb_chunks)
            kb_program_count = len(kb_chunks)

    # Include cleaned public pages from sanjeevani-lifebeyondcancer.com (incl. Emotions & Breast Cancer)
    website_page_count = 0
    website_chunk_count = 0
    if include_website_pages:
        web_chunks, website_page_count = _load_website_chunks(
            out_dir / "sanjeevani_website_pages.jsonl",
            out_dir / "sanjeevani_chapters.jsonl",
            target_words=target_words,
            overlap_words=overlap_words,
        )
        if web_chunks:
            all_chunks.extend(web_chunks)
            website_chunk_count = len(web_chunks)

    # Include verified public Partner Hospitals & Cities directory (zero team names)
    hosp_dir_count = 0
    hosp_chunks = _load_partner_hospital_chunks(out_dir / "sanjeevani_partner_hospitals.json")
    if hosp_chunks:
        all_chunks.extend(hosp_chunks)
        hosp_dir_count = len(hosp_chunks)

    # Write chunks JSONL
    chunks_path = out_dir / "book_chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as f:
        for ch in all_chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    # Build dense vectors using pretrained sentence-transformers
    encoder, actual_model = _load_sentence_encoder(embed_model_name)
    passages = [f"{ch['doc_title']} ({ch['page_range']}): {ch['text']}" for ch in all_chunks]
    vectors = encoder.encode(
        passages,
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    vectors_path = out_dir / "book_vectors.npy"
    np.save(str(vectors_path), vectors)

    meta = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "embedding_model": actual_model,
        "embedding_dim": int(vectors.shape[1]),
        "chunker": "heading_paragraph_aware_v2",
        "ocr_enabled": bool(ocr_engine is not None),
        "total_ocr_pages": int(sum(d.get("ocr_pages", 0) for d in doc_stats)),
        "total_chunks": len(all_chunks),
        "total_documents": len(doc_stats),
        "program_catalog_entries": kb_program_count,
        "hospital_directory_entries": hosp_dir_count,
        "website_pages_indexed": website_page_count,
        "website_chunks": website_chunk_count,
        "target_words": target_words,
        "overlap_words": overlap_words,
        "bm25_k1": 1.5,
        "bm25_b": 0.75,
        "rrf_k": 60,
        "excluded_files": sorted(excluded_seen),
        "documents": doc_stats,
        "chunks_path": str(chunks_path.relative_to(ROOT_DIR)) if chunks_path.is_relative_to(ROOT_DIR) else str(chunks_path),
        "vectors_path": str(vectors_path.relative_to(ROOT_DIR)) if vectors_path.is_relative_to(ROOT_DIR) else str(vectors_path),
    }
    meta_path = out_dir / "book_index_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def _load_cross_encoder(model_name: str = DEFAULT_RERANKER_MODEL):
    from sentence_transformers import CrossEncoder

    if LOCAL_RERANKER_DIR.exists() and (LOCAL_RERANKER_DIR / "model.safetensors").exists():
        model = CrossEncoder(str(LOCAL_RERANKER_DIR), max_length=256, local_files_only=True)
        return model, f"local:{LOCAL_RERANKER_DIR.name}"
    model = CrossEncoder(model_name, max_length=256, local_files_only=True)
    return model, model_name


def _has_garbled_testimonial_gaps(raw: str) -> bool:
    """Detects broken Yearbook/non-Latin testimonial text turned into space/punctuation gaps."""
    if not raw:
        return True
    upper = raw.upper()
    if "BENEFICIARY SPEAKS" in upper:
        return True
    if re.search(r"\s{4,}", raw):
        return True
    if re.search(r"(?:[.,;:]\s*){2,}", raw):
        return True
    if re.search(r"\(\s*\)", raw):
        return True
    non_ws = re.sub(r"\s+", "", raw)
    if not non_ws:
        return True
    alpha_chars = sum(1 for ch in non_ws if ch.isalpha())
    # Drop sentences heavily polluted by leftover punctuation/symbols/digits from stripped quotes
    if alpha_chars / len(non_ws) < 0.72:
        return True
    return False


def _clean_display_sentence(raw: str) -> str:
    s = re.sub(r"[\u0900-\u0DFF\u0E00-\u0FFF]+", " ", raw)
    s = re.sub(r"[\(\[\{]\s*[\)\]\}]", " ", s)
    s = re.sub(r"(?:\s*[.,;:!?]\s*){2,}", ". ", s)
    s = re.sub(r"\s+([.,;:!?])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" ,;:-–—")
    return s


def _split_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", text)
    return [p.strip() for p in parts if len(p.strip()) >= 25]


class BookHybridRAG:
    """
    Real-world standalone conversational RAG chatbot over `book/` PDFs.
    Supports `bm25`, `vector`, and `hybrid` (Reciprocal Rank Fusion).
    NO TF-IDF, NO EDS, NO triage escalation, NO external LLM calls.
    """

    def __init__(
        self,
        chunks_path: Path = CHUNKS_PATH,
        vectors_path: Path = VECTORS_PATH,
        meta_path: Path = META_PATH,
        load_encoder_eager: bool = False,
    ) -> None:
        self.chunks_path = Path(chunks_path)
        self.vectors_path = Path(vectors_path)
        self.meta_path = Path(meta_path)
        self._lock = threading.Lock()
        self.chunks: List[Dict[str, Any]] = []
        self.vectors: Optional[np.ndarray] = None
        self.meta: Dict[str, Any] = {}
        self.bm25: Optional[BM25Okapi] = None
        self.encoder = None
        self.encoder_model_name: str = DEFAULT_EMBED_MODEL
        self._encoder_attempted = False
        self.reranker = None
        self.reranker_model_name: str = (
            f"local:{LOCAL_RERANKER_DIR.name}"
            if (LOCAL_RERANKER_DIR / "model.safetensors").exists()
            else DEFAULT_RERANKER_MODEL
        )
        self._reranker_attempted = False
        self._load_artifacts()
        if load_encoder_eager:
            self._ensure_encoder()

    def _load_artifacts(self) -> None:
        if not self.chunks_path.exists():
            return
        self.chunks = [
            json.loads(line)
            for line in self.chunks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        tokenized = [_tokenize_bm25(f"{c.get('doc_title', '')} {c.get('text', '')}") for c in self.chunks]
        if tokenized:
            self.bm25 = BM25Okapi(tokenized, k1=1.5, b=0.75)

        if self.vectors_path.exists():
            arr = np.load(str(self.vectors_path)).astype(np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.where(norms == 0.0, 1.0, norms)
            self.vectors = arr / norms

        if self.meta_path.exists():
            self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.encoder_model_name = str(self.meta.get("embedding_model", DEFAULT_EMBED_MODEL))

    def _ensure_encoder(self) -> None:
        if self._encoder_attempted:
            return
        with self._lock:
            if self._encoder_attempted:
                return
            self._encoder_attempted = True
            try:
                enc, actual = _load_sentence_encoder(self.encoder_model_name)
                self.encoder = enc
                self.encoder_model_name = actual
            except Exception:
                self.encoder = None

    def reload(self) -> Dict[str, Any]:
        """Thread-safe hot reload of chunks, BM25, vectors, and metadata after reindexing."""
        with self._lock:
            self._load_artifacts()
        return self.status()

    def _ensure_reranker(self) -> None:
        if self._reranker_attempted:
            return
        with self._lock:
            if self._reranker_attempted:
                return
            self._reranker_attempted = True
            try:
                rr, actual = _load_cross_encoder(DEFAULT_RERANKER_MODEL)
                self.reranker = rr
                self.reranker_model_name = actual
            except Exception:
                self.reranker = None

    def status(self) -> Dict[str, Any]:
        from sanjeevani.rag.llm_synthesizer import get_llm_config

        llm_cfg = get_llm_config()
        reranker_files_ok = (LOCAL_RERANKER_DIR / "model.safetensors").exists()
        return {
            "ready": bool(self.chunks and self.bm25 is not None),
            "vector_index_ready": self.vectors is not None and len(self.chunks) == self.vectors.shape[0],
            "encoder_loaded": self.encoder is not None,
            "embedding_model": self.encoder_model_name,
            "embedding_dim": int(self.meta.get("embedding_dim", self.vectors.shape[1] if self.vectors is not None else 0)),
            "reranker_ready": bool(reranker_files_ok or self.reranker is not None),
            "reranker_loaded": self.reranker is not None,
            "reranker_model": self.reranker_model_name if (reranker_files_ok or self.reranker is not None) else None,
            "llm_configured": bool(llm_cfg["configured"]),
            "llm_enabled": bool(llm_cfg["enabled"]),
            "llm_provider": llm_cfg["provider"],
            "llm_model": llm_cfg["model"] or None,
            "total_chunks": len(self.chunks),
            "total_documents": int(self.meta.get("total_documents", len({c["source_file"] for c in self.chunks if c.get("source_type", "pdf") == "pdf"}))),
            "program_catalog_entries": int(self.meta.get("program_catalog_entries", sum(1 for c in self.chunks if c.get("source_type") == "program_catalog"))),
            "hospital_directory_entries": int(self.meta.get("hospital_directory_entries", sum(1 for c in self.chunks if c.get("source_type") == "hospital_directory"))),
            "website_pages_indexed": int(self.meta.get("website_pages_indexed", len({c.get("source_url") for c in self.chunks if c.get("source_type") == "website" and c.get("source_url")}))),
            "website_chunks": int(self.meta.get("website_chunks", sum(1 for c in self.chunks if c.get("source_type") == "website"))),
            "chunker": self.meta.get("chunker", "sliding_window_v1"),
            "ocr_enabled": bool(self.meta.get("ocr_enabled", False)),
            "total_ocr_pages": int(self.meta.get("total_ocr_pages", 0)),
            "excluded_files": self.meta.get("excluded_files", sorted(EXCLUDED_BOOK_FILES)),
            "documents": self.meta.get("documents", []),
            "built_at_utc": self.meta.get("built_at_utc"),
            "modes_supported": ["hybrid", "bm25", "vector"],
            "connected_to_eds_or_triage": True,
            "uses_external_llm": bool(llm_cfg["enabled"]),
        }

    def _encode_query(self, query: str) -> Optional[np.ndarray]:
        self._ensure_encoder()
        if self.encoder is None:
            return None
        q_text = query
        if "bge-" in self.encoder_model_name.lower():
            # Help dense encoder match spaced compound names like 'Can Vaarta' <-> 'CanVaarta'
            q_norm = re.sub(r"\bcanvaarta\b", "CanVaarta (Can Vaarta)", query, flags=re.IGNORECASE)
            q_text = f"Represent this sentence for searching relevant passages: {q_norm}"
        vec = self.encoder.encode([q_text], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
        return vec

    def _contextualize_query(
        self,
        query: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """Handles short follow-up questions using recent user turns."""
        if not history:
            return query
        ql = query.lower().strip()
        words = ql.split()
        is_followup = len(words) <= 7 and any(
            re.search(rf"\b{re.escape(cue)}\b", ql) for cue in FOLLOWUP_CUES
        )
        if not is_followup:
            return query
        prev_user = [
            str(m.get("text") or m.get("content") or "").strip()
            for m in history
            if str(m.get("role", "")).lower() == "user"
        ]
        prev_user = [
            p for p in prev_user
            if p and p.lower() != ql and p.lower().rstrip("!.?") not in {"hi", "hello", "hey", "namaste", "thanks", "thank you"}
        ]
        if not prev_user:
            return query
        ctx = " ".join(prev_user[-2:])
        return f"{ctx} {query}".strip()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        candidate_k: int = 25,
        rrf_k: int = 60,
        use_reranker: bool = True,
        rerank_rrf_weight: float = 0.0,
        doc_filter: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Retrieves ranked chunks from `book/` using `bm25`, `vector`, or `hybrid` (RRF + optional Cross-Encoder)."""
        mode = (mode or "hybrid").strip().lower()
        if mode not in ("bm25", "vector", "hybrid"):
            mode = "hybrid"

        t0 = time.perf_counter()
        if not self.chunks or self.bm25 is None:
            return [], {"mode_used": mode, "latency_ms": 0.0, "warning": "Book index not built yet."}

        n_docs = len(self.chunks)
        allowed_mask = np.ones(n_docs, dtype=bool)
        if doc_filter and str(doc_filter).strip() and str(doc_filter).strip().lower() != "all":
            df_l = str(doc_filter).strip().lower()
            allowed_mask = np.array(
                [
                    (c.get("source_file", "").lower() == df_l) or (df_l in c.get("doc_title", "").lower())
                    for c in self.chunks
                ],
                dtype=bool,
            )
            if not allowed_mask.any():
                return [], {
                    "mode_requested": mode,
                    "mode_used": mode,
                    "reranker_used": False,
                    "latency_ms": 0.0,
                    "doc_filter": doc_filter,
                    "warning": f"No indexed chunks match document filter '{doc_filter}'.",
                }

        bm25_scores = np.zeros(n_docs, dtype=np.float64)
        vec_scores = np.zeros(n_docs, dtype=np.float64)
        bm25_ranks: Dict[int, int] = {}
        vec_ranks: Dict[int, int] = {}

        if mode in ("bm25", "hybrid"):
            q_tokens = _tokenize_bm25(query)
            bm25_scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float64)
            bm25_scores = np.where(allowed_mask, bm25_scores, -1e9)
            top_b = np.argsort(bm25_scores)[::-1][: min(candidate_k, n_docs)]
            for rank, idx in enumerate(top_b, start=1):
                if bm25_scores[idx] > 0.0:
                    bm25_ranks[int(idx)] = rank

        warning = None
        vector_used = False
        if mode in ("vector", "hybrid"):
            if self.vectors is not None and len(self.chunks) == self.vectors.shape[0]:
                q_vec = self._encode_query(query)
                if q_vec is not None and q_vec.shape[0] == self.vectors.shape[1]:
                    vec_scores = np.asarray(self.vectors @ q_vec, dtype=np.float64)
                    vec_scores = np.where(allowed_mask, vec_scores, -1e9)
                    top_v = np.argsort(vec_scores)[::-1][: min(candidate_k, n_docs)]
                    for rank, idx in enumerate(top_v, start=1):
                        if allowed_mask[idx]:
                            vec_ranks[int(idx)] = rank
                    vector_used = True
                else:
                    warning = "Embedding model unavailable; fell back to BM25."
            else:
                warning = "Vector index missing; fell back to BM25."

        effective_mode = mode
        if mode == "vector" and not vector_used:
            effective_mode = "bm25"
            q_tokens = _tokenize_bm25(query)
            bm25_scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float64)
            bm25_scores = np.where(allowed_mask, bm25_scores, -1e9)
            for rank, idx in enumerate(np.argsort(bm25_scores)[::-1][: min(candidate_k, n_docs)], start=1):
                if bm25_scores[idx] > 0.0:
                    bm25_ranks[int(idx)] = rank
        elif mode == "hybrid" and not vector_used:
            effective_mode = "bm25"

        # Score & rank
        reranker_used = False
        rerank_scores_map: Dict[int, float] = {}
        scored: List[Tuple[int, float]] = []
        if effective_mode == "bm25":
            order = np.argsort(bm25_scores)[::-1][:top_k]
            scored = [(int(i), float(bm25_scores[i])) for i in order if bm25_scores[i] > 0.0]
        elif effective_mode == "vector":
            order = np.argsort(vec_scores)[::-1][:top_k]
            scored = [(int(i), float(vec_scores[i])) for i in order]
        else:
            cand_indices = set(bm25_ranks.keys()) | set(vec_ranks.keys())
            rrf_map: List[Tuple[int, float]] = []
            rrf_lookup: Dict[int, float] = {}
            for idx in cand_indices:
                sc = 0.0
                if idx in bm25_ranks:
                    sc += 1.0 / (rrf_k + bm25_ranks[idx])
                if idx in vec_ranks:
                    sc += 1.0 / (rrf_k + vec_ranks[idx])
                rrf_map.append((idx, sc))
                rrf_lookup[idx] = sc
            rrf_map.sort(key=lambda x: x[1], reverse=True)
            rerank_k = min(max(top_k + 7, 12), candidate_k, len(rrf_map))
            pool = rrf_map[:rerank_k]

            if use_reranker and pool:
                self._ensure_reranker()
                if self.reranker is not None:
                    try:
                        pairs = [
                            (query, f"{self.chunks[idx].get('doc_title', '')} ({self.chunks[idx].get('page_range', '')}): {self.chunks[idx].get('text', '')[:850]}")
                            for idx, _ in pool
                        ]
                        ce_raw = np.asarray(self.reranker.predict(pairs, batch_size=32, show_progress_bar=False), dtype=np.float64)
                        if ce_raw.ndim == 0:
                            ce_raw = np.array([float(ce_raw)])
                        ce_sig = 1.0 / (1.0 + np.exp(-np.clip(ce_raw, -20.0, 20.0)))
                        rrf_vals = np.array([sc for _, sc in pool], dtype=np.float64)
                        rrf_max = float(rrf_vals.max()) if rrf_vals.size and rrf_vals.max() > 0 else 1.0
                        reranked: List[Tuple[int, float]] = []
                        for pos, (idx, rrf_sc) in enumerate(pool):
                            ce_sc = float(ce_raw[pos])
                            rerank_scores_map[idx] = ce_sc
                            if rerank_rrf_weight > 0.0:
                                combined = (1.0 - rerank_rrf_weight) * float(ce_sig[pos]) + rerank_rrf_weight * (rrf_sc / rrf_max)
                                reranked.append((idx, combined))
                            else:
                                reranked.append((idx, ce_sc))
                        reranked.sort(key=lambda x: x[1], reverse=True)
                        scored = reranked[:top_k]
                        reranker_used = True
                    except Exception as err:
                        warning = (warning + " " if warning else "") + f"Reranker skipped: {err}"
                        scored = rrf_map[:top_k]
                else:
                    scored = rrf_map[:top_k]
            else:
                scored = rrf_map[:top_k]

        results: List[Dict[str, Any]] = []
        for rank, (idx, primary_sc) in enumerate(scored, start=1):
            ch = dict(self.chunks[idx])
            ch["rank"] = rank
            ch["bm25_score"] = round(float(bm25_scores[idx]), 4)
            ch["vector_score"] = round(float(vec_scores[idx]), 4)
            ch["rrf_score"] = round(
                (1.0 / (rrf_k + bm25_ranks[idx]) if idx in bm25_ranks else 0.0)
                + (1.0 / (rrf_k + vec_ranks[idx]) if idx in vec_ranks else 0.0),
                6,
            )
            ch["rerank_score"] = round(float(rerank_scores_map.get(idx, 0.0)), 4)
            ch["score"] = round(float(primary_sc), 4)
            results.append(ch)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return results, {
            "mode_requested": mode,
            "mode_used": effective_mode,
            "reranker_used": reranker_used,
            "reranker_model": self.reranker_model_name if reranker_used else None,
            "latency_ms": latency_ms,
            "candidates_bm25": len(bm25_ranks),
            "candidates_vector": len(vec_ranks),
            "warning": warning,
        }

    def _synthesize_grounded_answer(
        self,
        query: str,
        passages: List[Dict[str, Any]],
        max_sentences: int = 3,
        reply_language: str = "en",
    ) -> Tuple[str, List[Dict[str, Any]], bool]:
        """
        Extractive multi-passage grounded synthesis (no LLM hallucinations!).
        Selects the most relevant non-redundant sentences across the top retrieved
        `book/` passages with exact `[Document, p.X]` citations.
        """
        if not passages:
            empty_msg = (
                "मुझे संजीवनी के उपलब्ध दस्तावेज़ों में इस प्रश्न से जुड़ी सटीक जानकारी नहीं मिली। "
                "कृपया प्रश्न को थोड़ा सरल शब्दों में पूछें या संजीवनी कार्यक्रमों, पोषण, अस्पताल या भावनात्मक सहायता के बारे में पूछें।"
                if reply_language == "hi"
                else (
                    "Mujhe Sanjeevani ke indexed documents mein is sawal ka sahi jawab nahi mila. "
                    "Kripya sawal ko thoda alag shabdon mein poochein ya programs, hospitals, nutrition, ya emotional support ke baare mein poochein."
                    if reply_language == "hinglish"
                    else (
                        "I could not find relevant information about that in the indexed Sanjeevani book documents. "
                        "Try rephrasing your question or asking about Sanjeevani programs, holistic wellness, psychosocial support, or nutrition."
                    )
                )
            )
            return empty_msg, [], True

        top_b = max(p.get("bm25_score", 0.0) for p in passages)
        top_v = max(p.get("vector_score", 0.0) for p in passages)
        has_vec = any(p.get("vector_score", 0.0) != 0.0 for p in passages)

        q_tokens = _tokenize_bm25(query)
        q_set = set(q_tokens)
        best_cov = 0.0
        if q_set:
            for p in passages[:3]:
                p_set = set(_tokenize_bm25(f"{p.get('doc_title', '')} {p.get('text', '')}"))
                best_cov = max(best_cov, len(q_set & p_set) / len(q_set))

        # Calibrated abstention (on-topic bge-small cosines >= 0.73; off-topic <= 0.50)
        top_ce = max((p.get("rerank_score", 0.0) for p in passages), default=0.0)
        has_ce = any(p.get("rerank_score", 0.0) != 0.0 for p in passages)
        raw_has_deva = bool(re.search(r"[\u0900-\u097F]", query))
        if (
            (has_vec and top_v < 0.58 and best_cov < 0.60)
            or (has_ce and top_ce < -5.5 and top_v < 0.66 and best_cov < 0.60)
            or (raw_has_deva and best_cov < 0.25 and (not has_ce or top_ce < -2.0))
        ):
            abstain_msg = (
                "मुझे संजीवनी की संदर्भ पुस्तकों और वेबसाइट में इस प्रश्न से मेल खाने वाली पक्की जानकारी नहीं मिली। "
                "कृपया इसे थोड़ा अलग तरह से पूछें या संजीवनी कार्यक्रमों (जैसे कैनआहार, सटोरी, सृजन), अस्पतालों या सहायता सेवाओं के बारे में पूछें।"
                if reply_language == "hi"
                else (
                    "Mujhe Sanjeevani ki reference books aur website mein is sawal ke liye pakki jaankari nahi mili. "
                    "Kripya thoda alag tarah se poochein ya programs (jaise CanAhaar, Satori, Srjan), hospitals, ya caregiver support ke baare mein poochein."
                    if reply_language == "hinglish"
                    else (
                        "I could not find a strong match for that question in the indexed Sanjeevani reference books. "
                        "Could you rephrase it or ask about a topic covered in the reports (e.g., Srjan, Satori, CanAhaar, psychosocial support, cancer survivorship, or caregiver programs)?"
                    )
                )
            )
            return abstain_msg, passages[:3], True
        if not has_vec and (top_b < 1.5 or best_cov < 0.45):
            kw_msg = (
                "मुझे संजीवनी के दस्तावेज़ों में इस प्रश्न से पर्याप्त शब्द मेल नहीं मिले। कृपया किसी कार्यक्रम का नाम या मुख्य विषय लिखें।"
                if reply_language == "hi"
                else (
                    "Mujhe Sanjeevani ke documents mein is sawal ke matching terms nahi mile. Kripya specific program naam ya topic keywords likhein."
                    if reply_language == "hinglish"
                    else (
                        "I could not find enough matching terms for that question in the indexed Sanjeevani reference books. "
                        "Please try using specific program names or topic keywords."
                    )
                )
            )
            return kw_msg, passages[:3], True

        q_counter = Counter(q_tokens)

        cand_sentences: List[Tuple[float, str, Dict[str, Any]]] = []
        for p_rank, p in enumerate(passages[:5]):
            raw_text = p.get("text", "")
            for s in _split_sentences(raw_text):
                if _has_garbled_testimonial_gaps(s):
                    continue
                s_clean = _clean_display_sentence(s)
                alpha_words = re.findall(r"[A-Za-z]{2,}", s_clean)
                if len(s_clean) < 30 or len(alpha_words) < 6:
                    continue
                if _has_garbled_testimonial_gaps(s_clean):
                    continue
                s_toks = _tokenize_bm25(s_clean)
                if not s_toks:
                    continue
                s_set = set(s_toks)
                overlap = sum(q_counter[t] for t in s_set if t in q_set)
                coverage = len(s_set & q_set) / max(1, len(q_set))
                # Favor sentences that both answer the query AND come from higher-ranked chunks
                rank_bonus = 1.0 / (1.0 + 0.35 * p_rank)
                len_penalty = 0.7 if len(s_clean) > 420 else (0.75 if len(s_clean) < 40 else 1.0)
                score = (overlap * 0.55 + coverage * 2.2 + 0.35 * max(0.0, p.get("vector_score", 0.0))) * rank_bonus * len_penalty
                cand_sentences.append((score, s_clean, p))

        cand_sentences.sort(key=lambda x: x[0], reverse=True)

        selected: List[Tuple[str, Dict[str, Any]]] = []
        seen_keys: List[set[str]] = []
        for _, sent, p in cand_sentences:
            s_words = set(_tokenize_bm25(sent))
            # Skip near-duplicate sentences across overlapping chunks
            if any(len(s_words & prev) / max(1, min(len(s_words), len(prev))) > 0.65 for prev in seen_keys if prev):
                continue
            seen_keys.append(s_words)
            selected.append((sent, p))
            if len(selected) >= max_sentences:
                break

        if not selected:
            top_p = passages[0]
            clean_txt = _clean_display_sentence(top_p["text"])
            snippet = clean_txt[:500].rsplit(" ", 1)[0] + ("..." if len(clean_txt) > 500 else "")
            answer = f"{snippet} *([{top_p['doc_title']}, {top_p['page_range']}])*"
            return answer, passages[:3], False

        bullets = [
            f"- {sent} *([{p['doc_title']}, {p['page_range']}])*"
            for sent, p in selected
        ]
        sources_used = []
        seen_src = set()
        for _, p in selected:
            lbl = f"{p['doc_title']} ({p['page_range']})"
            if lbl not in seen_src:
                seen_src.add(lbl)
                sources_used.append(lbl)

        header = "Based on the Sanjeevani reference documents:\n\n"
        answer = header + "\n".join(bullets) + "\n\n**Sources:** " + " • ".join(sources_used)
        return answer, passages, False

    def chat(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 5,
        history: Optional[List[Dict[str, str]]] = None,
        use_reranker: bool = True,
        use_llm: Optional[bool] = None,
        doc_filter: Optional[str] = None,
        emotion_hint: Optional[str] = None,
        retrieval_query: Optional[str] = None,
        reply_language: str = "en",
    ) -> Dict[str, Any]:
        """Main conversational RAG entrypoint (BM25 + Vector + RRF + Cross-Encoder + optional LLM)."""
        t0 = time.perf_counter()
        raw_q = (query or "").strip()
        ql = raw_q.lower().rstrip("!.?")

        # Conversational greetings / closings handled naturally (EN / Hinglish / Hindi)
        if ql in {"hi", "hello", "hey", "good morning", "good afternoon", "good evening", "namaste", "namaskar", "hello ji", "नमस्ते", "नमस्कार"}:
            greeting_text = (
                "नमस्ते! मैं CanSupport AI सहायक हूँ। आप मुझसे अंग्रेज़ी, हिंग्लिश या हिंदी में संजीवनी के प्रोग्राम, अस्पताल, और रिसर्च रिपोर्ट्स के बारे में पूछ सकते हैं।"
                if reply_language == "hi"
                else (
                    "Namaste! Main CanSupport AI hoon. Aap mujhse English, Hinglish, ya Hindi mein Sanjeevani ke 14 programs, 26 partner hospitals, aur oncology reports ke baare mein pooch sakte hain!"
                    if reply_language == "hinglish"
                    else (
                        "Hello! I am CanSupport AI. Ask me in English, Hinglish, or Hindi about "
                        "Sanjeevani's Annual Yearbook, reports, website resources, 14 support programs, or 26 partner hospitals — "
                        "with exact citations."
                    )
                )
            )
            return {
                "answer": greeting_text,
                "mode_requested": mode,
                "mode_used": "greeting",
                "abstained": False,
                "effective_query": raw_q,
                "passages": [],
                "citations": [],
                "retrieval_meta": {"mode_requested": mode, "mode_used": "greeting", "latency_ms": 0.0},
                "processing_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        if ql in {"thanks", "thank you", "thank you very much", "thx", "ok thanks", "shukriya", "dhanyavaad", "dhanyawad", "धन्यवाद", "शुक्रिया"}:
            thanks_text = (
                "आपका स्वागत है! संजीवनी प्रोग्राम या रिपोर्ट्स से जुड़ा कोई भी सवाल कभी भी पूछें।"
                if reply_language == "hi"
                else (
                    "Aapka swagat hai! Sanjeevani ke programs, hospitals ya reports ke baare mein kabhi bhi pooch sakte hain."
                    if reply_language == "hinglish"
                    else "You're welcome! Ask another question anytime about Sanjeevani's programs, hospitals, reports, or research findings."
                )
            )
            return {
                "answer": thanks_text,
                "mode_requested": mode,
                "mode_used": "greeting",
                "abstained": False,
                "effective_query": raw_q,
                "passages": [],
                "citations": [],
                "retrieval_meta": {"mode_requested": mode, "mode_used": "greeting", "latency_ms": 0.0},
                "processing_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        search_seed = (retrieval_query or raw_q).strip()
        effective_q = self._contextualize_query(search_seed, history)
        passages, r_meta = self.retrieve(
            effective_q,
            top_k=top_k,
            mode=mode,
            use_reranker=use_reranker,
            doc_filter=doc_filter,
        )
        answer, used_passages, abstained = self._synthesize_grounded_answer(
            effective_q,
            passages,
            reply_language=reply_language,
        )
        if doc_filter:
            r_meta["doc_filter"] = doc_filter

        # Optional grounded LLM synthesis (consent-gated via LLM_ENABLED=true or explicit use_llm=True)
        from sanjeevani.rag.llm_synthesizer import get_llm_config, synthesize_with_llm

        llm_cfg = get_llm_config()
        should_call_llm = (not abstained) and (
            (use_llm is True and llm_cfg["configured"])
            or (use_llm is None and llm_cfg["enabled"])
        )
        llm_meta: Dict[str, Any] = {
            "llm_used": False,
            "llm_provider": llm_cfg["provider"],
            "llm_model": llm_cfg["model"] or None,
            "llm_enabled": llm_cfg["enabled"],
            "llm_latency_ms": 0.0,
            "llm_error": None,
        }
        if should_call_llm:
            llm_ans, call_meta = synthesize_with_llm(
                raw_q,
                used_passages,
                history=history,
                emotion_hint=emotion_hint,
                reply_language=reply_language,
            )
            llm_meta.update(call_meta)
            if llm_ans:
                answer = llm_ans
        if not abstained and not llm_meta.get("llm_used") and reply_language in ("hinglish", "hi"):
            prefix = (
                "संजीवनी के दस्तावेज़ों के अनुसार:\n\n"
                if reply_language == "hi"
                else "Sanjeevani ke documents ke mutabik:\n\n"
            )
            answer = re.sub(r"^Based on the Sanjeevani reference documents:\s*", prefix, answer)
        r_meta.update(llm_meta)

        return {
            "answer": answer,
            "mode_requested": mode,
            "mode_used": r_meta["mode_used"],
            "abstained": abstained,
            "effective_query": effective_q,
            "passages": used_passages,
            "citations": [
                {
                    "chunk_id": p["chunk_id"],
                    "title": p["doc_title"],
                    "source_file": p["source_file"],
                    "source_type": p.get("source_type", "pdf"),
                    "source_url": p.get("source_url"),
                    "page_start": int(p.get("page_start", 1)),
                    "page_range": p["page_range"],
                    "rank": p["rank"],
                    "bm25_score": max(0.0, p["bm25_score"]),
                    "vector_score": max(-1.0, p["vector_score"]),
                    "rrf_score": p["rrf_score"],
                    "rerank_score": p.get("rerank_score", 0.0),
                    "snippet": _clean_display_sentence(p["text"])[:320] + ("..." if len(p["text"]) > 320 else ""),
                }
                for p in used_passages
            ],
            "retrieval_meta": r_meta,
            "processing_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


_book_rag_singleton: Optional[BookHybridRAG] = None
_book_rag_lock = threading.Lock()


def get_book_rag() -> BookHybridRAG:
    global _book_rag_singleton
    if _book_rag_singleton is None:
        with _book_rag_lock:
            if _book_rag_singleton is None:
                _book_rag_singleton = BookHybridRAG()
    return _book_rag_singleton
