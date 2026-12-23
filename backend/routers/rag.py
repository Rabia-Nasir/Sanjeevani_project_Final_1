"""
Sanjeevani AI - Standalone Book RAG & Programs Router
Endpoints:
  - POST /v1/chat         (BM25 / Vector / Hybrid RRF + Reranker + Guardrails + EDS)
  - POST /v1/chat/stream  (SSE token streaming for CanSupport AI)
  - GET  /v1/rag/status   (Index stats, excluded internal files, embedding model)
  - GET  /v1/programs     (Verified 14 Sanjeevani programs catalog)
"""

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, File, Form, Header, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from backend.schemas.rag_schemas import ChatRequest, ChatResponse
from backend.services.rag_service import rag_service
from backend.routers.triage import verify_counsellor_access
from backend.core.logging import logger
from sanjeevani.rag.hybrid_index import BOOK_DIR, EXCLUDED_BOOK_FILES, KB_DIR

router = APIRouter(prefix="/v1", tags=["Book RAG Chatbot (BM25 + Vector + Hybrid)"])
MAX_PDF_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB


@router.get(
    "/rag/status",
    status_code=status.HTTP_200_OK,
    summary="Inspect standalone book/ RAG index status",
)
def get_rag_status():
    return rag_service.get_index_status()


@router.get(
    "/rag/documents",
    status_code=status.HTTP_200_OK,
    summary="List indexed PDFs and structured program catalog sources",
)
def list_rag_documents():
    return rag_service.list_documents()


@router.get(
    "/rag/pdf/{source_file}",
    status_code=status.HTTP_200_OK,
    summary="Serve an indexed non-internal PDF for citation deep-linking",
)
def serve_indexed_pdf(source_file: str):
    try:
        pdf_path = rag_service.get_allowed_pdf_path(source_file)
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(fnf))
    return FileResponse(str(pdf_path), media_type="application/pdf", filename=pdf_path.name)


@router.post(
    "/rag/reindex",
    status_code=status.HTTP_200_OK,
    summary="Rebuild Book RAG index and hot-reload (Counsellor/Admin key required)",
)
def reindex_rag_endpoint(
    use_ocr: bool = True,
    include_kb_programs: bool = True,
    x_counsellor_key: Optional[str] = Header(None),
):
    verify_counsellor_access(x_counsellor_key)
    try:
        return rag_service.reindex(use_ocr=use_ocr, include_kb_programs=include_kb_programs)
    except Exception as exc:
        logger.error(f"RAG reindex failed: {exc}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@router.post(
    "/rag/upload",
    status_code=status.HTTP_200_OK,
    summary="Upload a new PDF into book/ and optionally reindex (Counsellor/Admin key required)",
)
async def upload_rag_pdf_endpoint(
    file: UploadFile = File(...),
    reindex: bool = Form(True),
    use_ocr: bool = Form(True),
    x_counsellor_key: Optional[str] = Header(None),
):
    verify_counsellor_access(x_counsellor_key)
    raw_name = Path(file.filename or "").name
    if not raw_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Only .pdf files are supported.")
    safe_name = re.sub(r"[^A-Za-z0-9._\- ]+", "_", raw_name).strip()
    if not safe_name or safe_name in EXCLUDED_BOOK_FILES:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Filename is empty or reserved/excluded.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded PDF file is empty.")
    if len(content) > MAX_PDF_UPLOAD_BYTES:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="PDF exceeds 25 MB limit.")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="File header is not a valid PDF (%PDF-).")

    BOOK_DIR.mkdir(parents=True, exist_ok=True)
    dest = (BOOK_DIR / safe_name).resolve()
    if dest.parent != BOOK_DIR.resolve():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid destination path.")
    dest.write_bytes(content)

    result = {"uploaded": True, "source_file": safe_name, "bytes": len(content), "reindexed": False}
    if reindex:
        ri = rag_service.reindex(use_ocr=use_ocr, include_kb_programs=True)
        result["reindexed"] = True
        result["meta"] = ri["meta"]
    return result


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="CanSupport AI Book RAG chatbot",
    description=(
        "BM25 + Dense Vector + Hybrid (RRF) + local Cross-Encoder reranking over indexed `book/` PDFs. "
        "Optional consent-gated LLM synthesis activates only when configured in `.env` (`LLM_ENABLED=true`)."
    ),
)
@router.post(
    "/chat/message",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    include_in_schema=False,
)
def chat_endpoint(payload: ChatRequest, request: Request) -> ChatResponse:
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    try:
        return rag_service.answer_chat(payload, request_id)
    except ValueError as ve:
        logger.warning(f"Validation error in book RAG chat: {ve}", extra={"request_id": request_id})
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except Exception as e:
        logger.error(f"Internal error in book RAG chat: {e}", extra={"request_id": request_id})
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while searching the Sanjeevani documents. Please try again.",
        )


class RagFeedbackRequest(BaseModel):
    rating: str = Field(..., pattern="^(up|down)$", description="'up' or 'down'")
    query: str = Field(..., min_length=1, max_length=2000)
    answer_preview: str = Field(default="", max_length=600)
    mode_used: str = Field(default="hybrid", max_length=32)
    doc_filter: Optional[str] = Field(default=None, max_length=200)
    top_chunk_id: Optional[str] = Field(default=None, max_length=120)
    note: Optional[str] = Field(default=None, max_length=400)


@router.post(
    "/rag/feedback",
    status_code=status.HTTP_200_OK,
    summary="Log user thumbs-up/down feedback on CanSupport AI answers",
)
def log_rag_feedback(payload: RagFeedbackRequest):
    KB_DIR.mkdir(parents=True, exist_ok=True)
    fb_path = KB_DIR / "rag_feedback.jsonl"
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "rating": payload.rating,
        "query": payload.query,
        "answer_preview": payload.answer_preview,
        "mode_used": payload.mode_used,
        "doc_filter": payload.doc_filter,
        "top_chunk_id": payload.top_chunk_id,
        "note": payload.note,
    }
    with fb_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"saved": True, "rating": payload.rating}


@router.post(
    "/chat/stream",
    status_code=status.HTTP_200_OK,
    summary="Stream emotion-aware CanSupport AI replies via Server-Sent Events (SSE)",
)
def chat_stream_endpoint(payload: ChatRequest, request: Request):
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    return StreamingResponse(
        rag_service.stream_chat(payload, request_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get(
    "/programs",
    status_code=status.HTTP_200_OK,
    summary="List all verified Sanjeevani programs",
    description="Returns verified oncology handholding, counseling, and nutrition programs.",
)
def list_programs():
    programs = rag_service.programs_cache
    return {"total": len(programs), "total_programs": len(programs), "programs": programs}


@router.get(
    "/hospitals",
    status_code=status.HTTP_200_OK,
    summary="Public directory of Sanjeevani partner hospitals and cities",
    description="Returns verified public partner hospitals and 20 city chapters (zero staff/counsellor names or fabricated counts).",
)
def list_partner_hospitals():
    return rag_service.hospitals_cache
