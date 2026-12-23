"""
Sanjeevani AI - Triage & Counsellor Management Router
Endpoints:
- POST /v1/triage/session (Multi-turn consultation checkup)
- GET  /v1/counsellor/queue (Protected escalation queue)
- POST /v1/counsellor/resolve (Protected case resolution)
- GET  /v1/counsellor/longitudinal (Protected longitudinal records)
"""

import os
import uuid
from typing import Optional
from fastapi import APIRouter, Header, HTTPException, status, Request
from backend.schemas.triage_schemas import (
    SessionTriageRequest,
    SessionTriageResponse,
    EscalationQueueResponse,
    ResolveCaseRequest,
    ResolveCaseResponse,
    LongitudinalHistoryResponse
)
from backend.services.triage_service import triage_service
from backend.core.logging import logger
from pydantic import BaseModel, Field
from sanjeevani.clinical.counsellor_ops import get_counsellor_ops_assistant

router = APIRouter(prefix="/v1", tags=["Triage & Counsellor Operations"])

COUNSELLOR_AUTH_KEY = os.getenv("COUNSELLOR_AUTH_KEY", "sanjeevani-counsellor-demo-2026")

def verify_counsellor_access(x_counsellor_key: Optional[str] = Header(None)):
    """Guards protected counselor data against unauthenticated public access."""
    if not x_counsellor_key or x_counsellor_key != COUNSELLOR_AUTH_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Access Denied: Valid X-Counsellor-Key header required to access patient escalation queue."
        )

@router.post(
    "/triage/session",
    response_model=SessionTriageResponse,
    status_code=status.HTTP_200_OK,
    summary="Evaluate full multi-turn consultation session",
    description="Processes dialogue turns, identifies peak distress moment, generates counselor plan, and escalates if EDS > 60."
)
def evaluate_session_endpoint(payload: SessionTriageRequest, request: Request) -> SessionTriageResponse:
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    try:
        response = triage_service.evaluate_session(payload, request_id)
        return response
    except Exception as e:
        logger.error(f"Error evaluating session triage: {e}", extra={"request_id": request_id})
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while evaluating the consultation session."
        )

@router.get(
    "/counsellor/queue",
    response_model=EscalationQueueResponse,
    status_code=status.HTTP_200_OK,
    summary="Get priority escalation queue (Counsellor only)",
    description="Requires X-Counsellor-Key header for authentication."
)
def get_escalation_queue_endpoint(
    x_counsellor_key: Optional[str] = Header(None)
) -> EscalationQueueResponse:
    verify_counsellor_access(x_counsellor_key)
    return triage_service.get_escalation_queue()

@router.post(
    "/counsellor/resolve",
    response_model=ResolveCaseResponse,
    status_code=status.HTTP_200_OK,
    summary="Resolve and close an escalation case (Counsellor only)",
    description="Requires X-Counsellor-Key header for authentication."
)
def resolve_case_endpoint(
    payload: ResolveCaseRequest,
    x_counsellor_key: Optional[str] = Header(None)
) -> ResolveCaseResponse:
    verify_counsellor_access(x_counsellor_key)
    return triage_service.resolve_escalation_case(payload)

@router.get(
    "/counsellor/longitudinal",
    response_model=LongitudinalHistoryResponse,
    status_code=status.HTTP_200_OK,
    summary="Get 30-day longitudinal recovery trajectory",
    description="Requires X-Counsellor-Key header for authentication."
)
def get_longitudinal_endpoint(
    x_counsellor_key: Optional[str] = Header(None)
) -> LongitudinalHistoryResponse:
    verify_counsellor_access(x_counsellor_key)
    return triage_service.get_longitudinal_history()


@router.get(
    "/counsellor/analytics",
    status_code=status.HTTP_200_OK,
    summary="Get anonymous patient query-pattern analytics (Counsellor only)",
    description="Requires X-Counsellor-Key header. Aggregates anonymous query_analytics.jsonl, feedback, and queue breakdown.",
)
def get_counsellor_analytics_endpoint(
    x_counsellor_key: Optional[str] = Header(None)
):
    verify_counsellor_access(x_counsellor_key)
    return triage_service.get_query_analytics()


class CounsellorChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000, description="Counsellor/volunteer operational question")


class SaveCounselorPlanRequest(BaseModel):
    session_id: str = Field(default="SESSION-CHECKUP", max_length=120)
    counsellor_name: str = Field(default="Authorized Counselor", max_length=120)
    session_eds: float = Field(default=0.0, ge=0.0, le=100.0)
    plan_text: str = Field(..., min_length=3, max_length=6000)
    original_rag_plan: Optional[str] = Field(default=None, max_length=6000)
    sources: list = Field(default_factory=list)


@router.post(
    "/counsellor/plan",
    status_code=status.HTTP_200_OK,
    summary="Save an edited RAG-grounded counselor guidance plan (Counsellor only)",
    description="Appends the counselor-reviewed plan locally to knowledge_base/session_counselor_plans.jsonl. Requires valid X-Counsellor-Key.",
)
def save_counselor_plan_endpoint(
    payload: SaveCounselorPlanRequest,
    x_counsellor_key: Optional[str] = Header(None),
):
    import json
    from datetime import datetime, timezone
    from pathlib import Path

    verify_counsellor_access(x_counsellor_key)
    kb_dir = Path(__file__).resolve().parent.parent.parent / "knowledge_base"
    kb_dir.mkdir(parents=True, exist_ok=True)
    log_path = kb_dir / "session_counselor_plans.jsonl"
    saved_at = datetime.now(timezone.utc).isoformat()
    record = {
        "saved_at_utc": saved_at,
        "session_id": payload.session_id,
        "counsellor_name": payload.counsellor_name,
        "session_eds": round(float(payload.session_eds), 1),
        "edited_by_counsellor": bool(payload.original_rag_plan is not None and payload.plan_text.strip() != payload.original_rag_plan.strip()),
        "plan_text": payload.plan_text.strip(),
        "sources": [s.get("title", "") for s in (payload.sources or []) if isinstance(s, dict)],
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {
        "saved": True,
        "saved_at_utc": saved_at,
        "edited_by_counsellor": record["edited_by_counsellor"],
        "storage": "knowledge_base/session_counselor_plans.jsonl",
    }


class AffectFeedbackRequest(BaseModel):
    rating: str = Field(..., pattern="^(up|down)$", description="'up' or 'down'")
    channel: str = Field(default="voice_check", max_length=40)
    input_mode: str = Field(default="text", max_length=20)
    predicted_label: str = Field(default="", max_length=120)
    eds_score: float = Field(default=0.0, ge=0.0, le=100.0)
    note_preview: str = Field(default="", max_length=300)


@router.post(
    "/feedback/affect",
    status_code=status.HTTP_200_OK,
    summary="Log simple thumbs-up/down feedback on Voice & Note Check predictions",
)
def log_affect_feedback(payload: AffectFeedbackRequest):
    import json
    from datetime import datetime, timezone
    from pathlib import Path

    kb_dir = Path(__file__).resolve().parent.parent.parent / "knowledge_base"
    kb_dir.mkdir(parents=True, exist_ok=True)
    fb_path = kb_dir / "affect_feedback.jsonl"
    rec = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "rating": payload.rating,
        "channel": payload.channel,
        "input_mode": payload.input_mode,
        "predicted_label": payload.predicted_label,
        "eds_score": round(float(payload.eds_score), 1),
        "note_preview": payload.note_preview,
    }
    with fb_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"saved": True, "rating": payload.rating}


@router.post(
    "/counsellor/chat",
    status_code=status.HTTP_200_OK,
    summary="Authenticated Counsellor / Volunteer Ops Assistant (Tool Calling + Book RAG)",
    description=(
        "Protected read-only tool-calling chatbot for counsellors and volunteers. "
        "Supports hospital registration status, intake & accepted cancer types, live queue summary, "
        "counselor desk directory, and Book Hybrid RAG fallback. Requires valid X-Counsellor-Key."
    ),
)
def counsellor_chat_endpoint(
    payload: CounsellorChatRequest,
    x_counsellor_key: Optional[str] = Header(None),
):
    verify_counsellor_access(x_counsellor_key)
    ops = get_counsellor_ops_assistant()
    return ops.answer(payload.message.strip(), actor_role="counsellor")
