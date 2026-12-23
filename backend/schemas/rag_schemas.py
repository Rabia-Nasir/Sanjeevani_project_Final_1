"""
Sanjeevani AI - Standalone Book RAG Schemas
Pure BM25 / Dense Vector / Hybrid (RRF) RAG over `book/` PDFs.
Decoupled from EDS scoring, triage escalation, and external LLMs.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, model_validator


class ChatTurn(BaseModel):
    role: str = Field(..., description="'user' or 'assistant'")
    text: str = Field(..., description="Turn text")


class ChatRequest(BaseModel):
    message: Optional[str] = Field(default=None, description="User question")
    query: Optional[str] = Field(default=None, description="Alias for message")
    session_id: Optional[str] = Field(default=None, description="Optional conversation session ID")
    mode: Optional[str] = Field(default="hybrid", description="Retrieval mode: 'hybrid', 'bm25', or 'vector'")
    top_k: Optional[int] = Field(default=5, ge=1, le=12, description="Number of passages to retrieve")
    use_reranker: Optional[bool] = Field(default=True, description="Apply local cross-encoder reranking in hybrid mode")
    use_llm: Optional[bool] = Field(default=None, description="Optional override for grounded LLM synthesis (requires key in .env)")
    doc_filter: Optional[str] = Field(default=None, description="Optional source_file or doc_title filter")
    history: Optional[List[ChatTurn]] = Field(default=None, description="Recent conversation turns for follow-up context")

    @model_validator(mode="before")
    @classmethod
    def reconcile_query_message(cls, data: Any) -> Any:
        if isinstance(data, dict):
            msg = data.get("message") or data.get("query") or ""
            if not str(msg).strip():
                raise ValueError("Chat message or query cannot be empty or whitespace.")
            data["message"] = str(msg).strip()
            data["query"] = str(msg).strip()
            m = str(data.get("mode") or "hybrid").strip().lower()
            if m not in ("hybrid", "bm25", "vector"):
                raise ValueError("mode must be one of: 'hybrid', 'bm25', 'vector'.")
            data["mode"] = m
        return data


class PassageCitation(BaseModel):
    chunk_id: str
    title: str
    source_file: str
    source_type: str = "pdf"
    source_url: Optional[str] = None
    page_start: int = 1
    page_range: str
    rank: int
    bm25_score: float
    vector_score: float
    rrf_score: float
    rerank_score: float = 0.0
    snippet: str


class ChatResponse(BaseModel):
    request_id: str
    session_id: str
    reply: str = Field(..., description="Emotion-aware grounded answer from indexed Sanjeevani documents")
    answer: str = Field(..., description="Alias for reply")
    mode_requested: str
    mode_used: str
    abstained: bool = Field(..., description="True when no strong supporting passage exists or guardrail declined")
    effective_query: str = Field(..., description="Contextualized query used for retrieval")
    citations: List[PassageCitation] = Field(default_factory=list)
    sources: List[str] = Field(default_factory=list)
    retrieval_meta: Dict[str, Any] = Field(default_factory=dict)
    processing_time_ms: float
    # Point 4: Emotion-aware EDS & Guardrail & Triage Escalation coupling
    turn_eds: float = 0.0
    running_eds: float = 0.0
    peak_eds: float = 0.0
    triage_tier: str = "Low"
    primary_emotion: str = "Calm & Composed"
    emotion_key: str = "calm"
    group_eds_window: List[Dict[str, Any]] = Field(default_factory=list)
    is_escalated: bool = False
    escalation_case_id: Optional[str] = None
    crisis_detected: bool = False
    helpline_banner: Optional[str] = None
    guardrail_triggered: Optional[str] = None
    # Module 2 NLP Query Understanding, Language & Low-Confidence Escalation
    language: str = "en"
    intent: str = "general_inquiry"
    secondary_intents: List[str] = Field(default_factory=list)
    intent_confidence: float = 0.0
    entities: Dict[str, List[str]] = Field(default_factory=lambda: {"cities": [], "hospitals": [], "programs": []})
    low_confidence_escalated: bool = False
