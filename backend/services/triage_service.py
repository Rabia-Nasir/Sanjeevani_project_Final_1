"""
Sanjeevani AI - Triage & Counsellor Service (Gradio-free).
Thread-safe management of escalation queues, case resolutions, and session triage.
"""

import json
import os
import sys
import time
import threading
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from sanjeevani.clinical.calibrated_escalation import compute_calibrated_escalation
from sanjeevani.clinical.counsellor import get_counsellor_manager
from sanjeevani.clinical.soap import get_soap_manager
from sanjeevani.clinical.triage import (
    compute_eds_triage,
    generate_rag_counselor_plan,
    project_text_to_panas,
)
from sanjeevani.features.text_features import extract_clinical_entities
from backend.schemas.triage_schemas import (
    EscalationCase,
    EscalationQueueResponse,
    EvaluatedTurnOutput,
    LongitudinalHistoryResponse,
    LongitudinalSessionItem,
    ResolveCaseRequest,
    ResolveCaseResponse,
    SessionTriageRequest,
    SessionTriageResponse,
)
from backend.core.config import settings
from backend.core.logging import logger

QUEUE_LOCK = threading.Lock()
HISTORY_LOCK = threading.Lock()


class TriageAndEscalationService:
    def __init__(self) -> None:
        logger.info("Initializing TriageAndEscalationService (Gradio-free, thread-safe)...")
        self.counsellor_mgr = get_counsellor_manager()
        self.soap_mgr = get_soap_manager()
        self.version = "Sanjeevani-Triage-v2.2"

    def evaluate_session(self, req: SessionTriageRequest, request_id: str) -> SessionTriageResponse:
        t0 = time.perf_counter()
        session_id = req.session_id or f"sess_{request_id[:8]}"

        evaluated_turns_out: List[EvaluatedTurnOutput] = []
        session_distress_list = []
        peak_moment = None
        peak_distress = -1.0
        all_entities: Dict[str, List[str]] = {}

        for idx, turn in enumerate(req.turns):
            txt = turn.text
            prosody = {
                "f0_std_hz": turn.f0_std_hz or 10.0,
                "rms_mean": turn.rms_mean or 0.04,
                "zcr_mean": turn.zcr_mean or 0.04,
                "jitter_proxy": turn.jitter_proxy or 0.015,
                "f0_mean_hz": 140.0,
            }
            text_panas = project_text_to_panas(txt)
            ents = extract_clinical_entities(txt)
            for k, v in ents.items():
                all_entities[k] = sorted(list(set(all_entities.get(k, []) + v)))

            turn_triage = compute_eds_triage({
                "scores": text_panas["scores"],
                "pa_sum": text_panas["pa_sum"],
                "na_sum": text_panas["na_sum"],
                "has_escalation": text_panas["has_escalation"],
                "biomarkers": prosody,
                "vad": None,
                "eval_text": txt,
            })
            turn_eds = turn_triage["eds"]
            session_distress_list.append(turn_eds)

            if turn_eds > peak_distress:
                peak_distress = turn_eds
                peak_moment = {
                    "time_str": f"{int(turn.timestamp_start // 60):02d}:{int(turn.timestamp_start % 60):02d}",
                    "text": txt,
                    "distress": turn_eds,
                }

            st, et = turn.timestamp_start, turn.timestamp_end
            evaluated_turns_out.append(
                EvaluatedTurnOutput(
                    turn_num=idx + 1,
                    timestamp=f"{int(st // 60):02d}:{int(st % 60):02d} - {int(et // 60):02d}:{int(et % 60):02d}",
                    text=txt,
                    turn_eds=turn_eds,
                    vocal_status=turn_triage["badge"],
                    primary_emotion=turn_triage["primary_emo"][2],
                    entities=ents,
                )
            )

        avg_distress = float(sum(session_distress_list) / max(1, len(session_distress_list)))
        session_eds = round(0.60 * avg_distress + 0.40 * max(0.0, peak_distress), 1)

        escalate = session_eds > 60.0
        escalation_case_id = None
        if session_eds > 80.0:
            level, urgency = "4", "🔴 Priority Review Required"
        elif session_eds > 60.0:
            level, urgency = "3", "🟠 Counsellor Attention Recommended"
        elif session_eds > 30.0:
            level, urgency = "2", "🟡 Support Resources Offered"
        else:
            level, urgency = "1", "🟢 Healthy Conversational Balance"

        counselor_plan, counselor_plan_sources = generate_rag_counselor_plan(
            session_eds, peak_moment, all_entities, use_llm=False, use_reranker=False
        )

        if escalate:
            with QUEUE_LOCK:
                esc_item = self.counsellor_mgr.add_escalation(
                    query=peak_moment["text"] if peak_moment else (req.turns[0].text if req.turns else "High distress"),
                    eds=session_eds,
                    lang=req.language or "English",
                    city=req.hospital.split()[0] if req.hospital else "National Desk",
                    hospital=req.hospital or "Sanjeevani Tele-Desk",
                )
                escalation_case_id = esc_item.get("id")

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return SessionTriageResponse(
            request_id=request_id,
            session_id=session_id,
            session_eds=session_eds,
            peak_distress=peak_distress,
            triage_level=level,
            urgency_category=urgency,
            escalate_to_counsellor=escalate,
            escalation_case_id=escalation_case_id,
            evaluated_turns=evaluated_turns_out,
            counselor_plan=counselor_plan,
            counselor_plan_sources=counselor_plan_sources,
            rag_grounded=bool(counselor_plan_sources),
            causal_reasoning_html=f"<div>Peak distress detected: {peak_distress}% at {peak_moment['time_str'] if peak_moment else '00:00'}</div>",
            processing_time_ms=elapsed_ms,
            safety_disclaimer=settings.SAFETY_DISCLAIMER,
        )

    def upsert_ask_sanjeevani_escalation(
        self,
        session_id: str,
        summary_query: str,
        running_eds: float,
        peak_eds: float,
        primary_emotion: str,
        group_eds_window: List[Dict[str, Any]],
        crisis_detected: bool = False,
        xai_breakdown: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        with QUEUE_LOCK:
            return self.counsellor_mgr.upsert_chat_escalation(
                session_id=session_id,
                summary_query=summary_query,
                running_eds=running_eds,
                peak_eds=peak_eds,
                primary_emotion=primary_emotion,
                group_eds_window=group_eds_window,
                crisis_detected=crisis_detected,
                xai_breakdown=xai_breakdown,
            )

    def add_low_confidence_rag_escalation(
        self,
        session_id: str,
        query: str,
        intent: str,
        cities: List[str],
        hospitals: List[str],
        programs: List[str],
        running_eds: float = 0.0,
        xai_breakdown: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        with QUEUE_LOCK:
            return self.counsellor_mgr.add_low_confidence_escalation(
                session_id=session_id,
                query=query,
                intent=intent,
                cities=cities,
                hospitals=hospitals,
                programs=programs,
                running_eds=running_eds,
                xai_breakdown=xai_breakdown,
            )

    def get_escalation_queue(self) -> EscalationQueueResponse:
        with QUEUE_LOCK:
            self.counsellor_mgr._load_queue()
            cases_raw = self.counsellor_mgr.queue
            pending = sum(1 for c in cases_raw if c.get("status") == "PENDING")
            resolved = sum(1 for c in cases_raw if c.get("status") == "RESOLVED")
            cases_out = []
            for c in cases_raw:
                src = c.get("source", "session_checkup")
                c_eds = float(c.get("eds", 75.0))
                c_peak = float(c["peak_eds"]) if c.get("peak_eds") is not None else c_eds
                grp = c.get("group_eds_window") or []
                xai = c.get("xai_breakdown")
                if not xai:
                    is_unans = src == "ask_sanjeevani_low_confidence"
                    sustained = sum(1 for g in grp[-3:] if float(g.get("eds", 0.0)) >= 45.0) >= 2
                    crisis_guess = "Priority Review" in str(c.get("urgency", "")) and c_peak >= 90.0
                    xai = compute_calibrated_escalation(
                        eds=c_eds,
                        peak_eds=c_peak,
                        retrieval_confidence=(0.22 if is_unans else None),
                        is_domain_query=True,
                        crisis_detected=crisis_guess,
                        sustained_distress=sustained,
                        source=src,
                    )
                cases_out.append(
                    EscalationCase(
                        id=c.get("id", "ESC-000"),
                        timestamp=c.get("timestamp", ""),
                        session_id=c.get("session_id", ""),
                        patient_name=c.get("patient_name", "Anonymous"),
                        city=c.get("city", "Mumbai"),
                        hospital=c.get("hospital", "TMH"),
                        patient_query=c.get("patient_query", ""),
                        language=c.get("language", "English"),
                        eds=c_eds,
                        urgency=c.get("urgency", "High"),
                        status=c.get("status", "PENDING"),
                        suggested_reply=c.get("suggested_reply", ""),
                        counsellor_action=c.get("counsellor_action", ""),
                        source=src,
                        peak_eds=float(c["peak_eds"]) if c.get("peak_eds") is not None else None,
                        primary_emotion=c.get("primary_emotion"),
                        intent=c.get("intent"),
                        group_eds_window=grp,
                        resolved_reply=c.get("resolved_reply"),
                        resolved_by=c.get("resolved_by"),
                        resolved_at=c.get("resolved_at"),
                        delivery_status=c.get("delivery_status"),
                        xai_breakdown=xai,
                    )
                )
            return EscalationQueueResponse(
                total_cases=len(cases_out),
                pending_count=pending,
                resolved_count=resolved,
                cases=cases_out,
            )

    def resolve_escalation_case(self, req: ResolveCaseRequest) -> ResolveCaseResponse:
        with QUEUE_LOCK:
            approved_reply = (req.reply_text or req.resolution_notes or "").strip()
            success = self.counsellor_mgr.resolve_escalation(
                esc_id=req.case_id,
                final_reply=approved_reply,
                counsellor_name=req.counsellor_name,
                delivery_channel=req.delivery_channel or "local_log",
            )
            delivery_status = (
                "OPENED_MAILTO_CLIENT_LOGGED_LOCAL"
                if req.delivery_channel == "mailto"
                else "SAVED_LOCAL_NO_SMTP"
            )
            msg = (
                f"Case {req.case_id} resolved by {req.counsellor_name} ({delivery_status})"
                if success
                else f"Case {req.case_id} not found"
            )
            return ResolveCaseResponse(
                status="success" if success else "not_found",
                case_id=req.case_id,
                message=msg,
                resolved_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                delivery_status=delivery_status if success else "NOT_FOUND",
            )

    def get_query_analytics(self) -> Dict[str, Any]:
        """Aggregates real anonymous query patterns, feedback, and queue breakdown (zero fake data)."""
        kb_dir = Path(BASE_DIR) / "knowledge_base"
        q_log = kb_dir / "query_analytics.jsonl"
        fb_log = kb_dir / "rag_feedback.jsonl"

        events: List[Dict[str, Any]] = []
        if q_log.exists():
            for ln in q_log.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                try:
                    events.append(json.loads(ln))
                except Exception:
                    continue

        intents = Counter(str(e.get("intent", "general_inquiry")) for e in events)
        emotions = Counter(str(e.get("emotion_key", "calm")) for e in events)
        languages = Counter(str(e.get("language", "en")) for e in events)
        tiers = Counter(str(e.get("triage_tier", "Low")) for e in events)
        guardrails = Counter(str(e["guardrail_triggered"]) for e in events if e.get("guardrail_triggered"))
        cities = Counter(c for e in events for c in (e.get("cities") or []))
        hospitals = Counter(h for e in events for h in (e.get("hospitals") or []))
        programs = Counter(p for e in events for p in (e.get("programs") or []))
        sessions = {str(e.get("session_hash", "")) for e in events if e.get("session_hash")}
        n = len(events)
        abstains = sum(1 for e in events if e.get("abstained"))
        eds_esc = sum(1 for e in events if e.get("eds_escalated"))
        lc_esc = sum(1 for e in events if e.get("low_confidence_escalated"))
        avg_lat = round(sum(float(e.get("latency_ms", 0.0)) for e in events) / n, 1) if n else 0.0
        avg_eds = round(sum(float(e.get("turn_eds", 0.0)) for e in events) / n, 1) if n else 0.0

        fb_up = fb_down = 0
        recent_downs: List[Dict[str, Any]] = []
        if fb_log.exists():
            for ln in fb_log.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                    if rec.get("rating") == "up":
                        fb_up += 1
                    elif rec.get("rating") == "down":
                        fb_down += 1
                        recent_downs.append({
                            "source": "CanSupport AI",
                            "label": str(rec.get("query") or "")[:120],
                            "detail": str(rec.get("mode_used") or "hybrid"),
                            "timestamp_utc": rec.get("timestamp_utc", ""),
                        })
                except Exception:
                    continue

        aff_log = kb_dir / "affect_feedback.jsonl"
        aff_up = aff_down = 0
        if aff_log.exists():
            for ln in aff_log.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                    if rec.get("rating") == "up":
                        aff_up += 1
                    elif rec.get("rating") == "down":
                        aff_down += 1
                        recent_downs.append({
                            "source": "Voice & Note Check",
                            "label": str(rec.get("note_preview") or rec.get("predicted_label") or "Voice sample")[:120],
                            "detail": f"{rec.get('predicted_label', '')} • EDS {rec.get('eds_score', 0)}%",
                            "timestamp_utc": rec.get("timestamp_utc", ""),
                        })
                except Exception:
                    continue
        recent_downs.sort(key=lambda x: x.get("timestamp_utc", ""), reverse=True)

        with QUEUE_LOCK:
            self.counsellor_mgr._load_queue()
            q_rows = list(self.counsellor_mgr.queue)
        by_source = Counter(str(c.get("source", "session_checkup")) for c in q_rows)

        def _top(cnt: Counter, limit: int = 8) -> List[Dict[str, Any]]:
            return [{"label": k, "count": v} for k, v in cnt.most_common(limit)]

        return {
            "privacy_notice": "Anonymous aggregates only — zero raw patient text or PII stored in query_analytics.jsonl.",
            "total_queries": n,
            "unique_sessions": len(sessions),
            "avg_latency_ms": avg_lat,
            "avg_turn_eds": avg_eds,
            "abstain_count": abstains,
            "abstain_rate": round(abstains / n, 4) if n else 0.0,
            "eds_escalations_logged": eds_esc,
            "low_confidence_escalations_logged": lc_esc,
            "intent_distribution": _top(intents),
            "emotion_distribution": _top(emotions),
            "language_distribution": _top(languages),
            "triage_tier_distribution": _top(tiers),
            "guardrail_counts": _top(guardrails),
            "top_cities": _top(cities),
            "top_hospitals": _top(hospitals),
            "top_programs": _top(programs),
            "feedback_summary": {"up": fb_up, "down": fb_down, "total": fb_up + fb_down},
            "affect_feedback_summary": {"up": aff_up, "down": aff_down, "total": aff_up + aff_down},
            "recent_down_feedback": recent_downs[:8],
            "queue_summary": {
                "total": len(q_rows),
                "pending": sum(1 for c in q_rows if c.get("status") == "PENDING"),
                "resolved": sum(1 for c in q_rows if c.get("status") == "RESOLVED"),
                "by_source": dict(by_source),
            },
            "smtp_configured": bool(os.getenv("SMTP_HOST", "").strip()),
        }

    def get_longitudinal_history(self) -> LongitudinalHistoryResponse:
        with HISTORY_LOCK:
            self.soap_mgr._load_history()
            items = [
                LongitudinalSessionItem(
                    day=r.get("day", 1),
                    date=r.get("date", ""),
                    stage=r.get("stage", "Checkup"),
                    pa=float(r.get("pa", 20.0)),
                    na=float(r.get("na", 20.0)),
                    eds=float(r.get("eds", 50.0)),
                    primary_emotion=r.get("primary_emotion", "Neutral"),
                )
                for r in self.soap_mgr.history
            ]
            trend = "Stabilizing & Positive Recovery" if len(items) > 1 and items[-1].eds < items[0].eds else "Active Monitoring"
            return LongitudinalHistoryResponse(
                patient_journey="Sanjeevani 30-Day Recovery & Rehabilitation Cohort",
                total_sessions=len(items),
                trajectory=items,
                recovery_trend=trend,
            )


triage_service = TriageAndEscalationService()
