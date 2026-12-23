"""
Sanjeevani AI - Emotion-Aware CanSupport AI Book RAG Service.
Combines BM25Okapi + Dense Vector (bge-small) + Cross-Encoder Reranker + Guardrails
+ Rolling Group EDS Emotion Tracking + Direct Counsellor Triage Auto-Escalation
+ Optional consent-gated LLM synthesis + SSE streaming.
"""

import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from sanjeevani.clinical.calibrated_escalation import (
    compute_calibrated_escalation,
    estimate_emotion_confidence_from_eds,
    estimate_retrieval_confidence,
)
from sanjeevani.clinical.rag import get_rag_engine
from sanjeevani.clinical.triage import compute_eds_triage, project_text_to_panas
from sanjeevani.rag.guardrails import (
    SANJEEVANI_HELPLINE_TEXT,
    check_guardrails,
    empathetic_opener_for_emotion,
)
from sanjeevani.rag.query_understanding import (
    classify_intent,
    detect_language,
    extract_entities,
    is_sanjeevani_domain_query,
    log_query_analytics,
    normalize_query_for_retrieval,
)
from sanjeevani.rag.hybrid_index import BOOK_DIR, EXCLUDED_BOOK_FILES, build_book_index
from sanjeevani.rag.live_fallback import try_live_website_fallback
from sanjeevani.rag.llm_synthesizer import (
    get_llm_config,
    synthesize_with_llm,
    translate_query_to_english,
)
from backend.schemas.rag_schemas import ChatRequest, ChatResponse, PassageCitation
from backend.services.triage_service import triage_service
from backend.core.logging import logger, mask_text_summary

_GREETINGS = {
    "hi", "hello", "hey", "good morning", "good afternoon", "good evening",
    "namaste", "namaskar", "hello ji", "नमस्ते", "नमस्कार",
    "thanks", "thank you", "thank you very much", "thx", "ok thanks",
    "shukriya", "dhanyavaad", "dhanyawad", "धन्यवाद", "शुक्रिया",
}


def _score_single_message_emotion(text: str) -> Dict[str, Any]:
    """Fast deterministic PANAS-20 + Section 8 EDS evaluation (<2 ms per message)."""
    panas = project_text_to_panas(text)
    triage_out = compute_eds_triage({
        "scores": panas["scores"],
        "pa_sum": panas["pa_sum"],
        "na_sum": panas["na_sum"],
        "has_escalation": panas["has_escalation"],
        "biomarkers": {"f0_std_hz": 12.0, "rms_mean": 0.04, "zcr_mean": 0.04, "jitter_proxy": 0.015, "f0_mean_hz": 140.0},
        "vad": None,
        "eval_text": text,
    })
    p_emo = triage_out["primary_emo"]
    return {
        "eds": round(float(triage_out["eds"]), 1),
        "emotion_key": str(p_emo[0]),
        "primary_emotion": str(p_emo[2]),
        "has_escalation": bool(panas["has_escalation"]),
    }


def _eds_tier(eds: float, crisis: bool) -> str:
    if crisis or eds >= 80.0:
        return "Critical"
    if eds >= 60.0:
        return "High"
    if eds >= 35.0:
        return "Moderate"
    return "Low"


class RAGInferenceService:
    def __init__(self) -> None:
        logger.info("Initializing RAGInferenceService (Emotion-Aware Book RAG + Guardrails + Counsellor Triage)...")
        self.rag_engine = get_rag_engine()
        self.version = "Sanjeevani-EmotionAwareBookRAG-v4.0"
        self.programs_cache: List[Dict[str, Any]] = self._load_programs_catalog()
        self.hospitals_cache: Dict[str, Any] = self._load_partner_hospitals()
        self._session_lock = threading.Lock()
        self._session_windows: Dict[str, List[Dict[str, Any]]] = {}

    @staticmethod
    def _load_programs_catalog() -> List[Dict[str, Any]]:
        kb_path = Path(BASE_DIR) / "knowledge_base" / "sanjeevani_kb.json"
        if not kb_path.exists():
            return []
        try:
            docs = json.loads(kb_path.read_text(encoding="utf-8"))
            programs = []
            for d in docs:
                if d.get("type") == "program":
                    meta = d.get("metadata", {})
                    programs.append({
                        "id": d.get("id"),
                        "title": d.get("title"),
                        "category": d.get("category"),
                        "description": meta.get("description", ""),
                        "eligibility": meta.get("eligibility", ""),
                        "contact": meta.get("contact", ""),
                    })
            return programs
        except Exception:
            return []

    @staticmethod
    def _load_partner_hospitals() -> Dict[str, Any]:
        h_path = Path(BASE_DIR) / "knowledge_base" / "sanjeevani_partner_hospitals.json"
        if not h_path.exists():
            return {"total_cities": 0, "total_hospitals": 0, "cities": [], "hospitals": []}
        try:
            return json.loads(h_path.read_text(encoding="utf-8"))
        except Exception:
            return {"total_cities": 0, "total_hospitals": 0, "cities": [], "hospitals": []}

    def get_index_status(self) -> Dict[str, Any]:
        return self.rag_engine.status()

    def list_documents(self) -> Dict[str, Any]:
        st = self.rag_engine.status()
        docs = list(st.get("documents", []))
        if st.get("program_catalog_entries", 0) > 0:
            docs.append({
                "source_file": "sanjeevani_kb.json",
                "doc_title": "Sanjeevani Programs Catalog",
                "source_type": "program_catalog",
                "total_pages": 1,
                "indexed_pages": 1,
                "ocr_pages": 0,
                "skipped_low_text_pages": 0,
                "chunks": int(st["program_catalog_entries"]),
            })
        if st.get("hospital_directory_entries", 0) > 0:
            docs.append({
                "source_file": "sanjeevani_partner_hospitals.json",
                "doc_title": "Sanjeevani Partner Hospitals Directory",
                "source_type": "hospital_directory",
                "total_pages": int(st.get("hospital_directory_entries", 0)),
                "indexed_pages": int(st.get("hospital_directory_entries", 0)),
                "ocr_pages": 0,
                "skipped_low_text_pages": 0,
                "chunks": int(st["hospital_directory_entries"]),
            })
        if st.get("website_chunks", 0) > 0:
            docs.append({
                "source_file": ".web",
                "doc_title": f"Sanjeevani Website ({st.get('website_pages_indexed', 0)} pages)",
                "source_type": "website",
                "total_pages": int(st.get("website_pages_indexed", 0)),
                "indexed_pages": int(st.get("website_pages_indexed", 0)),
                "ocr_pages": 0,
                "skipped_low_text_pages": 0,
                "chunks": int(st["website_chunks"]),
            })
        return {
            "total_pdf_documents": int(st.get("total_documents", 0)),
            "program_catalog_entries": int(st.get("program_catalog_entries", 0)),
            "website_pages_indexed": int(st.get("website_pages_indexed", 0)),
            "website_chunks": int(st.get("website_chunks", 0)),
            "total_chunks": int(st.get("total_chunks", 0)),
            "documents": docs,
        }

    def get_allowed_pdf_path(self, source_file: str) -> Path:
        clean_name = Path(source_file).name
        if clean_name != source_file or clean_name in EXCLUDED_BOOK_FILES or not clean_name.lower().endswith(".pdf"):
            raise ValueError("Invalid or disallowed PDF filename.")
        indexed = {d.get("source_file") for d in self.rag_engine.status().get("documents", [])}
        if clean_name not in indexed:
            raise FileNotFoundError(f"PDF not indexed: {clean_name}")
        target = (BOOK_DIR / clean_name).resolve()
        if target.parent != BOOK_DIR.resolve() or not target.exists():
            raise FileNotFoundError(f"PDF file not found: {clean_name}")
        return target

    def reindex(self, use_ocr: bool = True, include_kb_programs: bool = True) -> Dict[str, Any]:
        meta = build_book_index(use_ocr=use_ocr, include_kb_programs=include_kb_programs)
        self.rag_engine.reload()
        self.programs_cache = self._load_programs_catalog()
        self.hospitals_cache = self._load_partner_hospitals()
        return {"reindexed": True, "meta": meta}

    def _update_session_eds_group(
        self,
        session_id: str,
        current_text: str,
        history: List[Dict[str, str]],
        crisis_detected: bool,
        skip_window: bool = False,
    ) -> Dict[str, Any]:
        emo = _score_single_message_emotion(current_text)
        turn_eds = max(emo["eds"], 92.0) if crisis_detected else emo["eds"]

        with self._session_lock:
            window = self._session_windows.get(session_id)
            if window is None:
                # Reconstruct prior user turns from request history on fresh server boot
                window = []
                prior_users = [
                    str(t.get("text", "")).strip()
                    for t in history
                    if str(t.get("role", "")).lower() == "user"
                    and str(t.get("text", "")).strip().lower().rstrip("!.?") not in _GREETINGS
                ]
                for i, ptxt in enumerate(prior_users[-3:], start=1):
                    pe = _score_single_message_emotion(ptxt)
                    window.append({
                        "turn": i,
                        "text": ptxt[:160],
                        "eds": pe["eds"],
                        "emotion": pe["primary_emotion"],
                        "emotion_key": pe["emotion_key"],
                    })

            if not skip_window:
                next_turn = (window[-1]["turn"] + 1) if window else 1
                window.append({
                    "turn": next_turn,
                    "text": current_text[:160],
                    "eds": round(float(turn_eds), 1),
                    "emotion": emo["primary_emotion"],
                    "emotion_key": emo["emotion_key"],
                })
                window = window[-4:]
                self._session_windows[session_id] = window

        if not window:
            return {
                "turn_eds": round(float(turn_eds), 1),
                "running_eds": round(float(turn_eds), 1),
                "peak_eds": round(float(turn_eds), 1),
                "triage_tier": _eds_tier(turn_eds, crisis_detected),
                "primary_emotion": emo["primary_emotion"],
                "emotion_key": emo["emotion_key"],
                "group_eds_window": [],
                "should_escalate": crisis_detected,
            }

        eds_vals = [float(x["eds"]) for x in window]
        avg_eds = sum(eds_vals) / len(eds_vals)
        peak_eds = max(eds_vals)
        running_eds = round(0.55 * avg_eds + 0.45 * peak_eds, 1)
        if crisis_detected:
            running_eds = max(running_eds, 92.0)
            peak_eds = max(peak_eds, 92.0)

        recent_3 = window[-3:]
        sustained_distress = sum(1 for x in recent_3 if float(x["eds"]) >= 45.0) >= 2
        should_escalate = (not skip_window) and (crisis_detected or running_eds >= 60.0 or sustained_distress)

        return {
            "turn_eds": round(float(turn_eds), 1),
            "running_eds": round(float(running_eds), 1),
            "peak_eds": round(float(peak_eds), 1),
            "triage_tier": _eds_tier(running_eds, crisis_detected),
            "primary_emotion": emo["primary_emotion"],
            "emotion_key": emo["emotion_key"],
            "group_eds_window": list(window),
            "should_escalate": should_escalate,
        }

    def answer_chat(self, req: ChatRequest, request_id: str) -> ChatResponse:
        t0 = time.perf_counter()
        query = (req.message or "").strip()
        ql = query.lower().rstrip("!.?")
        session_id = req.session_id or f"ask_{request_id[:8]}"
        history = [{"role": t.role, "text": t.text} for t in (req.history or [])]

        logger.info(
            f"Processing emotion-aware CanSupport AI query (mode={req.mode}, sess={session_id}): {mask_text_summary(query)}",
            extra={"request_id": request_id},
        )

        is_greeting = ql in _GREETINGS
        lang = detect_language(query)
        query_translated_via_llm = False
        if not is_greeting and lang in ("hi", "hinglish"):
            translated_en = (
                translate_query_to_english(query, language=lang, history=history)
                if req.use_llm is not False
                else None
            )
            if translated_en:
                retrieval_q = translated_en
                query_translated_via_llm = True
            else:
                retrieval_q = normalize_query_for_retrieval(query, language=lang)
        else:
            retrieval_q = query

        if is_greeting:
            entities = {"cities": [], "hospitals": [], "programs": []}
            intent_info = {"primary_intent": "general_inquiry", "secondary_intents": [], "confidence": 1.0, "matched_cues": []}
        else:
            ent_raw = extract_entities(query)
            if retrieval_q != query:
                ent_en = extract_entities(retrieval_q)
                entities = {
                    k: list(dict.fromkeys(ent_raw.get(k, []) + ent_en.get(k, [])))
                    for k in ("cities", "hospitals", "programs")
                }
                intent_info = classify_intent(f"{query} {retrieval_q}", entities)
            else:
                entities = ent_raw
                intent_info = classify_intent(query, entities)

        guard = {"triggered": False, "category": None, "block_rag": False, "crisis_detected": False, "refusal_message": None, "helpline_banner": None}
        if not is_greeting:
            guard = check_guardrails(query, language=lang)

        skip_eds_window = is_greeting or guard["category"] in ("internal_dev", "live_db_pii")
        emo_state = self._update_session_eds_group(
            session_id=session_id,
            current_text=retrieval_q,
            history=history,
            crisis_detected=bool(guard["crisis_detected"]),
            skip_window=skip_eds_window,
        )

        # Escalate the last group of distressed messages directly into Counsellor Triage queue
        is_escalated = False
        escalation_case_id: Optional[str] = None
        if emo_state["should_escalate"]:
            grp = emo_state["group_eds_window"]
            grp_summary = " | ".join(
                f"T{g['turn']} ({g['eds']:.0f}% {g['emotion_key']}): {g['text']}" for g in grp[-3:]
            )
            c_emo_val, c_emo_src = estimate_emotion_confidence_from_eds(emo_state["running_eds"])
            sustained_flag = sum(1 for x in grp[-3:] if float(x.get("eds", 0.0)) >= 45.0) >= 2
            xai_chat = compute_calibrated_escalation(
                eds=emo_state["running_eds"],
                peak_eds=emo_state["peak_eds"],
                emotion_confidence=c_emo_val,
                emotion_conf_source=c_emo_src,
                is_domain_query=True,
                crisis_detected=bool(guard["crisis_detected"]),
                sustained_distress=sustained_flag,
                source="ask_sanjeevani_chat",
            )
            esc_item = triage_service.upsert_ask_sanjeevani_escalation(
                session_id=session_id,
                summary_query=grp_summary or query,
                running_eds=emo_state["running_eds"],
                peak_eds=emo_state["peak_eds"],
                primary_emotion=emo_state["primary_emotion"],
                group_eds_window=grp,
                crisis_detected=bool(guard["crisis_detected"]),
                xai_breakdown=xai_chat,
            )
            is_escalated = True
            escalation_case_id = esc_item.get("id")

        helpline_banner = guard["helpline_banner"]
        if not helpline_banner and (emo_state["running_eds"] >= 45.0 or is_escalated):
            helpline_banner = SANJEEVANI_HELPLINE_TEXT

        # Guardrail short-circuit (crisis / medical_rx / live_db_pii / internal_dev)
        if guard["block_rag"]:
            reply_text = str(guard["refusal_message"])
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            log_query_analytics(
                session_id=session_id,
                query=query,
                intent_info=intent_info,
                entities=entities,
                emotion_key=emo_state["emotion_key"],
                turn_eds=emo_state["turn_eds"],
                running_eds=emo_state["running_eds"],
                triage_tier=emo_state["triage_tier"],
                mode_used=f"guardrail:{guard['category']}",
                abstained=True,
                eds_escalated=is_escalated,
                low_confidence_escalated=False,
                guardrail_triggered=guard["category"],
                latency_ms=elapsed_ms,
                language=lang,
            )
            return ChatResponse(
                request_id=request_id,
                session_id=session_id,
                reply=reply_text,
                answer=reply_text,
                mode_requested=req.mode or "hybrid",
                mode_used=f"guardrail:{guard['category']}",
                abstained=True,
                effective_query=query,
                citations=[],
                sources=[],
                retrieval_meta={
                    "mode_requested": req.mode or "hybrid",
                    "mode_used": f"guardrail:{guard['category']}",
                    "guardrail": guard["category"],
                    "latency_ms": elapsed_ms,
                },
                processing_time_ms=elapsed_ms,
                turn_eds=emo_state["turn_eds"],
                running_eds=emo_state["running_eds"],
                peak_eds=emo_state["peak_eds"],
                triage_tier=emo_state["triage_tier"],
                primary_emotion=emo_state["primary_emotion"],
                emotion_key=emo_state["emotion_key"],
                group_eds_window=emo_state["group_eds_window"],
                is_escalated=is_escalated,
                escalation_case_id=escalation_case_id,
                crisis_detected=bool(guard["crisis_detected"]),
                helpline_banner=helpline_banner,
                guardrail_triggered=guard["category"],
                language=lang,
                intent=intent_info["primary_intent"],
                secondary_intents=intent_info["secondary_intents"],
                intent_confidence=intent_info["confidence"],
                entities=entities,
                low_confidence_escalated=False,
            )

        # Normal Book + Programs + Website (on-disk) Hybrid RAG retrieval
        emo_hint = f"{emo_state['primary_emotion']} (group EDS {emo_state['running_eds']:.1f}%, tier {emo_state['triage_tier']})"
        rag_out = self.rag_engine.generate_grounded_answer(
            query=query,
            conversation_history=history,
            mode=req.mode or "hybrid",
            top_k=req.top_k or 5,
            use_reranker=True if req.use_reranker is None else bool(req.use_reranker),
            use_llm=req.use_llm,
            doc_filter=req.doc_filter,
            emotion_hint=emo_hint,
            retrieval_query=retrieval_q,
            reply_language=lang,
        )

        # On-demand live URL fallback ONLY when missing/weak on disk (never for staff team names!)
        r_meta = rag_out.get("retrieval_meta", {})
        if lang in ("hi", "hinglish"):
            r_meta["query_translated_via_llm"] = query_translated_via_llm
            r_meta["retrieval_query_used"] = retrieval_q
        top_vec = max((c.get("vector_score", 0.0) for c in rag_out.get("citations", [])), default=0.0)
        needs_live = (not is_greeting) and (not req.doc_filter) and (
            rag_out["abstained"] or ("sanjeevani-lifebeyondcancer.com" in query.lower()) or (top_vec and top_vec < 0.62)
        )
        if needs_live:
            live_hits = try_live_website_fallback(retrieval_q, max_urls=2)
            if live_hits:
                r_meta["live_url_fallback_used"] = True
                r_meta["live_urls_fetched"] = [h["source_url"] for h in live_hits]
                # Merge live excerpts into citations (mapping doc_title -> title for PassageCitation)
                live_cits = [
                    {
                        "chunk_id": h["chunk_id"],
                        "title": h.get("title") or h.get("doc_title") or "Sanjeevani Live Website",
                        "source_file": h["source_file"],
                        "source_type": h.get("source_type", "website"),
                        "source_url": h.get("source_url"),
                        "page_start": int(h.get("page_start", 1)),
                        "page_range": h.get("page_range", "Live Web Page"),
                        "rank": i,
                        "bm25_score": float(h.get("bm25_score", 0.0)),
                        "vector_score": float(h.get("vector_score", 0.0)),
                        "rrf_score": float(h.get("rrf_score", 0.0)),
                        "rerank_score": float(h.get("rerank_score", 0.0)),
                        "snippet": h.get("snippet", ""),
                    }
                    for i, h in enumerate(live_hits, start=1)
                ]
                local_cits = list(rag_out.get("citations", []))[: max(0, (req.top_k or 5) - len(live_cits))]
                for offset, lc in enumerate(local_cits, start=len(live_cits) + 1):
                    lc = dict(lc)
                    lc["rank"] = offset
                    live_cits.append(lc)
                rag_out["citations"] = live_cits
                rag_out["abstained"] = False
                llm_cfg = get_llm_config()
                live_prefix = (
                    "संजीवनी की लाइव वेबसाइट के अनुसार:"
                    if lang == "hi"
                    else ("Sanjeevani ki live website ke mutabik:" if lang == "hinglish" else "From Sanjeevani's live website:")
                )
                if (req.use_llm is True and llm_cfg["configured"]) or (req.use_llm is None and llm_cfg["enabled"]):
                    llm_ans, call_meta = synthesize_with_llm(query, live_hits, history=history, emotion_hint=emo_hint, reply_language=lang)
                    r_meta.update(call_meta)
                    if llm_ans:
                        rag_out["answer"] = llm_ans
                    else:
                        rag_out["answer"] = f"{live_prefix}\n\n- {live_hits[0]['text']} *([{live_hits[0]['doc_title']}, Live Web Page])*"
                else:
                    rag_out["answer"] = f"{live_prefix}\n\n- {live_hits[0]['text']} *([{live_hits[0]['doc_title']}, Live Web Page])*"
        rag_out["retrieval_meta"] = r_meta

        final_answer = str(rag_out["answer"])
        if not is_greeting and not rag_out["abstained"] and not rag_out.get("retrieval_meta", {}).get("llm_used"):
            opener = empathetic_opener_for_emotion(emo_state["emotion_key"], emo_state["running_eds"], language=lang)
            if opener:
                final_answer = f"{opener}\n\n{final_answer}"

        # Item 2: Low-confidence escalation for domain-relevant abstained queries (ignores trivia!)
        low_confidence_escalated = False
        if (
            (not is_greeting)
            and bool(rag_out["abstained"])
            and (not guard["block_rag"])
            and (not is_escalated)
            and is_sanjeevani_domain_query(query, intent_info, entities)
        ):
            top_v_lc = max((c.get("vector_score", 0.0) for c in rag_out.get("citations", [])), default=0.0)
            top_ce_lc = max((c.get("rerank_score", 0.0) for c in rag_out.get("citations", [])), default=0.0)
            ret_conf_lc = estimate_retrieval_confidence(top_v_lc, top_ce_lc, abstained=True)
            c_emo_lc, c_emo_src_lc = estimate_emotion_confidence_from_eds(emo_state["running_eds"])
            xai_lc = compute_calibrated_escalation(
                eds=emo_state["running_eds"],
                peak_eds=emo_state["peak_eds"],
                emotion_confidence=c_emo_lc,
                emotion_conf_source=c_emo_src_lc,
                retrieval_confidence=ret_conf_lc,
                is_domain_query=True,
                crisis_detected=False,
                sustained_distress=False,
                source="ask_sanjeevani_low_confidence",
            )
            lc_item = triage_service.add_low_confidence_rag_escalation(
                session_id=session_id,
                query=query,
                intent=intent_info["primary_intent"],
                cities=entities["cities"],
                hospitals=entities["hospitals"],
                programs=entities["programs"],
                running_eds=emo_state["running_eds"],
                xai_breakdown=xai_lc,
            )
            low_confidence_escalated = True
            is_escalated = True
            escalation_case_id = lc_item.get("id")

        citations = [PassageCitation(**c) for c in rag_out.get("citations", [])]
        sources = [f"{c.title} ({c.page_range})" for c in citations]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if not is_greeting:
            log_query_analytics(
                session_id=session_id,
                query=query,
                intent_info=intent_info,
                entities=entities,
                emotion_key=emo_state["emotion_key"],
                turn_eds=emo_state["turn_eds"],
                running_eds=emo_state["running_eds"],
                triage_tier=emo_state["triage_tier"],
                mode_used=rag_out["mode_used"],
                abstained=bool(rag_out["abstained"]),
                eds_escalated=bool(emo_state["should_escalate"]),
                low_confidence_escalated=low_confidence_escalated,
                guardrail_triggered=guard["category"],
                latency_ms=elapsed_ms,
                language=lang,
            )

        return ChatResponse(
            request_id=request_id,
            session_id=session_id,
            reply=final_answer,
            answer=final_answer,
            mode_requested=rag_out["mode_requested"],
            mode_used=rag_out["mode_used"],
            abstained=rag_out["abstained"],
            effective_query=rag_out["effective_query"],
            citations=citations,
            sources=sources,
            retrieval_meta=rag_out.get("retrieval_meta", {}),
            processing_time_ms=elapsed_ms,
            turn_eds=emo_state["turn_eds"],
            running_eds=emo_state["running_eds"],
            peak_eds=emo_state["peak_eds"],
            triage_tier=emo_state["triage_tier"],
            primary_emotion=emo_state["primary_emotion"],
            emotion_key=emo_state["emotion_key"],
            group_eds_window=emo_state["group_eds_window"],
            is_escalated=is_escalated,
            escalation_case_id=escalation_case_id,
            crisis_detected=bool(guard["crisis_detected"]),
            helpline_banner=helpline_banner,
            guardrail_triggered=guard["category"],
            language=lang,
            intent=intent_info["primary_intent"],
            secondary_intents=intent_info["secondary_intents"],
            intent_confidence=intent_info["confidence"],
            entities=entities,
            low_confidence_escalated=low_confidence_escalated,
        )

    def stream_chat(self, req: ChatRequest, request_id: str) -> Iterator[str]:
        """Streams Server-Sent Events (emotion -> meta -> token chunks -> done)."""
        def _sse(event: str, payload: Dict[str, Any]) -> str:
            return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

        resp = self.answer_chat(req, request_id)
        yield _sse("emotion", {
            "session_id": resp.session_id,
            "turn_eds": resp.turn_eds,
            "running_eds": resp.running_eds,
            "peak_eds": resp.peak_eds,
            "triage_tier": resp.triage_tier,
            "primary_emotion": resp.primary_emotion,
            "emotion_key": resp.emotion_key,
            "group_eds_window": resp.group_eds_window,
            "is_escalated": resp.is_escalated,
            "escalation_case_id": resp.escalation_case_id,
            "crisis_detected": resp.crisis_detected,
            "helpline_banner": resp.helpline_banner,
        })
        yield _sse("meta", {
            "mode_used": resp.mode_used,
            "abstained": resp.abstained,
            "guardrail_triggered": resp.guardrail_triggered,
            "language": resp.language,
            "intent": resp.intent,
            "secondary_intents": resp.secondary_intents,
            "intent_confidence": resp.intent_confidence,
            "entities": resp.entities,
            "low_confidence_escalated": resp.low_confidence_escalated,
            "citations": [c.model_dump() for c in resp.citations],
            "retrieval_meta": resp.retrieval_meta,
        })
        # Stream answer progressively in smooth small chunks
        chunks = re.findall(r"\S+\s*|\n+", resp.reply)
        step = 3
        for idx in range(0, len(chunks), step):
            piece = "".join(chunks[idx : idx + step])
            if piece:
                yield _sse("token", {"delta": piece})
                time.sleep(0.015)
        yield _sse("done", resp.model_dump())


rag_service = RAGInferenceService()
