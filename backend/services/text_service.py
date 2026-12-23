"""
Sanjeevani AI - Text Inference Service (English-only, Gradio-free).
Runs ALL loaded local trained ML models side-by-side with rule/PANAS-20 EDS triage.
"""

import os
import sys
import time
from typing import List

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from sanjeevani.features.text_features import extract_clinical_entities
from sanjeevani.clinical.triage import compute_eds_triage, project_text_to_panas
from sanjeevani.inference.live_engine import get_live_engine
from backend.schemas.text_schemas import (
    CausalReasoning,
    PrimaryEmotion,
    TextAnalysisRequest,
    TextAnalysisResponse,
    TriageResult,
)
from backend.core.config import settings
from backend.core.logging import logger, mask_text_summary


class TextInferenceService:
    def __init__(self) -> None:
        logger.info("Initializing TextInferenceService (wired to live ML engine)...")
        self.engine = get_live_engine()
        self.version = "Sanjeevani-LiveFusion-EN-v3.1"
        self.device = "cpu"
        self.has_neural = self.engine.enable_neural

    def analyze(self, req: TextAnalysisRequest, request_id: str) -> TextAnalysisResponse:
        t0 = time.perf_counter()
        raw_text = req.text.strip()

        logger.info(
            f"Processing text analysis request: {mask_text_summary(raw_text)}",
            extra={"request_id": request_id},
        )

        entities = extract_clinical_entities(raw_text)
        ml_out = self.engine.predict_turn(text=raw_text, prosody_vec=None)
        neural_probs = ml_out.get("raw_text_backbone_probs") or {}
        text_panas = project_text_to_panas(raw_text, neural_probs=neural_probs)

        triage_data = compute_eds_triage({
            "scores": text_panas["scores"],
            "pa_sum": text_panas["pa_sum"],
            "na_sum": text_panas["na_sum"],
            "has_escalation": text_panas["has_escalation"],
            "eval_text": raw_text,
            "biomarkers": None,
            "vad": None,
        })
        primary_emo_tuple = triage_data["primary_emo"]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        warnings: List[str] = []
        if not ml_out.get("active_models"):
            warnings.append("Transformer text encoder unavailable (lightweight mode); operating in lexical fallback mode.")

        ml_payload = {
            "primary_prediction": ml_out.get("primary_prediction"),
            "models": ml_out.get("models"),
            "active_models": ml_out.get("active_models"),
            "unavailable_models": ml_out.get("unavailable_models"),
            "text_backbone_id": ml_out.get("text_backbone_id"),
        }

        return TextAnalysisResponse(
            request_id=request_id,
            task="english_lexical_affect_and_triage",
            model_version=self.version,
            transcription_meta={
                "language": "en",
                "input_char_count": len(raw_text),
                "input_word_count": len(raw_text.split()),
            },
            panas20_scores=text_panas["scores"],
            pa_sum=text_panas["pa_sum"],
            na_sum=text_panas["na_sum"],
            primary_emotion=PrimaryEmotion(
                key=primary_emo_tuple[0],
                score_pct=primary_emo_tuple[1],
                label=primary_emo_tuple[2],
                color=primary_emo_tuple[3],
                metric_name=primary_emo_tuple[4],
                action_guidance=primary_emo_tuple[5],
            ),
            triage=TriageResult(
                eds=triage_data["eds"],
                level=triage_data["level"],
                category=triage_data["category"],
                badge=triage_data["badge"],
                color=triage_data["color"],
                action=triage_data["action"],
                has_escalation=text_panas["has_escalation"],
            ),
            clinical_entities=entities,
            causal_reasoning=CausalReasoning(
                acoustic_evidence="Text-only analysis stream: audio prosody not provided.",
                linguistic_evidence=f"Themes identified: {list(entities.keys()) if entities else 'Conversational dialogue'}.",
                causal_attribution=primary_emo_tuple[5],
                recommended_action=triage_data["action"],
            ),
            ml_fusion=ml_payload,
            processing_time_ms=elapsed_ms,
            warnings=warnings,
            safety_disclaimer=settings.SAFETY_DISCLAIMER,
        )


text_service = TextInferenceService()
