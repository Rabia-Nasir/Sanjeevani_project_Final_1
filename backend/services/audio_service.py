"""
Sanjeevani AI - Audio & Real-Time Multimodal Timeline Service (English-only, Gradio-free).
Wires ALL locally available trained PyTorch models + Whisper timestamped ASR + Wav2Vec2 VAD
+ continuous F0 pitch contour & spike detection for moment-by-moment affective tracking.
"""

import json
import os
import sys
import time
import tempfile
from pathlib import Path
from typing import Dict, Any, Iterator, List, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from sanjeevani.features.audio_features import (
    detect_audio_extension,
    load_audio_resilient,
)
from sanjeevani.features.text_features import extract_clinical_entities
from sanjeevani.clinical.triage import (
    ALL_PANAS_ITEMS,
    CONSULTATION_SCENARIOS,
    compute_eds_triage,
    generate_rag_counselor_plan,
    project_text_to_panas,
)
from sanjeevani.inference.live_engine import get_live_engine
from backend.schemas.audio_schemas import (
    AudioAnalysisResponse,
    AudioBiomarkers,
    AudioTranscriptionMeta,
    AudioVAD,
)
from backend.core.config import settings
from backend.core.logging import logger

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac"}
MAX_AUDIO_DURATION_SEC = 180.0
MIN_AUDIO_DURATION_SEC = 0.35


class AudioInferenceService:
    def __init__(self) -> None:
        logger.info("Initializing AudioInferenceService (wired to live ML engine)...")
        self.version = "Sanjeevani-LiveFusion-EN-v3.1"
        self.engine = get_live_engine()
        self.audio_encoder = self.engine.audio_encoder
        self.device = self.audio_encoder.device

    def _decode_bytes_to_wave(self, raw_bytes: bytes, original_filename: str, request_id: str):
        _, ext = os.path.splitext((original_filename or "audio.wav").lower())
        if ext not in SUPPORTED_AUDIO_EXTENSIONS:
            raise ValueError(
                f"Unsupported audio format '{ext}'. Supported formats: {', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))}"
            )
        if len(raw_bytes) == 0:
            raise ValueError("Uploaded audio file is empty (0 bytes).")
        if len(raw_bytes) > settings.MAX_AUDIO_BYTES:
            raise ValueError(f"Audio file size exceeds {settings.MAX_AUDIO_BYTES / (1024 * 1024):.0f} MB limit.")

        real_ext = detect_audio_extension(raw_bytes)
        if ext == ".wav" or not ext:
            ext = real_ext

        temp_audio_path = None
        try:
            temp_fd, temp_audio_path = tempfile.mkstemp(suffix=ext, prefix=f"sanjeevani_aud_{request_id[:8]}_")
            with os.fdopen(temp_fd, "wb") as f:
                f.write(raw_bytes)
            try:
                y = load_audio_resilient(temp_audio_path, target_sr=16000)
            except Exception as load_err:
                raise ValueError(f"Corrupted or unreadable audio file: {load_err}")
            if y is None or len(y) == 0:
                raise ValueError("Could not decode audio samples from file.")
            duration = len(y) / 16000.0
            if duration < MIN_AUDIO_DURATION_SEC:
                raise ValueError(f"Audio duration ({duration:.2f}s) is too short. Provide at least {MIN_AUDIO_DURATION_SEC}s.")
            if duration > MAX_AUDIO_DURATION_SEC:
                raise ValueError(f"Audio duration ({duration:.1f}s) exceeds {MAX_AUDIO_DURATION_SEC:.0f}s limit.")
            return y, ext, duration
        finally:
            if temp_audio_path and os.path.exists(temp_audio_path):
                try:
                    os.remove(temp_audio_path)
                except Exception as cleanup_err:
                    logger.warning(f"Failed to remove temporary audio file: {cleanup_err}")

    def process_and_analyze_audio(
        self,
        raw_bytes: bytes,
        original_filename: str,
        preferred_lang: str,
        request_id: str,
    ) -> AudioAnalysisResponse:
        t0 = time.perf_counter()
        y, ext, duration = self._decode_bytes_to_wave(raw_bytes, original_filename, request_id)

        audio_out = self.audio_encoder.extract_embedding_and_vad(y, sr=16000)
        prosody = audio_out["prosody_summary"]
        prosody_vec = audio_out["prosody_vector"]
        vad_dict = audio_out["vad"]
        transcript = self.audio_encoder.transcribe(y, sr=16000, preferred_lang="en")

        ml_out = self.engine.predict_turn(text=transcript, prosody_vec=prosody_vec)
        neural_probs = ml_out.get("raw_text_backbone_probs") or {}

        text_panas = (
            project_text_to_panas(transcript, neural_probs=neural_probs)
            if transcript
            else {"scores": {k: 1.0 for k in ALL_PANAS_ITEMS}, "pa_sum": 10.0, "na_sum": 10.0, "has_escalation": False}
        )
        entities = extract_clinical_entities(transcript) if transcript else {}

        biomarkers_obj = AudioBiomarkers(
            rms_mean=prosody["rms_mean"],
            zcr_mean=prosody["zcr_mean"],
            f0_mean_hz=prosody["f0_mean_hz"],
            f0_std_hz=prosody["f0_std_hz"],
            jitter_proxy=prosody["jitter_proxy"],
        )
        triage_data = compute_eds_triage({
            "scores": text_panas["scores"],
            "pa_sum": text_panas["pa_sum"],
            "na_sum": text_panas["na_sum"],
            "has_escalation": text_panas["has_escalation"],
            "eval_text": transcript,
            "biomarkers": prosody,
            "vad": vad_dict,
        })
        primary_emo_tuple = triage_data["primary_emo"]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        warnings: List[str] = []
        if biomarkers_obj.f0_std_hz > 100.0:
            warnings.append("High pitch standard deviation detected; may reflect acoustic artifact.")

        ml_payload = {
            "primary_prediction": ml_out.get("primary_prediction"),
            "models": ml_out.get("models"),
            "active_models": ml_out.get("active_models"),
            "unavailable_models": ml_out.get("unavailable_models"),
            "text_backbone_id": ml_out.get("text_backbone_id"),
        }

        return AudioAnalysisResponse(
            request_id=request_id,
            task="multimodal_audio_prosody_and_triage",
            model_version=self.version,
            audio_meta={
                "duration_sec": round(duration, 2),
                "sampling_rate": 16000,
                "channels": 1,
                "original_format": ext,
            },
            biomarkers=biomarkers_obj,
            vad=AudioVAD(**vad_dict),
            transcription=AudioTranscriptionMeta(
                transcript=transcript,
                detected_language="en",
            ),
            panas20_scores=text_panas["scores"],
            pa_sum=text_panas["pa_sum"],
            na_sum=text_panas["na_sum"],
            primary_emotion={
                "key": primary_emo_tuple[0],
                "label": primary_emo_tuple[2],
                "score_pct": primary_emo_tuple[1],
                "color": primary_emo_tuple[3],
                "metric_name": primary_emo_tuple[4],
                "action_guidance": primary_emo_tuple[5],
            },
            triage={
                "eds": triage_data["eds"],
                "level": triage_data["level"],
                "category": triage_data["category"],
                "badge": triage_data["badge"],
                "color": triage_data["color"],
                "action": triage_data["action"],
                "has_escalation": text_panas["has_escalation"],
            },
            cross_attention=None,
            ml_fusion=ml_payload,
            clinical_entities=entities,
            causal_reasoning={
                "acoustic_evidence": (
                    f"RMS={biomarkers_obj.rms_mean:.4f}, F0_mean={biomarkers_obj.f0_mean_hz:.1f}Hz, "
                    f"F0_std={biomarkers_obj.f0_std_hz:.1f}Hz, ZCR={biomarkers_obj.zcr_mean:.4f}, "
                    f"F0_cycle_jitter={prosody['f0_cycle_jitter']:.4f}."
                ),
                "linguistic_evidence": f"Transcript: \"{transcript or '[Non-verbal audio]'}\". Themes: {list(entities.keys()) if entities else 'None'}.",
                "causal_attribution": primary_emo_tuple[5],
                "recommended_action": triage_data["action"],
            },
            processing_time_ms=elapsed_ms,
            warnings=warnings,
            safety_disclaimer=settings.SAFETY_DISCLAIMER,
        )

    def get_scenarios(self) -> List[str]:
        return list(CONSULTATION_SCENARIOS.keys())

    @staticmethod
    def _triage_tier_meta(eds: float) -> tuple[str, str]:
        if eds > 80.0:
            return "4", "Severe Crisis (Urgent Escalation)"
        if eds > 60.0:
            return "3", "Counsellor Attention Recommended"
        if eds > 30.0:
            return "2", "Support Resources Recommended"
        return "1", "Calm / Low Distress"

    def _enrich_turn_with_clinical_triage(self, turn_payload: Dict[str, Any]) -> Dict[str, Any]:
        txt = turn_payload.get("text", "")
        eval_txt = "" if txt.startswith("[Non-verbal") else txt
        neural_probs = (turn_payload.get("ml_fusion") or {}).get("raw_text_backbone_probs") or {}
        panas = project_text_to_panas(eval_txt, neural_probs=neural_probs) if eval_txt else {
            "scores": {k: 1.0 for k in ALL_PANAS_ITEMS},
            "pa_sum": 10.0,
            "na_sum": 10.0,
            "has_escalation": False,
        }
        ents = extract_clinical_entities(eval_txt) if eval_txt else {}
        triage = compute_eds_triage({
            "scores": panas["scores"],
            "pa_sum": panas["pa_sum"],
            "na_sum": panas["na_sum"],
            "has_escalation": panas["has_escalation"],
            "eval_text": eval_txt,
            "biomarkers": turn_payload.get("prosody"),
            "vad": turn_payload.get("vad"),
        })
        t_eds = float(triage["eds"])
        emo_label = triage["primary_emo"][2]
        turn_payload.update({
            "eds": t_eds,
            "turn_eds": t_eds,
            "primary_emotion": emo_label,
            "emotion_key": triage["primary_emo"][0],
            "pa_sum": panas["pa_sum"],
            "na_sum": panas["na_sum"],
            "panas20_scores": panas["scores"],
            "entities": ents,
        })
        # Strip bulky duplicate raw probs from response payload
        if "ml_fusion" in turn_payload and isinstance(turn_payload["ml_fusion"], dict):
            turn_payload["ml_fusion"].pop("raw_text_backbone_probs", None)
        return turn_payload

    def iter_consultation_events(
        self,
        raw_bytes: Optional[bytes] = None,
        original_filename: Optional[str] = None,
        sample_scenario: Optional[str] = None,
        request_id: str = "req_cons",
    ) -> Iterator[Dict[str, Any]]:
        """
        Streams real-time affective evaluation events (meta -> turn 1..N -> summary).
        Works for uploaded/recorded audio and API scenario calls.
        """
        t0 = time.perf_counter()

        if raw_bytes and len(raw_bytes) > 0:
            y, _, _ = self._decode_bytes_to_wave(raw_bytes, original_filename or "audio.wav", request_id)
            turns_acc: List[Dict[str, Any]] = []
            eds_vals: List[float] = []
            all_entities: Dict[str, List[str]] = {}
            peak_eds = -1.0
            peak_moment: Optional[Dict[str, Any]] = None
            peak_emo = "neutral"

            for ev in self.engine.analyze_audio_conversation_stream(
                y, sr=16000, evaluate_turn_fn=self._enrich_turn_with_clinical_triage
            ):
                if ev["event"] == "meta":
                    yield ev
                elif ev["event"] == "turn":
                    tr = ev["turn"]
                    turns_acc.append(tr)
                    eds_vals.append(float(tr["turn_eds"]))
                    for k, v in (tr.get("entities") or {}).items():
                        all_entities[k] = sorted(list(set(all_entities.get(k, []) + v)))
                    if float(tr["turn_eds"]) > peak_eds:
                        peak_eds = float(tr["turn_eds"])
                        peak_emo = tr.get("ml_emotion") or tr.get("primary_emotion") or "neutral"
                        peak_moment = {"time_str": tr["timestamp"], "distress": peak_eds, "text": tr["text"]}
                    yield ev
                elif ev["event"] == "done":
                    session_eds = round(0.60 * (sum(eds_vals) / max(1, len(eds_vals))) + 0.40 * max(0.0, peak_eds), 1)
                    level, urgency = self._triage_tier_meta(session_eds)
                    rag_plan, rag_sources = generate_rag_counselor_plan(
                        session_eds, peak_moment, all_entities, use_llm=True, use_reranker=True
                    )
                    yield {
                        "event": "summary",
                        "request_id": request_id,
                        "session_eds": session_eds,
                        "peak_distress": round(max(0.0, peak_eds), 1),
                        "peak_moment": peak_moment,
                        "triage_level": level,
                        "urgency_category": urgency,
                        "overall_vocal_status": str(peak_emo).title(),
                        "turn_count": len(turns_acc),
                        "total_duration": ev["total_duration"],
                        "svg_html": ev["svg_html"],
                        "highlights": ev["highlights"],
                        "pitch_stats": ev["pitch_stats"],
                        "pitch_contour": ev["pitch_contour"],
                        "pitch_events": ev["pitch_events"],
                        "evaluated_turns": turns_acc,
                        "turns": [{"turn_num": t["turn_num"], "text": t["text"], "eds": t["turn_eds"], "primary_emotion": t["primary_emotion"], "ml_emotion": t["ml_emotion"]} for t in turns_acc],
                        "counselor_plan": rag_plan,
                        "counselor_plan_sources": rag_sources,
                        "rag_grounded": bool(rag_sources),
                        "engine_status": self.engine.status_summary(),
                        "processing_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "safety_disclaimer": settings.SAFETY_DISCLAIMER,
                    }
            return

        # Preset text + prosody scenario path (still runs ALL local ML models per turn!)
        turns = CONSULTATION_SCENARIOS.get(sample_scenario or "", next(iter(CONSULTATION_SCENARIOS.values())))
        total_dur = max((float(t.get("end", 4.0)) for t in turns), default=1.0)
        yield {
            "event": "meta",
            "total_duration": round(total_dur, 2),
            "planned_turns": len(turns),
            "pitch_stats": {"baseline_f0_hz": 140.0, "f0_std_hz": 20.0, "peak_f0_hz": 225.0, "baseline_rms": 0.04, "pitch_spike_threshold_hz": 185.0, "duration_sec": round(total_dur, 2)},
            "pitch_contour": [],
            "pitch_events": [],
            "engine_status": self.engine.status_summary(),
        }

        evaluated_turns, legacy_turns, eds_vals, all_entities, contour_pts, pitch_events = [], [], [], {}, [], []
        peak_moment, peak_eds, peak_emo = None, -1.0, "Calm & Composed"

        for idx, turn in enumerate(turns, start=1):
            txt = turn["text"]
            st = float(turn.get("start", 0.0))
            et = float(turn.get("end", st + 4.0))
            pr = turn.get("prosody") or {}
            prosody_full = {
                "f0_mean_hz": float(pr.get("f0_mean_hz", 140.0)),
                "f0_std_hz": float(pr.get("f0_std_hz", 12.0)),
                "rms_mean": float(pr.get("rms_mean", 0.04)),
                "zcr_mean": float(pr.get("zcr_mean", 0.04)),
                "jitter_proxy": float(pr.get("jitter_proxy", 0.02)),
            }
            contour_pts.append({"t": round(0.5 * (st + et), 2), "f0_hz": round(prosody_full["f0_mean_hz"] + prosody_full["f0_std_hz"], 1), "rms": prosody_full["rms_mean"]})
            if prosody_full["f0_std_hz"] >= 35.0:
                pitch_events.append({
                    "type": "pitch_spike",
                    "t": round(0.5 * (st + et), 2),
                    "time_str": f"00:{int(0.5 * (st + et)):02d}",
                    "value": round(prosody_full["f0_mean_hz"] + prosody_full["f0_std_hz"], 1),
                    "baseline": 140.0,
                    "delta_pct": round((prosody_full["f0_std_hz"] / 140.0) * 100.0, 1),
                    "label": f"Pitch variation high: ±{prosody_full['f0_std_hz']:.0f} Hz",
                })

            ml_out = self.engine.predict_turn(text=txt, prosody_vec=None)
            prim_ml = ml_out.get("primary_prediction") or {}
            t_str = f"00:{int(st):02d}"
            turn_payload = {
                "turn_num": idx,
                "speaker": turn.get("speaker", "Patient"),
                "start": round(st, 1),
                "end": round(et, 1),
                "timestamp": f"{t_str} - 00:{int(et):02d}",
                "text": txt,
                "prosody": prosody_full,
                "vad": None,
                "ml_emotion": prim_ml.get("predicted_emotion", "neutral"),
                "ml_confidence": prim_ml.get("confidence", 0.0),
                "ml_fusion": ml_out,
                "vocal_flags": ["High Variation"] if prosody_full["f0_std_hz"] >= 35.0 else [],
                "vocal_status": "High Variation" if prosody_full["f0_std_hz"] >= 35.0 else "Normal Cadence",
                "pitch_events": [ev for ev in pitch_events if st <= ev["t"] <= et],
            }
            turn_payload = self._enrich_turn_with_clinical_triage(turn_payload)
            t_eds = float(turn_payload["turn_eds"])
            eds_vals.append(t_eds)
            for k, v in (turn_payload.get("entities") or {}).items():
                all_entities[k] = sorted(list(set(all_entities.get(k, []) + v)))
            if t_eds > peak_eds:
                peak_eds = t_eds
                peak_emo = turn_payload["primary_emotion"]
                peak_moment = {"time_str": t_str, "distress": t_eds, "text": txt}
            evaluated_turns.append(turn_payload)
            legacy_turns.append({"turn_num": idx, "text": txt, "eds": t_eds, "primary_emotion": turn_payload["primary_emotion"]})
            yield {"event": "turn", "turn": turn_payload, "progress": round(idx / max(1, len(turns)), 2)}

        session_eds = round(0.60 * (sum(eds_vals) / max(1, len(eds_vals))) + 0.40 * max(0.0, peak_eds), 1)
        level, urgency = self._triage_tier_meta(session_eds)
        p_stats = {"baseline_f0_hz": 140.0, "f0_std_hz": 20.0, "peak_f0_hz": max((c["f0_hz"] for c in contour_pts), default=140.0), "baseline_rms": 0.04, "pitch_spike_threshold_hz": 180.0, "duration_sec": round(total_dur, 2)}
        highlights = [
            {
                "type": "emotion",
                "emotion": str(tr.get("ml_emotion") or tr.get("emotion_key") or "neutral").lower(),
                "start": tr["start"],
                "end": tr["end"],
                "timestamp": tr["timestamp"],
                "confidence": float(tr.get("ml_confidence") or 0.0),
                "color": "#dc2626" if tr["turn_eds"] > 60 else ("#d97706" if tr["turn_eds"] > 30 else "#059669"),
                "label": f"{(tr.get('ml_emotion') or tr['primary_emotion']).title()} at {tr['timestamp']}",
            }
            for tr in evaluated_turns
        ]
        rag_plan, rag_sources = generate_rag_counselor_plan(
            session_eds, peak_moment, all_entities, use_llm=True, use_reranker=True
        )
        yield {
            "event": "summary",
            "request_id": request_id,
            "session_eds": session_eds,
            "peak_distress": peak_eds,
            "peak_moment": peak_moment,
            "triage_level": level,
            "urgency_category": urgency,
            "overall_vocal_status": peak_emo,
            "turn_count": len(evaluated_turns),
            "total_duration": round(total_dur, 1),
            "svg_html": self.engine.build_dual_track_svg(evaluated_turns, contour_pts, pitch_events, p_stats, total_dur),
            "highlights": highlights,
            "pitch_stats": p_stats,
            "pitch_contour": contour_pts,
            "pitch_events": pitch_events,
            "evaluated_turns": evaluated_turns,
            "turns": legacy_turns,
            "counselor_plan": rag_plan,
            "counselor_plan_sources": rag_sources,
            "rag_grounded": bool(rag_sources),
            "engine_status": self.engine.status_summary(),
            "processing_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "safety_disclaimer": settings.SAFETY_DISCLAIMER,
        }

    def process_and_analyze_consultation(
        self,
        raw_bytes: Optional[bytes] = None,
        original_filename: Optional[str] = None,
        preferred_lang: str = "en",
        sample_scenario: Optional[str] = None,
        request_id: str = "req_cons",
    ) -> Dict[str, Any]:
        last_summary: Dict[str, Any] = {}
        for ev in self.iter_consultation_events(
            raw_bytes=raw_bytes,
            original_filename=original_filename,
            sample_scenario=sample_scenario,
            request_id=request_id,
        ):
            if ev["event"] == "summary":
                last_summary = {k: v for k, v in ev.items() if k != "event"}
        return last_summary

    def stream_consultation_ndjson(
        self,
        raw_bytes: Optional[bytes] = None,
        original_filename: Optional[str] = None,
        sample_scenario: Optional[str] = None,
        request_id: str = "req_cons",
    ) -> Iterator[str]:
        try:
            for ev in self.iter_consultation_events(
                raw_bytes=raw_bytes,
                original_filename=original_filename,
                sample_scenario=sample_scenario,
                request_id=request_id,
            ):
                yield json.dumps(ev) + "\n"
        except Exception as exc:
            yield json.dumps({"event": "error", "detail": str(exc)}) + "\n"


audio_service = AudioInferenceService()
