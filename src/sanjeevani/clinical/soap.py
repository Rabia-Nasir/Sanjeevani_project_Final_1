"""
Sanjeevani Clinical SOAP Note & Longitudinal Mood Tracking Engine.
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Any

HISTORY_FILE = "knowledge_base/longitudinal_history.json"


class ClinicalSOAPManager:
    def __init__(self, history_file: str = HISTORY_FILE):
        self.history_file = history_file
        self.history: List[Dict[str, Any]] = []
        self._load_history()

    def _load_history(self) -> None:
        if os.path.exists(self.history_file):
            try:
                with open(self.history_file, "r", encoding="utf-8") as f:
                    self.history = json.load(f)
            except Exception:
                self.history = self._get_initial_longitudinal_seed()
        else:
            self.history = self._get_initial_longitudinal_seed()
            self._save_history()

    def _save_history(self) -> None:
        os.makedirs(os.path.dirname(self.history_file) or ".", exist_ok=True)
        with open(self.history_file, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2, ensure_ascii=False)

    def _get_initial_longitudinal_seed(self) -> List[Dict[str, Any]]:
        return [
            {"day": 1, "date": "2026-10-01", "stage": "Pre-Biopsy Panic", "pa": 14, "na": 42, "eds": 82.0, "primary_emotion": "🔴 Severe Anxiety"},
            {"day": 7, "date": "2026-10-07", "stage": "Post-Diagnosis Shock", "pa": 18, "na": 36, "eds": 72.0, "primary_emotion": "🟠 Moderate Distress"},
            {"day": 14, "date": "2026-10-14", "stage": "Chemo Cycle 1 Support", "pa": 26, "na": 28, "eds": 54.0, "primary_emotion": "🟡 Cautious Hope"},
            {"day": 21, "date": "2026-10-21", "stage": "Satori Pranayama Started", "pa": 34, "na": 20, "eds": 38.0, "primary_emotion": "🟢 Calm & Stabilizing"},
            {"day": 30, "date": "2026-10-24", "stage": "CanSahyogi Fellowship", "pa": 41, "na": 15, "eds": 24.0, "primary_emotion": "🌟 Happy & Resilient"},
        ]

    def add_session(self, pa: float, na: float, eds: float, primary_emotion: str, stage: str = "Live Checkup") -> None:
        now_str = datetime.now().strftime("%Y-%m-%d")
        next_day = self.history[-1]["day"] + 3 if self.history else 1
        self.history.append({
            "day": next_day,
            "date": now_str,
            "stage": stage,
            "pa": round(pa, 1),
            "na": round(na, 1),
            "eds": round(eds, 1),
            "primary_emotion": primary_emotion,
        })
        self._save_history()

    def generate_soap_note_text(
        self,
        transcript: str,
        pa: float,
        na: float,
        eds: float,
        primary_emotion: str,
        f0_mean: float = 165.0,
        f0_std: float = 24.0,
        rms: float = 0.045,
    ) -> str:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        triage_tier = "Priority 1 (Urgent)" if eds > 80 else ("Priority 2 (Follow-up)" if eds > 60 else "Priority 3 (Routine Maintenance)")

        recommended_programs = []
        if na > 25 or eds > 50:
            recommended_programs.append("CanSahyogi (1-on-1 Bedside Counseling with Cancer Victor)")
            recommended_programs.append("Satori Holistic Breathwork (4-session weekly online pranayama)")
        if any(k in transcript.lower() for k in ("chemo", "nutrition", "khana")):
            recommended_programs.append("CanAhaar Nutritional Support (High-protein ration supplementation)")
        if any(k in transcript.lower() for k in ("surgery", "prosthesis")):
            recommended_programs.append("CanRehab (Free silicone prosthesis & mastectomy kit)")
        if not recommended_programs:
            recommended_programs.append("Sanjeevani Wellness Club & CanUtsav fellowship")

        recs_str = "\n".join(f"  • {prog}" for prog in recommended_programs)
        return (
            "================================================================================\n"
            "SANJEEVANI LIFE BEYOND CANCER — CLINICAL PSYCHO-ONCOLOGY CONSULTATION NOTE\n"
            "Classification: Experimental Support & Prioritisation Tool (Non-Diagnostic)\n"
            f"Date & Timestamp: {now}\n"
            "================================================================================\n\n"
            "1. [S] SUBJECTIVE COMPLAINT & PATIENT NARRATIVE:\n"
            f"   - Self-Reported Utterance: \"{transcript if transcript else 'Patient spoke directly with counselor.'}\"\n"
            f"   - Subjective Affective Presentation: '{primary_emotion}'\n"
            f"   - Emotional Distress Scale (EDS): {eds}%\n\n"
            "2. [O] OBJECTIVE BIOMARKERS & QUANTITATIVE PSYCHOMETRICS:\n"
            "   - Multimodal Affect Scale: PANAS-20\n"
            f"     * Positive Affect (PA): {pa:.1f} / 50.0  ({(pa / 50.0) * 100:.1f}%)\n"
            f"     * Negative Affect (NA): {na:.1f} / 50.0  ({(na / 50.0) * 100:.1f}%)\n"
            "   - Acoustic Prosody Biomarkers:\n"
            f"     * Mean Pitch (F0): {f0_mean:.1f} Hz (Std Dev: {f0_std:.1f} Hz)\n"
            f"     * RMS Energy: {rms:.4f}\n\n"
            "3. [A] PSYCHO-ONCOLOGICAL ASSESSMENT:\n"
            f"   - Primary Emotional State: {primary_emotion}\n"
            f"   - Triage Urgency Level: {triage_tier}\n\n"
            "4. [P] CARE PLAN & SANJEEVANI PROGRAM LINKAGE:\n"
            f"{recs_str}\n"
            f"   - Follow-up: {'24 hours (Priority Contact)' if eds > 70 else '7 days (Routine Checkup)'}\n"
            "   - Helpline: +91 8691000800\n"
            "================================================================================\n"
        )


_soap_mgr = None


def get_soap_manager() -> ClinicalSOAPManager:
    global _soap_mgr
    if _soap_mgr is None:
        _soap_mgr = ClinicalSOAPManager()
    return _soap_mgr
