"""
Explainable, calibrated escalation scorer for Sanjeevani AI / CanSupport AI.

Combines three auditable signals already computed by the platform:
  1. Distress score (EDS / 100)
  2. Emotion confidence (calibrated probability / margin; uncertainty raises human review)
  3. Retrieval confidence (vector + cross-encoder + coverage; low confidence on domain queries flags verification)

Plus hard safety overrides:
  - Multilingual crisis guardrail match -> immediate Tier 4 escalation
  - Sustained rolling-window distress (e.g., 2 of last 3 turns >= 45%) -> flagged as reason code

IMPORTANT: Non-diagnostic decision-support prototype. Thresholds loaded from
`artifacts_rag/calibrated_escalation_params.json` are fitted on a small curated pilot
template (`data/eval/escalation_eval_template.csv`), NOT prospective clinical records.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
PARAMS_PATH = ROOT_DIR / "artifacts_rag" / "calibrated_escalation_params.json"

DEFAULT_PARAMS: Dict[str, Any] = {
    "w_distress": 0.68,
    "w_uncertainty_interaction": 0.22,
    "w_retrieval_gap": 0.34,
    "bias": -0.05,
    "threshold_review": 0.34,
    "threshold_urgent": 0.72,
    "params_source": "default_heuristic",
}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(x)))))


def load_escalation_params(params_path: Path = PARAMS_PATH) -> Dict[str, Any]:
    """Loads pilot-calibrated parameters if present on disk, else transparent defaults."""
    if params_path.exists():
        try:
            loaded = json.loads(params_path.read_text(encoding="utf-8"))
            merged = dict(DEFAULT_PARAMS)
            for k in ("w_distress", "w_uncertainty_interaction", "w_retrieval_gap", "bias", "threshold_review", "threshold_urgent"):
                if k in loaded and isinstance(loaded[k], (int, float)):
                    merged[k] = float(loaded[k])
            merged["params_source"] = str(loaded.get("params_source", "pilot_calibrated"))
            return merged
        except Exception:
            pass
    return dict(DEFAULT_PARAMS)


def estimate_retrieval_confidence(
    vector_score: Optional[float] = None,
    rerank_score: Optional[float] = None,
    abstained: bool = False,
) -> Optional[float]:
    """Maps raw retrieval scores into a bounded [0, 1] confidence estimate."""
    if vector_score is None and rerank_score is None and not abstained:
        return None
    if abstained:
        v_part = max(0.0, min(0.35, float(vector_score or 0.0) * 0.45))
        return round(v_part, 3)
    v_norm = max(0.0, min(1.0, (float(vector_score or 0.0) - 0.35) / 0.50))
    if rerank_score is not None and float(rerank_score) != 0.0:
        ce_norm = _sigmoid(float(rerank_score) * 0.45)
        return round(max(0.0, min(1.0, 0.45 * v_norm + 0.55 * ce_norm)), 3)
    return round(v_norm, 3)


def estimate_emotion_confidence_from_eds(
    eds: float,
    pa_sum: Optional[float] = None,
    na_sum: Optional[float] = None,
    ml_confidence: Optional[float] = None,
) -> tuple[float, str]:
    """Returns (confidence_0_to_1, source_label) transparently."""
    if ml_confidence is not None and 0.0 < float(ml_confidence) <= 1.0:
        return round(float(ml_confidence), 3), "ml_model"
    if pa_sum is not None and na_sum is not None:
        margin = abs(float(na_sum) - float(pa_sum)) / 40.0
        conf = max(0.32, min(0.95, 0.42 + 0.53 * margin))
        return round(conf, 3), "panas_margin_proxy"
    # Transparent fallback when only aggregate EDS is stored (legacy cases)
    dist_from_mid = abs(float(eds) - 50.0) / 50.0
    conf = max(0.38, min(0.88, 0.48 + 0.35 * dist_from_mid))
    return round(conf, 3), "eds_margin_proxy"


def compute_calibrated_escalation(
    eds: float,
    emotion_confidence: Optional[float] = None,
    retrieval_confidence: Optional[float] = None,
    is_domain_query: bool = True,
    crisis_detected: bool = False,
    sustained_distress: bool = False,
    peak_eds: Optional[float] = None,
    source: str = "chat",
    emotion_conf_source: str = "provided",
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Computes an explainable, calibrated escalation decision with exact factor
    contributions and plain-language reason codes for Counsellor Desk.
    """
    p = params if params is not None else load_escalation_params()
    d_norm = max(0.0, min(1.0, float(eds) / 100.0))
    peak_norm = max(d_norm, max(0.0, min(1.0, float(peak_eds) / 100.0))) if peak_eds is not None else d_norm

    if emotion_confidence is None:
        c_emo, emotion_conf_source = estimate_emotion_confidence_from_eds(eds)
    else:
        c_emo = max(0.0, min(1.0, float(emotion_confidence)))
    u_emo = round(1.0 - c_emo, 3)

    c_ret: Optional[float] = None
    u_ret = 0.0
    if retrieval_confidence is not None:
        c_ret = max(0.0, min(1.0, float(retrieval_confidence)))
        u_ret = round(1.0 - c_ret, 3)

    # Effective distress combines running distress with peak severity safety margin
    eff_d = 0.65 * d_norm + 0.35 * peak_norm

    distress_term = p["w_distress"] * eff_d
    uncertainty_term = p["w_uncertainty_interaction"] * (eff_d * u_emo)
    retrieval_term = p["w_retrieval_gap"] * u_ret if (is_domain_query and c_ret is not None and c_ret < 0.55) else 0.0
    sustained_bonus = 0.08 if sustained_distress else 0.0

    raw_linear = distress_term + uncertainty_term + retrieval_term + sustained_bonus + p["bias"]
    # Smoothly map linear risk to [0, 1] when calibrated logits are large, else clamp additive score
    if p.get("params_source") == "logistic_pilot_calibrated":
        risk_score = round(_sigmoid(raw_linear), 3)
    else:
        risk_score = round(max(0.0, min(1.0, distress_term + uncertainty_term + retrieval_term + sustained_bonus)), 3)

    reason_codes: List[Dict[str, str]] = []
    if crisis_detected:
        reason_codes.append({
            "code": "CRISIS_OVERRIDE",
            "label": "Crisis phrase matched",
            "impact": "override",
            "detail": "Multilingual self-harm / crisis safety rule triggered immediate escalation.",
        })
        risk_score = max(risk_score, 0.96)

    if eff_d >= 0.70:
        reason_codes.append({
            "code": "HIGH_EDS",
            "label": "High distress score",
            "impact": f"+{distress_term:.2f}",
            "detail": f"EDS {eds:.1f}%" + (f" (Peak {peak_eds:.1f}%)" if peak_eds is not None else ""),
        })
    elif eff_d >= 0.40:
        reason_codes.append({
            "code": "MOD_EDS",
            "label": "Moderate distress score",
            "impact": f"+{distress_term:.2f}",
            "detail": f"EDS {eds:.1f}%" + (f" (Peak {peak_eds:.1f}%)" if peak_eds is not None else ""),
        })

    if sustained_distress:
        reason_codes.append({
            "code": "SUSTAINED_GROUP",
            "label": "Sustained multi-turn distress",
            "impact": f"+{sustained_bonus:.2f}",
            "detail": "Multiple recent messages showed elevated distress (>= 45% EDS).",
        })

    if eff_d >= 0.30 and u_emo >= 0.40:
        reason_codes.append({
            "code": "LOW_EMO_CONF",
            "label": "Uncertain emotion confidence",
            "impact": f"+{uncertainty_term:.2f}",
            "detail": f"Confidence {c_emo:.2f} ({emotion_conf_source}) — human review preferred over suppressing distress.",
        })

    if is_domain_query and c_ret is not None and c_ret < 0.55:
        reason_codes.append({
            "code": "LOW_RET_CONF",
            "label": "Low retrieval confidence (domain gap)",
            "impact": f"+{retrieval_term:.2f}",
            "detail": f"Retrieval confidence {c_ret:.2f} on an oncology/Sanjeevani query.",
        })

    if not is_domain_query and c_ret is not None and c_ret < 0.50 and eff_d < 0.35:
        reason_codes.append({
            "code": "NON_DOMAIN_LOW_RET",
            "label": "Off-topic query ignored",
            "impact": "0.00",
            "detail": "Abstained cleanly without escalating trivia to counsellors.",
        })

    if crisis_detected or risk_score >= p["threshold_urgent"] or eff_d >= 0.80:
        tier = "Tier 4: Urgent Escalation"
        escalate = True
    elif eff_d >= 0.45 and risk_score >= p["threshold_review"]:
        tier = "Tier 3: Human Review"
        escalate = True
    elif is_domain_query and c_ret is not None and c_ret < 0.55:
        tier = "Tier 2: Knowledge Verification"
        escalate = True
    elif risk_score >= p["threshold_review"]:
        tier = "Tier 3: Human Review"
        escalate = True
    else:
        tier = "Tier 1: Automated Safe"
        escalate = False

    if not reason_codes:
        reason_codes.append({
            "code": "LOW_RISK",
            "label": "Low distress & confident signals",
            "impact": f"{risk_score:.2f}",
            "detail": "Within safe automated range.",
        })

    return {
        "risk_score": risk_score,
        "decision_tier": tier,
        "escalate": escalate,
        "signals": {
            "distress_norm": round(d_norm, 3),
            "effective_distress": round(eff_d, 3),
            "emotion_confidence": round(c_emo, 3),
            "emotion_conf_source": emotion_conf_source,
            "emotion_uncertainty": u_emo,
            "retrieval_confidence": c_ret,
            "retrieval_uncertainty": round(u_ret, 3) if c_ret is not None else None,
            "is_domain_query": bool(is_domain_query),
            "crisis_override": bool(crisis_detected),
            "sustained_distress": bool(sustained_distress),
        },
        "contributions": {
            "distress_term": round(distress_term, 3),
            "uncertainty_interaction_term": round(uncertainty_term, 3),
            "retrieval_gap_term": round(retrieval_term, 3),
            "sustained_bonus": round(sustained_bonus, 3),
        },
        "reason_codes": reason_codes,
        "source": source,
        "params_source": p.get("params_source", "default_heuristic"),
    }
