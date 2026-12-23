"""
Clinical PANAS-20 projection and Section 8 Emotional Distress Score (EDS) triage (English-only).
"""

from typing import Dict, Any, List, Optional, Tuple

PANAS_PA_ITEMS = [
    "interested", "excited", "strong", "enthusiastic", "proud",
    "alert", "inspired", "determined", "attentive", "active",
]
PANAS_NA_ITEMS = [
    "distressed", "upset", "guilty", "scared", "hostile",
    "irritable", "ashamed", "nervous", "jittery", "afraid",
]
ALL_PANAS_ITEMS = PANAS_PA_ITEMS + PANAS_NA_ITEMS

CRISIS_ESCALATION_PHRASES = [
    "suicide", "kill myself", "want to die", "end my life", "cannot bear this pain",
    "unbearable agony", "give up on life", "no reason to live",
]

DOMAIN_LEXICON: Dict[str, List[str]] = {
    "interested": ["interested", "curious", "want to know"],
    "excited": ["excited", "happy", "great", "promotion", "selected", "celebrating", "celebrate", "relief", "relieved"],
    "strong": ["strong", "resilient", "determined", "courage"],
    "hostile": ["never listen", "dont listen", "ignore", "argument", "angry", "fed up", "shout", "screaming", "hate", "shut up"],
    "irritable": ["annoyed", "irritated", "frustrated"],
    "scared": ["scared", "fear", "terrified", "panic"],
    "afraid": ["afraid", "frightened", "dread"],
    "nervous": ["nervous", "anxious", "anxiety", "worried", "tension", "cannot sleep", "insomnia", "scan tomorrow"],
    "jittery": ["jittery", "shaking", "tremor", "trembling"],
    "distressed": ["distressed", "pain", "chest pain", "nausea", "nauseous", "vomiting", "weak", "weakness", "fatigue", "suffering", "hopeless", "helpless", "unbearable", "crying", "tired", "exhausted", "sad", "no money", "tight"],
    "upset": ["upset", "sad", "hurt", "devastated"],
}

CONSULTATION_SCENARIOS: Dict[str, List[Dict[str, Any]]] = {
    "Health Concern & Physical Exhaustion": [
        {"start": 0.0, "end": 4.2, "speaker": "Patient", "text": "I feel very weak and nauseous after chemotherapy today.", "prosody": {"f0_std_hz": 14.5, "rms_mean": 0.032, "zcr_mean": 0.041, "jitter_proxy": 0.02}},
        {"start": 4.5, "end": 9.8, "speaker": "Patient", "text": "I feel so anxious and scared about the scan tomorrow, cannot sleep.", "prosody": {"f0_std_hz": 38.0, "rms_mean": 0.055, "zcr_mean": 0.072, "jitter_proxy": 0.06}},
    ],
    "Heated Interpersonal Argument & Shouting (High Conflict)": [
        {"start": 0.0, "end": 4.5, "speaker": "Speaker", "text": "You never listen to me! I have told you ten times, but you just ignore whatever I say.", "prosody": {"f0_std_hz": 48.5, "rms_mean": 0.078, "zcr_mean": 0.065, "jitter_proxy": 0.045}},
        {"start": 5.0, "end": 11.2, "speaker": "Speaker", "text": "Every single time we talk about this, you turn it around on me! I am completely fed up with this!", "prosody": {"f0_std_hz": 85.0, "rms_mean": 0.095, "zcr_mean": 0.078, "jitter_proxy": 0.092}},
    ],
    "Positive Recovery & Remission Milestone": [
        {"start": 0.0, "end": 4.5, "speaker": "Patient", "text": "The doctor said my scan report is completely clear, I am so relieved and happy!", "prosody": {"f0_std_hz": 22.0, "rms_mean": 0.062, "zcr_mean": 0.040, "jitter_proxy": 0.012}},
    ],
}


def project_text_to_panas(text: str, neural_probs: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    scores = {item: 1.0 for item in ALL_PANAS_ITEMS}
    tl = text.lower()
    has_escalation = any(p in tl for p in CRISIS_ESCALATION_PHRASES)

    dist = neural_probs or {}
    joy_opt = dist.get("joy", 0.0) + dist.get("optimism", 0.0)
    ant_trust = dist.get("anticipation", 0.0) + dist.get("trust", 0.0)
    fear = dist.get("fear", 0.0)
    sad_pess = dist.get("sadness", 0.0) + dist.get("pessimism", 0.0)
    anger_disg = dist.get("anger", 0.0) + dist.get("disgust", 0.0)

    scores["excited"] += joy_opt * 3.5
    scores["proud"] += joy_opt * 3.0
    scores["enthusiastic"] += (joy_opt + ant_trust) * 2.2
    scores["interested"] += ant_trust * 3.2
    scores["attentive"] += ant_trust * 2.8
    scores["determined"] += (joy_opt + ant_trust) * 2.4
    scores["strong"] += (joy_opt + ant_trust) * 2.2
    scores["active"] += joy_opt * 2.0

    scores["scared"] += fear * 3.8
    scores["afraid"] += fear * 3.6
    scores["nervous"] += fear * 3.2
    scores["jittery"] += fear * 3.0
    scores["distressed"] += (sad_pess + fear) * 3.2
    scores["upset"] += sad_pess * 3.0
    scores["hostile"] += anger_disg * 3.8
    scores["irritable"] += (anger_disg + sad_pess) * 2.8

    for itm, words in DOMAIN_LEXICON.items():
        for w in words:
            c = tl.count(w)
            if c > 0:
                scores[itm] += min(3.8, 1.4 + (c - 1) * 0.4)

    if has_escalation:
        scores["distressed"] = max(scores["distressed"], 4.9)
        scores["afraid"] = max(scores["afraid"], 4.8)
        scores["scared"] = max(scores["scared"], 4.7)

    scores = {k: round(max(1.0, min(5.0, v)), 2) for k, v in scores.items()}
    return {
        "scores": scores,
        "pa_sum": round(sum(scores[k] for k in PANAS_PA_ITEMS), 2),
        "na_sum": round(sum(scores[k] for k in PANAS_NA_ITEMS), 2),
        "has_escalation": has_escalation,
        "neural_dist": dist,
    }


def classify_primary_emotion(
    scores: Dict[str, float],
    pa_sum: float,
    na_sum: float,
    biomarkers: Optional[Dict[str, float]] = None,
    text: str = "",
    vad: Optional[Dict[str, float]] = None,
) -> Tuple[str, int, str, str, str, str]:
    tl = text.lower() if text else ""
    joy_words = ["happy", "excited", "celebrate", "celebrating", "great", "selected", "relief", "relieved", "remission", "cancer-free"]
    hostile_words = ["angry", "anger", "never listen", "dont listen", "ignore", "argument", "fight", "fed up", "shut up"]
    panic_words = ["scared", "fear", "panic", "shaking", "anxious", "anxiety", "terrified"]
    sad_words = ["sad", "depressed", "unbearable", "crying", "helpless", "hopeless", "tired", "exhausted", "weak", "weakness", "nauseous", "nausea"]

    has_joy = any(w in tl for w in joy_words)
    has_hostile = any(w in tl for w in hostile_words)
    has_panic = any(w in tl for w in panic_words)
    has_sad = any(w in tl for w in sad_words)

    happy_score = max(scores.get("excited", 1.0), scores.get("enthusiastic", 1.0), 4.5 if has_joy else 1.0)
    anger_score = max(scores.get("hostile", 1.0), scores.get("irritable", 1.0), 4.6 if has_hostile else 1.0)
    anxiety_score = max(scores.get("scared", 1.0), scores.get("afraid", 1.0), scores.get("nervous", 1.0), scores.get("jittery", 1.0), 4.3 if has_panic else 1.0)
    sad_score = max(scores.get("distressed", 1.0), scores.get("upset", 1.0), 4.2 if has_sad else 1.0)
    conf_score = max(scores.get("strong", 1.0), scores.get("determined", 1.0), scores.get("proud", 1.0))
    calm_score = max(scores.get("attentive", 1.0), scores.get("interested", 1.0), 4.2 if (na_sum <= 14.0 and not has_hostile and not has_panic and not has_sad) else 1.0)

    if vad:
        v_val, v_aro = vad.get("valence", 0.5), vad.get("arousal", 0.5)
        if v_val < 0.35 and v_aro > 0.45:
            anger_score = max(anger_score, 3.8 + (v_aro - 0.45) * 2.0)
        elif v_val < 0.35 and v_aro <= 0.45:
            sad_score = max(sad_score, 3.8 + (0.35 - v_val) * 2.5)
        elif v_val > 0.65 and v_aro > 0.35 and not has_sad and not has_hostile:
            happy_score = max(happy_score, 3.8 + (v_val - 0.65) * 2.5)

    if biomarkers and not has_joy:
        rms_val = biomarkers.get("rms_mean", 0.04)
        zcr_val = biomarkers.get("zcr_mean", 0.04)
        f0_s = biomarkers.get("f0_std_hz", 12.0)
        jit = biomarkers.get("jitter_proxy", 0.02)
        if (has_hostile and (rms_val > 0.070 or f0_s > 30.0)) or (rms_val > 0.10 and f0_s > 45.0) or f0_s > 70.0:
            anger_score = max(anger_score, 4.6)
        elif (has_panic and (zcr_val > 0.055 or f0_s > 30.0)) or (zcr_val > 0.075 and rms_val < 0.065) or jit > 0.42:
            anxiety_score = max(anxiety_score, 4.3)

    def to_pct(sc: float) -> int:
        return int(max(5, min(98, ((sc - 1.0) / 4.0) * 100)))

    candidates = [
        ("happy", to_pct(happy_score), "Happy & Joyful", "#059669", "Happy & Joy Score", "Speaker expresses positive vitality and relief."),
        ("anger", to_pct(anger_score), "Angry & Agitated", "#dc2626", "Anger & Agitation Score", "High emotional agitation detected. Active de-escalation recommended."),
        ("anxiety", to_pct(anxiety_score), "Anxious & Scared", "#ea580c", "Anxiety & Tension Score", "Acute anxiety or panic detected. Practice grounding and 4-7-8 breathing."),
        ("sad", to_pct(sad_score), "Sad & Distressed", "#2563eb", "Sadness & Distress Score", "Speaker experiences sadness or fatigue. Compassionate support recommended."),
        ("calm", to_pct(calm_score), "Calm & Composed", "#16a34a", "Calmness & Stability Score", "Speaker appears emotionally composed."),
        ("confident", to_pct(conf_score), "Confident & Strong", "#7c3aed", "Confidence & Strength Score", "Speaker demonstrates resilience and determination."),
    ]

    if has_joy and not has_sad and not has_hostile:
        return candidates[0]
    if has_hostile or scores.get("hostile", 1.0) >= 3.5:
        return candidates[1]
    if has_panic and anxiety_score >= sad_score:
        return candidates[2]
    if has_sad and na_sum > pa_sum:
        return candidates[3]
    return max(candidates, key=lambda x: x[1])


def compute_eds_triage(fused_result: Dict[str, Any]) -> Dict[str, Any]:
    pa_sum, na_sum = fused_result["pa_sum"], fused_result["na_sum"]
    has_esc = fused_result.get("has_escalation", False)
    scores = fused_result["scores"]
    eval_txt = (fused_result.get("eval_text") or "").lower()

    norm_na_sum = max(0.0, min(100.0, ((na_sum - 10.0) / 40.0) * 100.0))
    max_na_peak = max((scores.get(k, 1.0) for k in PANAS_NA_ITEMS), default=1.0)
    norm_peak = max(0.0, min(100.0, ((max_na_peak - 1.0) / 4.0) * 100.0))
    text_distress = 0.60 * norm_na_sum + 0.40 * norm_peak

    hostile_score = max(scores.get("hostile", 1.0), scores.get("irritable", 1.0))
    if hostile_score >= 2.8:
        text_distress = max(text_distress, (hostile_score / 5.0) * 85.0)

    distress_words = [
        "anxious", "anxiety", "tired", "exhausted", "fatigue", "worried", "scared",
        "afraid", "fear", "empty", "alone", "hopeless", "helpless", "upset", "crying",
        "sad", "depressed", "stress", "tension", "pain", "hurt", "nervous", "panic",
    ]
    joy_words = [
        "happy", "excited", "celebrate", "celebrating", "great",
        "selected", "relief", "relieved", "remission", "cancer-free", "grateful",
    ]
    has_distress_text = any(w in eval_txt for w in distress_words)
    has_joy_word = any(w in eval_txt for w in joy_words)

    bio = fused_result.get("biomarkers")
    vad_data = fused_result.get("vad")
    final_acoustic: Optional[float] = None
    if vad_data:
        v_val = vad_data.get("valence", 0.5)
        v_aro = vad_data.get("arousal", 0.5)
        acoustic_distress = max(0.0, min(100.0, ((1.0 - v_val) * 0.60 + v_aro * 0.40) * 100.0))
        mod = 0.0
        if bio:
            f0_std = bio.get("f0_std_hz", 12.0)
            zcr = bio.get("zcr_mean", 0.04)
            rms = bio.get("rms_mean", 0.04)
            f0_mean = bio.get("f0_mean_hz", 140.0)
            if f0_std > 35.0 or zcr > 0.08:
                mod += min(12.0, max(0.0, (f0_std - 35.0) * 0.20 + (zcr - 0.08) * 80.0))
            if rms > 0.065 and f0_std > 30.0:
                mod += min(15.0, max(0.0, (rms - 0.065) * 150.0 + (f0_std - 30.0) * 0.15))
            if f0_mean > 240.0:
                mod += min(10.0, max(0.0, (f0_mean - 240.0) * 0.12))
        final_acoustic = max(0.0, min(100.0, acoustic_distress + mod))
    elif bio and (has_distress_text or "fed up" in eval_txt or scores.get("hostile", 1.0) >= 2.0):
        f0_std = bio.get("f0_std_hz", 12.0)
        rms = bio.get("rms_mean", 0.04)
        if f0_std > 35.0 or rms > 0.08:
            boost = min(30.0, max(0.0, (f0_std - 35.0) * 0.45 + max(0.0, rms - 0.06) * 140.0))
            text_distress = min(100.0, text_distress + boost)

    if final_acoustic is not None and len(eval_txt.strip()) > 3:
        raw_eds = 0.55 * text_distress + 0.45 * final_acoustic
    elif final_acoustic is not None:
        raw_eds = final_acoustic
    else:
        raw_eds = text_distress

    has_joy = (
        (has_joy_word or pa_sum >= na_sum + 8.0)
        and (vad_data is None or vad_data.get("valence", 0.5) > 0.55)
        and not has_distress_text
    )
    if has_joy:
        v_val = vad_data.get("valence", 0.65) if vad_data else 0.65
        joy_factor = max(0.08, min(0.35, 1.0 - (v_val - 0.50) * 2.2))
        raw_eds *= joy_factor

    if has_esc:
        raw_eds = max(raw_eds, 92.0)

    eds = round(max(1.0, min(99.0, raw_eds)), 1)
    primary_emo = classify_primary_emotion(scores, pa_sum, na_sum, bio, eval_txt, vad=vad_data)
    if primary_emo[0] == "happy" and not has_esc and not has_distress_text:
        has_joy = True

    if has_joy and not has_esc:
        eds = min(12.0, eds)
        level, category, badge, color, action = "1", primary_emo[2], primary_emo[2].split()[0], primary_emo[3], primary_emo[5]
    elif eds <= 30.0:
        level, category, badge, color, action = "1", primary_emo[2], primary_emo[2].split()[0], primary_emo[3], primary_emo[5]
    elif eds <= 60.0:
        level, category, badge, color, action = "2", primary_emo[2], primary_emo[2].split()[0], primary_emo[3], primary_emo[5]
    elif eds <= 80.0:
        level, category, badge, color, action = "3", primary_emo[2], primary_emo[2].split()[0], primary_emo[3], primary_emo[5]
    else:
        level, category, badge, color = "4", "Severe Crisis (Urgent Escalation)", "Crisis", "#dc2626"
        action = "Acute crisis or severe distress flagged. Immediate counselor escalation & 24/7 helpline provided."

    return {
        "eds": eds,
        "primary_emo": primary_emo,
        "has_joy": has_joy and not has_esc,
        "level": level,
        "category": category,
        "badge": badge,
        "color": color,
        "action": action,
    }


def generate_session_counselor_plan(
    session_eds: float,
    peak_moment: Optional[Dict[str, Any]],
    all_entities: Dict[str, List[str]],
) -> str:
    if session_eds > 80.0:
        urgency = "Immediate senior counselor outreach within 15 minutes."
    elif session_eds > 60.0:
        urgency = "Schedule 1-on-1 CanSahyogi check-in within 24 hours."
    elif session_eds > 30.0:
        urgency = "Offer Satori breathwork & peer support resources."
    else:
        urgency = "Routine follow-up; reinforce positive coping."

    peak_txt = f"Peak distress ({peak_moment['distress']}%) at {peak_moment['time_str']}." if peak_moment else "No acute peak."
    themes = ", ".join(all_entities.keys()) if all_entities else "General dialogue"
    return f"{urgency} {peak_txt} Key themes: {themes}."


def generate_rag_counselor_plan(
    session_eds: float,
    peak_moment: Optional[Dict[str, Any]],
    all_entities: Dict[str, List[str]],
    use_llm: bool = True,
    use_reranker: bool = True,
    top_k: int = 4,
) -> tuple[str, List[Dict[str, Any]]]:
    """
    Generates an editable, RAG-grounded Clinical Counselor Guidance & Action Plan
    backed by Sanjeevani's indexed PDFs, 14 programs, and website pages.
    Returns (plan_text, citations_list). Never raises if RAG/LLM is unavailable.
    """
    base_plan = generate_session_counselor_plan(session_eds, peak_moment, all_entities)
    if session_eds > 80.0:
        tier_label = "Severe Crisis (Level 4)"
        tier_query = "crisis escalation helpline psychosocial counselling urgent support CanSahyogi"
    elif session_eds > 60.0:
        tier_label = "High Distress (Level 3)"
        tier_query = "CanSahyogi one-on-one counselling psychosocial support emotional distress"
    elif session_eds > 30.0:
        tier_label = "Moderate Distress (Level 2)"
        tier_query = "Satori mindfulness breathwork Srjan holistic support peer group"
    else:
        tier_label = "Calm / Low Distress (Level 1)"
        tier_query = "survivorship wellness routine follow-up coping Satori CanVaarta"

    theme_terms = " ".join(all_entities.keys()).replace("_", " ")
    peak_snippet = str((peak_moment or {}).get("text") or "").strip()[:180]
    rag_query = f"{tier_query} {theme_terms} {peak_snippet}".strip()

    try:
        from sanjeevani.rag.hybrid_index import get_book_rag

        rag = get_book_rag()
        mode = "hybrid" if use_reranker else "bm25"
        passages, _ = rag.retrieve(
            rag_query,
            top_k=top_k,
            mode=mode,
            use_reranker=use_reranker,
        )
    except Exception:
        passages = []

    if not passages:
        return base_plan, []

    citations: List[Dict[str, Any]] = [
        {
            "title": p.get("doc_title", "Sanjeevani Document"),
            "source_file": p.get("source_file", ""),
            "source_type": p.get("source_type", "pdf"),
            "source_url": p.get("source_url"),
            "page_start": int(p.get("page_start", 1)),
            "page_range": p.get("page_range", "p.1"),
            "snippet": str(p.get("text", "")).strip()[:260],
        }
        for p in passages[:top_k]
    ]

    if use_llm:
        try:
            from sanjeevani.rag.llm_synthesizer import get_llm_config, synthesize_with_llm

            cfg = get_llm_config()
            if cfg["enabled"] and cfg["configured"]:
                themes_str = ", ".join(all_entities.keys()) if all_entities else "General consultation"
                peak_str = (
                    f"{peak_moment['distress']}% at {peak_moment['time_str']} — \"{str(peak_moment.get('text', ''))[:200]}\""
                    if peak_moment
                    else "No acute spike recorded"
                )
                counselor_prompt = (
                    "Draft a concise, practical, editable Clinical Counselor Guidance & Action Plan "
                    "for a Sanjeevani Life Beyond Cancer counsellor reviewing this consultation.\n"
                    f"- Session Distress (EDS): {session_eds:.1f}% ({tier_label})\n"
                    f"- Peak Moment: {peak_str}\n"
                    f"- Detected Themes: {themes_str}\n\n"
                    "Structure strictly with these 4 short sections using bullet points:\n"
                    "1. Priority & Recommended Response Window\n"
                    "2. Recommended Sanjeevani Programs & Evidence (cite EXACT English [Document Title, p.X])\n"
                    "3. Practical Next Steps for the Counsellor (tailored to the peak moment & themes)\n"
                    "4. Safety & Non-Diagnostic Note (remind to refer medical/Rx concerns to the oncologist and include +91 8691000800 / Tele-MANAS 14416 for high distress)\n"
                    "Do NOT invent statistics or diagnose any condition."
                )
                llm_plan, llm_meta = synthesize_with_llm(
                    counselor_prompt,
                    passages,
                    emotion_hint=f"{tier_label}, EDS {session_eds:.1f}%",
                    reply_language="en",
                )
                if llm_plan and llm_meta.get("llm_used"):
                    return llm_plan.strip(), citations
        except Exception:
            pass

    # Deterministic RAG-grounded fallback (zero hallucination, exact citations)
    bullets = []
    for p in passages[:3]:
        excerpt = str(p.get("text", "")).strip().replace("\n", " ")
        short = excerpt[:210].rsplit(" ", 1)[0] + ("..." if len(excerpt) > 210 else "")
        bullets.append(f"- {short} [{p.get('doc_title', 'Sanjeevani Document')}, {p.get('page_range', 'p.1')}]")

    plan_text = (
        f"Priority & Window: {base_plan}\n\n"
        "RAG-Grounded Sanjeevani Guidance:\n"
        + "\n".join(bullets)
        + "\n\nSafety Note: Non-diagnostic support signal. Refer medical/medication concerns to the treating oncologist. "
        "Helpline: +91 8691000800 (Mon–Sat, 9 AM–6 PM) | Tele-MANAS: 14416."
    )
    return plan_text, citations
