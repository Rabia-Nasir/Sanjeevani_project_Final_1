"""
Provider-agnostic grounded LLM synthesizer for CanSupport AI Book RAG.

Supports Groq, Gemini, OpenAI, and any OpenAI-compatible endpoint (e.g. Ollama)
configured via `.env` or environment variables.

Privacy / consent safeguard:
  - Performs ZERO outbound network calls unless BOTH a key/endpoint is configured
    AND (`LLM_ENABLED=true` OR caller explicitly passes `use_llm=True`).
  - Falls back cleanly to deterministic extractive synthesis if unconfigured or on error.
"""

from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
ENV_PATH = ROOT_DIR / ".env"

_TRANSLATION_CACHE_LOCK = threading.Lock()
_TRANSLATION_CACHE: Dict[Tuple[str, str], str] = {}

TRANSLATE_SYSTEM_PROMPT = (
    "You are a search-query translator for an Indian oncology NGO knowledge base "
    "(Sanjeevani Life Beyond Cancer). Translate the user's Hindi or Hinglish question "
    "into a single concise, natural English search query suitable for semantic retrieval.\n"
    "Rules:\n"
    "- Output ONLY the translated English question (no quotes, no explanation, no bullets).\n"
    "- Preserve official names exactly: Sanjeevani, CanAhaar, CanSahyogi, CanSaarthi, CanChetna, "
    "CanVaarta, CanUtsav, CanDaan, Satori, Satori 2, Srjan, Aham Sanjeevani, Toy Bank, Clothes Bank, "
    "Tata Memorial Hospital, ACTREC, AIIMS, and Indian city names (Mumbai, Delhi, etc.).\n"
    "- Use clear English oncology/support terminology (e.g., nutrition, ration box, chemotherapy, "
    "radiation, psychosocial counselling, emotional wellbeing, financial aid, partner hospitals, eligibility)."
)

SYSTEM_PROMPT = (
    "You are CanSupport AI, a careful, compassionate oncology support information assistant "
    "for Sanjeevani Life Beyond Cancer (Hindi: संजीवनी लाइफ बियॉन्ड कैंसर). Answer the user's question "
    "ONLY using the numbered reference passages provided below.\n"
    "Rules:\n"
    "1. Cite supporting passages inline using the EXACT ENGLISH document title and page range from the passage header, "
    "e.g. [Nirmala Niketan Report: Psychosocial Support, p.96] or [Sanjeevani Programs Catalog, Program Card (PROG-05)] — "
    "NEVER write bare numbers like [2, p.96] and NEVER translate citation titles into Hindi.\n"
    "2. Never invent statistics, program details, hospital counts, or medical claims not present in the passages.\n"
    "3. Do NOT diagnose conditions or advise changing prescribed medical treatments.\n"
    "4. If the passages do not contain enough evidence to answer clearly, say so honestly in the user's language.\n"
    "5. Adapt your response language to the user:\n"
    "   - English ('en'): clear, warm English.\n"
    "   - Hinglish ('hinglish'): natural, warm Roman Hindi + English.\n"
    "   - Hindi ('hi'): clear, warm, natural everyday Devanagari Hindi (सरल, शुद्ध और सम्मानजनक हिंदी, 'आप' का प्रयोग करें).\n"
    "6. Canonical Hindi spellings (use EXACTLY these when writing Hindi):\n"
    "   - Sanjeevani = संजीवनी (NEVER संजेवीनी / संज़ीवनी / संजिवनी)\n"
    "   - Chemotherapy = कीमोथेरेपी (NEVER चिमोथेरपी), Radiation = रेडिएशन, Ration = राशन (NEVER रेशन)\n"
    "   - Programs: कैनआहार (CanAhaar), कैनसहयोगी (CanSahyogi), कैनसारथी (CanSaarthi), कैनचेतना (CanChetna), "
    "कैनवार्ता (CanVaarta), कैनउत्सव (CanUtsav), कैनदान (CanDaan), सटोरी (Satori), सृजन (Srjan), "
    "अहम संजीवनी (Aham Sanjeevani), टॉय बैंक (Toy Bank), क्लॉथ्स बैंक (Clothes Bank).\n"
    "   - Keep phone numbers, hospital acronyms (TMH, ACTREC, AIIMS), and [English Title, p.X] citations verbatim.\n"
    "7. Script hygiene: When writing Hindi, use ONLY Devanagari + allowed English names/citations/digits — NEVER mix Cyrillic, Chinese, or Arabic characters (e.g., write 'योगा', never 'योга')."
)

_ENV_LOADED = False


def load_dotenv_once(env_path: Path = ENV_PATH) -> None:
    """Loads key=value lines from `.env` without overriding existing environment vars."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    _ENV_LOADED = True
    if not env_path.exists():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except Exception:
        pass


def get_llm_config() -> Dict[str, Any]:
    """Resolves active LLM configuration from environment / `.env`."""
    load_dotenv_once()

    explicit_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    llm_enabled_env = os.getenv("LLM_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    custom_url = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
    custom_key = os.getenv("LLM_API_KEY", "").strip()
    model_override = os.getenv("LLM_MODEL", "").strip()

    provider = "none"
    base_url = ""
    api_key = ""
    model = ""

    def _pick(p: str) -> bool:
        nonlocal provider, base_url, api_key, model
        if p == "groq" and groq_key:
            provider = "groq"
            base_url = "https://api.groq.com/openai/v1/chat/completions"
            api_key = groq_key
            model = model_override or "qwen/qwen3.8-27b"
            return True
        if p == "gemini" and gemini_key:
            provider = "gemini"
            base_url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
            api_key = gemini_key
            model = model_override or "gemini-3.8-flash"
            return True
        if p == "openai" and openai_key:
            provider = "openai"
            base_url = "https://api.openai.com/v1/chat/completions"
            api_key = openai_key
            model = model_override or "gpt-4o-mini"
            return True
        if p == "custom" and custom_url:
            provider = "custom"
            base_url = custom_url if custom_url.endswith("/chat/completions") else f"{custom_url}/chat/completions"
            api_key = custom_key
            model = model_override or "local-model"
            return True
        return False

    if explicit_provider and explicit_provider != "auto":
        _pick(explicit_provider)
    else:
        for cand in ("groq", "gemini", "openai", "custom"):
            if _pick(cand):
                break

    configured = provider != "none"
    return {
        "configured": configured,
        "enabled": configured and llm_enabled_env,
        "provider": provider,
        "model": model,
        "endpoint": base_url,
        "api_key": api_key,
    }


def _post_chat_with_retry(
    endpoint: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    timeout_sec: float,
    max_retries: int = 1,
) -> requests.Response:
    """Posts to OpenAI-compatible chat endpoint with a bounded retry on HTTP 429."""
    resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout_sec)
    attempt = 0
    while resp.status_code == 429 and attempt < max_retries:
        retry_after = 1.5
        try:
            ra_hdr = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
            if ra_hdr:
                retry_after = min(3.5, max(0.5, float(ra_hdr)))
        except Exception:
            retry_after = 1.5
        time.sleep(retry_after)
        attempt += 1
        resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout_sec)
    return resp


def _strip_think_tags(text: str) -> str:
    """Strips any stray <think>...</think> block if a reasoning model emits one."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    return cleaned or text.strip()


def translate_query_to_english(
    query: str,
    language: str,
    history: Optional[List[Dict[str, str]]] = None,
    timeout_sec: float = 6.0,
) -> Optional[str]:
    """
    Translates a Hindi / Hinglish query into a crisp English retrieval query via the
    configured LLM (cached, fast, zero impact on English queries). Returns None if
    LLM is disabled/unavailable or errors so caller falls back cleanly to dictionary translation.
    """
    q = (query or "").strip()
    if not q or language not in ("hi", "hinglish"):
        return None
    cfg = get_llm_config()
    if not cfg["enabled"] or not cfg["configured"]:
        return None

    prior_users = [
        str(t.get("text") or t.get("content") or "").strip()
        for t in (history or [])
        if str(t.get("role", "")).lower() == "user" and str(t.get("text") or t.get("content") or "").strip()
    ]
    ctx_seed = prior_users[-1][:160] if prior_users and len(q.split()) <= 12 else ""
    cache_key = (q.lower(), ctx_seed.lower())
    with _TRANSLATION_CACHE_LOCK:
        if cache_key in _TRANSLATION_CACHE:
            return _TRANSLATION_CACHE[cache_key]

    user_msg = f"Question ({language}): {q}"
    if ctx_seed:
        user_msg = f"Previous user turn (use ONLY if the current question is a follow-up): {ctx_seed}\n{user_msg}"

    headers = {"Content-Type": "application/json"}
    if cfg["api_key"]:
        headers["Authorization"] = f"Bearer {cfg['api_key']}"

    payload = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": TRANSLATE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.0,
        "max_tokens": 96,
    }
    try:
        resp = _post_chat_with_retry(cfg["endpoint"], headers=headers, payload=payload, timeout_sec=timeout_sec, max_retries=1)
        resp.raise_for_status()
        choices = resp.json().get("choices") or []
        raw = (choices[0].get("message", {}).get("content", "") if choices else "").strip()
        translated = _strip_think_tags(raw).splitlines()[0].strip().strip('"').strip("'")
        # Sanity check: must contain mostly Latin chars and be reasonably concise
        latin_chars = len(re.findall(r"[A-Za-z]", translated))
        deva_chars = len(re.findall(r"[\u0900-\u097F]", translated))
        if latin_chars >= 4 and deva_chars <= 2 and len(translated) <= 260:
            with _TRANSLATION_CACHE_LOCK:
                if len(_TRANSLATION_CACHE) >= 256:
                    _TRANSLATION_CACHE.pop(next(iter(_TRANSLATION_CACHE)))
                _TRANSLATION_CACHE[cache_key] = translated
            return translated
        return None
    except Exception:
        return None


def synthesize_with_llm(
    query: str,
    passages: List[Dict[str, Any]],
    history: Optional[List[Dict[str, str]]] = None,
    timeout_sec: float = 20.0,
    emotion_hint: Optional[str] = None,
    reply_language: str = "en",
) -> Tuple[Optional[str], Dict[str, Any]]:
    """
    Calls the configured OpenAI-compatible chat endpoint to produce a grounded answer.
    Returns (answer_text_or_None, meta_dict). Never raises on network/API errors.
    """
    cfg = get_llm_config()
    if not cfg["configured"]:
        return None, {
            "llm_used": False,
            "llm_provider": "none",
            "llm_model": None,
            "llm_latency_ms": 0.0,
            "llm_error": "No LLM API key configured in .env.",
        }

    ctx_blocks: List[str] = []
    for idx, p in enumerate(passages[:5], start=1):
        title = p.get("doc_title", "Sanjeevani Document")
        page_range = p.get("page_range", "p.?")
        text = str(p.get("text", "")).strip()[:1200]
        ctx_blocks.append(f"[{idx}] {title} ({page_range}):\n{text}")
    context_str = "\n\n".join(ctx_blocks)

    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        for turn in history[-4:]:
            role = str(turn.get("role", "")).lower()
            text = str(turn.get("text") or turn.get("content") or "").strip()
            if role in ("user", "assistant") and text and "ask me anything" not in text.lower():
                messages.append({"role": role, "content": text[:600]})

    tone_line = f"\nDetected patient emotional context (adapt tone gently, do NOT diagnose): {emotion_hint}\n" if emotion_hint else ""
    lang_instr = (
        "Reply naturally in simple, accurate, warm Devanagari Hindi (सरल और सम्मानजनक हिंदी, 'आप' का प्रयोग करें). "
        "Spell Sanjeevani strictly as 'संजीवनी', chemotherapy as 'कीमोथेरेपी', and ration as 'राशन'. "
        "Keep program names paired cleanly (e.g., कैनआहार (CanAhaar)) and keep [English Title, p.X] citations verbatim in English."
        if reply_language == "hi"
        else (
            "Reply naturally in clear, warm Hinglish (Roman Hindi mixed with English, e.g. 'Sanjeevani ke mutabik...'), "
            "keeping program/hospital names and [English Title, p.X] citations verbatim."
            if reply_language == "hinglish"
            else "Provide a clear, grounded answer in English with inline [Title, p.X] citations."
        )
    )
    user_prompt = (
        f"Reference Passages:\n{context_str}\n"
        f"{tone_line}\n"
        f"User Question: {query}\n\n"
        f"{lang_instr}"
    )
    messages.append({"role": "user", "content": user_prompt})

    headers = {"Content-Type": "application/json"}
    if cfg["api_key"]:
        headers["Authorization"] = f"Bearer {cfg['api_key']}"

    payload = {
        "model": cfg["model"],
        "messages": messages,
        "temperature": 0.15,
        "max_tokens": 1000,
    }

    t0 = time.perf_counter()
    used_model = cfg["model"]
    try:
        resp = _post_chat_with_retry(cfg["endpoint"], headers=headers, payload=payload, timeout_sec=timeout_sec, max_retries=1)
        # On Groq rate-limit (429), fall back once to a separate model bucket before giving up
        if resp.status_code == 429 and cfg["provider"] == "groq" and cfg["model"] != "openai/gpt-oss-120b":
            fallback_payload = dict(payload)
            fallback_payload["model"] = "openai/gpt-oss-120b"
            fallback_payload["max_tokens"] = 1200
            fb_resp = requests.post(cfg["endpoint"], headers=headers, json=fallback_payload, timeout=timeout_sec)
            if fb_resp.status_code == 200:
                resp = fb_resp
                used_model = "openai/gpt-oss-120b"
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        raw_content = (choices[0].get("message", {}).get("content", "") if choices else "").strip()
        content = _strip_think_tags(raw_content)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if not content:
            return None, {
                "llm_used": False,
                "llm_provider": cfg["provider"],
                "llm_model": used_model,
                "llm_latency_ms": latency_ms,
                "llm_error": "LLM returned an empty response.",
            }
        return content, {
            "llm_used": True,
            "llm_provider": cfg["provider"],
            "llm_model": used_model,
            "llm_latency_ms": latency_ms,
            "llm_error": None,
        }
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return None, {
            "llm_used": False,
            "llm_provider": cfg["provider"],
            "llm_model": used_model,
            "llm_latency_ms": latency_ms,
            "llm_error": str(exc)[:180],
        }
