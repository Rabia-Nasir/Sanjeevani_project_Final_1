"""
On-demand live URL fallback for CanSupport AI.

Rules:
  - Called ONLY when the on-disk hybrid index does NOT have a strong answer
    (abstained OR top_vector_score < 0.62), never on every query.
  - Restricted strictly to https://www.sanjeevani-lifebeyondcancer.com/ (SSRF-safe).
  - Zero disk writes (optional short in-memory TTL cache only).
  - ALWAYS strips "Our Team Members" / "Our SLBC Team" sections so counsellor/staff
    names remain strictly inside the authenticated Counsellor Triage tab.
"""

from __future__ import annotations

import re
import threading
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

BASE = "https://www.sanjeevani-lifebeyondcancer.com"
ALLOWED_HOST = "sanjeevani-lifebeyondcancer.com"
HEADERS = {"User-Agent": "SanjeevaniResearchBot/1.0 (live fallback lookup)"}
CACHE_TTL_SEC = 900.0  # 15 min RAM-only cache

ROUTE_KEYWORDS: Dict[str, tuple[str, ...]] = {
    "/chapter/ahmedabad": ("ahmedabad", "gcri"),
    "/chapter/bengaluru": ("bengaluru", "bangalore", "kidwai", "kmio"),
    "/chapter/bikaner": ("bikaner", "atctrc", "acharya tulsi"),
    "/chapter/chandigarh": ("chandigarh", "pgimer"),
    "/chapter/delhi": ("delhi", "dsci", "rajiv gandhi cancer", "northern railway"),
    "/chapter/goa": ("goa", "goa medical"),
    "/chapter/goraj": ("goraj", "kailash cancer"),
    "/chapter/guwahati": ("guwahati", "borooah", "bbci"),
    "/chapter/jaipur": ("jaipur", "sawai man singh", "smsmch"),
    "/chapter/kolkata": ("kolkata", "cnci", "chittaranjan"),
    "/chapter/manipal": ("manipal", "kasturba"),
    "/chapter/mullanpur": ("mullanpur",),
    "/chapter/mumbai": ("mumbai", "tmh", "tata memorial", "actrec"),
    "/chapter/rishikesh": ("rishikesh", "aiims rishikesh"),
    "/chapter/sangrur": ("sangrur",),
    "/chapter/shimla": ("shimla", "indira gandhi medical"),
    "/chapter/silchar": ("silchar", "cachar"),
    "/chapter/surat": ("surat", "bharat cancer", "sdbtci", "tejani"),
    "/chapter/varanasi": ("varanasi", "mpmmcc", "malviya"),
    "/chapter/visakhapatnam": ("visakhapatnam", "vizag", "homibhaba"),
    "/emotions-and-breast-cancer": ("emotions", "breast cancer emotions", "coping with breast cancer"),
    "/smoking-and-cancer": ("smoking", "tobacco"),
    "/breast-self-examination": ("breast self", "bse", "self examination"),
    "/medical-tests-breast-cancer": ("mammogram", "medical tests"),
    "/causes-breast-cancer": ("causes of breast cancer",),
    "/risk-signs-symptoms-prevention": ("risk signs", "early signs", "prevention"),
    "/what-cancer": ("what is cancer",),
    "/treatment": ("treatment options",),
    "/tele-counselling": ("tele-counselling", "tele counselling", "telecounselling"),
    "/cansahyogi": ("cansahyogi", "can sahyogi"),
    "/cansaarthi": ("cansaarthi", "can saarthi"),
    "/satori": ("satori",),
    "/canchetna": ("canchetna", "can chetna"),
    "/canahaar": ("canahaar", "can ahaar"),
    "/canvaarta": ("canvaarta", "can vaarta"),
    "/canutsav": ("canutsav", "can utsav"),
    "/aham-sanjeevani": ("aham sanjeevani",),
    "/adopt-patient": ("adopt a patient",),
    "/toy-bank": ("toy bank",),
    "/clothes-bank": ("clothes bank",),
    "/community-cancer-leader": ("community cancer leader",),
    "/about-us": ("about sanjeevani", "about us", "ruby ahluwalia"),
    "/contact": ("contact", "office address", "working hours"),
    "/chapters": ("chapters", "cities", "locations"),
}

TEAM_START_RE = re.compile(
    r"(?:our\s+team\s+members\s*(?:are|is|:)?|our\s+slbc\s+team\s+in\s+[a-z]+\s+are\b)",
    re.I,
)
TEAM_END_RE = re.compile(
    r"(?:our\s+intervention\s+in\s+the\s+above|this\s+centre\s+is\s+supported|to\s+get\s+in\s+touch\s+with)",
    re.I,
)
URL_RE = re.compile(r"https?://(?:www\.)?sanjeevani-lifebeyondcancer\.com[^\s)\]>]*", re.I)

_cache_lock = threading.Lock()
_mem_cache: Dict[str, tuple[float, str, str]] = {}  # url -> (ts, title, clean_public_text)


def _strip_team_and_cta(text: str) -> str:
    txt = (text or "").strip()
    for m_str in (
        "If you’d like to be a part of this movement",
        "If you'd like to be a part of this movement",
    ):
        idx = txt.find(m_str)
        if idx > 40:
            txt = txt[:idx].strip()
    m = TEAM_START_RE.search(txt)
    if m:
        tail = txt[m.end():]
        em = TEAM_END_RE.search(tail)
        if em:
            txt = (txt[: m.start()].rstrip() + "\n" + tail[em.start():].lstrip()).strip()
        else:
            txt = txt[: m.start()].strip()
    return txt


def _fetch_public_page(url: str) -> Optional[tuple[str, str]]:
    parsed = urlparse(url)
    host = (parsed.netloc or "").lower().replace("www.", "")
    if parsed.scheme not in ("http", "https") or host != ALLOWED_HOST:
        return None
    norm_url = f"https://www.{ALLOWED_HOST}{parsed.path}".rstrip("/") or BASE
    now = time.monotonic()
    with _cache_lock:
        cached = _mem_cache.get(norm_url)
        if cached and (now - cached[0]) < CACHE_TTL_SEC:
            return cached[1], cached[2]

    try:
        r = requests.get(norm_url, headers=HEADERS, timeout=(4, 6))
        if r.status_code != 200 or "text/html" not in r.headers.get("content-type", "").lower():
            return None
        soup = BeautifulSoup(r.text, "html.parser")
        raw_title = soup.title.string.strip() if soup.title and soup.title.string else norm_url
        title = raw_title.split("|")[0].strip() or raw_title
        for tag in soup(["script", "style", "noscript", "svg", "iframe", "header", "nav", "footer", "form"]):
            tag.decompose()
        main_el = soup.find("main") or soup.find("article") or soup.body or soup
        lines = []
        seen = set()
        for ln in main_el.get_text("\n", strip=True).splitlines():
            s = re.sub(r"\s+", " ", ln).strip()
            if len(s) >= 15 and s.lower() not in seen:
                seen.add(s.lower())
                lines.append(s)
        clean_txt = _strip_team_and_cta("\n".join(lines))
        if len(clean_txt) < 80:
            return None
        with _cache_lock:
            _mem_cache[norm_url] = (now, title, clean_txt)
        return title, clean_txt
    except Exception:
        return None


def _pick_candidate_urls(query: str, max_urls: int = 2) -> List[str]:
    urls: List[str] = []
    for match in URL_RE.findall(query or ""):
        if match not in urls:
            urls.append(match)
    ql = (query or "").lower()
    for path, kws in ROUTE_KEYWORDS.items():
        if any(kw in ql for kw in kws):
            full = BASE + path
            if full not in urls:
                urls.append(full)
        if len(urls) >= max_urls:
            break
    return urls[:max_urls]


def try_live_website_fallback(query: str, max_urls: int = 2) -> List[Dict[str, Any]]:
    """Fetches up to `max_urls` matching Sanjeevani pages live in RAM (team names stripped)."""
    candidates = _pick_candidate_urls(query, max_urls=max_urls)
    if not candidates:
        return []
    out: List[Dict[str, Any]] = []
    q_words = {w for w in re.findall(r"[a-z0-9]{3,}", query.lower())}
    for rank, url in enumerate(candidates, start=1):
        fetched = _fetch_public_page(url)
        if not fetched:
            continue
        title, text = fetched
        # Score best matching excerpt (~700 chars)
        paras = [p.strip() for p in text.splitlines() if len(p.strip()) >= 25]
        if q_words and paras:
            scored = sorted(
                paras,
                key=lambda p: sum(1 for w in q_words if w in p.lower()),
                reverse=True,
            )
            excerpt = " ".join(scored[:4])[:900]
        else:
            excerpt = text[:900]
        slug = re.sub(r"[^a-z0-9]+", "-", urlparse(url).path.strip("/")).strip("-") or "site"
        out.append({
            "chunk_id": f"live_{slug}_{rank}",
            "doc_title": title,
            "source_file": f"{slug}.live",
            "source_type": "website",
            "source_url": url,
            "page_start": 1,
            "page_range": "Live Web Page",
            "rank": rank,
            "bm25_score": 0.0,
            "vector_score": 0.0,
            "rrf_score": 0.0,
            "rerank_score": 0.0,
            "snippet": excerpt[:320] + ("..." if len(excerpt) > 320 else ""),
            "text": excerpt,
        })
    return out
