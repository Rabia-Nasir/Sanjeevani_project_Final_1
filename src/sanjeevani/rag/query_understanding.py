"""
NLP Query Understanding, Language Detection (EN / Hinglish / Hindi),
Hinglish/Hindi -> English Retrieval Bridge & Anonymous Query-Pattern Logging
for CanSupport AI.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
ANALYTICS_LOG_PATH = ROOT_DIR / "knowledge_base" / "query_analytics.jsonl"

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

_HINGLISH_MARKERS = {
    "mujhe", "mujhko", "mera", "meri", "mere", "hum", "hume", "humko", "humara", "humari",
    "aap", "aapka", "aapki", "aapke", "tum", "tumhe", "kya", "kaise", "kaisa", "kaisi",
    "kahan", "kaha", "kab", "kyu", "kyun", "kaun", "kitna", "kitni", "kitne", "kiski", "kiska",
    "hai", "hain", "tha", "thi", "the", "hota", "hoti", "hote", "hoga", "hogi", "honge",
    "nahi", "nahin", "mat", "bhi", "bahut", "bohot", "bahot", "thoda", "zyada", "jyada",
    "abhi", "yahan", "wahan", "sab", "koi", "kuch", "sirf", "lekin", "aur", "mein", "main",
    "par", "ke", "ki", "ko", "se", "ka", "ne", "liye", "wala", "wali", "wale",
    "madad", "batao", "bataye", "bataiye", "samajh", "ilaaj", "ilaj", "dawai", "dawa",
    "goli", "khana", "rashan", "kharcha", "paise", "paisa", "aspataal", "aspatal",
    "bimari", "beemari", "dar", "darr", "pareshan", "dukhi", "udas", "thakan", "kamzori",
    "dard", "neend", "rona", "ro", "marna", "jeena", "jaan", "chahiye", "milega", "milegi",
    "milta", "milti", "karo", "karna", "karni", "kare", "karein", "karega", "sakta", "sakti",
    "sakte", "lag", "raha", "rahi", "rahe", "jaankari", "jankari", "suvidha", "yojana",
    "parivar", "gharwale", "mariz", "mareez", "bacche", "bacchon", "muft", "sarkari",
    "dilli", "bambai", "kalkatta", "banaras", "kripaya", "namaste", "shukriya", "dhanyavaad",
    "judna", "bharna", "pata", "samay", "ghabrahat", "chinta", "tanav", "bhavnatmak",
    "me", "baare", "bare", "bata", "bachcha", "bachche", "beti", "beta", "maa", "papa",
    "pati", "patni", "baat", "rehna", "theharna", "lakshan", "ilaaj", "suvidhayein",
    "kar", "rahe", "wali", "mil", "lagta", "lagenge", "kharch", "muft", "sarkari",
}

# Phrase & token mappings so English BM25 + bge-small retrieve accurately for Hindi / Hinglish queries
# Ordered longest/most-specific first when used for clean fallback translation.
_HINGLISH_TO_EN: List[tuple[str, str]] = [
    ("neend nahi", "insomnia cannot sleep"),
    ("dar lag", "scared fear anxious"),
    ("darr lag", "scared fear anxious"),
    ("tension ho", "anxious anxiety worried stress"),
    ("pareshan hu", "distressed worried anxious"),
    ("pareshan hoon", "distressed worried anxious"),
    ("bura lag", "sad distressed upset"),
    ("rona aa", "crying sad distressed"),
    ("baat karna", "talk speak counsellor"),
    ("kaise milega", "how to get enroll eligibility"),
    ("kaise milegi", "how to get enroll eligibility"),
    ("kaise mil sakta", "how to get enroll eligibility"),
    ("kaise mil sakti", "how to get enroll eligibility"),
    ("kaise join", "how to join enroll register"),
    ("kaise judu", "how to join enroll register"),
    ("kaise jude", "how to join enroll register"),
    ("kaise bane", "how to become volunteer"),
    ("kaise kar", "how to"),
    ("kahan hai", "location address hospital chapter"),
    ("kaha hai", "location address hospital chapter"),
    ("kahan mil", "where to find location hospital"),
    ("kaha mil", "where to find location hospital"),
    ("kaun se", "which"),
    ("kaunsi", "which"),
    ("kaunsa", "which"),
    ("sarkari yojana", "government scheme financial aid pm-jay ayushman"),
    ("stan kanser", "breast cancer"),
    ("stan cancer", "breast cancer"),
    ("paise lagenge", "cost free fees charges"),
    ("kya karta hai", "what programs services overview"),
    ("kya karti hai", "what programs services overview"),
    ("kya hai", "what is overview"),
    ("bare me", "about overview"),
    ("baare me", "about overview"),
    ("bare mein", "about overview"),
    ("baare mein", "about overview"),
    ("batao", "information overview"),
    ("bataye", "information overview"),
    ("bataiye", "information overview"),
    ("bata", "information overview"),
    ("jaankari", "information overview"),
    ("jankari", "information overview"),
    ("madad", "help support"),
    ("sahayata", "help support assistance"),
    ("sahyog", "support help"),
    ("khana", "food nutrition diet"),
    ("bhojan", "food nutrition diet"),
    ("rashan", "ration box nutrition"),
    ("poshan", "nutrition diet"),
    ("kharcha", "cost expense financial aid"),
    ("kharch", "cost expense financial aid"),
    ("paisa", "money financial aid"),
    ("paise", "money financial aid"),
    ("arthik", "financial aid fund grant"),
    ("muft", "free"),
    ("aspataal", "hospital"),
    ("aspatal", "hospital"),
    ("ilaaj", "treatment therapy"),
    ("ilaj", "treatment therapy"),
    ("upchar", "treatment therapy"),
    ("dawai", "medicine medication"),
    ("dawa", "medicine medication"),
    ("goli", "tablet medicine"),
    ("keemo", "chemotherapy"),
    ("kimo", "chemotherapy"),
    ("lakshan", "symptoms"),
    ("bimari", "disease cancer illness"),
    ("beemari", "disease cancer illness"),
    ("kanser", "cancer"),
    ("darr", "fear scared"),
    ("dar", "fear scared"),
    ("bhay", "fear scared"),
    ("chinta", "anxiety worried"),
    ("ghabrahat", "anxiety panic nervous"),
    ("tanav", "stress tension"),
    ("shant", "calm wellbeing mindfulness"),
    ("dukhi", "sad distressed"),
    ("udas", "sad depressed"),
    ("nirash", "hopeless depressed"),
    ("thakan", "fatigue tired exhaustion"),
    ("kamzori", "weakness weak fatigue"),
    ("dard", "pain"),
    ("bukhar", "fever"),
    ("ulti", "vomiting nausea"),
    ("neend", "sleep"),
    ("bhavnatmak", "emotional psychosocial"),
    ("mansik", "mental psychosocial emotional"),
    ("parivar", "family caregiver"),
    ("gharwale", "family caregiver"),
    ("mariz", "patient"),
    ("mareez", "patient"),
    ("rogi", "patient"),
    ("bachcha", "child children pediatric"),
    ("bachche", "children pediatric"),
    ("bacche", "children pediatric"),
    ("bacchon", "children pediatric"),
    ("beti", "daughter child"),
    ("beta", "son child"),
    ("maa", "mother family caregiver"),
    ("papa", "father family caregiver"),
    ("rehna", "accommodation stay shelter"),
    ("theharna", "accommodation stay shelter"),
    ("kiraya", "travel transport cost"),
    ("aana jaana", "transport travel"),
    ("baal", "hair wig"),
    ("dilli", "delhi"),
    ("bambai", "mumbai"),
    ("kalkatta", "kolkata"),
    ("banaras", "varanasi"),
    ("yojana", "scheme program"),
    ("suvidha", "service facility support"),
    ("suvidhayein", "services facilities support"),
    ("judna", "join enroll"),
    ("panjikaran", "registration enroll"),
    ("patrata", "eligibility"),
    ("yogyata", "eligibility"),
    ("pata", "address location"),
    ("samay", "hours timing schedule"),
    ("helpline", "helpline contact"),
    ("number", "phone contact"),
    ("sankhya", "number contact"),
    ("shahar", "city"),
    ("salah", "advice counselling"),
    ("baat", "talk counselling"),
]

_HINGLISH_STOPWORDS = {
    "mujhe", "mujhko", "mera", "meri", "mere", "hum", "hume", "humko", "humara", "humari",
    "aap", "aapka", "aapki", "aapke", "tum", "tumhe", "kya", "kaise", "kaisa", "kaisi",
    "kahan", "kaha", "kab", "kyu", "kyun", "kaun", "kaunsi", "kaunsa", "kitna", "kitni", "kitne",
    "kiski", "kiska", "hai", "hain", "tha", "thi", "the", "hota", "hoti", "hote", "hoga", "hogi",
    "honge", "nahi", "nahin", "mat", "bhi", "bahut", "bohot", "bahot", "thoda", "zyada", "jyada",
    "abhi", "yahan", "wahan", "sab", "koi", "kuch", "sirf", "lekin", "aur", "mein", "main", "me",
    "par", "ke", "ki", "ko", "se", "ka", "ne", "liye", "wala", "wali", "wale", "ho", "hu", "hoon",
    "karo", "karna", "karni", "kare", "karein", "karega", "karta", "karti", "karte", "sakta", "sakti",
    "sakte", "lag", "raha", "rahi", "rahe", "mila", "mili", "mile", "mil", "milega", "milegi",
    "milta", "milti", "chahiye", "chahie", "baare", "bare", "batao", "bataye", "bataiye", "bata",
    "kripaya", "namaste", "shukriya", "dhanyavaad", "hi", "to", "ye", "yeh", "wo", "woh", "jo",
    "is", "us", "iska", "iski", "iske", "uska", "uski", "uske", "ya", "phir", "fir", "bas", "ab",
    "de", "do", "diya", "ja", "sake", "wala", "kar", "gaya", "gayi", "hue", "hui", "hua",
}

_DEVANAGARI_TO_EN: Dict[str, str] = {
    "संजीवनी": "sanjeevani",
    "कैंसर": "cancer",
    "स्तन": "breast",
    "फेफड़े": "lung",
    "कीमोथेरेपी": "chemotherapy",
    "कीमो": "chemotherapy",
    "रेडिएशन": "radiation",
    "सर्जरी": "surgery",
    "इलाज": "treatment",
    "उपचार": "treatment",
    "दौरान": "during",
    "बाद": "after",
    "पहले": "before",
    "अस्पताल": "hospital",
    "अस्पतालों": "hospitals",
    "पार्टनर": "partner",
    "केंद्र": "centre",
    "दवाइयाँ": "medicines",
    "दवाई": "medicine",
    "दवा": "medicine",
    "गोली": "tablet medicine",
    "खाना": "food nutrition",
    "भोजन": "food nutrition",
    "राशन": "ration box nutrition",
    "पोषण": "nutrition diet",
    "आहार": "diet nutrition",
    "मदद": "help support",
    "सहायता": "help support",
    "सहयोग": "support",
    "समर्थन": "support",
    "जानकारी": "information overview",
    "योजना": "scheme program",
    "योजनाओं": "schemes programs",
    "प्रोग्राम": "program",
    "कार्यक्रम": "program",
    "सरकारी": "government",
    "मुफ्त": "free",
    "निःशुल्क": "free",
    "खर्च": "cost financial aid",
    "पैसा": "money financial aid",
    "पैसे": "money financial aid",
    "आर्थिक": "financial aid grant",
    "फंड": "fund financial aid",
    "डर": "scared fear",
    "भय": "fear scared",
    "चिंता": "anxiety worried",
    "तनाव": "stress tension",
    "घबराहट": "anxiety panic",
    "शांत": "calm mindfulness wellbeing",
    "मन": "emotional mental wellbeing",
    "उदास": "sad distressed",
    "दुखी": "sad distressed",
    "निराश": "hopeless",
    "अकेला": "lonely",
    "थकान": "fatigue tired",
    "कमजोरी": "weakness weak",
    "दर्द": "pain",
    "बुखार": "fever",
    "उल्टी": "vomiting nausea",
    "नींद": "sleep insomnia",
    "परिवार": "family caregiver",
    "देखभाल": "caregiver care",
    "मरीज": "patient",
    "मरीजों": "patients",
    "रोगी": "patient",
    "रोगियों": "patients",
    "बच्चा": "child pediatric",
    "बच्चे": "children pediatric",
    "बच्चों": "children pediatric",
    "बेटी": "daughter child",
    "बेटा": "son child",
    "किशोर": "adolescent young adult",
    "युवा": "young adult",
    "पंजीकरण": "enroll register",
    "जुड़ना": "join enroll",
    "जुड़ें": "join enroll",
    "आवेदन": "apply enroll",
    "स्वयंसेवक": "volunteer",
    "वॉलंटियर": "volunteer",
    "रुकने": "accommodation stay",
    "ठहरने": "accommodation stay",
    "आवास": "accommodation shelter",
    "यात्रा": "travel transport",
    "विग": "wig",
    "बाल": "hair wig",
    "कहाँ": "location address",
    "कहां": "location address",
    "पता": "address location",
    "समय": "hours timing",
    "शहर": "city",
    "मुंबई": "mumbai",
    "दिल्ली": "delhi",
    "कोलकाता": "kolkata",
    "वाराणसी": "varanasi",
    "बनारस": "varanasi",
    "अहमदाबाद": "ahmedabad",
    "बेंगलुरु": "bengaluru",
    "जयपुर": "jaipur",
    "गुवाहाटी": "guwahati",
    "गोवा": "goa",
    "सूरत": "surat",
    "ऋषिकेश": "rishikesh",
    "चंडीगढ़": "chandigarh",
    "शिमला": "shimla",
    "बीकानेर": "bikaner",
    "सिलचर": "silchar",
    "संगरूर": "sangrur",
    "विशाखापत्तनम": "visakhapatnam",
    "मणिपाल": "manipal",
    "कानआहार": "canahaar",
    "कैनआहार": "canahaar",
    "कैनसहयोगी": "cansahyogi",
    "कैनसारथी": "cansaarthi",
    "कैनचेतना": "canchetna",
    "कैनवार्ता": "canvaarta",
    "कैनउत्सव": "canutsav",
    "कैनदान": "candaan",
    "सटोरी": "satori",
    "सृजन": "srjan",
    "अहम": "aham",
    "भावनात्मक": "emotional psychosocial",
    "मानसिक": "mental psychosocial",
    "काउंसलिंग": "counselling counseling",
    "काउंसलर": "counsellor counselor",
    "सेवा": "service",
    "सेवाएँ": "services",
    "योग्यता": "eligibility",
    "पात्रता": "eligibility",
    "लक्षण": "symptoms",
    "हेल्पलाइन": "helpline contact",
    "संपर्क": "contact",
    "फोन": "phone contact",
    "नंबर": "phone contact",
    "रिपोर्ट": "report research",
    "किताब": "book report",
    "कैसे": "how",
}

CITY_ALIASES: Dict[str, tuple[str, ...]] = {
    "Ahmedabad": ("ahmedabad", "अहमदाबाद"),
    "Bengaluru": ("bengaluru", "bangalore", "बेंगलुरु", "बैंगलोर"),
    "Bikaner": ("bikaner", "बीकानेर"),
    "Chandigarh": ("chandigarh", "चंडीगढ़"),
    "Delhi": ("delhi", "new delhi", "ncr", "dilli", "दिल्ली"),
    "Goa": ("goa", "गोवा"),
    "Goraj": ("goraj", "गोरज"),
    "Guwahati": ("guwahati", "गुवाहाटी"),
    "Jaipur": ("jaipur", "जयपुर"),
    "Kolkata": ("kolkata", "calcutta", "kalkatta", "कोलकाता"),
    "Manipal": ("manipal", "मणिपाल"),
    "Mullanpur": ("mullanpur", "मुल्लांपुर"),
    "Mumbai": ("mumbai", "navi mumbai", "kharghar", "bombay", "bambai", "मुंबई"),
    "Rishikesh": ("rishikesh", "ऋषिकेश"),
    "Sangrur": ("sangrur", "संगरूर"),
    "Shimla": ("shimla", "शिमला"),
    "Silchar": ("silchar", "सिलचर"),
    "Surat": ("surat", "सूरत"),
    "Varanasi": ("varanasi", "banaras", "kashi", "वाराणसी", "बनारस"),
    "Visakhapatnam": ("visakhapatnam", "vizag", "विशाखापत्तनम"),
}

HOSPITAL_ALIASES: Dict[str, tuple[str, ...]] = {
    "Tata Memorial Hospital (TMH)": ("tata memorial", "tmh", "टाटा मेमोरियल"),
    "ACTREC": ("actrec",),
    "Delhi State Cancer Institute (DSCI)": ("delhi state cancer", "dsci"),
    "Rajiv Gandhi Cancer Institute": ("rajiv gandhi cancer", "rgci"),
    "AIIMS Delhi": ("aiims delhi",),
    "AIIMS Rishikesh": ("aiims rishikesh",),
    "AIIMS": ("aiims", "एम्स"),
    "Northern Railway Central Hospital": ("northern railway central",),
    "Gujarat Cancer & Research Institute (GCRI)": ("gujarat cancer", "gcri"),
    "Sawai Man Singh Hospital (SMSMCH)": ("sawai man singh", "smsmch", "sms hospital"),
    "Chittaranjan National Cancer Institute (CNCI)": ("chittaranjan", "cnci"),
    "B. Borooah Cancer Institute (BBCI)": ("borooah", "bbci"),
    "MPMMCC Varanasi": ("mpmmcc", "malviya cancer", "madan mohan malviya"),
    "Homi Bhabha Cancer Hospital (HBCH/HBCHRC)": ("homi bhabha", "homibhaba", "hbchrc", "hbch"),
    "Kidwai Memorial Institute of Oncology (KMIO)": ("kidwai", "kmio"),
    "Acharya Tulsi Cancer Centre (ATCTRC)": ("acharya tulsi", "atctrc"),
    "PGIMER Chandigarh": ("pgimer",),
    "Goa Medical College": ("goa medical college",),
    "Kailash Cancer Hospital": ("kailash cancer",),
    "Kasturba Medical College": ("kasturba medical",),
    "Indira Gandhi Medical College": ("indira gandhi medical", "igmc"),
    "Cachar Cancer Hospital": ("cachar cancer",),
    "SDBTCI Surat": ("tejani cancer", "sdbtci"),
    "Bharat Cancer Hospital": ("bharat cancer",),
}

PROGRAM_ALIASES: Dict[str, tuple[str, ...]] = {
    "CanSahyogi": ("cansahyogi", "can sahyogi", "कैनसहयोगी"),
    "CanSaarthi": ("cansaarthi", "can saarthi", "कैनसारथी"),
    "CanAhaar": ("canahaar", "can ahaar", "कानआहार", "कैनआहार"),
    "CanChetna": ("canchetna", "can chetna", "कैनचेतना"),
    "CanVaarta": ("canvaarta", "can vaarta", "कैनवार्ता"),
    "CanUtsav": ("canutsav", "can utsav", "कैनउत्सव"),
    "CanDaan": ("candaan", "can daan", "कैनदान"),
    "Satori 2": ("satori 2", "satori2", "सटोरी 2"),
    "Satori": ("satori", "सटोरी"),
    "Srjan": ("srjan", "सृजन"),
    "Aham Sanjeevani": ("aham sanjeevani", "अहम संजीवनी"),
    "Sanjeevani Angels": ("sanjeevani angels",),
    "Tele-Counselling": ("tele-counselling", "tele counselling", "telecounselling", "helpline", "हेल्पलाइन"),
    "Adopt a Patient": ("adopt a patient",),
    "Toy Bank": ("toy bank",),
    "Clothes Bank": ("clothes bank",),
    "Community Cancer Leader": ("community cancer leader",),
}

_INTENT_PATTERNS: Dict[str, tuple[str, ...]] = {
    "emotional_support": (
        r"\b(scared|afraid|fear|anxious|anxiety|panic|terrified|depressed|sad|crying|lonely|isolated|hopeless|helpless|overwhelmed|stressed|stress|exhausted|weak|weakness|cannot sleep|insomnia|worried|grief|trauma|suicid\w*|die|hurt myself|cope|coping|emotional support)\b",
        r"\b(dar|darr|bhay|chinta|ghabrahat|tanav|pareshan|dukhi|udas|nirash|thakan|kamzori|rona|neend nahi|tension|bhavnatmak|mansik|marna|jeena nahi)\b",
        r"(डर|भय|चिंता|तनाव|घबराहट|उदास|दुखी|निराश|थकान|कमजोरी|नींद|रोना|भावनात्मक|मानसिक)",
    ),
    "enrolment_request": (
        r"\b(enroll|enrol|enrollment|enrolment|register|registration|sign\s*up|apply|application|join|participate|how (?:can|do) i (?:get|access|join|enroll|enrol|register|book|receive)|eligibility|eligible|who can join|documents required|how to avail)\b",
        r"\b(kaise mileg[ai]|kaise join|kaise jud[ue]|panjikaran|judna|bharna|patrata|yogyata)\b",
        r"(पंजीकरण|जुड़ना|योग्यता|पात्रता|कैसे मिल)",
    ),
    "hospital_lookup": (
        r"\b(hospital|chapter|centre|center|clinic|location|branch|near me|nearby|address|where is|which city|which hospital|partner hospital|desk|directions|opd|ward|timing|working hours)\b",
        r"\b(aspataal|aspatal|kahan hai|kaha hai|pata|samay|shahar)\b",
        r"(अस्पताल|कहाँ|कहां|पता|शहर)",
    ),
    "program_info": (
        r"\b(program|programme|initiative|service|workshop|course|ration|nutrition|diet|box|podcast|newsletter|report|study|research|yearbook|finding|benefit|impact|what is|tell me about|overview|explain|summary)\b",
        r"\b(kya hai|batao|bataye|bataiye|jaankari|jankari|yojana|suvidha|khana|rashan|poshan|muft|kharcha|sarkari)\b",
        r"(क्या है|बताइए|बताओ|जानकारी|योजना|कार्यक्रम|सेवा|राशन|पोषण|खाना|मुफ्त|सरकारी)",
    ),
}

_DOMAIN_RELEVANCE_TERMS = (
    "cancer", "oncolog", "chemo", "radiation", "tumor", "tumour", "carcinoma",
    "leukemia", "lymphoma", "biopsy", "remission", "survivor", "caregiver",
    "sanjeevani", "slbc", "hospital", "patient", "counsel", "therapy",
    "nutrition", "ration", "diet", "grant", "fund", "financial", "ayushman",
    "pm-jay", "pmnrf", "scheme", "workshop", "ambulance", "wig", "mastectomy",
    "prosthes", "accommodation", "shelter", "transport", "travel", "support",
    "volunteer", "chapter", "program", "enroll", "enrol", "register", "helpline",
    "ilaaj", "ilaj", "aspataal", "aspatal", "madad", "yojana", "kanser",
    "कैंसर", "अस्पताल", "इलाज", "मदद", "योजना", "संजीवनी", "राशन",
)


def detect_language(text: str) -> str:
    """Detects 'hi' (Devanagari Hindi), 'hinglish' (Roman Hindi-English), or 'en' (English)."""
    s = (text or "").strip()
    if not s:
        return "en"
    deva_count = len(_DEVANAGARI_RE.findall(s))
    if deva_count >= 2:
        return "hi"
    words = re.findall(r"[a-z]+", s.lower())
    if not words:
        return "en"
    hits = sum(1 for w in words if w in _HINGLISH_MARKERS)
    strong_markers = {
        "mujhe", "mera", "meri", "kya", "kaise", "kahan", "kaha", "nahi", "nahin",
        "batao", "bataye", "bataiye", "madad", "chahiye", "milega", "milegi", "hai",
        "hain", "mein", "bohot", "bahut", "darr", "pareshan", "ilaaj", "ilaj",
        "aspataal", "aspatal", "khana", "rashan", "kharcha", "jaankari", "jankari",
        "yojana", "namaste", "shukriya", "dhanyavaad", "kitne", "kitna", "kaun",
    }
    strong_hits = sum(1 for w in words if w in strong_markers)
    if strong_hits >= 1 and (hits >= 2 or len(words) <= 4):
        return "hinglish"
    if hits >= 2 and (hits / len(words)) >= 0.25:
        return "hinglish"
    return "en"


def normalize_query_for_retrieval(query: str, language: Optional[str] = None) -> str:
    """
    Produces a CLEAN English-focused retrieval query from Hindi / Hinglish input
    (stripping Devanagari & Hindi stopwords so English-only BM25, bge-small,
    ms-marco-MiniLM reranker, and abstention coverage scoring are not polluted).
    """
    lang = language or detect_language(query)
    if lang == "en":
        return query

    terms: List[str] = []
    seen = set()

    def _add(phrase: str) -> None:
        for tok in phrase.split():
            tl = tok.lower().strip()
            if tl and tl not in seen:
                seen.add(tl)
                terms.append(tok)

    ql = (query or "").lower()
    if lang == "hinglish":
        for src, eng in _HINGLISH_TO_EN:
            if " " in src:
                if src in ql:
                    _add(eng)
            elif re.search(rf"\b{re.escape(src)}\b", ql):
                _add(eng)
        # Keep genuine English/proper-noun tokens (program names, cities, English terms)
        for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-']*", query):
            tl = tok.lower()
            if tl in _HINGLISH_STOPWORDS:
                continue
            if tl in seen:
                continue
            # Skip tokens that were already translated from Hinglish dictionary keys
            if any(src == tl for src, _ in _HINGLISH_TO_EN):
                continue
            _add(tok)
    elif lang == "hi":
        # Longest-match Devanagari translation first so 'कीमोथेरेपी' matches before 'कीमो'
        matched_spans: List[tuple[int, int]] = []
        for deva, eng in sorted(_DEVANAGARI_TO_EN.items(), key=lambda kv: len(kv[0]), reverse=True):
            start = 0
            while True:
                idx = query.find(deva, start)
                if idx == -1:
                    break
                end = idx + len(deva)
                if not any(s <= idx and end <= e for s, e in matched_spans):
                    matched_spans.append((idx, end))
                    _add(eng)
                start = end
        # Preserve any embedded Latin proper nouns (e.g. CanAhaar, TMH, Satori 2)
        for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-']*", query):
            _add(tok)

    if not terms:
        return query
    return " ".join(terms).strip()


def extract_entities(query: str) -> Dict[str, List[str]]:
    ql = (query or "").lower()
    cities: List[str] = []
    for city, aliases in CITY_ALIASES.items():
        if any((a in ql) if _DEVANAGARI_RE.search(a) else re.search(rf"\b{re.escape(a)}\b", ql) for a in aliases):
            cities.append(city)

    hospitals: List[str] = []
    matched_specific_aiims = False
    for hosp, aliases in HOSPITAL_ALIASES.items():
        if hosp == "AIIMS" and matched_specific_aiims:
            continue
        if any((a in ql) if _DEVANAGARI_RE.search(a) else re.search(rf"\b{re.escape(a)}\b", ql) for a in aliases):
            hospitals.append(hosp)
            if hosp in ("AIIMS Delhi", "AIIMS Rishikesh"):
                matched_specific_aiims = True

    programs: List[str] = []
    matched_satori2 = False
    for prog, aliases in PROGRAM_ALIASES.items():
        if prog == "Satori" and matched_satori2:
            continue
        if any((a in ql) if _DEVANAGARI_RE.search(a) else re.search(rf"\b{re.escape(a)}\b", ql) for a in aliases):
            programs.append(prog)
            if prog == "Satori 2":
                matched_satori2 = True

    return {"cities": cities, "hospitals": hospitals, "programs": programs}


def classify_intent(query: str, entities: Optional[Dict[str, List[str]]] = None) -> Dict[str, Any]:
    """Deterministic multi-signal intent classifier matching Section 4 Module 2 (EN / Hinglish / HI)."""
    ql = (query or "").lower()
    ents = entities if entities is not None else extract_entities(query)

    scores: Dict[str, float] = {
        "emotional_support": 0.0,
        "enrolment_request": 0.0,
        "hospital_lookup": 0.0,
        "program_info": 0.0,
    }
    matched_cues: Dict[str, List[str]] = {k: [] for k in scores}

    for intent_name, patterns in _INTENT_PATTERNS.items():
        for pat in patterns:
            hits = sorted({m.group(0) for m in re.finditer(pat, ql)})
            if hits:
                scores[intent_name] += len(hits) * 1.0
                matched_cues[intent_name].extend(hits)

    if ents.get("cities") or ents.get("hospitals"):
        scores["hospital_lookup"] += 1.4
    if ents.get("programs"):
        scores["program_info"] += 1.2
    # When user asks how to enroll/get a specific program in a city, prioritize enrolment/program over generic hospital lookup
    if scores["enrolment_request"] >= 1.0 and ents.get("programs"):
        scores["enrolment_request"] += 0.8

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_intent, top_score = ranked[0]
    if top_score <= 0.0:
        return {
            "primary_intent": "general_inquiry",
            "secondary_intents": [],
            "confidence": 0.35,
            "matched_cues": [],
        }

    total_score = sum(v for _, v in ranked if v > 0.0)
    conf = round(min(0.98, max(0.45, top_score / max(1.0, total_score + 0.35))), 2)
    secondary = [k for k, v in ranked[1:] if v >= 1.0]
    return {
        "primary_intent": top_intent,
        "secondary_intents": secondary,
        "confidence": conf,
        "matched_cues": matched_cues[top_intent][:6],
    }


def is_sanjeevani_domain_query(
    query: str,
    intent_info: Dict[str, Any],
    entities: Dict[str, List[str]],
) -> bool:
    """True if an abstained query genuinely asks about oncology/Sanjeevani (worth escalating)."""
    if entities.get("cities") or entities.get("hospitals") or entities.get("programs"):
        return True
    ql = (query or "").lower()
    if any(term in ql for term in _DOMAIN_RELEVANCE_TERMS):
        return True
    # Only trust intent alone when it is strictly clinical/navigational (never generic "बताइए"/"tell me")
    p_intent = intent_info.get("primary_intent")
    if p_intent in ("emotional_support", "enrolment_request", "hospital_lookup"):
        return True
    return False


def log_query_analytics(
    session_id: str,
    query: str,
    intent_info: Dict[str, Any],
    entities: Dict[str, List[str]],
    emotion_key: str,
    turn_eds: float,
    running_eds: float,
    triage_tier: str,
    mode_used: str,
    abstained: bool,
    eds_escalated: bool,
    low_confidence_escalated: bool,
    guardrail_triggered: Optional[str],
    latency_ms: float,
    language: str = "en",
    log_path: Path = ANALYTICS_LOG_PATH,
) -> None:
    """Appends an anonymous (no raw text/PII) structured event for future query-pattern analytics."""
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        sess_hash = hashlib.sha256(session_id.encode("utf-8", errors="ignore")).hexdigest()[:8]
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "session_hash": sess_hash,
            "language": language,
            "intent": intent_info.get("primary_intent", "general_inquiry"),
            "secondary_intents": intent_info.get("secondary_intents", []),
            "intent_confidence": intent_info.get("confidence", 0.0),
            "cities": entities.get("cities", []),
            "hospitals": entities.get("hospitals", []),
            "programs": entities.get("programs", []),
            "emotion_key": emotion_key,
            "turn_eds": round(float(turn_eds), 1),
            "running_eds": round(float(running_eds), 1),
            "triage_tier": triage_tier,
            "mode_used": mode_used,
            "abstained": bool(abstained),
            "eds_escalated": bool(eds_escalated),
            "low_confidence_escalated": bool(low_confidence_escalated),
            "guardrail_triggered": guardrail_triggered,
            "latency_ms": round(float(latency_ms), 2),
            "query_len": len(query),
            "word_count": len(query.split()),
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass
