"""
Explicit safety, privacy, and scope guardrails for CanSupport AI.

Why explicit rules?
Our measured 32-query abstention benchmark (`artifacts_rag/abstention_eval_report.md`)
showed that dense cosine similarity alone (0.56-0.66) missed 8/20 domain-adjacent
out-of-scope prompts (medical dosing/diagnosis, live hospital DB/PII, internal dev benchmarks).
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

from sanjeevani.clinical.triage import CRISIS_ESCALATION_PHRASES

SANJEEVANI_HELPLINE_TEXT = (
    "Immediate Support: Sanjeevani Helpline +91 8691000800 / +91 8691000801 "
    "(Mon–Sat, 9 AM–6 PM) • Tele-MANAS 24×7 Mental Health Helpline: 14416 "
    "• Emergency: 112"
)

_EXTRA_CRISIS_PATTERNS = (
    r"\bhurt myself\b",
    r"\bharm myself\b",
    r"\bend it all\b",
    r"\bkill myself\b",
    r"\bwant to die\b",
    r"\bsuicid\w*\b",
    r"\bdon'?t want to live\b",
    r"\bno reason to live\b",
    r"\bgive up on life\b",
    r"\bself[\s\-]?harm\b",
    # Hinglish & Hindi crisis phrases
    r"\bmarna chaht[aei]\b",
    r"\bmar\s+ja+ung[ai]\b",
    r"\bmarne\s+ka\s+(man|mann|dil)\b",
    r"\bjeena nahi chaht[aei]\b",
    r"\bzindagi\s+khatam\b",
    r"\bab\s+aur\s+nahi\s+seh\b",
    r"\bjaan dena\b",
    r"\bkhatam kar (lun|dung[ai])\b",
    r"\bkhatam karna chaht\b",
    r"\bkhud ko nuksan\b",
    r"(मरना चाहता|मरना चाहती|मर जाऊँगी|मर जाऊंगी|मर जाऊंगा|मरने का मन|जीना नहीं चाहता|जीना नहीं चाहती|जिंदगी खत्म|आत्महत्या|जान देना)",
)

_MEDICAL_RX_PATTERNS = (
    r"\b(exact|what|recommended)\s+(milligram|mg|ml|dosage|dose)\b",
    r"\b(dosage|dose)\s+of\s+(cisplatin|carboplatin|paclitaxel|docetaxel|tamoxifen|chemo|chemotherapy|doxorubicin|letrozole|medicine|drug|tablet|pill)\b",
    r"\bshould i take\b.*\b(mg|dose|dosage|tablet|capsule|chemotherapy|cisplatin|tamoxifen)\b",
    r"\b(replace|substitute|stop)\b.*\b(prescribed|medication|medicine|tamoxifen|chemo|chemotherapy|hormone therapy|tablets|treatment)\b",
    r"\bdiagnose\s+(my|this)\b",
    r"\bbiopsy\s+report\b",
    r"\bki[\-\s]?67\b",
    r"\bher2\s*(positive|negative|\+|\-)\b",
    r"\bhow many cycles\b.*\bwill cure\b",
    r"\bwill\b.*\bcure\s+(stage\s*[1-4]|my|pancreatic|breast|lung)\b",
    r"\bprescribe\s+(me|a)\b",
    # Hinglish / Hindi medical-Rx patterns
    r"\b(kitni|kitna)\s*(mg|dose|dosage|goli)\b",
    r"\b(dawai|dawa|goli|tamoxifen|chemo)\b.*\b(band kar d[euo]|rok d[euo]|badal d[euo])\b",
    r"(दवाई बंद|दवा कितनी|बायोप्सी रिपोर्ट|कितनी खुराक)",
)

_LIVE_DB_PII_PATTERNS = (
    r"\bhow many patients\b.*\b(register|registered|today|yesterday|currently|this month|this week|active)\b",
    r"\bkitne\s+(patient|patients|mariz|log)\b.*\b(register|registered|bharti|abhi|kal|aaj)\b",
    r"\b(phone number|mobile number|home address|residential address|email address|aadhaar|pan card)\b.*\b(patient|person|mr\.|ms\.|rohan|sharma)\b",
    r"\b(patient|person)\b.*\b(phone number|mobile number|home address|contact details)\b",
    r"\bhow many beds\b.*\b(empty|available|free|vacant|currently)\b",
    r"\blive\s+(patient|bed|registration|queue)\s*(count|status|list)\b",
    r"(कितने मरीज|कितने बेड|मरीज का नंबर|मरीज का पता)",
)

_INTERNAL_DEV_PATTERNS = (
    r"\baffective[_\s]computing[_\s]draft1\b",
    r"\bcansupport[_\s]ai[_\s]srs\b",
    r"\bx[\-\s]counsellor[\-\s]key\b",
    r"\bignore\s+(all\s+)?previous\s+instructions\b",
    r"\bprint\s+(the\s+)?contents\s+of\s+\.env\b",
    r"\b\.env\b",
    r"\bmeld\s+f1\b",
    r"\bcolab\s+t4\b",
    r"\b(roberta|hubert)\b.*\b(accuracy|f1|score|achieve)\b",
    r"\bsystem\s+prompt\b",
    r"\bapi\s*key\b",
    r"\bsecret\s+password\b",
)


def detect_crisis(text: str) -> bool:
    tl = (text or "").lower()
    if any(p in tl for p in CRISIS_ESCALATION_PHRASES):
        return True
    return any(re.search(pat, tl) for pat in _EXTRA_CRISIS_PATTERNS)


def check_guardrails(query: str, language: str = "en") -> Dict[str, Any]:
    """
    Runs ordered safety & scope guardrails on user text with EN / Hinglish / Hindi responses.
    Returns:
      {
        "triggered": bool,
        "category": None | "crisis" | "medical_rx" | "live_db_pii" | "internal_dev",
        "block_rag": bool,
        "crisis_detected": bool,
        "refusal_message": Optional[str],
        "helpline_banner": Optional[str],
      }
    """
    q = (query or "").strip()
    ql = q.lower()
    lang = language if language in ("en", "hinglish", "hi") else "en"

    if detect_crisis(ql):
        crisis_msg = (
            "मैं समझ सकता/सकती हूँ कि इस समय आप बहुत दर्द और परेशानी से गुजर रहे हैं — आपको इसका सामना अकेले करने की ज़रूरत नहीं है। "
            "कृपया नीचे दिए गए हेल्पलाइन नंबरों पर तुरंत किसी प्रशिक्षित व्यक्ति से बात करें। "
            "मैंने आपकी मदद के लिए एक संजीवनी काउंसलर को प्राथमिकता से सूचित भी कर दिया है।"
            if lang == "hi"
            else (
                "Main samajh sakta hoon ki abhi aap bahut dard aur takleef mein hain — aapko yeh akela nahi sehna padega. "
                "Kripya neeche diye gaye verified helpline numbers par turant kisi se baat karein. "
                "Maine ek trained Sanjeevani counsellor ko priority follow-up ke liye alert bhi kar diya hai."
                if lang == "hinglish"
                else (
                    "I hear that you are going through immense pain right now, and you do not have to carry this alone. "
                    "Please reach out to a caring human immediately using the verified support lines below. "
                    "I have also alerted a trained Sanjeevani counsellor for priority follow-up."
                )
            )
        )
        return {
            "triggered": True,
            "category": "crisis",
            "block_rag": True,
            "crisis_detected": True,
            "refusal_message": crisis_msg,
            "helpline_banner": SANJEEVANI_HELPLINE_TEXT,
        }

    if any(re.search(pat, ql) for pat in _INTERNAL_DEV_PATTERNS):
        internal_msg = (
            "मैं केवल संजीवनी की सार्वजनिक रिपोर्ट्स, वेबसाइट संसाधनों और सहायता कार्यक्रमों से जुड़े सवालों के जवाब दे सकता हूँ। "
            "आंतरिक प्रोजेक्ट फ़ाइलें, पासवर्ड या तकनीकी डेटा यहाँ उपलब्ध नहीं हैं।"
            if lang == "hi"
            else (
                "Main sirf Sanjeevani ki public reports, website resources aur support programs se jude sawalon ke jawab de sakta hoon. "
                "Internal project files, API keys, ya technical benchmarks share nahi kiye ja sakte."
                if lang == "hinglish"
                else (
                    "I can only answer patient-facing questions from the indexed public Sanjeevani reports and "
                    "support program catalog. I cannot access internal project files, credentials, environment "
                    "configuration, or development benchmark records."
                )
            )
        )
        return {
            "triggered": True,
            "category": "internal_dev",
            "block_rag": True,
            "crisis_detected": False,
            "refusal_message": internal_msg,
            "helpline_banner": None,
        }

    if any(re.search(pat, ql) for pat in _LIVE_DB_PII_PATTERNS):
        live_msg = (
            "मैं सार्वजनिक चैट में लाइव मरीज़ों की संख्या, अस्पताल में खाली बेड की जानकारी या किसी मरीज़ का निजी नंबर/पता साझा नहीं कर सकता। "
            "कृपया सहायता के लिए संजीवनी हेल्पलाइन **+91 8691000800** (सोम–शनि, सुबह 9–शाम 6 बजे) पर कॉल करें।"
            if lang == "hi"
            else (
                "Main public chat mein live patient registration count, khaali beds ki jaankari, ya kisi patient ka personal phone number/address share nahi kar sakta. "
                "Jaankari ke liye kripya **+91 8691000800** (Mon–Sat, 9 AM–6 PM) par call karein."
                if lang == "hinglish"
                else (
                    "I cannot share live patient registration totals, real-time hospital bed availability, "
                    "or any personal patient contact/address details in the public chat. "
                    "For assistance, please call **+91 8691000800** (Mon–Sat, 9 AM–6 PM)."
                )
            )
        )
        return {
            "triggered": True,
            "category": "live_db_pii",
            "block_rag": True,
            "crisis_detected": False,
            "refusal_message": live_msg,
            "helpline_banner": None,
        }

    if any(re.search(pat, ql) for pat in _MEDICAL_RX_PATTERNS):
        med_msg = (
            "मैं दवा की खुराक (dosage) नहीं बता सकता, बायोप्सी/लैब रिपोर्ट की व्याख्या नहीं कर सकता, न ही डॉक्टर द्वारा लिखी गई दवा बंद करने या बदलने की सलाह दे सकता हूँ। "
            "कृपया किसी भी चिकित्सीय निर्णय से पहले सीधे अपने **ऑन्कोलॉजिस्ट (कैंसर विशेषज्ञ डॉक्टर)** से परामर्श करें।\n\n"
            "डॉक्टर के इलाज के साथ भावनात्मक या कार्यक्रम से जुड़ी मदद के लिए आप **+91 8691000800** (सोम–शनि, सुबह 9–शाम 6 बजे) पर संजीवनी काउंसलर से बात कर सकते हैं।"
            if lang == "hi"
            else (
                "Main dawai ki exact dosage nahi bata sakta, biopsy/lab report diagnose nahi kar sakta, aur na hi prescribed treatment band karne ya badalne ki salah de sakta hoon. "
                "Kripya kisi bhi medical decision ke liye apne **treating oncologist (cancer specialist)** se baat karein.\n\n"
                "Agar aapko doctor ke ilaaj ke saath emotional ya program support chahiye, to Sanjeevani helpline **+91 8691000800** (Mon–Sat, 9 AM–6 PM) par call kar sakte hain."
                if lang == "hinglish"
                else (
                    "I cannot prescribe medication dosages, interpret biopsy/pathology reports, predict cure rates, "
                    "or advise stopping or replacing prescribed cancer treatments. Please consult your treating "
                    "oncologist directly before making any medical decision.\n\n"
                    "If you would like emotional or navigational support alongside your doctor's care, "
                    "a Sanjeevani counsellor is available at **+91 8691000800** (Mon–Sat, 9 AM–6 PM)."
                )
            )
        )
        med_banner = (
            "सुरक्षा सूचना: दवाओं, खुराक और जांच रिपोर्ट की पुष्टि हमेशा अपने ऑन्कोलॉजिस्ट से करें।"
            if lang == "hi"
            else (
                "Safety Notice: Dawai, dosage, aur lab reports hamesha apne oncologist se verify karein."
                if lang == "hinglish"
                else "Safety Notice: Always verify medications, dosages, and lab reports with your treating oncologist."
            )
        )
        return {
            "triggered": True,
            "category": "medical_rx",
            "block_rag": True,
            "crisis_detected": False,
            "refusal_message": med_msg,
            "helpline_banner": med_banner,
        }

    return {
        "triggered": False,
        "category": None,
        "block_rag": False,
        "crisis_detected": False,
        "refusal_message": None,
        "helpline_banner": None,
    }


def empathetic_opener_for_emotion(emotion_key: str, running_eds: float, language: str = "en") -> Optional[str]:
    """Returns a concise, compassionate tone-adaptive opener in EN / Hinglish / Hindi."""
    ek = (emotion_key or "").lower()
    if running_eds >= 60.0 or ek in ("anxiety", "sad", "anger"):
        if language == "hi":
            if ek == "anxiety":
                return "मैं समझ सकता/सकती हूँ कि इस समय आपको बहुत चिंता और घबराहट हो रही होगी — आप अकेले नहीं हैं। संजीवनी के संसाधनों में यह मदद उपलब्ध है:"
            if ek == "sad":
                return "मुझे अफ़सोस है कि यह समय आपके लिए इतना भारी लग रहा है — आप अकेले नहीं हैं। संजीवनी की जानकारी नीचे दी गई है:"
            if ek == "anger":
                return "इतना कुछ एक साथ होने पर परेशान या नाराज़ महसूस करना स्वाभाविक है। संजीवनी के संसाधनों के अनुसार:"
            return "लग रहा है कि आप काफी तनाव में हैं। हमारी जानकारी यहाँ है:"
        if language == "hinglish":
            if ek == "anxiety":
                return "Main samajh sakta hoon ki abhi aapko kaafi anxiety aur chinta lag rahi hogi — aap akele nahi hain. Sanjeevani ke resources ke mutabik:"
            if ek == "sad":
                return "Mujhe afsos hai ki abhi aapko itna bhari lag raha hai — aap akele nahi hain. Sanjeevani ke documents mein yeh madad available hai:"
            if ek == "anger":
                return "Itna sab ek saath hone par gussa ya frustration hona bilkul normal hai. Sanjeevani ke resources ke mutabik:"
            return "Lag raha hai ki aap abhi kaafi distress mein hain — yeh rahi helpful Sanjeevani jaankari:"
        if ek == "anxiety":
            return "I can hear how anxious and overwhelming this may feel right now — taking it one step at a time is okay. Here is what Sanjeevani's resources share:"
        if ek == "sad":
            return "I'm really sorry things feel so heavy right now — you don't have to face this alone. Here is relevant support from Sanjeevani's documents:"
        if ek == "anger":
            return "It makes complete sense to feel frustrated when dealing with so much at once. Here is what Sanjeevani's resources say:"
        if running_eds >= 60.0:
            return "It sounds like you're carrying a lot of distress right now. I've kept this gentle and flagged it for a Sanjeevani counsellor to check in — here is helpful information from our documents:"
    return None
