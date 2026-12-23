"""
Sanjeevani Counsellor & Admin Queue Manager (English-only).
Manages priority escalation queue, AI-drafted reply suggestions, and resolutions.
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Any, Optional

QUEUE_FILE = "knowledge_base/escalation_queue.json"


class CounsellorDashboardManager:
    def __init__(self, queue_file: str = QUEUE_FILE):
        self.queue_file = queue_file
        self.queue: List[Dict[str, Any]] = []
        self._load_queue()

    def _load_queue(self) -> None:
        if os.path.exists(self.queue_file):
            try:
                with open(self.queue_file, "r", encoding="utf-8") as f:
                    self.queue = json.load(f)
            except Exception:
                self.queue = self._get_initial_seed_data()
        else:
            self.queue = self._get_initial_seed_data()
            self._save_queue()

    def _save_queue(self) -> None:
        os.makedirs(os.path.dirname(self.queue_file) or ".", exist_ok=True)
        with open(self.queue_file, "w", encoding="utf-8") as f:
            json.dump(self.queue, f, indent=2, ensure_ascii=False)

    def _get_initial_seed_data(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": "ESC-101",
                "timestamp": "2026-10-24 16:15",
                "session_id": "SESS-MUM-892",
                "patient_name": "Anonymous Caregiver",
                "city": "Mumbai",
                "hospital": "Tata Memorial Hospital (TMH)",
                "patient_query": "Chemo side effects are unbearable, patient has stopped eating and we are crying constantly.",
                "language": "English",
                "eds": 86.5,
                "urgency": "🔴 Priority Review",
                "status": "PENDING",
                "suggested_reply": "Dear Caregiver, we understand your extreme anxiety seeing your loved one unable to eat. Senior counselor Sonal Virkayade at TMH Golden Jubilee Ward has been informed. Please call our direct desk at 8691000800 immediately.",
                "counsellor_action": "Pending Counselor Review",
            },
            {
                "id": "ESC-102",
                "timestamp": "2026-10-24 17:40",
                "session_id": "SESS-DEL-431",
                "patient_name": "Anonymous Patient",
                "city": "Delhi",
                "hospital": "Delhi State Cancer Institute (DSCI)",
                "patient_query": "I have to be admitted for surgery tomorrow and I feel terrified about what will happen.",
                "language": "English",
                "eds": 74.0,
                "urgency": "🟠 Attention Recommended",
                "status": "PENDING",
                "suggested_reply": "Feeling fearful before surgery is completely natural. Counselor Rajesh Sharma at DSCI Radiotherapy Block is available at 9 AM. Please try 4-7-8 breathing and call 8691000800.",
                "counsellor_action": "Pending Counselor Review",
            },
            {
                "id": "ESC-103",
                "timestamp": "2026-10-24 18:20",
                "session_id": "SESS-KOL-219",
                "patient_name": "Anonymous Patient",
                "city": "Kolkata",
                "hospital": "Chittaranjan National Cancer Institute (CNCI)",
                "patient_query": "Treatment cost is too high, we have no funds left for radiation cycle 3",
                "language": "English",
                "eds": 78.5,
                "urgency": "🟠 Attention Recommended",
                "status": "PENDING",
                "suggested_reply": "We hear your financial distress. Under Sanjeevani's CanDaan program, we navigate Ayushman Bharat (PM-JAY) and PMNRF government funds. Counselor Debolina Mukherjee at CNCI can help submit documentation tomorrow morning.",
                "counsellor_action": "Pending Counselor Review",
            },
        ]

    def add_escalation(
        self,
        query: str,
        eds: float,
        lang: str = "English",
        city: str = "Mumbai",
        hospital: str = "Tata Memorial Hospital",
    ) -> Dict[str, Any]:
        urgency = "🔴 Priority Review" if eds > 80 else "🟠 Attention Recommended"
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        esc_id = f"ESC-{len(self.queue) + 101}"
        draft = (
            f"Hello. We understand the emotional distress you are experiencing. "
            f"A dedicated Sanjeevani counselor at {hospital} has been alerted to review your inquiry. "
            f"You can also dial our national helpline at 8691000800 for immediate support."
        )
        item = {
            "id": esc_id,
            "timestamp": now_str,
            "session_id": f"SESS-LIVE-{len(self.queue) + 1:03d}",
            "patient_name": "Live Patient / Caregiver",
            "city": city,
            "hospital": hospital,
            "patient_query": query,
            "language": "English",
            "eds": round(eds, 1),
            "urgency": urgency,
            "status": "PENDING",
            "suggested_reply": draft,
            "counsellor_action": "Pending Counselor Review",
        }
        self.queue.insert(0, item)
        self._save_queue()
        return item

    def upsert_chat_escalation(
        self,
        session_id: str,
        summary_query: str,
        running_eds: float,
        peak_eds: float,
        primary_emotion: str,
        group_eds_window: List[Dict[str, Any]],
        crisis_detected: bool = False,
        hospital: str = "Sanjeevani Tele-Desk",
        city: str = "National Desk",
        xai_breakdown: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Creates or updates one PENDING Counsellor Triage case for a distressed CanSupport AI session."""
        self._load_queue()
        urgency = "🔴 Priority Review" if (crisis_detected or running_eds >= 80.0 or peak_eds >= 85.0) else "🟠 Attention Recommended"
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        draft = (
            f"Hello. Our CanSupport AI assistant noticed elevated distress ({primary_emotion}, group EDS {running_eds:.1f}%). "
            f"A trained Sanjeevani counselor has been alerted for follow-up. "
            f"Immediate support: +91 8691000800 / +91 8691000801 or Tele-MANAS 14416 (24×7)."
        )

        existing = None
        for item in self.queue:
            if item.get("session_id") == session_id and item.get("status") == "PENDING":
                existing = item
                break

        if existing is not None:
            existing["timestamp"] = now_str
            existing["patient_query"] = summary_query
            existing["eds"] = round(float(running_eds), 1)
            existing["peak_eds"] = round(float(max(existing.get("peak_eds", 0.0), peak_eds)), 1)
            existing["primary_emotion"] = primary_emotion
            existing["group_eds_window"] = list(group_eds_window)
            existing["urgency"] = urgency
            existing["suggested_reply"] = draft
            existing["source"] = "ask_sanjeevani_chat"
            if xai_breakdown is not None:
                existing["xai_breakdown"] = xai_breakdown
            target = existing
        else:
            existing_nums = []
            for it in self.queue:
                parts = str(it.get("id", "")).split("-")
                if len(parts) == 2 and parts[1].isdigit():
                    existing_nums.append(int(parts[1]))
            next_num = (max(existing_nums) + 1) if existing_nums else 101
            target = {
                "id": f"ESC-{next_num}",
                "timestamp": now_str,
                "session_id": session_id,
                "patient_name": "CanSupport AI Patient",
                "city": city,
                "hospital": hospital,
                "patient_query": summary_query,
                "language": "English",
                "eds": round(float(running_eds), 1),
                "peak_eds": round(float(peak_eds), 1),
                "primary_emotion": primary_emotion,
                "group_eds_window": list(group_eds_window),
                "source": "ask_sanjeevani_chat",
                "urgency": urgency,
                "status": "PENDING",
                "suggested_reply": draft,
                "counsellor_action": "Pending Counselor Review",
                "xai_breakdown": xai_breakdown,
            }
            self.queue.append(target)

        # Keep PENDING cases sorted at top by highest EDS
        self.queue.sort(key=lambda c: (0 if c.get("status") == "PENDING" else 1, -float(c.get("eds", 0.0))))
        self._save_queue()
        return target

    def add_low_confidence_escalation(
        self,
        session_id: str,
        query: str,
        intent: str,
        cities: List[str],
        hospitals: List[str],
        programs: List[str],
        running_eds: float = 0.0,
        xai_breakdown: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Queues a domain-relevant CanSupport AI question that RAG could not confidently answer."""
        self._load_queue()
        norm_q = " ".join((query or "").lower().split())
        # Deduplicate identical pending unanswered query within the same session
        for item in self.queue:
            if (
                item.get("session_id") == session_id
                and item.get("source") == "ask_sanjeevani_low_confidence"
                and item.get("status") == "PENDING"
                and " ".join(str(item.get("patient_query", "")).lower().split()) == norm_q
            ):
                return item

        existing_nums = []
        for it in self.queue:
            parts = str(it.get("id", "")).split("-")
            if len(parts) == 2 and parts[1].isdigit():
                existing_nums.append(int(parts[1]))
        next_num = (max(existing_nums) + 1) if existing_nums else 101

        city_lbl = cities[0] if cities else "National Desk"
        hosp_lbl = hospitals[0] if hospitals else "Sanjeevani Tele-Desk"
        topic_hint = ", ".join(programs or hospitals or cities) or intent.replace("_", " ")
        draft = (
            f"Hello, thank you for reaching out to Sanjeevani Life Beyond Cancer. "
            f"I wanted to confirm accurate details about your question on {topic_hint} before replying. "
            f"You can also reach our team directly at +91 8691000800 (Mon–Sat, 9 AM–6 PM)."
        )
        item = {
            "id": f"ESC-{next_num}",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "session_id": session_id,
            "patient_name": "CanSupport AI Patient",
            "city": city_lbl,
            "hospital": hosp_lbl,
            "patient_query": query,
            "language": "English",
            "eds": round(float(running_eds), 1),
            "peak_eds": round(float(running_eds), 1),
            "primary_emotion": f"Unanswered ({intent})",
            "group_eds_window": [],
            "source": "ask_sanjeevani_low_confidence",
            "intent": intent,
            "urgency": "🟡 Unanswered Query Review",
            "status": "PENDING",
            "suggested_reply": draft,
            "counsellor_action": "Pending Knowledge Verification",
            "xai_breakdown": xai_breakdown,
        }
        self.queue.append(item)
        self.queue.sort(key=lambda c: (0 if c.get("status") == "PENDING" else 1, -float(c.get("eds", 0.0))))
        self._save_queue()
        return item

    def resolve_escalation(
        self,
        esc_id: str,
        final_reply: str = None,
        counsellor_name: str = "Authorized Counselor",
        delivery_channel: str = "local_log",
    ) -> bool:
        self._load_queue()
        for item in self.queue:
            if item["id"] == esc_id:
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                approved_reply = (final_reply or item.get("suggested_reply", "")).strip()
                delivery_status = "OPENED_MAILTO_CLIENT_LOGGED_LOCAL" if delivery_channel == "mailto" else "SAVED_LOCAL_NO_SMTP"
                item["status"] = "RESOLVED"
                item["resolved_reply"] = approved_reply
                item["resolved_by"] = counsellor_name
                item["resolved_at"] = now_str
                item["delivery_status"] = delivery_status
                item["counsellor_action"] = f"Resolved by {counsellor_name} ({delivery_status})"
                self._save_queue()

                # Append honest local reply audit record (no external email claimed)
                try:
                    out_log = os.path.join(os.path.dirname(self.queue_file) or ".", "counsellor_sent_replies.jsonl")
                    with open(out_log, "a", encoding="utf-8") as f:
                        f.write(
                            json.dumps(
                                {
                                    "timestamp": now_str,
                                    "case_id": esc_id,
                                    "counsellor_name": counsellor_name,
                                    "delivery_channel": delivery_channel,
                                    "delivery_status": delivery_status,
                                    "reply_text": approved_reply,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                except Exception:
                    pass
                return True
        return False


_counsellor_mgr = None


def get_counsellor_manager() -> CounsellorDashboardManager:
    global _counsellor_mgr
    if _counsellor_mgr is None:
        _counsellor_mgr = CounsellorDashboardManager()
    return _counsellor_mgr
