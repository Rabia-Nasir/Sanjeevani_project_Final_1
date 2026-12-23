"""
Authenticated Counsellor / Volunteer Operations Assistant (RBAC Tool-Calling Router).

Strictly separated from the public Patient Chatbot (`POST /v1/chat`).
Provides deterministic, read-only parameterized tools:
  1. get_hospital_registration_stats  — live queue counts + explicit DB-not-connected status
                                        (NEVER fabricates patient registration counts!)
  2. get_hospital_intake_status       — hospital intake status & accepted cancer types
                                        (backed by `knowledge_base/hospital_ops_demo.json` schema)
  3. get_active_queue_summary         — live escalation counts from `knowledge_base/escalation_queue.json`
  4. get_counsellor_desk_info         — verified counselor names, contacts & visiting hours from `sanjeevani_kb.json`
  5. search_books_rag                 — falls back to standalone Book Hybrid RAG (`bm25 + vector + RRF`)

Every query and tool call is audit-logged to `knowledge_base/counsellor_audit.log` (no PII).
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from sanjeevani.rag.hybrid_index import get_book_rag

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
KB_DIR = ROOT_DIR / "knowledge_base"
HOSP_OPS_PATH = KB_DIR / "hospital_ops_demo.json"
KB_JSON_PATH = KB_DIR / "sanjeevani_kb.json"
CHAPTER_TEAMS_PATH = KB_DIR / "sanjeevani_chapter_teams.json"
QUEUE_PATH = KB_DIR / "escalation_queue.json"
AUDIT_LOG_PATH = KB_DIR / "counsellor_audit.log"

CANCER_TYPE_ALIASES = {
    "breast": "Breast",
    "oral": "Oral",
    "mouth": "Oral",
    "cervical": "Cervical",
    "lung": "Lung",
    "blood": "Blood / Leukemia",
    "leukemia": "Blood / Leukemia",
    "pediatric": "Pediatric",
    "paediatric": "Pediatric",
    "child": "Pediatric",
    "prostate": "Prostate",
    "head": "Head & Neck",
    "neck": "Head & Neck",
    "gi": "GI / Colorectal",
    "colorectal": "GI / Colorectal",
    "gynecological": "Gynecological",
    "ovarian": "Gynecological",
}


class CounsellorOpsAssistant:
    """Read-only tool-calling assistant exclusively for authenticated counsellors/volunteers."""

    def __init__(self) -> None:
        self.hosp_ops: List[Dict[str, Any]] = self._load_hosp_ops()
        self.kb_hospitals: Dict[str, Dict[str, Any]] = self._load_kb_hospitals()
        self.chapter_teams: Dict[str, Dict[str, Any]] = self._load_chapter_teams()

    @staticmethod
    def _load_chapter_teams() -> Dict[str, Dict[str, Any]]:
        if not CHAPTER_TEAMS_PATH.exists():
            return {}
        try:
            data = json.loads(CHAPTER_TEAMS_PATH.read_text(encoding="utf-8"))
            return dict(data.get("teams", {}))
        except Exception:
            return {}

    @staticmethod
    def _load_hosp_ops() -> List[Dict[str, Any]]:
        if not HOSP_OPS_PATH.exists():
            return []
        try:
            data = json.loads(HOSP_OPS_PATH.read_text(encoding="utf-8"))
            return list(data.get("hospitals", []))
        except Exception:
            return []

    @staticmethod
    def _load_kb_hospitals() -> Dict[str, Dict[str, Any]]:
        if not KB_JSON_PATH.exists():
            return {}
        try:
            docs = json.loads(KB_JSON_PATH.read_text(encoding="utf-8"))
            return {d["id"]: d for d in docs if d.get("type") == "hospital"}
        except Exception:
            return {}

    @staticmethod
    def _load_queue() -> List[Dict[str, Any]]:
        if not QUEUE_PATH.exists():
            return []
        try:
            return list(json.loads(QUEUE_PATH.read_text(encoding="utf-8")))
        except Exception:
            return []

    def _match_hospitals(self, query: str) -> List[Dict[str, Any]]:
        ql = query.lower()
        hits = []
        for h in self.hosp_ops:
            aliases = [str(a).lower() for a in h.get("aliases", [])] + [h.get("name", "").lower(), h.get("city", "").lower()]
            if any(a and a in ql for a in aliases):
                hits.append(h)
        return hits

    @staticmethod
    def _match_cancer_type(query: str) -> Optional[str]:
        ql = query.lower()
        for k, v in CANCER_TYPE_ALIASES.items():
            if k in ql:
                return v
        return None

    # ---- Read-only parameterized tools ----

    def tool_get_active_queue_summary(self, hospital_filter: Optional[str] = None) -> Dict[str, Any]:
        queue = self._load_queue()
        if hospital_filter:
            hf = hospital_filter.lower()
            filtered = [c for c in queue if hf in str(c.get("hospital", "")).lower() or hf in str(c.get("city", "")).lower()]
        else:
            filtered = queue
        pending = [c for c in filtered if c.get("status") == "PENDING"]
        resolved = [c for c in filtered if c.get("status") == "RESOLVED"]
        critical = [c for c in pending if float(c.get("eds", 0.0)) >= 80.0]
        high = [c for c in pending if 60.0 <= float(c.get("eds", 0.0)) < 80.0]
        return {
            "source": "knowledge_base/escalation_queue.json (live local queue)",
            "filter": hospital_filter or "all",
            "total_cases": len(filtered),
            "pending_count": len(pending),
            "resolved_count": len(resolved),
            "critical_pending_eds_ge_80": len(critical),
            "high_pending_eds_60_79": len(high),
            "pending_case_ids": [c.get("id") for c in pending[:10]],
        }

    def tool_get_hospital_registration_stats(self, matched: List[Dict[str, Any]]) -> Dict[str, Any]:
        targets = matched or self.hosp_ops
        queue = self._load_queue()
        rows = []
        for h in targets:
            city_l = h["city"].lower()
            name_tok = h["name"].split()[0].lower()
            q_hits = [
                c for c in queue
                if city_l in str(c.get("city", "")).lower()
                or name_tok in str(c.get("hospital", "")).lower()
            ]
            rows.append({
                "hospital_id": h["hospital_id"],
                "hospital": h["name"],
                "city": h["city"],
                "live_registered_patients": h.get("registered_patients_demo"),
                "active_this_month": h.get("active_this_month_demo"),
                "local_queue_cases": len(q_hits),
                "local_queue_pending": sum(1 for c in q_hits if c.get("status") == "PENDING"),
            })
        return {
            "source": "DEMO SCHEMA (live registration DB NOT connected) + escalation_queue.json",
            "live_db_connected": False,
            "hospitals": rows,
        }

    def tool_get_hospital_intake_status(
        self,
        matched: List[Dict[str, Any]],
        cancer_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        targets = matched or self.hosp_ops
        if cancer_type:
            targets = [h for h in targets if cancer_type in h.get("accepted_cancer_types", [])]
        rows = [
            {
                "hospital_id": h["hospital_id"],
                "hospital": h["name"],
                "city": h["city"],
                "state": h["state"],
                "is_accepting_new_patients": h.get("is_accepting_new_patients"),
                "intake_status": h.get("intake_status"),
                "accepted_cancer_types": h.get("accepted_cancer_types", []),
            }
            for h in targets
        ]
        return {
            "source": "knowledge_base/hospital_ops_demo.json (SCHEMA/REFERENCE — verify with live hospital desk)",
            "cancer_type_filter": cancer_type or "all",
            "matching_hospitals": len(rows),
            "hospitals": rows,
        }

    def tool_get_counsellor_desk_info(self, matched: List[Dict[str, Any]]) -> Dict[str, Any]:
        targets = matched or self.hosp_ops
        rows = []
        for h in targets:
            doc = self.kb_hospitals.get(h["hospital_id"], {})
            meta = doc.get("metadata", {})
            rows.append({
                "hospital_id": h["hospital_id"],
                "hospital": h["name"],
                "city": h["city"],
                "counselor": meta.get("counselor", "Not listed"),
                "schedule": meta.get("schedule", "Not listed"),
                "contact": meta.get("contact", "Not listed"),
                "address": meta.get("address", "Not listed"),
            })
        return {
            "source": "knowledge_base/sanjeevani_kb.json (verified hospital directory)",
            "hospitals": rows,
        }

    def tool_get_chapter_team_members(self, query: str) -> Dict[str, Any]:
        """Returns staff-only chapter team/counsellor names behind X-Counsellor-Key."""
        ql = (query or "").lower()
        self.chapter_teams = self._load_chapter_teams()
        hits = []
        for city, info in sorted(self.chapter_teams.items()):
            cl = city.lower()
            if cl in ql or (cl == "bengaluru" and "bangalore" in ql) or (cl == "mumbai" and "tmh" in ql):
                hits.append(info)
        if not hits and any(k in ql for k in ("all chapter", "all team", "list team", "team member", "staff")):
            hits = [self.chapter_teams[c] for c in sorted(self.chapter_teams.keys())]
        return {
            "source": "knowledge_base/sanjeevani_chapter_teams.json (COUNSELLOR_ONLY, from sanjeevani-lifebeyondcancer.com/chapters)",
            "matching_chapters": len(hits),
            "chapters": hits,
        }

    @staticmethod
    def _audit_log(actor_role: str, query: str, tools_called: List[Dict[str, Any]]) -> None:
        try:
            AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "role": actor_role,
                "query_len": len(query),
                "tools": [t["tool"] for t in tools_called],
            }
            with AUDIT_LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception:
            pass

    def answer(self, query: str, actor_role: str = "counsellor") -> Dict[str, Any]:
        t0 = time.perf_counter()
        q = (query or "").strip()
        ql = q.lower()
        matched_hosps = self._match_hospitals(q)
        cancer_type = self._match_cancer_type(q)

        tools_called: List[Dict[str, Any]] = []
        citations: List[Dict[str, Any]] = []
        sections: List[str] = []

        wants_reg = any(w in ql for w in ("how many", "count", "registered", "register", "total patient", "number of patient", "enrollment", "enrolled"))
        wants_intake = any(w in ql for w in ("accept", "intake", "taking", "open", "admit", "cancer type", "types of cancer", "which cancer", "waitlist"))
        wants_queue = any(w in ql for w in ("queue", "pending", "escalat", "resolved", "critical", "triage", "urgent case"))
        wants_desk = any(w in ql for w in ("counselor", "counsellor", "schedule", "hours", "timing", "contact", "phone", "address", "who is at", "desk"))
        wants_team = any(w in ql for w in ("team", "staff", "coordinator", "executive", "who works", "members", "chapter team")) or (
            any(c.lower() in ql or (c == "Bengaluru" and "bangalore" in ql) for c in self.chapter_teams.keys())
            and any(w in ql for w in ("who", "name", "counselor", "counsellor", "team", "member", "contact"))
        )

        if wants_queue:
            h_filt = matched_hosps[0]["city"] if len(matched_hosps) == 1 else None
            res = self.tool_get_active_queue_summary(h_filt)
            tools_called.append({"tool": "get_active_queue_summary", "args": {"filter": res["filter"]}, "source": res["source"]})
            sections.append(
                f"**Live Escalation Queue ({res['filter']}):**\n"
                f"- Total cases: **{res['total_cases']}** | Pending: **{res['pending_count']}** | Resolved: **{res['resolved_count']}**\n"
                f"- Pending breakdown — Critical (EDS ≥ 80): **{res['critical_pending_eds_ge_80']}**, High (60–79): **{res['high_pending_eds_60_79']}**\n"
                + (f"- Pending IDs: `{', '.join(res['pending_case_ids'])}`" if res["pending_case_ids"] else "- No pending cases.")
            )

        if wants_reg:
            res = self.tool_get_hospital_registration_stats(matched_hosps)
            tools_called.append({
                "tool": "get_hospital_registration_stats",
                "args": {"hospitals": [h["hospital_id"] for h in matched_hosps] or "all"},
                "source": res["source"],
            })
            lines = [
                "**Hospital Registration Status:**",
                "> *Live Sanjeevani registration database is NOT connected yet — I will not fabricate patient registration counts. Showing live local escalation queue counts per hospital instead:*",
            ]
            for h in res["hospitals"]:
                reg_txt = str(h["live_registered_patients"]) if h["live_registered_patients"] is not None else "Not connected (live DB required)"
                lines.append(
                    f"- **{h['hospital']}** ({h['city']}): Registrations = `{reg_txt}` | Local queue = **{h['local_queue_cases']}** ({h['local_queue_pending']} pending)"
                )
            sections.append("\n".join(lines))

        if wants_intake or (cancer_type and not wants_reg and not wants_queue):
            res = self.tool_get_hospital_intake_status(matched_hosps, cancer_type)
            tools_called.append({
                "tool": "get_hospital_intake_status",
                "args": {"hospitals": [h["hospital_id"] for h in matched_hosps] or "all", "cancer_type": res["cancer_type_filter"]},
                "source": res["source"],
            })
            lines = [f"**Hospital Intake & Cancer Types (Filter: `{res['cancer_type_filter']}`, schema/reference data):**"]
            for h in res["hospitals"]:
                c_list = ", ".join(h["accepted_cancer_types"])
                lines.append(f"- **{h['hospital']}** ({h['city']}, {h['state']}) — Status: **`{h['intake_status']}`** | Types: {c_list}")
            if not res["hospitals"]:
                lines.append("- No hospital matched that filter in the reference schema.")
            sections.append("\n".join(lines))

        if wants_desk:
            res = self.tool_get_counsellor_desk_info(matched_hosps)
            tools_called.append({
                "tool": "get_counsellor_desk_info",
                "args": {"hospitals": [h["hospital_id"] for h in matched_hosps] or "all"},
                "source": res["source"],
            })
            lines = ["**Counsellor Desk Directory:**"]
            for h in res["hospitals"]:
                lines.append(f"- **{h['hospital']}** ({h['city']}): Counselor: {h['counselor']} | Hours: {h['schedule']} | Contact: {h['contact']}")
            sections.append("\n".join(lines))

        if wants_team:
            tres = self.tool_get_chapter_team_members(q)
            if tres["matching_chapters"] > 0:
                tools_called.append({
                    "tool": "get_chapter_team_members",
                    "args": {"chapters": [c["city"] for c in tres["chapters"]]},
                    "source": tres["source"],
                })
                lines = [f"**Chapter Team Members (Counsellor-Only, {tres['matching_chapters']} chapter(s)):**"]
                for ch in tres["chapters"]:
                    lines.append(f"- **{ch['city']}** ({ch.get('url', '')}): {ch['team_members']}")
                sections.append("\n".join(lines))

        # Fall back to Book Hybrid RAG if no ops tool matched (or also asked a policy/program question)
        if not tools_called:
            rag_out = get_book_rag().chat(q, mode="hybrid", top_k=4)
            tools_called.append({
                "tool": "search_books_rag",
                "args": {"mode": "hybrid", "top_k": 4},
                "source": "knowledge_base/book_chunks.jsonl + book_vectors.npy",
            })
            citations = rag_out.get("citations", [])
            sections.append(rag_out["answer"])

        self._audit_log(actor_role, q, tools_called)

        return {
            "reply": "\n\n".join(sections),
            "tools_called": tools_called,
            "data_mode": "LIVE_QUEUE_JSON + OPS_REFERENCE_SCHEMA + BOOK_HYBRID_RAG (live registration DB not connected)",
            "citations": citations,
            "processing_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


_ops_singleton: Optional[CounsellorOpsAssistant] = None


def get_counsellor_ops_assistant() -> CounsellorOpsAssistant:
    global _ops_singleton
    if _ops_singleton is None:
        _ops_singleton = CounsellorOpsAssistant()
    return _ops_singleton
