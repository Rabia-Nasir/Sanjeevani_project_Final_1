"""
Builds `knowledge_base/sanjeevani_partner_hospitals.json` strictly from verified
public `knowledge_base/sanjeevani_chapters.jsonl` pages.

- Zero counsellor / staff / team-member names.
- Zero fabricated patient registration counts or live bed availability.
- Clean structured lists for both `cities` (20) and `hospitals` (all verified partner hospitals).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KB_DIR = ROOT / "knowledge_base"
CHAPTERS_PATH = KB_DIR / "sanjeevani_chapters.jsonl"
TEAMS_PATH = KB_DIR / "sanjeevani_chapter_teams.json"
OUT_PATH = KB_DIR / "sanjeevani_partner_hospitals.json"

# Exact verified mapping from the 20 crawled public /chapter/<city> pages
CITY_HOSPITALS_VERIFIED = {
    "Ahmedabad": ("Gujarat", ["Gujarat Cancer and Research Institute (GCRI)"]),
    "Bengaluru": ("Karnataka", ["Kidwai Memorial Institute of Oncology (KMIO)"]),
    "Bikaner": ("Rajasthan", ["Acharya Tulsi Cancer Treatment & Research Centre (ATCTRC)"]),
    "Chandigarh": ("Chandigarh", ["Post Graduate Institute of Medical Education and Research (PGIMER)"]),
    "Delhi": ("Delhi NCR", [
        "Delhi State Cancer Institute (DSCI)",
        "Rajiv Gandhi Cancer Institute",
        "All India Institute of Medical Sciences (AIIMS Delhi)",
        "Northern Railway Central Hospital",
    ]),
    "Goa": ("Goa", ["Goa Medical College"]),
    "Goraj": ("Gujarat", ["Kailash Cancer Hospital and Research Center"]),
    "Guwahati": ("Assam", ["Dr. B. Borooah Cancer Institute (BBCI)"]),
    "Jaipur": ("Rajasthan", ["Sawai Man Singh Medical College & Hospital (SMSMCH)"]),
    "Kolkata": ("West Bengal", ["Chittaranjan National Cancer Institute (CNCI)"]),
    "Manipal": ("Karnataka", ["Kasturba Medical College"]),
    "Mullanpur": ("Punjab", ["Homi Bhabha Cancer Hospital and Research Centre (TMC)"]),
    "Mumbai": ("Maharashtra", [
        "Tata Memorial Hospital (TMH)",
        "ACTREC (Advanced Centre for Treatment, Research and Education in Cancer)",
    ]),
    "Rishikesh": ("Uttarakhand", ["All India Institute of Medical Sciences (AIIMS Rishikesh)"]),
    "Sangrur": ("Punjab", ["Homi Bhabha Cancer Hospital"]),
    "Shimla": ("Himachal Pradesh", ["Indira Gandhi Medical College & Hospital"]),
    "Silchar": ("Assam", ["Cachar Cancer Hospital and Research Institute"]),
    "Surat": ("Gujarat", [
        "Shri Devrajbhai Bavabhai Tejani Cancer Institute (SDBTCI)",
        "Bharat Cancer Hospital",
    ]),
    "Varanasi": ("Uttar Pradesh", [
        "Mahamana Pandit Madan Mohan Malviya Cancer Centre (MPMMCC)",
        "Homi Bhabha Cancer Hospital",
    ]),
    "Visakhapatnam": ("Andhra Pradesh", ["Homi Bhabha Cancer Hospital and Research Centre"]),
}

PROGRAM_DETECT = [
    ("CanSahyogi", ("cansahyogi", "can sahyogi")),
    ("CanSaarthi", ("cansaarthi", "can saarthi")),
    ("CanAhaar", ("canahaar", "can ahaar")),
    ("CanChetna", ("canchetna", "can chetna")),
    ("CanVaarta", ("canvaarta", "can vaarta")),
    ("CanUtsav", ("canutsav", "can utsav")),
    ("Satori", ("satori",)),
    ("Srjan", ("srjan",)),
    ("Aham Sanjeevani", ("aham sanjeevani",)),
    ("Tele-Counselling", ("tele-counselling", "tele counselling")),
    ("Toy Bank", ("toy bank",)),
    ("Clothes Bank", ("clothes bank",)),
]


def main() -> None:
    chapter_rows = [
        json.loads(ln)
        for ln in CHAPTERS_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    by_city = {r["city"]: r for r in chapter_rows}

    cities_out = []
    hospitals_out = []
    hosp_idx = 1

    for city in sorted(CITY_HOSPITALS_VERIFIED.keys()):
        state, h_list = CITY_HOSPITALS_VERIFIED[city]
        ch = by_city.get(city, {})
        url = ch.get("url", f"https://www.sanjeevani-lifebeyondcancer.com/chapter/{city.lower()}")
        txt_l = str(ch.get("text", "")).lower()

        active_programs = [
            p_name for p_name, kws in PROGRAM_DETECT if any(kw in txt_l for kw in kws)
        ]

        cities_out.append({
            "city": city,
            "state": state,
            "hospital_count": len(h_list),
            "hospitals": h_list,
            "active_programs": active_programs,
            "helpline": "+91 8691000800",
            "hours": "Mon–Sat, 9 AM–6 PM",
            "source_url": url,
        })

        for h_name in h_list:
            hospitals_out.append({
                "id": f"PHOSP-{hosp_idx:02d}",
                "name": h_name,
                "city": city,
                "state": state,
                "active_programs": active_programs,
                "helpline": "+91 8691000800",
                "hours": "Mon–Sat, 9 AM–6 PM",
                "source_url": url,
            })
            hosp_idx += 1

    payload = {
        "notice": (
            "Public directory extracted from sanjeevani-lifebeyondcancer.com/chapters. "
            "No staff/counsellor names or live registration counts are exposed here. "
            "Please call +91 8691000800 (Mon–Sat, 9 AM–6 PM) to confirm current desk timings and availability."
        ),
        "head_office": "306, Gold Mohur, 3rd Floor, 174, Princess Street, Mumbai, Maharashtra 400002",
        "helplines": ["+91 8691000800", "+91 8691000801", "+91 8691000802"],
        "hours": "Mon–Sat, 9 AM–6 PM (Sunday Closed)",
        "total_cities": len(cities_out),
        "total_hospitals": len(hospitals_out),
        "cities": cities_out,
        "hospitals": hospitals_out,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Quick leak check against staff-only team roster
    blob = OUT_PATH.read_text(encoding="utf-8").lower()
    leaks = []
    if TEAMS_PATH.exists():
        teams = json.loads(TEAMS_PATH.read_text(encoding="utf-8")).get("teams", {})
        for c, info in teams.items():
            for part in re.split(r"\|", info["team_members"]):
                p = re.sub(r"^\s*\d+[.)]?\s*", "", part).strip()
                p = re.sub(r"\s*-\s*(?:sr\.?|jr\.?)?\s*(?:counsel(?:l)?or|program\s+\w+).*$", "", p, flags=re.I).strip()
                if len(p.split()) >= 2 and len(p) >= 6 and p.lower() in blob:
                    leaks.append((c, p))

    print(f"Saved {len(cities_out)} cities & {len(hospitals_out)} partner hospitals -> {OUT_PATH}")
    print(f"Staff-name leaks inside partner hospitals JSON: {len(leaks)}")
    for c, n in leaks:
        print("  LEAK:", c, n)


if __name__ == "__main__":
    main()
