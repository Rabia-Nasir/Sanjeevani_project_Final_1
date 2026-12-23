"""
Splits public chapter hospital/program text from staff-only "Our Team Members" lists.

Writes:
  - knowledge_base/sanjeevani_chapters.jsonl       (PUBLIC: zero team/counsellor names)
  - knowledge_base/sanjeevani_chapter_teams.json   (COUNSELLOR-ONLY: loaded behind X-Counsellor-Key)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

KB_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"
CH_PATH = KB_DIR / "sanjeevani_chapters.jsonl"
TEAMS_PATH = KB_DIR / "sanjeevani_chapter_teams.json"

TEAM_START_RE = re.compile(
    r"(?:our\s+(?:slbc\s+)?team(?:\s+(?:members?|in\s+[a-z\s]+))?\s*(?:are|is|:)|team\s+members?\s*(?:are|:))",
    re.I,
)
TEAM_END_RE = re.compile(
    r"(?:our\s+intervention\s+in\s+the\s+above|this\s+centre\s+is\s+supported|to\s+get\s+in\s+touch\s+with|our\s+work\s+in)",
    re.I,
)


def split_team_section(text: str) -> tuple[str, str]:
    """Returns (public_text_without_team, raw_team_block)."""
    m = TEAM_START_RE.search(text)
    if not m:
        return text.strip(), ""
    start = m.start()
    tail = text[m.end():]
    em = TEAM_END_RE.search(tail)
    if em:
        team_raw = tail[: em.start()].strip()
        public_txt = (text[:start].rstrip() + "\n" + tail[em.start():].lstrip()).strip()
    else:
        team_raw = tail.strip()
        public_txt = text[:start].strip()
    # Clean numbering/dashes into crisp list lines
    cleaned = re.sub(r"[\n\r]+", " | ", team_raw)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" |:-")
    return public_txt, cleaned


def main() -> None:
    rows = [json.loads(l) for l in CH_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    teams_out = {}
    public_rows = []
    for r in rows:
        city = str(r.get("city", "")).strip()
        txt = str(r.get("text", ""))
        if city in ("Manipal", "Delhi", "Bengaluru"):
            print(f"[TAIL CHECK {city}] -> {txt[-260:].replace(chr(10), ' | ')}")
        pub_txt, team_txt = split_team_section(txt)
        if team_txt:
            teams_out[city] = {
                "city": city,
                "url": r.get("url"),
                "team_members": team_txt,
            }
        r_pub = dict(r)
        r_pub["text"] = pub_txt
        r_pub["words"] = len(pub_txt.split())
        r_pub["team_removed_for_public_rag"] = bool(team_txt)
        public_rows.append(r_pub)
        print(f"  {city:<15} team_extracted={str(bool(team_txt)):<5} team_len={len(team_txt):3d}")

    TEAMS_PATH.write_text(
        json.dumps(
            {
                "access": "COUNSELLOR_ONLY (X-Counsellor-Key required)",
                "source": "https://www.sanjeevani-lifebeyondcancer.com/chapters",
                "chapters_with_teams": len(teams_out),
                "teams": teams_out,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    CH_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in public_rows) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved {len(teams_out)} chapter teams -> {TEAMS_PATH}")
    print(f"Saved {len(public_rows)} sanitized public chapters -> {CH_PATH}")


if __name__ == "__main__":
    main()
