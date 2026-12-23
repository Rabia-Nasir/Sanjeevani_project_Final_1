"""
Download and store the MELD Text + Audio dataset directly inside the project (`data/meld/`),
extract 16 kHz FLAC utterance audio, verify dialogue-disjoint splits, and write JSONL manifests.

Downloads via resumable HTTP streaming (`requests`) so there is no dependency on `datasets`
and no HuggingFace Xet/cache lock hangs on Windows.

Usage:
    python -u scripts/prepare_meld.py --out-dir data/meld
"""

import argparse
import sys
import tarfile
from pathlib import Path
from typing import Dict, List, Any

import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from sanjeevani.data.meld_loader import MELD_EMOTION_TO_ID, save_manifest_jsonl
from sanjeevani.data.splits import assert_disjoint_groups

HF_BASE_URL = "https://huggingface.co/datasets/ajyy/MELD_audio/resolve/main"


def _stream_download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [SKIP] Already present: {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)
        return dest

    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}

    with requests.get(url, headers=headers, stream=True, allow_redirects=True, timeout=(15, 60)) as resp:
        if resp.status_code == 416 and existing > 0:
            part.rename(dest)
            return dest
        resp.raise_for_status()
        mode = "ab" if (existing > 0 and resp.status_code == 206) else "wb"
        if mode == "wb":
            existing = 0

        total_bytes = int(resp.headers.get("content-length", 0)) + existing
        downloaded = existing
        last_pct = -1

        with part.open(mode) as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if total_bytes > 0:
                    pct = int((downloaded * 100) / total_bytes)
                    if pct >= last_pct + 10 or pct == 100:
                        print(
                            f"    -> {dest.name}: {downloaded / (1024 * 1024):.1f} / "
                            f"{total_bytes / (1024 * 1024):.1f} MB ({pct}%)",
                            flush=True,
                        )
                        last_pct = pct

    part.rename(dest)
    return dest


def _extract_tar_safely(tar_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    marker = dest_dir / f".extracted_{tar_path.stem}"
    if marker.exists():
        return
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            member_path = (dest_dir / member.name).resolve()
            if not str(member_path).startswith(str(dest_dir.resolve())):
                raise ValueError(f"Unsafe tar path detected: {member.name}")
        tf.extractall(path=dest_dir)
    marker.write_text("ok", encoding="utf-8")


def prepare_meld_local(out_dir: Path, max_per_split: int = 0) -> None:
    raw_dir = out_dir / "raw"
    audio_dir = out_dir / "audio"
    manifests: Dict[str, List[Dict[str, Any]]] = {}

    for split in ("dev", "test", "train"):
        print(f"[*] Preparing MELD '{split}' split in {raw_dir}...", flush=True)
        csv_path = _stream_download(f"{HF_BASE_URL}/{split}.csv", raw_dir / f"{split}.csv")
        tar_path = _stream_download(f"{HF_BASE_URL}/archive/{split}.tar.gz", raw_dir / "archive" / f"{split}.tar.gz")

        print(f"[*] Extracting {tar_path.name} into {audio_dir}...", flush=True)
        _extract_tar_safely(tar_path, audio_dir)

        df = pd.read_csv(csv_path, encoding="utf-8", encoding_errors="replace")
        records: List[Dict[str, Any]] = []
        missing_audio = 0

        limit = max_per_split if max_per_split > 0 else len(df)
        for _, row in df.iloc[:limit].iterrows():
            emo_raw = str(row.get("Emotion", "neutral")).lower().strip()
            if emo_raw not in MELD_EMOTION_TO_ID:
                continue

            dlg_raw = int(row["Dialogue_ID"])
            utt_raw = int(row["Utterance_ID"])
            flac_path = audio_dir / split / f"dia{dlg_raw}_utt{utt_raw}.flac"
            if not flac_path.exists():
                missing_audio += 1
                continue

            records.append(
                {
                    "sample_id": f"{split}_dia{dlg_raw}_utt{utt_raw}",
                    "dialogue_id": f"{split}_dia{dlg_raw}",
                    "speaker": str(row.get("Speaker", "Unknown")).strip(),
                    "text": str(row.get("Utterance", "")).strip(),
                    "audio_path": str(flac_path),
                    "label": MELD_EMOTION_TO_ID[emo_raw],
                    "label_name": emo_raw,
                    "sentiment": str(row.get("Sentiment", "neutral")).lower().strip(),
                    "season": int(row["Season"]) if "Season" in row and pd.notna(row["Season"]) else None,
                    "episode": int(row["Episode"]) if "Episode" in row and pd.notna(row["Episode"]) else None,
                    "split": split,
                }
            )

        manifests[split] = records
        save_manifest_jsonl(records, out_dir / f"{split}.jsonl")
        print(
            f"[OK] {split}: {len(records)} paired Text+Audio samples saved "
            f"(skipped {missing_audio} rows without matching .flac)",
            flush=True,
        )

    assert_disjoint_groups(
        [r["dialogue_id"] for r in manifests["train"]],
        [r["dialogue_id"] for r in manifests["dev"]],
        [r["dialogue_id"] for r in manifests["test"]],
    )
    print("[OK] Verified strict dialogue-ID disjointness across train / dev / test splits.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare MELD Text+Audio dataset locally.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/meld"))
    parser.add_argument("--max-per-split", type=int, default=0, help="Optional cap per split (0 = full dataset)")
    args = parser.parse_args()
    prepare_meld_local(args.out_dir, max_per_split=args.max_per_split)


if __name__ == "__main__":
    main()
