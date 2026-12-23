"""
Download and store the CREMA-D clean acted English speech emotion dataset locally (`data/cremad/`),
build strict speaker-disjoint (actor_id) train/dev/test splits, and align emotion label IDs
with MELD (`neutral=0, joy=1, sadness=2, anger=3, fear=4, disgust=5`).

Uses resumable HTTP streaming (`requests`) + stdlib `tarfile` (no `datasets` package needed).

Usage:
    python -u scripts/prepare_cremad.py --out-dir data/cremad
"""

import argparse
import sys
import tarfile
from pathlib import Path
from typing import Dict, List, Any

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from sanjeevani.data.meld_loader import MELD_EMOTION_TO_ID, save_manifest_jsonl
from sanjeevani.data.splits import assert_disjoint_groups, group_train_val_test_split

CREMAD_TAR_URL = "https://huggingface.co/datasets/myleslinder/crema-d/resolve/main/data/crema_d.tar.gz"

# Aligned directly to MELD emotion IDs (CREMA-D has 6 of MELD's 7 emotions; lacks 'surprise')
CREMAD_CODE_TO_NAME: Dict[str, str] = {
    "NEU": "neutral",
    "HAP": "joy",
    "SAD": "sadness",
    "ANG": "anger",
    "FEA": "fear",
    "DIS": "disgust",
}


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


def prepare_cremad_local(out_dir: Path, seed: int = 42) -> None:
    raw_dir = out_dir / "raw"
    audio_dir = out_dir / "audio"

    print(f"[*] Downloading CREMA-D archive (~449 MB) into {raw_dir}...", flush=True)
    tar_path = _stream_download(CREMAD_TAR_URL, raw_dir / "crema_d.tar.gz")

    print(f"[*] Extracting {tar_path.name} into {audio_dir}...", flush=True)
    _extract_tar_safely(tar_path, audio_dir)

    wav_files = sorted(audio_dir.rglob("*.wav"))
    if not wav_files:
        raise RuntimeError(f"No .wav files found after extracting {tar_path}")

    records: List[Dict[str, Any]] = []
    skipped = 0
    for wav in wav_files:
        parts = wav.stem.split("_")
        # Standard CREMA-D naming: <actor_id>_<sentence>_<emotion>_<intensity>.wav
        if len(parts) < 3:
            skipped += 1
            continue
        actor_id, sentence_code, emo_code = parts[0], parts[1], parts[2].upper()
        if emo_code not in CREMAD_CODE_TO_NAME:
            skipped += 1
            continue
        emo_name = CREMAD_CODE_TO_NAME[emo_code]
        records.append(
            {
                "sample_id": wav.stem,
                "dialogue_id": f"cremad_actor_{actor_id}",
                "actor_id": actor_id,
                "speaker": f"Actor_{actor_id}",
                "sentence_code": sentence_code,
                "text": "",  # Scripted neutral prompts; audio-only pretraining corpus
                "audio_path": str(wav),
                "label": MELD_EMOTION_TO_ID[emo_name],
                "label_name": emo_name,
            }
        )

    train_recs, dev_recs, test_recs = group_train_val_test_split(
        records, group_key="actor_id", val_size=0.15, test_size=0.15, seed=seed
    )
    assert_disjoint_groups(
        [r["actor_id"] for r in train_recs],
        [r["actor_id"] for r in dev_recs],
        [r["actor_id"] for r in test_recs],
    )

    for split_name, split_recs in (("train", train_recs), ("dev", dev_recs), ("test", test_recs)):
        for r in split_recs:
            r["split"] = split_name
        save_manifest_jsonl(split_recs, out_dir / f"{split_name}.jsonl")
        actors = len({r["actor_id"] for r in split_recs})
        print(f"[OK] cremad {split_name}: {len(split_recs)} clips across {actors} actors", flush=True)

    print(f"[OK] Verified speaker-disjoint splits (skipped {skipped} unrecognized files).", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare speaker-disjoint CREMA-D audio dataset.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/cremad"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare_cremad_local(args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
