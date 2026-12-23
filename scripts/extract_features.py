"""
Extract and cache frozen Text + Audio embeddings and 38-dim acoustic prosody features
from JSONL manifests to compressed .npz files for fast CPU/GPU fusion training.

Uses batched Transformer encoding for text and multi-process workers for 38-dim
Librosa prosody extraction, with optional Wav2Vec2 neural audio embeddings.

Usage:
    python -u scripts/extract_features.py --data-dir data/meld
    python -u scripts/extract_features.py --data-dir data/meld --skip-neural-audio
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from sanjeevani.data.meld_loader import load_manifest_jsonl
from sanjeevani.features.audio_features import (
    AudioEncoderExtractor,
    extract_prosody_features,
    load_audio_resilient,
)
from sanjeevani.features.text_features import TextEncoderExtractor


def _extract_single_prosody(audio_path: Optional[str]) -> Tuple[bool, np.ndarray]:
    if not audio_path or not Path(audio_path).exists():
        return False, np.zeros(38, dtype=np.float32)
    try:
        y = load_audio_resilient(audio_path, target_sr=16000)
        _, vec = extract_prosody_features(y, sr=16000)
        if not np.all(np.isfinite(vec)):
            vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        return True, vec.astype(np.float32)
    except Exception:
        return False, np.zeros(38, dtype=np.float32)


def extract_split(
    manifest_path: Path,
    out_npz: Path,
    text_enc: TextEncoderExtractor,
    audio_enc: AudioEncoderExtractor,
    skip_neural_text: bool = False,
    skip_neural_audio: bool = False,
    workers: int = 4,
    batch_size: int = 32,
) -> None:
    if out_npz.exists():
        print(f"[SKIP] Cached features already exist: {out_npz}", flush=True)
        return

    records = load_manifest_jsonl(manifest_path)
    texts = [rec.get("text", "").strip() for rec in records]
    labels = np.array([int(rec["label"]) for rec in records], dtype=np.int64)
    audio_paths = [rec.get("audio_path") for rec in records]

    print(f"[*] {manifest_path.name}: extracting text features (N={len(records)})...", flush=True)
    if not skip_neural_text:
        text_arr = text_enc.extract_batch_embeddings(texts, batch_size=batch_size)
        if text_arr is not None:
            text_mask = np.array([bool(t) for t in texts], dtype=bool)
        else:
            text_arr = np.zeros((len(records), 1), dtype=np.float32)
            text_mask = np.zeros(len(records), dtype=bool)
    else:
        text_arr = np.zeros((len(records), 1), dtype=np.float32)
        text_mask = np.zeros(len(records), dtype=bool)

    print(f"[*] {manifest_path.name}: extracting 38-dim acoustic prosody (workers={workers})...", flush=True)
    prosody_list: List[np.ndarray] = []
    audio_mask_list: List[bool] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, (ok, vec) in enumerate(ex.map(_extract_single_prosody, audio_paths, chunksize=32)):
            audio_mask_list.append(ok)
            prosody_list.append(vec)
            if (idx + 1) % 500 == 0:
                print(f"    prosody {idx + 1}/{len(records)}...", flush=True)

    prosody_arr = np.stack(prosody_list).astype(np.float32)
    audio_mask = np.array(audio_mask_list, dtype=bool)

    if not skip_neural_audio:
        print(f"[*] {manifest_path.name}: extracting Wav2Vec2 neural audio embeddings...", flush=True)
        neural_embs: List[Optional[np.ndarray]] = []
        neural_dim = None
        for idx, apath in enumerate(audio_paths):
            if audio_mask[idx] and apath:
                try:
                    y = load_audio_resilient(apath, target_sr=16000)
                    a_out = audio_enc.extract_embedding_and_vad(y, sr=16000)
                    emb = a_out["neural_embedding"]
                    if emb is not None:
                        neural_dim = len(emb)
                    neural_embs.append(emb)
                except Exception:
                    neural_embs.append(None)
            else:
                neural_embs.append(None)
            if (idx + 1) % 250 == 0:
                print(f"    wav2vec2 {idx + 1}/{len(records)}...", flush=True)

        if neural_dim is not None:
            neural_arr = np.stack(
                [e if e is not None else np.zeros(neural_dim, dtype=np.float32) for e in neural_embs]
            ).astype(np.float32)
            audio_arr = np.concatenate([prosody_arr, neural_arr], axis=1)
        else:
            audio_arr = prosody_arr
    else:
        audio_arr = prosody_arr

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        texts=np.array(texts, dtype=object),
        text_features=text_arr.astype(np.float32),
        audio_features=audio_arr.astype(np.float32),
        prosody_features=prosody_arr,
        text_mask=text_mask,
        audio_mask=audio_mask,
        labels=labels,
    )
    print(
        f"[OK] Saved {out_npz} (N={len(labels)}, text_dim={text_arr.shape[1]}, audio_dim={audio_arr.shape[1]})",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract cached multimodal features.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/meld"))
    parser.add_argument("--skip-neural-text", action="store_true")
    parser.add_argument("--skip-neural-audio", action="store_true")
    parser.add_argument("--prosody-only", action="store_true", help="Skip all neural encoders")
    parser.add_argument("--workers", type=int, default=max(2, min(8, os.cpu_count() or 4)))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--splits", nargs="+", default=["dev", "test", "train"])
    args = parser.parse_args()

    skip_text = args.skip_neural_text or args.prosody_only
    skip_audio = args.skip_neural_audio or args.prosody_only

    text_enc = TextEncoderExtractor(enable_neural=not skip_text)
    audio_enc = AudioEncoderExtractor(enable_neural=not skip_audio)

    for split in args.splits:
        m_path = args.data_dir / f"{split}.jsonl"
        if m_path.exists():
            extract_split(
                m_path,
                args.data_dir / f"features_{split}.npz",
                text_enc,
                audio_enc,
                skip_neural_text=skip_text,
                skip_neural_audio=skip_audio,
                workers=args.workers,
                batch_size=args.batch_size,
            )


if __name__ == "__main__":
    main()
