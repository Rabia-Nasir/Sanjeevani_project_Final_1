"""
Direct resumable HTTP downloader for BAAI/bge-small-en-v1.5 into `models/bge-small-en-v1.5/`.
Avoids the Windows `huggingface_hub` / `hf_xet` 0-byte stall.
"""

from __future__ import annotations

from pathlib import Path
import requests

REPO = "BAAI/bge-small-en-v1.5"
BASE_URL = f"https://huggingface.co/{REPO}/resolve/main"
OUT_DIR = Path(__file__).resolve().parent.parent / "models" / "bge-small-en-v1.5"

FILES = [
    "config.json",
    "config_sentence_transformers.json",
    "modules.json",
    "sentence_bert_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "1_Pooling/config.json",
    "model.safetensors",
]


def download_file(rel_path: str) -> None:
    dest = OUT_DIR / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and rel_path != "model.safetensors":
        print(f"  [skip] {rel_path} ({dest.stat().st_size} B)")
        return
    if dest.exists() and rel_path == "model.safetensors" and dest.stat().st_size > 100_000_000:
        print(f"  [skip] {rel_path} ({dest.stat().st_size / 1e6:.1f} MB)")
        return

    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    url = f"{BASE_URL}/{rel_path}"

    with requests.get(url, headers=headers, stream=True, timeout=(15, 60)) as r:
        if r.status_code == 416:
            part.rename(dest)
            return
        r.raise_for_status()
        mode = "ab" if r.status_code == 206 and existing > 0 else "wb"
        downloaded = existing if mode == "ab" else 0
        total = int(r.headers.get("content-length", 0)) + downloaded
        print(f"  [dl]   {rel_path} (resume={downloaded}, total={total})")
        last_mb = downloaded // (10 * 1024 * 1024)
        with part.open(mode) as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                cur_mb = downloaded // (10 * 1024 * 1024)
                if cur_mb > last_mb and total > 10_000_000:
                    last_mb = cur_mb
                    print(f"         {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({downloaded * 100 / max(1, total):.0f}%)", flush=True)
    if dest.exists():
        dest.unlink()
    part.rename(dest)
    print(f"  [done] {rel_path} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {REPO} -> {OUT_DIR}")
    for rel in FILES:
        download_file(rel)
    print("ALL FILES DOWNLOADED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
