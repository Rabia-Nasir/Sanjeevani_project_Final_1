"""
Interactive & CLI manual testing script for the trained Text + Audio
GatedCrossAttentionFusionNet checkpoint (`artifacts/gated_cross_attn.pt`).

Examples:
    # 1. Interactive prompt (type text and/or paste audio path in a loop)
    python scripts/predict_manual.py

    # 2. Test text only
    python scripts/predict_manual.py --text "I am terrified about my chemo report tomorrow"

    # 3. Test audio only (WAV, FLAC, MP3, OGG, M4A)
    python scripts/predict_manual.py --audio data/meld/audio/test/dia0_utt0.flac

    # 4. Test audio + auto-transcribe with Whisper ASR
    python scripts/predict_manual.py --audio test_spoken.wav --transcribe

    # 5. Test both text + audio
    python scripts/predict_manual.py --text "Oh my God, I'm so excited!" --audio data/meld/audio/test/dia0_utt1.flac

    # 6. Test a real MELD test utterance by index (shows true vs predicted label)
    python scripts/predict_manual.py --test-sample 0
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from sanjeevani.data.meld_loader import load_manifest_jsonl
from sanjeevani.features.audio_features import (
    AudioEncoderExtractor,
    extract_prosody_features,
    load_audio_resilient,
)
from sanjeevani.features.text_features import TextEncoderExtractor, detect_language
from sanjeevani.models.fusion import GatedCrossAttentionFusionNet


def _load_checkpoint(ckpt_path: Path) -> Tuple[GatedCrossAttentionFusionNet, Dict[str, Any]]:
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            "Run `python scripts/train_and_eval.py --data-dir data/meld --out-dir artifacts` first."
        )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    f_cfg = cfg.get("fusion", {})

    model = GatedCrossAttentionFusionNet(
        text_dim=int(ckpt["text_dim"]),
        audio_dim=int(ckpt["audio_dim"]),
        num_classes=int(ckpt["num_classes"]),
        bio_dim=int(f_cfg.get("biosignal_dim", 0)),
        d_model=int(f_cfg.get("d_model", 128)),
        num_heads=int(f_cfg.get("num_heads", 4)),
        dropout=float(f_cfg.get("dropout", 0.25)),
        modality_dropout=0.0,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def _scale_audio(vec: np.ndarray, ckpt: Dict[str, Any]) -> np.ndarray:
    mean = ckpt.get("audio_scaler_mean")
    scale = ckpt.get("audio_scaler_scale")
    if mean is None or scale is None:
        return vec.astype(np.float32)
    mean_arr = np.asarray(mean, dtype=np.float32)
    scale_arr = np.asarray(scale, dtype=np.float32)
    scale_arr = np.where(scale_arr == 0.0, 1.0, scale_arr)
    return ((vec - mean_arr) / scale_arr).astype(np.float32)


def _predict(
    model: GatedCrossAttentionFusionNet,
    ckpt: Dict[str, Any],
    text_enc: TextEncoderExtractor,
    audio_enc: AudioEncoderExtractor,
    text: str = "",
    audio_path: Optional[str] = None,
    transcribe: bool = False,
) -> Dict[str, Any]:
    text = text.strip()
    text_dim = int(ckpt["text_dim"])
    audio_dim = int(ckpt["audio_dim"])
    temp = float(ckpt.get("temperature", 1.0))
    class_names = list(ckpt.get("class_names", [str(i) for i in range(int(ckpt["num_classes"]))]))

    use_neural_audio = audio_dim > 38
    prosody_summary: Optional[Dict[str, float]] = None
    audio_vec = np.zeros(audio_dim, dtype=np.float32)
    audio_present = False
    asr_text = ""

    if audio_path:
        ap = Path(audio_path.strip().strip('"').strip("'"))
        if not ap.exists():
            raise FileNotFoundError(f"Audio file not found: {ap}")
        y = load_audio_resilient(str(ap), target_sr=16000)
        if use_neural_audio:
            a_out = audio_enc.extract_embedding_and_vad(y, sr=16000)
            prosody_summary = a_out["prosody_summary"]
            raw_vec = a_out["combined_vector"]
        else:
            prosody_summary, raw_vec = extract_prosody_features(y, sr=16000)
        if len(raw_vec) != audio_dim:
            raise ValueError(
                f"Extracted audio feature dim ({len(raw_vec)}) does not match checkpoint audio_dim ({audio_dim})."
            )
        raw_vec = np.nan_to_num(raw_vec, nan=0.0, posinf=0.0, neginf=0.0)
        audio_vec = _scale_audio(raw_vec, ckpt)
        audio_present = True

        if transcribe and not text:
            asr_text = audio_enc.transcribe(y, sr=16000)
            text = asr_text.strip()

    text_vec = np.zeros(text_dim, dtype=np.float32)
    text_present = False
    if text:
        t_out = text_enc.extract_embedding_and_probs(text)
        emb = t_out.get("embedding")
        if emb is None:
            raise RuntimeError(
                f"Failed to load text backbone '{text_enc.model_id}'. Check internet/cache availability."
            )
        if len(emb) != text_dim:
            raise ValueError(
                f"Extracted text feature dim ({len(emb)}) does not match checkpoint text_dim ({text_dim})."
            )
        text_vec = emb.astype(np.float32)
        text_present = True

    if not text_present and not audio_present:
        raise ValueError("Provide at least --text or --audio.")

    with torch.no_grad():
        xt = torch.tensor(text_vec, dtype=torch.float32).unsqueeze(0)
        xa = torch.tensor(audio_vec, dtype=torch.float32).unsqueeze(0)
        t_mask = torch.tensor([text_present], dtype=torch.bool)
        a_mask = torch.tensor([audio_present], dtype=torch.bool)
        logits, aux = model(xt, xa, text_mask=t_mask, audio_mask=a_mask)
        probs = F.softmax(logits[0] / max(1e-3, temp), dim=-1).numpy()
        gates = aux["gates"][0].numpy()

    pred_idx = int(np.argmax(probs))
    ranked = sorted(
        [(class_names[i], float(probs[i])) for i in range(len(class_names))],
        key=lambda x: x[1],
        reverse=True,
    )
    return {
        "input_text": text,
        "asr_transcript": asr_text,
        "detected_language": detect_language(text) if text else "N/A",
        "text_present": text_present,
        "audio_present": audio_present,
        "predicted_label": class_names[pred_idx],
        "confidence": float(probs[pred_idx]),
        "ranked_probs": ranked,
        "gates": {"text": float(gates[0]), "audio": float(gates[1])},
        "prosody": prosody_summary,
    }


def _print_result(res: Dict[str, Any], ground_truth: Optional[str] = None) -> None:
    print("\n" + "=" * 64)
    if res["asr_transcript"]:
        print(f"Whisper ASR       : {res['asr_transcript']}")
    if res["input_text"]:
        print(f"Input Text ({res['detected_language']}) : {res['input_text']}")
    print(f"Active Modalities : text={res['text_present']} | audio={res['audio_present']}")
    print(f"Gate Weights      : text={res['gates']['text']:.3f} | audio={res['gates']['audio']:.3f}")
    if res["prosody"]:
        p = res["prosody"]
        print(
            f"Audio Prosody     : F0_mean={p['f0_mean_hz']:.1f} Hz | F0_std={p['f0_std_hz']:.1f} Hz | "
            f"RMS={p['rms_mean']:.4f} | ZCR={p['zcr_mean']:.4f} | F0_jitter={p['f0_cycle_jitter']:.4f}"
        )
    if ground_truth is not None:
        match = "MATCH" if res["predicted_label"] == ground_truth else "MISS"
        print(f"Ground Truth      : {ground_truth}  [{match}]")
    print(f"Predicted Emotion : {res['predicted_label'].upper()} ({res['confidence'] * 100:.1f}%)")
    print("-" * 64)
    for label, prob in res["ranked_probs"]:
        bar = "#" * int(round(prob * 28))
        print(f"  {label:10s} : {prob * 100:5.1f}%  {bar}")
    print("=" * 64 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Manually test the trained MELD Text + Audio fusion model.")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/gated_cross_attn.pt"))
    parser.add_argument("--text", type=str, default="", help="Utterance text to analyze")
    parser.add_argument("--audio", type=str, default="", help="Path to audio file (.wav, .flac, .mp3, .ogg, .m4a)")
    parser.add_argument("--transcribe", action="store_true", help="Run Whisper ASR if --audio is given without --text")
    parser.add_argument("--test-sample", type=int, default=None, help="Run on row index N of data/meld/test.jsonl")
    parser.add_argument("--manifest", type=Path, default=Path("data/meld/test.jsonl"))
    args = parser.parse_args()

    print(f"[*] Loading checkpoint: {args.checkpoint}")
    model, ckpt = _load_checkpoint(args.checkpoint)
    cfg_models = ckpt.get("config", {}).get("models", {})
    text_backbone = cfg_models.get("text_backbone", "tabularisai/multilingual-emotion-classification")
    audio_backbone = cfg_models.get("audio_backbone", "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim")
    asr_backbone = cfg_models.get("asr_backbone", "openai/whisper-base")

    text_enc = TextEncoderExtractor(model_id=text_backbone, enable_neural=True)
    audio_enc = AudioEncoderExtractor(
        model_id=audio_backbone,
        asr_model_id=asr_backbone,
        enable_neural=(int(ckpt["audio_dim"]) > 38 or args.transcribe),
    )

    if args.test_sample is not None:
        records = load_manifest_jsonl(args.manifest)
        if args.test_sample < 0 or args.test_sample >= len(records):
            raise IndexError(f"--test-sample must be between 0 and {len(records) - 1}.")
        rec = records[args.test_sample]
        print(f"[*] MELD test sample #{args.test_sample} | id={rec['sample_id']} | speaker={rec.get('speaker')}")
        res = _predict(
            model, ckpt, text_enc, audio_enc,
            text=rec.get("text", ""),
            audio_path=rec.get("audio_path"),
            transcribe=False,
        )
        _print_result(res, ground_truth=rec.get("label_name"))
        return

    if args.text or args.audio:
        res = _predict(
            model, ckpt, text_enc, audio_enc,
            text=args.text,
            audio_path=args.audio or None,
            transcribe=args.transcribe,
        )
        _print_result(res)
        return

    print("\nInteractive Manual Tester — press Enter on both prompts (or type 'q') to exit.\n")
    while True:
        txt = input("Enter text (or leave blank for audio-only): ").strip()
        if txt.lower() in ("q", "quit", "exit"):
            break
        aud = input("Enter audio file path (or leave blank for text-only): ").strip()
        if aud.lower() in ("q", "quit", "exit"):
            break
        if not txt and not aud:
            print("Done.")
            break
        try:
            res = _predict(
                model, ckpt, text_enc, audio_enc,
                text=txt,
                audio_path=aud or None,
                transcribe=args.transcribe,
            )
            _print_result(res)
        except Exception as exc:
            print(f"[ERROR] {exc}\n")


if __name__ == "__main__":
    main()
