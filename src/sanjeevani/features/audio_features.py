"""
Audio decoding, acoustic prosody/spectral extraction, and frozen Wav2Vec2/VAD encoder.
Fixes redundant disk reloads and separates true F0 cycle jitter from RMS flux shimmer.
"""

import os
import wave
from typing import Dict, Optional, Tuple, Any

import librosa
import numpy as np
import scipy.io.wavfile as wavfile
import soundfile as sf


PROSODY_FEATURE_NAMES = (
    [
        "rms_mean",
        "rms_std",
        "rms_flux_proxy",
        "f0_mean_hz",
        "f0_std_hz",
        "f0_voiced_ratio",
        "f0_cycle_jitter",
        "zcr_mean",
        "zcr_std",
        "spectral_centroid_mean",
        "spectral_bandwidth_mean",
        "spectral_rolloff_mean",
    ]
    + [f"mfcc_mean_{i}" for i in range(13)]
    + [f"mfcc_std_{i}" for i in range(13)]
)


def detect_audio_extension(raw_bytes: bytes) -> str:
    """Detects container format from magic bytes."""
    if not raw_bytes or len(raw_bytes) < 4:
        return ".wav"
    if raw_bytes[:4] == b"RIFF" and len(raw_bytes) >= 12 and raw_bytes[8:12] == b"WAVE":
        return ".wav"
    if raw_bytes[:3] == b"ID3" or raw_bytes[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return ".mp3"
    if raw_bytes[:4] == b"OggS":
        return ".ogg"
    if raw_bytes[:4] == b"fLaC":
        return ".flac"
    if raw_bytes[:4] == b"\x1a\x45\xdf\xa3":
        return ".webm"
    if len(raw_bytes) >= 8 and raw_bytes[4:8] in (b"ftyp", b"moov"):
        return ".m4a"
    return ".wav"


def load_audio_resilient(file_path: str, target_sr: int = 16000) -> np.ndarray:
    """Loads audio into a mono float32 numpy array resampled to `target_sr`."""
    if not os.path.exists(file_path):
        raise ValueError(f"Audio file does not exist: {file_path}")
    if os.path.getsize(file_path) < 44:
        raise ValueError("Audio file is empty or too small (<44 bytes).")

    for loader in (_load_soundfile, _load_librosa, _load_scipy_wav, _load_stdlib_wave):
        try:
            y = loader(file_path, target_sr)
            if y is not None and len(y) > 0:
                return y.astype(np.float32)
        except Exception:
            continue

    raise ValueError(
        "Audio file format was not recognized or is corrupted. "
        "Provide a valid WAV, MP3, OGG, FLAC, or M4A file."
    )


def _to_mono_resampled(y: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    y = y.astype(np.float32)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    return y


def _load_soundfile(file_path: str, target_sr: int) -> np.ndarray:
    y, sr = sf.read(file_path, dtype="float32")
    return _to_mono_resampled(y, sr, target_sr)


def _load_librosa(file_path: str, target_sr: int) -> np.ndarray:
    y, _ = librosa.load(file_path, sr=target_sr, mono=True)
    return y


def _load_scipy_wav(file_path: str, target_sr: int) -> np.ndarray:
    sr, data = wavfile.read(file_path)
    if data.dtype == np.int16:
        y = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        y = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        y = (data.astype(np.float32) - 128.0) / 128.0
    else:
        y = data.astype(np.float32)
    return _to_mono_resampled(y, sr, target_sr)


def _load_stdlib_wave(file_path: str, target_sr: int) -> np.ndarray:
    with wave.open(file_path, "rb") as wf:
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        y = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        y = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        y = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
    if n_ch > 1:
        y = y.reshape(-1, n_ch)
    return _to_mono_resampled(y, sr, target_sr)


def extract_prosody_features(y: np.ndarray, sr: int = 16000) -> Tuple[Dict[str, float], np.ndarray]:
    """
    Extracts interpretable acoustic prosody, spectral features, and 13 MFCCs
    from an in-memory 1D audio signal. Returns (summary_dict, 38-dim float32 vector).
    """
    if y is None or len(y) < 320:
        raise ValueError("Audio signal too short for prosody extraction (<320 samples).")

    hop_length = 512
    rms_arr = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    zcr_arr = librosa.feature.zero_crossing_rate(y=y, hop_length=hop_length)[0]

    rms_mean = float(np.mean(rms_arr))
    rms_std = float(np.std(rms_arr))
    rms_flux_proxy = float(np.mean(np.abs(np.diff(rms_arr))) / (rms_mean + 1e-6)) if len(rms_arr) > 1 else 0.0

    zcr_mean = float(np.mean(zcr_arr))
    zcr_std = float(np.std(zcr_arr))

    try:
        f0 = librosa.yin(y, fmin=50, fmax=500, sr=sr, hop_length=hop_length)
        voiced = (~np.isnan(f0)) & (f0 > 55.0) & (f0 < 480.0)
        f0_voiced = f0[voiced]
        f0_voiced_ratio = float(np.mean(voiced))
        if len(f0_voiced) > 5:
            f0_mean = float(np.mean(f0_voiced))
            f0_std = float(np.std(f0_voiced))
            f0_cycle_jitter = float(np.mean(np.abs(np.diff(f0_voiced))) / (f0_mean + 1e-6))
        else:
            f0_mean, f0_std, f0_cycle_jitter = 140.0, 10.0, 0.015
    except Exception:
        f0_mean, f0_std, f0_voiced_ratio, f0_cycle_jitter = 140.0, 10.0, 0.0, 0.015

    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop_length)))
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr, hop_length=hop_length)))
    rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr, hop_length=hop_length)))

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop_length)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    summary = {
        "rms_mean": round(rms_mean, 5),
        "rms_std": round(rms_std, 5),
        "rms_flux_proxy": round(rms_flux_proxy, 5),
        "jitter_proxy": round(rms_flux_proxy, 5),  # API compatibility alias
        "f0_mean_hz": round(f0_mean, 2),
        "f0_std_hz": round(f0_std, 2),
        "f0_voiced_ratio": round(f0_voiced_ratio, 4),
        "f0_cycle_jitter": round(f0_cycle_jitter, 5),
        "zcr_mean": round(zcr_mean, 5),
        "zcr_std": round(zcr_std, 5),
        "spectral_centroid_mean": round(centroid, 2),
        "spectral_bandwidth_mean": round(bandwidth, 2),
        "spectral_rolloff_mean": round(rolloff, 2),
    }

    vec = np.concatenate(
        [
            np.array(
                [
                    rms_mean,
                    rms_std,
                    rms_flux_proxy,
                    f0_mean,
                    f0_std,
                    f0_voiced_ratio,
                    f0_cycle_jitter,
                    zcr_mean,
                    zcr_std,
                    centroid,
                    bandwidth,
                    rolloff,
                ],
                dtype=np.float32,
            ),
            mfcc_mean.astype(np.float32),
            mfcc_std.astype(np.float32),
        ]
    )
    return summary, vec


class AudioEncoderExtractor:
    """
    Lazy-loaded Wav2Vec2 / audEERING dimensional affect + pooled hidden-state extractor
    plus Whisper ASR transcription. Falls back cleanly to prosody-only features if offline.
    """

    def __init__(
        self,
        model_id: str = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",
        asr_model_id: str = "openai/whisper-base",
        enable_neural: bool = True,
    ) -> None:
        self.model_id = model_id
        self.asr_model_id = asr_model_id
        self.enable_neural = enable_neural
        self._vad_loaded = False
        self._asr_loaded = False
        self.processor = None
        self.model = None
        self.asr_pipe = None
        self.device = "cpu"

    def _ensure_vad_model(self) -> None:
        if self._vad_loaded or not self.enable_neural:
            return
        self._vad_loaded = True
        try:
            import torch
            import torch.nn as nn
            from transformers import Wav2Vec2Processor
            from transformers.models.wav2vec2.modeling_wav2vec2 import (
                Wav2Vec2Model,
                Wav2Vec2PreTrainedModel,
            )

            class _RegressionHead(nn.Module):
                def __init__(self, config):
                    super().__init__()
                    self.dense = nn.Linear(config.hidden_size, config.hidden_size)
                    self.dropout = nn.Dropout(getattr(config, "final_dropout", 0.1))
                    self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

                def forward(self, features):
                    x = self.dropout(features)
                    x = torch.tanh(self.dense(x))
                    x = self.dropout(x)
                    return self.out_proj(x)

            class _AudEERINGModel(Wav2Vec2PreTrainedModel):
                _tied_weights_keys = {}
                all_tied_weights_keys = {}

                def __init__(self, config):
                    super().__init__(config)
                    self.wav2vec2 = Wav2Vec2Model(config)
                    self.classifier = _RegressionHead(config)
                    self.init_weights()

                def forward(self, input_values):
                    hidden = self.wav2vec2(input_values)[0]
                    pooled = torch.mean(hidden, dim=1)
                    logits = self.classifier(pooled)
                    return pooled, logits

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.processor = Wav2Vec2Processor.from_pretrained(self.model_id)
            self.model = _AudEERINGModel.from_pretrained(self.model_id)
            self.model.eval().to(self.device)
        except Exception:
            self.processor = None
            self.model = None

    def _ensure_asr_model(self) -> None:
        if self._asr_loaded or not self.enable_neural:
            return
        self._asr_loaded = True
        try:
            import torch
            from transformers import pipeline

            dev_idx = 0 if torch.cuda.is_available() else -1
            self.asr_pipe = pipeline("automatic-speech-recognition", model=self.asr_model_id, device=dev_idx)
        except Exception:
            self.asr_pipe = None

    def extract_embedding_and_vad(self, y: np.ndarray, sr: int = 16000) -> Dict[str, Any]:
        """
        Extracts 38-dim acoustic prosody, plus when neural backbone is available,
        1024-dim Wav2Vec2 pooled representation and continuous VAD scores.
        """
        prosody_summary, prosody_vec = extract_prosody_features(y, sr)
        self._ensure_vad_model()

        vad: Optional[Dict[str, float]] = None
        neural_emb: Optional[np.ndarray] = None

        if self.model is not None and self.processor is not None:
            import torch

            max_samples = sr * 15
            y_clip = y[:max_samples] if len(y) > max_samples else y
            inputs = self.processor(y_clip, sampling_rate=sr, return_tensors="pt", padding=True)
            inp_vals = inputs.input_values.to(self.device)
            with torch.no_grad():
                pooled, logits = self.model(inp_vals)
                arousal, dominance, valence = logits[0].cpu().tolist()
                neural_emb = pooled[0].cpu().numpy().astype(np.float32)
                vad = {
                    "arousal": round(float(np.clip(arousal, 0.0, 1.0)), 3),
                    "dominance": round(float(np.clip(dominance, 0.0, 1.0)), 3),
                    "valence": round(float(np.clip(valence, 0.0, 1.0)), 3),
                }

        if vad is None:
            zcr_val = prosody_summary["zcr_mean"]
            rms_val = prosody_summary["rms_mean"]
            f0_std_val = prosody_summary["f0_std_hz"]
            jitter_val = prosody_summary["rms_flux_proxy"]
            est_a = float(np.clip((f0_std_val / 30.0) * 0.45 + (zcr_val / 0.08) * 0.35 + (rms_val / 0.15) * 0.20, 0.15, 0.95))
            est_v = float(np.clip(0.70 - (jitter_val / 0.04) * 0.35 - (0.25 if rms_val < 0.035 else 0.0), 0.12, 0.90))
            est_d = float(np.clip((rms_val / 0.10) * 0.50 - (zcr_val / 0.08) * 0.30 + 0.30, 0.15, 0.85))
            vad = {
                "arousal": round(est_a, 3),
                "dominance": round(est_d, 3),
                "valence": round(est_v, 3),
            }

        combined = np.concatenate([prosody_vec, neural_emb]) if neural_emb is not None else prosody_vec
        return {
            "prosody_summary": prosody_summary,
            "prosody_vector": prosody_vec,
            "neural_embedding": neural_emb,
            "combined_vector": combined,
            "vad": vad,
        }

    def transcribe(self, y: np.ndarray, sr: int = 16000, preferred_lang: str = "en") -> str:
        """Runs English Whisper ASR on an in-memory waveform without re-reading disk."""
        self._ensure_asr_model()
        if self.asr_pipe is None or y is None or len(y) < 800:
            return ""
        gen_kwargs: Dict[str, Any] = {"task": "transcribe", "language": "english", "max_new_tokens": 128}
        try:
            out = self.asr_pipe({"raw": y.astype(np.float32), "sampling_rate": sr}, generate_kwargs=gen_kwargs)
            return out.get("text", "").strip() if isinstance(out, dict) else ""
        except Exception:
            return ""
