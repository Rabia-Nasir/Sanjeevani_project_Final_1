"""
Unified Live Multimodal Inference Engine for Sanjeevani AI.

Wires ALL locally available trained PyTorch checkpoints and cached neural backbones
into real-time FastAPI inference:
  1. artifacts/gated_cross_attn.pt              (Text 768-d + Prosody 38-d -> 7-cls + gates)
  2. artifacts_stage1/text_expert_meld.pt       (Text 768-d -> 7-cls MELD expert)
  3. artifacts_stage1/audio_expert_meld_scratch.pt (Prosody 38-d -> 7-cls MELD scratch)
  4. artifacts_stage1/audio_expert_meld_cremad.pt  (Prosody 38-d -> 7-cls CREMA-D transfer)
  5. Cached HuggingFace backbones:
       - Text backbone matching checkpoint (tabularisai/multilingual-emotion-classification)
       - audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim (continuous VAD)
       - openai/whisper-base (timestamped ASR segments)

Honestly reports any Colab-only checkpoints not present on local disk
(e.g., artifacts_colab/{roberta_best.pt,hubert_best.pt,residual_xattn_best.pt}).
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import librosa
import numpy as np
import torch
import torch.nn.functional as F

from sanjeevani.features.audio_features import (
    AudioEncoderExtractor,
    extract_prosody_features,
)
from sanjeevani.models.fusion import GatedCrossAttentionFusionNet
from sanjeevani.models.two_stage import AudioExpertNet, TextExpertNet

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
MELD_CLASSES = ["neutral", "joy", "sadness", "anger", "fear", "disgust", "surprise"]

EMOTION_COLORS: Dict[str, str] = {
    "neutral": "#64748b",
    "joy": "#059669",
    "sadness": "#2563eb",
    "anger": "#dc2626",
    "fear": "#ea580c",
    "disgust": "#7c3aed",
    "surprise": "#d97706",
}


def _fmt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:04.1f}"


def _fmt_ts_short(sec: float) -> str:
    sec = max(0.0, float(sec))
    mins = int(sec // 60)
    rem = int(round(sec - mins * 60))
    if rem == 60:
        mins += 1
        rem = 0
    return f"{mins:02d}:{rem:02d}"


def _scale_vec(vec: np.ndarray, mean: Optional[np.ndarray], scale: Optional[np.ndarray]) -> np.ndarray:
    arr = vec.astype(np.float32)
    if mean is None or scale is None:
        return arr
    safe_scale = np.where(scale == 0.0, 1.0, scale)
    return ((arr - mean) / safe_scale).astype(np.float32)


def _probs_summary(logits: torch.Tensor, temp: float, class_names: List[str]) -> Dict[str, Any]:
    probs = F.softmax(logits / max(1e-3, float(temp)), dim=-1).squeeze(0).cpu().numpy()
    idx = int(np.argmax(probs))
    return {
        "predicted_emotion": class_names[idx],
        "confidence": round(float(probs[idx]), 4),
        "temperature": round(float(temp), 4),
        "probabilities": {c: round(float(p), 4) for c, p in zip(class_names, probs)},
    }


def _probs_dict_summary(probs_dict: Dict[str, float]) -> Dict[str, Any]:
    best_emo = max(probs_dict, key=probs_dict.get)
    return {
        "predicted_emotion": best_emo,
        "confidence": round(float(probs_dict[best_emo]), 4),
        "probabilities": {k: round(float(v), 4) for k, v in probs_dict.items()},
    }


class _LocalTextEmbedder:
    """Thread-safe lazy loader matching the exact text_backbone saved in gated_cross_attn.pt."""

    def __init__(self, model_id: str, enable_neural: bool = True) -> None:
        self.model_id = model_id
        self.enable_neural = enable_neural
        self._lock = threading.Lock()
        self._loaded = False
        self.tokenizer = None
        self.model = None
        self.device = "cpu"

    def _ensure(self) -> None:
        if self._loaded or not self.enable_neural:
            return
        with self._lock:
            if self._loaded:
                return
            self._loaded = True
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                try:
                    self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, local_files_only=True)
                    self.model = AutoModelForSequenceClassification.from_pretrained(self.model_id, local_files_only=True)
                except Exception:
                    self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
                    self.model = AutoModelForSequenceClassification.from_pretrained(self.model_id)
                self.model.eval().to(self.device)
            except Exception:
                self.tokenizer = None
                self.model = None

    def embed(self, text: str) -> Tuple[Optional[np.ndarray], Dict[str, float]]:
        if not text or not text.strip():
            return None, {}
        self._ensure()
        if self.model is None or self.tokenizer is None:
            return None, {}
        encoded = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding=True)
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with torch.no_grad():
            out = self.model(**encoded, output_hidden_states=True)
            last_h = out.hidden_states[-1]
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            pooled = (last_h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            probs_t = torch.softmax(out.logits[0], dim=-1).cpu().numpy()
        id2label = getattr(self.model.config, "id2label", {})
        probs = {str(id2label.get(i, i)).lower(): float(p) for i, p in enumerate(probs_t)}
        return pooled[0].cpu().numpy().astype(np.float32), probs


class LiveMultimodalEngine:
    """Loads and runs all locally available trained models + real-time audio timeline segmentation."""

    def __init__(self, root_dir: Path = ROOT_DIR, enable_neural: Optional[bool] = None) -> None:
        self.root_dir = Path(root_dir)
        if enable_neural is None:
            enable_neural = os.getenv("SANJEEVANI_LIGHTWEIGHT", "0") != "1"
        self.enable_neural = enable_neural
        self._lock = threading.Lock()
        self._models_loaded = False

        # Trained local PyTorch heads
        self.gated_ckpt: Optional[Dict[str, Any]] = None
        self.gated_model: Optional[GatedCrossAttentionFusionNet] = None
        self.class_names: List[str] = list(MELD_CLASSES)
        self.text_dim: int = 768
        self.audio_dim: int = 38
        self.meld_scaler_mean: Optional[np.ndarray] = None
        self.meld_scaler_scale: Optional[np.ndarray] = None

        self.text_expert: Optional[TextExpertNet] = None
        self.text_expert_temp: float = 1.0

        self.audio_scratch: Optional[AudioExpertNet] = None
        self.audio_scratch_temp: float = 1.0

        self.audio_cremad: Optional[AudioExpertNet] = None
        self.audio_cremad_temp: float = 1.0
        self.cremad_scaler_mean: Optional[np.ndarray] = None
        self.cremad_scaler_scale: Optional[np.ndarray] = None

        # Backbone name matches gated_cross_attn.pt once loaded
        self.text_backbone_id: str = "tabularisai/multilingual-emotion-classification"
        self.text_embedder: Optional[_LocalTextEmbedder] = None
        self.audio_encoder = AudioEncoderExtractor(enable_neural=enable_neural)

        self._load_checkpoints()

    def _load_checkpoints(self) -> None:
        if self._models_loaded:
            return
        with self._lock:
            if self._models_loaded:
                return
            self._models_loaded = True

            # 1. Local GatedCrossAttentionFusionNet (artifacts/gated_cross_attn.pt)
            gated_path = self.root_dir / "artifacts" / "gated_cross_attn.pt"
            if gated_path.exists():
                try:
                    ck = torch.load(gated_path, map_location="cpu", weights_only=False)
                    f_cfg = ck.get("config", {}).get("fusion", {})
                    model = GatedCrossAttentionFusionNet(
                        text_dim=int(ck["text_dim"]),
                        audio_dim=int(ck["audio_dim"]),
                        num_classes=int(ck["num_classes"]),
                        bio_dim=int(f_cfg.get("biosignal_dim", 0)),
                        d_model=int(f_cfg.get("d_model", 128)),
                        num_heads=int(f_cfg.get("num_heads", 4)),
                        dropout=float(f_cfg.get("dropout", 0.25)),
                        modality_dropout=0.0,
                    )
                    model.load_state_dict(ck["state_dict"])
                    model.eval()
                    self.gated_ckpt = ck
                    self.gated_model = model
                    self.text_dim = int(ck["text_dim"])
                    self.audio_dim = int(ck["audio_dim"])
                    self.class_names = list(ck.get("class_names", MELD_CLASSES))
                    if ck.get("audio_scaler_mean") is not None:
                        self.meld_scaler_mean = np.asarray(ck["audio_scaler_mean"], dtype=np.float32)
                    if ck.get("audio_scaler_scale") is not None:
                        self.meld_scaler_scale = np.asarray(ck["audio_scaler_scale"], dtype=np.float32)
                    tb = ck.get("config", {}).get("models", {}).get("text_backbone")
                    if tb:
                        self.text_backbone_id = str(tb)
                except Exception:
                    self.gated_model = None

            # 2. Local Text Expert (artifacts_stage1/text_expert_meld.pt)
            te_path = self.root_dir / "artifacts_stage1" / "text_expert_meld.pt"
            if te_path.exists():
                try:
                    ck = torch.load(te_path, map_location="cpu", weights_only=False)
                    m = TextExpertNet(
                        in_dim=int(ck["text_dim"]),
                        d_model=int(ck.get("d_model", 128)),
                        num_classes=len(self.class_names),
                    )
                    m.load_state_dict(ck["state_dict"])
                    m.eval()
                    self.text_expert = m
                    self.text_expert_temp = float(ck.get("temperature", 1.0))
                except Exception:
                    self.text_expert = None

            # 3. Local Audio Expert — Scratch (artifacts_stage1/audio_expert_meld_scratch.pt)
            as_path = self.root_dir / "artifacts_stage1" / "audio_expert_meld_scratch.pt"
            if as_path.exists():
                try:
                    ck = torch.load(as_path, map_location="cpu", weights_only=False)
                    m = AudioExpertNet(
                        in_dim=int(ck["audio_dim"]),
                        d_model=int(ck.get("d_model", 128)),
                        num_classes=len(self.class_names),
                    )
                    m.load_state_dict(ck["state_dict"])
                    m.eval()
                    self.audio_scratch = m
                    self.audio_scratch_temp = float(ck.get("temperature", 1.0))
                except Exception:
                    self.audio_scratch = None

            # 4. Local Audio Expert — CREMA-D Transfer (artifacts_stage1/audio_expert_meld_cremad.pt)
            ac_path = self.root_dir / "artifacts_stage1" / "audio_expert_meld_cremad.pt"
            if ac_path.exists():
                try:
                    ck = torch.load(ac_path, map_location="cpu", weights_only=False)
                    m = AudioExpertNet(
                        in_dim=int(ck["audio_dim"]),
                        d_model=int(ck.get("d_model", 128)),
                        num_classes=len(self.class_names),
                    )
                    m.load_state_dict(ck["state_dict"])
                    m.eval()
                    self.audio_cremad = m
                    self.audio_cremad_temp = float(ck.get("temperature", 1.0))
                    if ck.get("scaler_mean") is not None:
                        self.cremad_scaler_mean = np.asarray(ck["scaler_mean"], dtype=np.float32)
                    if ck.get("scaler_scale") is not None:
                        self.cremad_scaler_scale = np.asarray(ck["scaler_scale"], dtype=np.float32)
                except Exception:
                    self.audio_cremad = None

            self.text_embedder = _LocalTextEmbedder(self.text_backbone_id, enable_neural=self.enable_neural)

    def status_summary(self) -> Dict[str, Any]:
        colab_dir = self.root_dir / "artifacts_colab"
        colab_weights = all((colab_dir / f).exists() for f in ("roberta_best.pt", "hubert_best.pt", "residual_xattn_best.pt"))
        return {
            "enable_neural_backbones": self.enable_neural,
            "text_backbone_id": self.text_backbone_id,
            "gated_cross_attn_loaded": self.gated_model is not None,
            "text_expert_loaded": self.text_expert is not None,
            "audio_scratch_loaded": self.audio_scratch is not None,
            "audio_cremad_loaded": self.audio_cremad is not None,
            "colab_roberta_hubert_weights_present": colab_weights,
            "asr_model": self.audio_encoder.asr_model_id if self.enable_neural else "disabled (lightweight)",
            "vad_model": self.audio_encoder.model_id if self.enable_neural else "prosody heuristic (lightweight)",
        }

    def predict_turn(
        self,
        text: str = "",
        prosody_vec: Optional[np.ndarray] = None,
        text_emb: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Runs ALL loaded local trained ML models side-by-side on a single turn."""
        has_text = bool(text and text.strip())
        raw_text_probs: Dict[str, float] = {}

        if text_emb is None and has_text and self.text_embedder is not None:
            text_emb, raw_text_probs = self.text_embedder.embed(text)

        t_ok = text_emb is not None and len(text_emb) == self.text_dim
        a_ok = prosody_vec is not None and len(prosody_vec) == self.audio_dim

        outputs: Dict[str, Any] = {}
        active_models: List[str] = []
        unavailable: List[str] = []

        if not self.enable_neural and has_text and not t_ok:
            unavailable.append(f"text_encoder ({self.text_backbone_id}) disabled in lightweight mode")

        colab_dir = self.root_dir / "artifacts_colab"
        if not (colab_dir / "residual_xattn_best.pt").exists():
            unavailable.append("colab_roberta_hubert_residual_xattn (.pt weights not downloaded locally)")

        # Text expert
        text_expert_probs: Optional[Dict[str, float]] = None
        if self.text_expert is not None and t_ok:
            with torch.no_grad():
                t_tensor = torch.from_numpy(text_emb.astype(np.float32)).unsqueeze(0)
                logits = self.text_expert(t_tensor)
                res = _probs_summary(logits, self.text_expert_temp, self.class_names)
                outputs["text_expert_meld"] = res
                text_expert_probs = res["probabilities"]
                active_models.append("text_expert_meld")

        # Audio expert — scratch (uses MELD train scaler from gated_ckpt)
        audio_scratch_probs: Optional[Dict[str, float]] = None
        if self.audio_scratch is not None and a_ok:
            a_scaled = _scale_vec(prosody_vec, self.meld_scaler_mean, self.meld_scaler_scale)
            with torch.no_grad():
                a_tensor = torch.from_numpy(a_scaled).unsqueeze(0)
                logits = self.audio_scratch(a_tensor)
                res = _probs_summary(logits, self.audio_scratch_temp, self.class_names)
                outputs["audio_expert_meld_scratch"] = res
                audio_scratch_probs = res["probabilities"]
                active_models.append("audio_expert_meld_scratch")

        # Audio expert — CREMA-D pretrained transfer
        if self.audio_cremad is not None and a_ok:
            c_mean = self.cremad_scaler_mean if self.cremad_scaler_mean is not None else self.meld_scaler_mean
            c_scale = self.cremad_scaler_scale if self.cremad_scaler_scale is not None else self.meld_scaler_scale
            a_scaled_c = _scale_vec(prosody_vec, c_mean, c_scale)
            with torch.no_grad():
                a_tensor = torch.from_numpy(a_scaled_c).unsqueeze(0)
                logits = self.audio_cremad(a_tensor)
                outputs["audio_expert_meld_cremad"] = _probs_summary(logits, self.audio_cremad_temp, self.class_names)
                active_models.append("audio_expert_meld_cremad")

        # Gated Cross-Attention Fusion (uses real modality masks!)
        if self.gated_model is not None and (t_ok or a_ok):
            t_in = torch.from_numpy(text_emb.astype(np.float32)).unsqueeze(0) if t_ok else torch.zeros(1, self.text_dim)
            if a_ok:
                a_scaled = _scale_vec(prosody_vec, self.meld_scaler_mean, self.meld_scaler_scale)
                a_in = torch.from_numpy(a_scaled).unsqueeze(0)
            else:
                a_in = torch.zeros(1, self.audio_dim)
            t_mask = torch.tensor([t_ok], dtype=torch.bool)
            a_mask = torch.tensor([a_ok], dtype=torch.bool)
            temp = float(self.gated_ckpt.get("temperature", 1.0)) if self.gated_ckpt else 1.0

            with torch.no_grad():
                logits, meta = self.gated_model(t_in, a_in, text_mask=t_mask, audio_mask=a_mask)
                res = _probs_summary(logits, temp, self.class_names)
                gates = meta["gates"][0].cpu().numpy()
                res["gates"] = {
                    "text": round(float(gates[0]), 4),
                    "audio": round(float(gates[1]), 4),
                }
                res["modalities_used"] = {
                    "text": bool(t_ok),
                    "audio": bool(a_ok),
                }
                outputs["gated_cross_attention"] = res
                active_models.append("gated_cross_attention")

        # Late Weighted Blend (0.7289 text / 0.2711 audio ratio over local experts)
        if text_expert_probs is not None and audio_scratch_probs is not None:
            w_t = 0.7289
            w_a = 1.0 - w_t
            blended = {
                c: w_t * text_expert_probs[c] + w_a * audio_scratch_probs[c]
                for c in self.class_names
            }
            out_blend = _probs_dict_summary(blended)
            out_blend["weights"] = {"text": round(w_t, 4), "audio": round(w_a, 4)}
            out_blend["note"] = "Local expert blend (MELD 768-d text + 38-d prosody audio)"
            outputs["late_weighted_blend"] = out_blend
            active_models.append("late_weighted_blend")

        # Best available single prediction for UI timeline badges
        primary = (
            outputs.get("gated_cross_attention")
            or outputs.get("late_weighted_blend")
            or outputs.get("text_expert_meld")
            or outputs.get("audio_expert_meld_scratch")
        )

        return {
            "primary_prediction": primary,
            "models": outputs,
            "active_models": active_models,
            "unavailable_models": unavailable,
            "raw_text_backbone_probs": raw_text_probs,
            "text_backbone_id": self.text_backbone_id,
        }

    # ------------------------------------------------------------------
    # REAL-TIME CONVERSATION TIMELINE & PITCH SPIKE ANALYSIS
    # ------------------------------------------------------------------

    def extract_pitch_contour_and_events(
        self,
        y: np.ndarray,
        sr: int = 16000,
        bin_sec: float = 0.25,
    ) -> Tuple[List[Dict[str, float]], List[Dict[str, Any]], Dict[str, float]]:
        """Computes a single-pass F0/RMS contour over the entire conversation and detects spikes."""
        hop = 512
        dur = len(y) / float(sr)
        rms_arr = librosa.feature.rms(y=y, hop_length=hop)[0]
        try:
            f0_arr = librosa.yin(y, fmin=50, fmax=500, sr=sr, hop_length=hop)
        except Exception:
            f0_arr = np.full_like(rms_arr, np.nan)

        times = librosa.frames_to_time(np.arange(len(rms_arr)), sr=sr, hop_length=hop)
        voiced_mask = (~np.isnan(f0_arr)) & (f0_arr > 55.0) & (f0_arr < 480.0) & (rms_arr > 0.008)
        voiced_f0 = f0_arr[voiced_mask]

        baseline_f0 = float(np.median(voiced_f0)) if len(voiced_f0) > 3 else 140.0
        std_f0 = float(np.std(voiced_f0)) if len(voiced_f0) > 3 else 18.0
        baseline_rms = float(np.median(rms_arr[rms_arr > 0.005])) if np.any(rms_arr > 0.005) else 0.03
        std_rms = float(np.std(rms_arr[rms_arr > 0.005])) if np.any(rms_arr > 0.005) else 0.02

        # Downsample into ~bin_sec windows for clean charting
        n_bins = max(1, min(240, int(np.ceil(dur / max(0.1, bin_sec)))))
        edges = np.linspace(0.0, dur, n_bins + 1)
        contour: List[Dict[str, float]] = []
        for i in range(n_bins):
            s_t, e_t = float(edges[i]), float(edges[i + 1])
            sel = (times >= s_t) & (times < e_t)
            if not np.any(sel):
                continue
            v_sel = sel & voiced_mask
            f0_val = float(np.median(f0_arr[v_sel])) if np.any(v_sel) else 0.0
            rms_val = float(np.mean(rms_arr[sel]))
            contour.append({
                "t": round((s_t + e_t) / 2.0, 2),
                "f0_hz": round(f0_val, 1),
                "rms": round(rms_val, 4),
            })

        # Detect notable pitch & energy peaks (minimum 1.2s separation)
        pitch_thresh = max(baseline_f0 + 1.2 * std_f0, baseline_f0 * 1.25)
        rms_thresh = max(baseline_rms + 1.5 * std_rms, baseline_rms * 1.75)

        events: List[Dict[str, Any]] = []
        last_pitch_t = -99.0
        last_rms_t = -99.0
        for pt in contour:
            t_v, f_v, r_v = pt["t"], pt["f0_hz"], pt["rms"]
            if f_v > pitch_thresh and (t_v - last_pitch_t) >= 1.2:
                pct = ((f_v - baseline_f0) / max(1.0, baseline_f0)) * 100.0
                events.append({
                    "type": "pitch_spike",
                    "t": t_v,
                    "time_str": _fmt_ts(t_v),
                    "value": f_v,
                    "baseline": round(baseline_f0, 1),
                    "delta_pct": round(pct, 1),
                    "label": f"Pitch high: {f_v:.0f} Hz (+{pct:.0f}% vs {baseline_f0:.0f} Hz baseline)",
                })
                last_pitch_t = t_v
            elif r_v > rms_thresh and (t_v - last_rms_t) >= 1.5:
                events.append({
                    "type": "volume_surge",
                    "t": t_v,
                    "time_str": _fmt_ts(t_v),
                    "value": r_v,
                    "baseline": round(baseline_rms, 4),
                    "delta_pct": round(((r_v - baseline_rms) / max(1e-4, baseline_rms)) * 100.0, 1),
                    "label": f"Loudness surge: RMS {r_v:.3f} (baseline {baseline_rms:.3f})",
                })
                last_rms_t = t_v

        stats = {
            "baseline_f0_hz": round(baseline_f0, 1),
            "f0_std_hz": round(std_f0, 1),
            "peak_f0_hz": round(float(np.max(voiced_f0)), 1) if len(voiced_f0) > 0 else 0.0,
            "baseline_rms": round(baseline_rms, 4),
            "pitch_spike_threshold_hz": round(pitch_thresh, 1),
            "duration_sec": round(dur, 2),
        }
        return contour, events[:16], stats

    def segment_audio_turns(
        self,
        y: np.ndarray,
        sr: int = 16000,
        max_chunks: int = 24,
        min_seg_sec: float = 0.8,
        max_seg_sec: float = 5.5,
    ) -> List[Dict[str, Any]]:
        """
        Segments a full conversation audio clip into real timestamped turns.
        1. Prefers Whisper ASR timestamped chunks when ASR is loaded and returns speech.
        2. Falls back to Librosa energy-based speech activity splitting merged to 1–5.5s turns.
        3. Slices continuous audio (e.g., loud/non-verbal clips) into 2.5s windows so the
           user always gets a genuine moment-by-moment affective timeline.
        """
        dur = len(y) / float(sr)
        if dur <= 2.8:
            # Even short clips get 2 half-windows if >= 2.0s? Keep 1–2 slices cleanly.
            if dur >= 1.8:
                mid = dur / 2.0
                return [
                    {"start": 0.0, "end": round(mid, 2), "text": ""},
                    {"start": round(mid, 2), "end": round(dur, 2), "text": ""},
                ]
            return [{"start": 0.0, "end": round(dur, 2), "text": ""}]

        # Attempt 1: Whisper timestamped chunking
        self.audio_encoder._ensure_asr_model()
        if self.audio_encoder.asr_pipe is not None:
            try:
                out = self.audio_encoder.asr_pipe(
                    {"raw": y.astype(np.float32), "sampling_rate": sr},
                    return_timestamps=True,
                    chunk_length_s=20,
                    stride_length_s=4,
                    generate_kwargs={"task": "transcribe", "language": "english"},
                )
                chunks = out.get("chunks") if isinstance(out, dict) else None
                if chunks:
                    parsed: List[Dict[str, Any]] = []
                    for ch in chunks:
                        ts = ch.get("timestamp") or (None, None)
                        st = float(ts[0]) if ts[0] is not None else (parsed[-1]["end"] if parsed else 0.0)
                        et = float(ts[1]) if ts[1] is not None else min(dur, st + 3.0)
                        st = max(0.0, min(dur, st))
                        et = max(st + 0.35, min(dur, et))
                        txt = str(ch.get("text") or "").strip()
                        if (et - st) > max_seg_sec * 1.4 and txt:
                            # Split overly long ASR segment roughly into <=max_seg_sec slices
                            words = txt.split()
                            n_parts = min(6, max(2, int(np.ceil((et - st) / 4.0))))
                            part_dur = (et - st) / n_parts
                            w_per = max(1, int(np.ceil(len(words) / n_parts)))
                            for p_i in range(n_parts):
                                p_st = st + p_i * part_dur
                                p_et = min(dur, st + (p_i + 1) * part_dur)
                                p_txt = " ".join(words[p_i * w_per : (p_i + 1) * w_per]).strip()
                                parsed.append({"start": round(p_st, 2), "end": round(p_et, 2), "text": p_txt})
                        else:
                            parsed.append({"start": round(st, 2), "end": round(et, 2), "text": txt})
                    if len(parsed) >= 2:
                        if dur - parsed[-1]["end"] >= 0.8:
                            parsed.append({"start": round(parsed[-1]["end"], 2), "end": round(dur, 2), "text": ""})
                        return parsed[:max_chunks]
                    if len(parsed) == 1 and dur > 6.5 and not parsed[0]["text"]:
                        pass
                    elif len(parsed) == 1 and dur <= 6.5:
                        return parsed
            except Exception:
                pass

        # Attempt 2: Energy-based VAD splitting
        intervals = librosa.effects.split(y, top_db=28)
        raw_segs: List[Tuple[float, float]] = []
        for s_idx, e_idx in intervals:
            st, et = s_idx / float(sr), e_idx / float(sr)
            if et - st < 0.25:
                continue
            if raw_segs and (et - raw_segs[-1][0]) <= max_seg_sec and (st - raw_segs[-1][1]) <= 0.7:
                raw_segs[-1] = (raw_segs[-1][0], et)
            else:
                raw_segs.append((st, et))

        final_segs: List[Dict[str, Any]] = []
        for st, et in raw_segs:
            if et - st < min_seg_sec and final_segs and (et - final_segs[-1]["start"]) <= max_seg_sec:
                final_segs[-1]["end"] = round(et, 2)
            elif et - st > max_seg_sec:
                # Sub-window long continuous speech
                step = 3.5
                cur = st
                while cur < et - 0.4:
                    nxt = min(et, cur + step)
                    final_segs.append({"start": round(cur, 2), "end": round(nxt, 2), "text": ""})
                    cur = nxt
            else:
                final_segs.append({"start": round(st, 2), "end": round(et, 2), "text": ""})

        # Attempt 3: Fixed sequential windows if VAD couldn't segment meaningfully
        if len(final_segs) < 2 and dur > 3.0:
            win = max(2.0, min(4.0, dur / min(max_chunks, max(2, int(round(dur / 3.0))))))
            final_segs = []
            cur = 0.0
            while cur < dur - 0.35:
                nxt = min(dur, cur + win)
                final_segs.append({"start": round(cur, 2), "end": round(nxt, 2), "text": ""})
                cur = nxt

        return (final_segs or [{"start": 0.0, "end": round(dur, 2), "text": ""}])[:max_chunks]

    @staticmethod
    def build_dual_track_svg(
        turns: List[Dict[str, Any]],
        contour: List[Dict[str, float]],
        pitch_events: List[Dict[str, Any]],
        pitch_stats: Dict[str, float],
        total_duration: float,
    ) -> str:
        """
        Builds a dual-track inline SVG:
          Top track    : Turn-by-turn EDS Distress % with emotion-colored markers + labels
          Bottom track : Continuous Pitch F0 (Hz) contour with red spike diamonds
        """
        w, h = 760, 320
        pad_l, pad_r = 52, 24
        plot_w = w - pad_l - pad_r
        dur = max(1.0, float(total_duration))

        def tx(t_sec: float) -> float:
            return pad_l + (max(0.0, min(dur, float(t_sec))) / dur) * plot_w

        # --- Top panel: EDS Distress % (y: 26..148) ---
        t_top, t_bot = 28.0, 148.0
        t_h = t_bot - t_top

        def ty_eds(v: float) -> float:
            return t_bot - (max(0.0, min(100.0, float(v))) / 100.0) * t_h

        parts: List[str] = [
            f'<svg viewBox="0 0 {w} {h}" class="w-full max-w-[760px] h-auto" role="img" aria-label="Real-time Affective Distress and Pitch Trajectory">',
            f'<rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="#f8fafc"/>',
            f'<text x="{pad_l}" y="17" font-size="10" font-weight="700" fill="#334155" font-family="Inter, sans-serif">TURN-BY-TURN DISTRESS (EDS %) &amp; DETECTED EMOTION</text>',
        ]

        for val, lbl, col in ((0, "0%", "#e2e8f0"), (30, "30%", "#bbf7d0"), (60, "60%", "#fde68a"), (80, "80%", "#fecaca"), (100, "100%", "#e2e8f0")):
            yy = ty_eds(val)
            parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" stroke="{col}" stroke-width="1" stroke-dasharray="4 4"/>')
            parts.append(f'<text x="{pad_l - 8}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#64748b" font-family="Inter, sans-serif">{lbl}</text>')

        if turns:
            pts = []
            for tr in turns:
                mid_t = 0.5 * (float(tr.get("start", 0.0)) + float(tr.get("end", dur)))
                pts.append((tx(mid_t), ty_eds(float(tr.get("turn_eds", 0.0))), tr))
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
            area = f"{pts[0][0]:.1f},{t_bot:.1f} {poly} {pts[-1][0]:.1f},{t_bot:.1f}"
            parts.append(f'<polygon points="{area}" fill="rgba(5,150,105,0.09)"/>')
            if len(pts) > 1:
                parts.append(f'<polyline fill="none" stroke="#0f172a" stroke-width="2" stroke-linejoin="round" points="{poly}"/>')
            for x, y, tr in pts:
                ml_emo = str(tr.get("ml_emotion") or tr.get("emotion_key") or "neutral").lower()
                col = EMOTION_COLORS.get(ml_emo, "#059669")
                lbl = ml_emo[:4].upper()
                eds_v = float(tr.get("turn_eds", 0.0))
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{col}" stroke="#ffffff" stroke-width="2"/>')
                parts.append(f'<text x="{x:.1f}" y="{max(28.0, y - 9):.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="{col}" font-family="Inter, sans-serif">{lbl} {eds_v:.0f}%</text>')

        # --- Bottom panel: Pitch F0 Hz contour (y: 186..292) ---
        p_top, p_bot = 186.0, 290.0
        p_h = p_bot - p_top
        f0_vals = [c["f0_hz"] for c in contour if c["f0_hz"] > 0]
        f0_min = max(40.0, (min(f0_vals) - 20.0) if f0_vals else 60.0)
        f0_max = max(f0_min + 80.0, (max(f0_vals) + 25.0) if f0_vals else 320.0)

        def py_f0(hz: float) -> float:
            return p_bot - (max(f0_min, min(f0_max, hz)) - f0_min) / (f0_max - f0_min) * p_h

        parts.append(f'<text x="{pad_l}" y="175" font-size="10" font-weight="700" fill="#334155" font-family="Inter, sans-serif">PITCH CONTOUR F0 (Hz) — BASELINE {pitch_stats.get("baseline_f0_hz", 140):.0f} Hz • SPIKE &gt; {pitch_stats.get("pitch_spike_threshold_hz", 200):.0f} Hz</text>')
        for frac in (0.0, 0.5, 1.0):
            hz_lbl = f0_min + frac * (f0_max - f0_min)
            yy = py_f0(hz_lbl)
            parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3 3"/>')
            parts.append(f'<text x="{pad_l - 8}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="9" fill="#64748b" font-family="Inter, sans-serif">{hz_lbl:.0f}</text>')

        base_hz = float(pitch_stats.get("baseline_f0_hz", 0.0))
        if f0_min <= base_hz <= f0_max:
            by = py_f0(base_hz)
            parts.append(f'<line x1="{pad_l}" y1="{by:.1f}" x2="{w - pad_r}" y2="{by:.1f}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="5 3"/>')

        if contour:
            voiced_seg: List[str] = []
            for pt in contour:
                if pt["f0_hz"] > 0:
                    voiced_seg.append(f"{tx(pt['t']):.1f},{py_f0(pt['f0_hz']):.1f}")
                elif len(voiced_seg) >= 2:
                    parts.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2" stroke-linecap="round" points="{" ".join(voiced_seg)}"/>')
                    voiced_seg = []
                else:
                    voiced_seg = []
            if len(voiced_seg) >= 2:
                parts.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2" stroke-linecap="round" points="{" ".join(voiced_seg)}"/>')

        for ev in pitch_events:
            if ev["type"] == "pitch_spike":
                ex, ey = tx(ev["t"]), py_f0(ev["value"])
                parts.append(f'<polygon points="{ex:.1f},{ey - 6:.1f} {ex + 5.5:.1f},{ey:.1f} {ex:.1f},{ey + 6:.1f} {ex - 5.5:.1f},{ey:.1f}" fill="#dc2626" stroke="#ffffff" stroke-width="1.2"/>')

        # Time ticks on bottom axis
        n_ticks = min(8, max(2, int(round(dur / 4.0)) + 1))
        for i in range(n_ticks):
            t_tick = (i / (n_ticks - 1)) * dur
            xx = tx(t_tick)
            parts.append(f'<text x="{xx:.1f}" y="{h - 10}" text-anchor="middle" font-size="9" fill="#64748b" font-family="Inter, sans-serif">{_fmt_ts_short(t_tick)}</text>')

        parts.append("</svg>")
        return "".join(parts)

    def analyze_audio_conversation_stream(
        self,
        y: np.ndarray,
        sr: int = 16000,
        evaluate_turn_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> Iterator[Dict[str, Any]]:
        """
        Generator emitting real-time NDJSON-friendly events as each turn finishes:
          1. {"event": "meta", ...}   — duration, segment count, pitch baseline, pitch contour, pitch_events
          2. {"event": "turn", ...}   — full turn analysis (transcript, prosody, VAD, ALL ML models, EDS)
          3. {"event": "summary", ...} — session EDS, emotion moments, dual-track SVG, counselor plan
        """
        contour, pitch_events, pitch_stats = self.extract_pitch_contour_and_events(y, sr=sr)
        segments = self.segment_audio_turns(y, sr=sr)
        total_dur = pitch_stats["duration_sec"]

        yield {
            "event": "meta",
            "total_duration": round(total_dur, 2),
            "planned_turns": len(segments),
            "pitch_stats": pitch_stats,
            "pitch_contour": contour,
            "pitch_events": pitch_events,
            "engine_status": self.status_summary(),
        }

        turns_out: List[Dict[str, Any]] = []
        for idx, seg in enumerate(segments, start=1):
            st, et = float(seg["start"]), float(seg["end"])
            s_idx = max(0, int(round(st * sr)))
            e_idx = min(len(y), int(round(et * sr)))
            y_seg = y[s_idx:e_idx]
            if len(y_seg) < 320:
                continue

            audio_out = self.audio_encoder.extract_embedding_and_vad(y_seg, sr=sr)
            prosody = audio_out["prosody_summary"]
            prosody_vec = audio_out["prosody_vector"]
            vad = audio_out["vad"]

            transcript = seg.get("text", "").strip()
            if not transcript and self.enable_neural and len(y_seg) >= 800:
                transcript = self.audio_encoder.transcribe(y_seg, sr=sr, preferred_lang="en")

            ml_out = self.predict_turn(text=transcript, prosody_vec=prosody_vec)

            # Determine vocal status tags relative to speaker's own baseline
            flags: List[str] = []
            if prosody["f0_mean_hz"] > pitch_stats["pitch_spike_threshold_hz"] or prosody["f0_std_hz"] > max(45.0, pitch_stats["f0_std_hz"] * 1.5):
                flags.append("Pitch Spike")
            if prosody["rms_mean"] > max(0.08, pitch_stats["baseline_rms"] * 1.75):
                flags.append("High Energy")
            if prosody["rms_flux_proxy"] > 0.35 or prosody["f0_cycle_jitter"] > 0.08:
                flags.append("Vocal Tremor")
            vocal_flag = " • ".join(flags) if flags else "Normal Cadence"

            seg_pitch_events = [ev for ev in pitch_events if st <= ev["t"] <= et]

            prim_ml = ml_out.get("primary_prediction") or {}
            ml_emo = prim_ml.get("predicted_emotion", "neutral")
            ml_conf = prim_ml.get("confidence", 0.0)

            payload: Dict[str, Any] = {
                "turn_num": idx,
                "speaker": "Speaker",
                "start": round(st, 2),
                "end": round(et, 2),
                "timestamp": f"{_fmt_ts(st)} - {_fmt_ts(et)}",
                "text": transcript or "[Non-verbal / acoustic segment]",
                "prosody": prosody,
                "vad": vad,
                "ml_emotion": ml_emo,
                "ml_confidence": ml_conf,
                "ml_fusion": ml_out,
                "vocal_flags": flags,
                "vocal_status": vocal_flag,
                "pitch_events": seg_pitch_events,
            }
            if evaluate_turn_fn is not None:
                payload = evaluate_turn_fn(payload)

            turns_out.append(payload)
            yield {"event": "turn", "turn": payload, "progress": round(idx / max(1, len(segments)), 2)}

        # Build concise emotion highlights ("Happy at 00:08–00:11", "Pitch high at 00:04.2")
        highlights: List[Dict[str, Any]] = []
        for tr in turns_out:
            emo = str(tr.get("ml_emotion") or "neutral").lower()
            conf = float(tr.get("ml_confidence") or 0.0)
            if emo != "neutral" or tr.get("vocal_flags"):
                highlights.append({
                    "type": "emotion",
                    "emotion": emo,
                    "start": tr["start"],
                    "end": tr["end"],
                    "timestamp": tr["timestamp"],
                    "confidence": conf,
                    "color": EMOTION_COLORS.get(emo, "#64748b"),
                    "label": f"{emo.title()} ({conf * 100:.0f}%) at {tr['timestamp']}",
                })
        for ev in pitch_events:
            highlights.append({
                "type": ev["type"],
                "emotion": "pitch",
                "start": ev["t"],
                "end": ev["t"],
                "timestamp": ev["time_str"],
                "confidence": 1.0,
                "color": "#dc2626" if ev["type"] == "pitch_spike" else "#d97706",
                "label": f"{ev['label']} ({ev['time_str']})",
            })
        highlights.sort(key=lambda x: x["start"])

        svg_html = self.build_dual_track_svg(turns_out, contour, pitch_events, pitch_stats, total_dur)
        yield {
            "event": "done",
            "evaluated_turns": turns_out,
            "highlights": highlights,
            "svg_html": svg_html,
            "pitch_stats": pitch_stats,
            "pitch_contour": contour,
            "pitch_events": pitch_events,
            "total_duration": round(total_dur, 2),
        }


_engine_singleton: Optional[LiveMultimodalEngine] = None
_engine_lock = threading.Lock()


def get_live_engine() -> LiveMultimodalEngine:
    global _engine_singleton
    if _engine_singleton is None:
        with _engine_lock:
            if _engine_singleton is None:
                _engine_singleton = LiveMultimodalEngine()
    return _engine_singleton
