# Sanjeevani AI — English Text + Audio Multimodal Affective Computing

> **English-only Text + Audio (+ Biosignal-Ready) Emotion Recognition, Grounded CanSupport RAG, and FastAPI Clinical Triage Platform.**  
> Gradio-free, leakage-free ML training/evaluation pipeline with two-stage `CREMA-D → MELD` audio transfer and residual cross-attention fusion.

---

## Architecture Overview

- **`src/sanjeevani/`** — Core Python ML & Clinical Package
  - `data/`: Dialogue/actor-disjoint splitting (`assert_disjoint_groups`) and PyTorch `MultimodalFeatureDataset`
  - `features/`: Single-pass 16 kHz decoding, 38-dim acoustic prosody/spectral/MFCC extraction (`f0_cycle_jitter`, `rms_flux_proxy`, pitch, energy, ZCR), English Whisper ASR, `Wav2Vec2` VAD/embedding extraction, and English Transformer text encoder
  - `models/`:
    - `baselines.py`: `TextTfidfBaseline`, `AudioProsodyBaseline`, `UnimodalMLP`
    - `fusion.py`: `EarlyConcatFusionNet`, `LateWeightedFusion`, `GatedCrossAttentionFusionNet`
    - `two_stage.py`: `AudioExpertNet` (`CREMA-D` pretrained → `MELD`), `TextExpertNet`, and `ResidualGatedCrossAttentionNet` (ReZero residual gate + optional `bio_dim` slot for Phase 2 biosignals)
  - `training/` & `evaluation/`: Class-weighted training, Macro-F1 early stopping, temperature scaling, AUROC, ECE, and confusion matrix plots
  - `clinical/`: English-only grounded TF-IDF + deterministic emergency/crisis RAG, PANAS-20 / Section 8 EDS triage, SOAP notes, and thread-safe escalation queue
- **`backend/`** — FastAPI REST API + PWA Portal (`frontend/patient_portal.html`)
- **`scripts/`** — Reproducible dataset preparation, feature caching, two-stage training, manual testing, and API launcher

---

## Reproducible English Text + Audio Pipeline (`CREMA-D` + `MELD`)

```bash
# 1. Download & store MELD (dialogue-disjoint) and CREMA-D (speaker-disjoint) locally
python -u scripts/prepare_meld.py --out-dir data/meld
python -u scripts/prepare_cremad.py --out-dir data/cremad

# 2. Extract and cache features (use --skip-neural-audio for fast CPU runs)
python -u scripts/extract_features.py --data-dir data/meld --skip-neural-audio
python -u scripts/extract_features.py --data-dir data/cremad --skip-neural-text --skip-neural-audio

# 3. Stage-1 separate experts (CREMA-D audio pretraining -> MELD) + Stage-2 residual fusion
python -u scripts/train_two_stage.py --meld-dir data/meld --cremad-dir data/cremad --out-dir artifacts_v2

# 4. Manual interactive test on any English text / audio file
python scripts/predict_manual.py
```

---

## Quick Start (FastAPI + Portal)

```bash
pip install -r requirements.txt
python scripts/run_api.py
```

- **Patient Portal:** `http://localhost:8000/portal`
- **API Docs:** `http://localhost:8000/docs`
- **Health Probe:** `http://localhost:8000/health`

## Running Tests

```bash
pytest tests/test_ml_pipeline.py -v
python test_rag.py
```
