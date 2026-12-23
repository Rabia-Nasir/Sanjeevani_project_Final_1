"""
Sanjeevani AI - Automated Audio Inference Test Suite
Tests POST /v1/analyze/audio against sample recordings and failure edge cases.
Verifies temporary file cleanup, supported format validation, and output schema compliance.
"""

import glob
import io
import os
import sys
import tempfile
import numpy as np
import soundfile as sf

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)

def _make_synthetic_wav_bytes(duration_sec: float = 3.0, sr: int = 16000) -> bytes:
    """Generates a deterministic synthetic voiced-like WAV clip in memory (no disk sample needed)."""
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    f0 = 210.0 + 35.0 * np.sin(2.0 * np.pi * 1.8 * t)
    sig = 0.25 * np.sin(2.0 * np.pi * f0 * t) + 0.08 * np.sin(4.0 * np.pi * f0 * t)
    buf = io.BytesIO()
    sf.write(buf, sig.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def count_sanjeevani_temp_files() -> int:
    return len(glob.glob(os.path.join(tempfile.gettempdir(), "sanjeevani_aud_*")))


def test_valid_audio_analysis():
    initial_temps = count_sanjeevani_temp_files()
    wav_bytes = _make_synthetic_wav_bytes()

    response = client.post(
        "/v1/analyze/audio",
        files={"file": ("synthetic_test.wav", io.BytesIO(wav_bytes), "audio/wav")},
        data={"language": "en"},
    )

    assert response.status_code == 200, f"Expected 200, got {response.status_code}: {response.text}"
    data = response.json()
    assert data["task"] == "multimodal_audio_prosody_and_triage"
    assert data["audio_meta"]["sampling_rate"] == 16000
    assert data["audio_meta"]["channels"] == 1
    assert data["biomarkers"]["f0_mean_hz"] > 0
    assert "triage" in data and "primary_emotion" in data and "safety_disclaimer" in data
    assert "X-Request-ID" in response.headers and "X-Process-Time" in response.headers
    assert count_sanjeevani_temp_files() == initial_temps, "Temporary file leak detected!"


def test_unsupported_format_rejection():
    response = client.post(
        "/v1/analyze/audio",
        files={"file": ("patient_report.pdf", b"Sample text", "application/pdf")},
    )
    assert response.status_code == 400
    assert "Unsupported audio format" in response.json()["detail"]


def test_empty_audio_rejection():
    response = client.post(
        "/v1/analyze/audio",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_corrupt_audio_rejection():
    corrupt_bytes = b"RIFF\x00\x00\x00\x00WAVEfmt \x10\x00\x00\x00randomcorruptedbytes"
    initial_temps = count_sanjeevani_temp_files()
    response = client.post(
        "/v1/analyze/audio",
        files={"file": ("corrupt.wav", corrupt_bytes, "audio/wav")},
    )
    assert response.status_code == 400
    assert count_sanjeevani_temp_files() == initial_temps


def test_too_short_audio_rejection():
    sr = 16000
    short_samples = np.zeros(int(0.1 * sr), dtype=np.float32)
    buf_path = os.path.join(tempfile.gettempdir(), "test_too_short.wav")
    sf.write(buf_path, short_samples, sr)
    try:
        with open(buf_path, "rb") as f:
            response = client.post(
                "/v1/analyze/audio",
                files={"file": ("test_too_short.wav", f, "audio/wav")},
            )
        assert response.status_code == 400
        assert "too short" in response.json()["detail"].lower()
    finally:
        if os.path.exists(buf_path):
            os.remove(buf_path)
