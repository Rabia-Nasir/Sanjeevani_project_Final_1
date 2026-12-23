"""
Sanjeevani AI - Real Evaluation Benchmarks Router
Serves verified metrics JSONs and generated plots directly from disk.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse

router = APIRouter(prefix="/v1/evaluation", tags=["Evaluation Benchmarks"])

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
COLAB_DIR = ROOT_DIR / "artifacts_colab"
PLOTS_DIR = COLAB_DIR / "plots"
STAGE1_DIR = ROOT_DIR / "artifacts_stage1"
LOCAL_DIR = ROOT_DIR / "artifacts"

ALLOWED_PLOTS = {
    "model_comparison.png": PLOTS_DIR / "model_comparison.png",
    "per_class_f1.png": PLOTS_DIR / "per_class_f1.png",
    "confusion_matrices_colab.png": PLOTS_DIR / "confusion_matrices_colab.png",
    "cremad_negative_transfer.png": PLOTS_DIR / "cremad_negative_transfer.png",
    "missing_modality_robustness.png": PLOTS_DIR / "missing_modality_robustness.png",
    "cm_cremad_audio.png": STAGE1_DIR / "cm_cremad_audio.png",
    "cm_meld_text_only.png": STAGE1_DIR / "cm_meld_text_only.png",
    "cm_meld_audio_cremad.png": STAGE1_DIR / "cm_meld_audio_cremad.png",
    "cm_gated_cross_attention.png": LOCAL_DIR / "cm_gated_cross_attention.png",
}


def _read_json_safe(path: Path) -> Dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@router.get("/summary", status_code=status.HTTP_200_OK)
def get_evaluation_summary():
    """Returns real measured benchmark summaries from Colab T4, Stage-1 ablation, and local baseline runs."""
    colab = _read_json_safe(COLAB_DIR / "eval_summary.json")
    stage1 = _read_json_safe(STAGE1_DIR / "stage1_summary.json")
    local = _read_json_safe(LOCAL_DIR / "eval_summary.json")

    available_plots: List[Dict[str, str]] = [
        {"filename": name, "url": f"/v1/evaluation/plots/{name}"}
        for name, path in ALLOWED_PLOTS.items()
        if path.exists()
    ]

    return {
        "colab_t4": colab,
        "stage1_ablation": stage1,
        "local_baselines": local,
        "plots": available_plots,
        "has_local_checkpoint": (LOCAL_DIR / "gated_cross_attn.pt").exists(),
        "has_colab_weights_locally": (COLAB_DIR / "residual_xattn_best.pt").exists(),
        "notes": {
            "late_fusion_calibration": (
                "Late Weighted Fusion achieves the highest Acc/WF1/MF1/AUROC on MELD test "
                "(N=2,610), but its ECE (0.0739) is uncalibrated because temperature scaling "
                "was not re-fit after logit blending."
            ),
            "cremad_negative_transfer": (
                "Pretraining 38-dim Librosa prosody features on clean acted studio speech (CREMA-D) "
                "and fine-tuning on noisy TV speech (MELD) caused negative transfer on Macro-F1 "
                "(0.1997 -> 0.1945) despite slightly higher AUROC (+0.0100)."
            ),
            "panas_status": (
                "PANAS-20 is currently a deterministic rule/lexicon scorer + MELD 7-class "
                "probability projection. Ground-truth human PANAS-20 validation is NOT yet done."
            ),
        },
    }


@router.get("/plots/{filename}", status_code=status.HTTP_200_OK)
def get_evaluation_plot(filename: str):
    """Serves allow-listed PNG benchmark plots generated from measured JSON results."""
    path = ALLOWED_PLOTS.get(filename)
    if path is None or not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Plot '{filename}' not found.")
    return FileResponse(str(path), media_type="image/png")
