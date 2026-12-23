"""
Classification metrics, Expected Calibration Error (ECE), AUROC, confusion matrices,
and real-result figure plotting (never fabricated/hardcoded numbers).
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Computes Expected Calibration Error (ECE) over predicted confidence."""
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        prop = float(np.mean(in_bin))
        if prop > 0:
            ece += prop * abs(float(np.mean(accuracies[in_bin])) - float(np.mean(confidences[in_bin])))
    return float(round(ece, 5))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Computes real evaluation metrics from predicted probabilities."""
    y_pred = np.argmax(y_prob, axis=1)
    num_classes = y_prob.shape[1]
    labels = list(range(num_classes))

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    ece = compute_ece(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    auroc_ovr: Optional[float] = None
    try:
        present = np.unique(y_true)
        if len(present) == num_classes and num_classes >= 2:
            if num_classes == 2:
                auroc_ovr = float(roc_auc_score(y_true, y_prob[:, 1]))
            else:
                auroc_ovr = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    except Exception:
        auroc_ovr = None

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names if class_names and len(class_names) == num_classes else None,
        output_dict=True,
        zero_division=0,
    )

    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "auroc_ovr": round(auroc_ovr, 4) if auroc_ovr is not None else None,
        "ece": ece,
        "confusion_matrix": cm,
        "per_class_report": report,
    }


def save_metrics_json(results: Dict[str, Any], out_path: str | Path) -> None:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def save_confusion_matrix_plot(
    cm: List[List[int]],
    class_names: List[str],
    title: str,
    out_path: str | Path,
) -> None:
    """Saves a normalized confusion matrix heatmap generated from actual predictions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm_arr = np.array(cm, dtype=np.float64)
    row_sums = np.maximum(cm_arr.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm_arr / row_sums

    fig, ax = plt.subplots(figsize=(7, 6), dpi=180)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm_norm[i, j]
            cnt = int(cm_arr[i, j])
            color = "white" if val > 0.55 else "black"
            ax.text(j, i, f"{val:.2f}\n({cnt})", ha="center", va="center", color=color, fontsize=7.5)

    plt.tight_layout()
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
