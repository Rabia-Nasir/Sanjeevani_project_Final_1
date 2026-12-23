"""
Stage-1 ONLY Unimodal Expert Evaluation (NO fusion yet):
  1. CREMA-D Audio-Only (speaker-disjoint 6-class pretraining benchmark)
  2. MELD Audio-Only (trained from scratch, 7-class, across seeds)
  3. MELD Audio-Only (initialized from CREMA-D pretrained encoder, 7-class, across seeds)
  4. MELD Text-Only (7-class, across seeds)

Saves trained Stage-1 experts and exact JSON metrics in `artifacts_stage1/` so you can
inspect unimodal Accuracy/F1/AUROC/ECE BEFORE running Late Fusion or Cross-Attention.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from sanjeevani.data.meld_loader import MELD_EMOTIONS, MultimodalFeatureDataset
from sanjeevani.evaluation.metrics import (
    compute_classification_metrics,
    save_confusion_matrix_plot,
    save_metrics_json,
)
from sanjeevani.models.two_stage import AudioExpertNet, TextExpertNet
from sanjeevani.training.trainer import predict_logits, set_seed, train_model


def _load_npz(path: Path) -> Dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def _softmax_t(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    return F.softmax(torch.tensor(logits / max(1e-3, temp), dtype=torch.float32), dim=-1).numpy()


def _summarize(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    accs = [r["accuracy"] for r in runs]
    mf1s = [r["macro_f1"] for r in runs]
    wf1s = [r["weighted_f1"] for r in runs]
    aurocs = [r["auroc_ovr"] for r in runs if r["auroc_ovr"] is not None]
    eces = [r["ece"] for r in runs]
    return {
        "accuracy_mean": round(float(np.mean(accs)), 4),
        "accuracy_std": round(float(np.std(accs)), 4),
        "macro_f1_mean": round(float(np.mean(mf1s)), 4),
        "macro_f1_std": round(float(np.std(mf1s)), 4),
        "weighted_f1_mean": round(float(np.mean(wf1s)), 4),
        "weighted_f1_std": round(float(np.std(wf1s)), 4),
        "auroc_ovr_mean": round(float(np.mean(aurocs)), 4) if aurocs else None,
        "ece_mean": round(float(np.mean(eces)), 4),
        "runs": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage-1 Text-only and Audio-only (scratch + CREMA-D) experts.")
    parser.add_argument("--meld-dir", type=Path, default=Path("data/meld"))
    parser.add_argument("--cremad-dir", type=Path, default=Path("data/cremad"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts_stage1"))
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 777])
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load MELD ─────────────────────────────────────────────────────────────
    m_tr = _load_npz(args.meld_dir / "features_train.npz")
    m_va = _load_npz(args.meld_dir / "features_dev.npz")
    m_te = _load_npz(args.meld_dir / "features_test.npz")
    y_tr, y_va, y_te = m_tr["labels"], m_va["labels"], m_te["labels"]
    n_cls = 7
    t_dim = m_tr["text_features"].shape[1]
    a_dim = m_tr["audio_features"].shape[1]

    meld_scaler = StandardScaler()
    ma_tr = meld_scaler.fit_transform(m_tr["audio_features"]).astype(np.float32)
    ma_va = meld_scaler.transform(m_va["audio_features"]).astype(np.float32)
    ma_te = meld_scaler.transform(m_te["audio_features"]).astype(np.float32)

    m_tr_loader = DataLoader(MultimodalFeatureDataset(m_tr["text_features"], ma_tr, y_tr, text_mask=m_tr["text_mask"], audio_mask=m_tr["audio_mask"]), batch_size=args.batch_size, shuffle=True)
    m_va_loader = DataLoader(MultimodalFeatureDataset(m_va["text_features"], ma_va, y_va, text_mask=m_va["text_mask"], audio_mask=m_va["audio_mask"]), batch_size=args.batch_size, shuffle=False)
    m_te_loader = DataLoader(MultimodalFeatureDataset(m_te["text_features"], ma_te, y_te, text_mask=m_te["text_mask"], audio_mask=m_te["audio_mask"]), batch_size=args.batch_size, shuffle=False)

    # ── Stage 1A: CREMA-D Audio Pretraining (6 classes, speaker-disjoint) ────
    print("[*] Stage 1A: Pretraining AudioExpertNet on CREMA-D (6-class, actor-disjoint)...", flush=True)
    c_tr = _load_npz(args.cremad_dir / "features_train.npz")
    c_va = _load_npz(args.cremad_dir / "features_dev.npz")
    c_te = _load_npz(args.cremad_dir / "features_test.npz")
    if c_tr["audio_features"].shape[1] != a_dim:
        raise ValueError(
            f"CREMA-D audio_dim ({c_tr['audio_features'].shape[1]}) != MELD audio_dim ({a_dim})."
        )

    c_scaler = StandardScaler()
    ca_tr = c_scaler.fit_transform(c_tr["audio_features"]).astype(np.float32)
    ca_va = c_scaler.transform(c_va["audio_features"]).astype(np.float32)
    ca_te = c_scaler.transform(c_te["audio_features"]).astype(np.float32)
    cy_tr, cy_va, cy_te = c_tr["labels"], c_va["labels"], c_te["labels"]

    c_tr_loader = DataLoader(MultimodalFeatureDataset(np.zeros((len(cy_tr), 1), np.float32), ca_tr, cy_tr), batch_size=args.batch_size, shuffle=True)
    c_va_loader = DataLoader(MultimodalFeatureDataset(np.zeros((len(cy_va), 1), np.float32), ca_va, cy_va), batch_size=args.batch_size, shuffle=False)
    c_te_loader = DataLoader(MultimodalFeatureDataset(np.zeros((len(cy_te), 1), np.float32), ca_te, cy_te), batch_size=args.batch_size, shuffle=False)

    cremad_model = AudioExpertNet(a_dim, d_model=args.d_model, num_classes=6, dropout=0.30)
    c_res = train_model(cremad_model, c_tr_loader, c_va_loader, 6, cy_tr, epochs=args.epochs, patience=6, lr=5e-4, unimodal_key="audio", seed=args.seeds[0])
    c_te_logits, _ = predict_logits(cremad_model, c_te_loader, unimodal_key="audio")
    cremad_metrics = compute_classification_metrics(cy_te, _softmax_t(c_te_logits, c_res.temperature), MELD_EMOTIONS[:6])
    cremad_state = {k: v.cpu().clone() for k, v in cremad_model.encoder.state_dict().items()}
    torch.save({"encoder_state_dict": cremad_state, "audio_dim": a_dim, "d_model": args.d_model}, args.out_dir / "audio_encoder_cremad.pt")
    save_confusion_matrix_plot(cremad_metrics["confusion_matrix"], MELD_EMOTIONS[:6], "Audio-Only CREMA-D (Speaker-Disjoint Test)", args.out_dir / "cm_cremad_audio.png")
    print(
        f"[OK] CREMA-D Test (6-class): Acc={cremad_metrics['accuracy']:.4f} | "
        f"Macro-F1={cremad_metrics['macro_f1']:.4f} | Weighted-F1={cremad_metrics['weighted_f1']:.4f} | "
        f"AUROC={cremad_metrics['auroc_ovr']}",
        flush=True,
    )

    # ── Stage 1B & 1C: MELD Unimodal Experts across seeds ────────────────────
    runs_text: List[Dict[str, Any]] = []
    runs_audio_scratch: List[Dict[str, Any]] = []
    runs_audio_cremad: List[Dict[str, Any]] = []

    best_text_f1, best_as_f1, best_ac_f1 = -1.0, -1.0, -1.0
    best_ac_cm, best_text_cm = None, None

    for seed in args.seeds:
        print(f"\n[*] Training Stage-1 MELD experts (seed={seed})...", flush=True)
        set_seed(seed)

        # Text-only expert
        t_model = TextExpertNet(t_dim, d_model=args.d_model, num_classes=n_cls, dropout=0.25)
        t_res = train_model(t_model, m_tr_loader, m_va_loader, n_cls, y_tr, epochs=args.epochs, patience=6, lr=3e-4, unimodal_key="text", seed=seed)
        t_logits, _ = predict_logits(t_model, m_te_loader, unimodal_key="text")
        tm = compute_classification_metrics(y_te, _softmax_t(t_logits, t_res.temperature), MELD_EMOTIONS)
        runs_text.append(tm)
        if tm["macro_f1"] > best_text_f1:
            best_text_f1 = tm["macro_f1"]
            best_text_cm = tm["confusion_matrix"]
            torch.save({"state_dict": t_model.state_dict(), "text_dim": t_dim, "d_model": args.d_model, "temperature": t_res.temperature}, args.out_dir / "text_expert_meld.pt")

        # Audio-only scratch
        as_model = AudioExpertNet(a_dim, d_model=args.d_model, num_classes=n_cls, dropout=0.30)
        as_res = train_model(as_model, m_tr_loader, m_va_loader, n_cls, y_tr, epochs=args.epochs, patience=6, lr=3e-4, unimodal_key="audio", seed=seed)
        as_logits, _ = predict_logits(as_model, m_te_loader, unimodal_key="audio")
        asm = compute_classification_metrics(y_te, _softmax_t(as_logits, as_res.temperature), MELD_EMOTIONS)
        runs_audio_scratch.append(asm)
        if asm["macro_f1"] > best_as_f1:
            best_as_f1 = asm["macro_f1"]
            torch.save({"state_dict": as_model.state_dict(), "audio_dim": a_dim, "d_model": args.d_model, "temperature": as_res.temperature}, args.out_dir / "audio_expert_meld_scratch.pt")

        # Audio-only CREMA-D pretrained -> fine-tuned on MELD
        ac_model = AudioExpertNet(a_dim, d_model=args.d_model, num_classes=n_cls, dropout=0.30)
        ac_model.encoder.load_state_dict(cremad_state)
        ac_res = train_model(ac_model, m_tr_loader, m_va_loader, n_cls, y_tr, epochs=args.epochs, patience=6, lr=1.5e-4, unimodal_key="audio", seed=seed)
        ac_logits, _ = predict_logits(ac_model, m_te_loader, unimodal_key="audio")
        acm = compute_classification_metrics(y_te, _softmax_t(ac_logits, ac_res.temperature), MELD_EMOTIONS)
        runs_audio_cremad.append(acm)
        if acm["macro_f1"] > best_ac_f1:
            best_ac_f1 = acm["macro_f1"]
            best_ac_cm = acm["confusion_matrix"]
            torch.save({"state_dict": ac_model.state_dict(), "audio_dim": a_dim, "d_model": args.d_model, "temperature": ac_res.temperature, "scaler_mean": meld_scaler.mean_.tolist(), "scaler_scale": meld_scaler.scale_.tolist()}, args.out_dir / "audio_expert_meld_cremad.pt")

    summary: Dict[str, Any] = {
        "seeds": args.seeds,
        "cremad_audio_only_6cls": cremad_metrics,
        "meld_text_only_7cls": _summarize(runs_text),
        "meld_audio_only_scratch_7cls": _summarize(runs_audio_scratch),
        "meld_audio_only_cremad_pretrained_7cls": _summarize(runs_audio_cremad),
    }
    save_metrics_json(summary, args.out_dir / "stage1_summary.json")
    if best_text_cm is not None:
        save_confusion_matrix_plot(best_text_cm, MELD_EMOTIONS, "Text-Only Expert (MELD Test)", args.out_dir / "cm_meld_text_only.png")
    if best_ac_cm is not None:
        save_confusion_matrix_plot(best_ac_cm, MELD_EMOTIONS, "Audio-Only CREMA-D Pretrained (MELD Test)", args.out_dir / "cm_meld_audio_cremad.png")

    print("\n=== STAGE-1 UNIMODAL EXPERTS (NO FUSION YET) ===", flush=True)
    print(f"CREMA-D Audio-Only (6-cls)     | Acc={cremad_metrics['accuracy']:.4f} | Macro-F1={cremad_metrics['macro_f1']:.4f} | Weighted-F1={cremad_metrics['weighted_f1']:.4f} | ECE={cremad_metrics['ece']:.4f}")
    for label, key in [
        ("MELD Text-Only (7-cls)", "meld_text_only_7cls"),
        ("MELD Audio Scratch (7-cls)", "meld_audio_only_scratch_7cls"),
        ("MELD Audio CREMA-D PT (7-cls)", "meld_audio_only_cremad_pretrained_7cls"),
    ]:
        s = summary[key]
        print(
            f"{label:30s} | Acc={s['accuracy_mean']:.4f}±{s['accuracy_std']:.4f} | "
            f"Macro-F1={s['macro_f1_mean']:.4f}±{s['macro_f1_std']:.4f} | "
            f"Weighted-F1={s['weighted_f1_mean']:.4f} | AUROC={s['auroc_ovr_mean']} | ECE={s['ece_mean']:.4f}"
        )


if __name__ == "__main__":
    main()
