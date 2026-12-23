"""
Two-Stage English Text + Audio Training & Ablation Pipeline:
  Stage 1A: Pretrain AudioExpertNet on clean acted speech (CREMA-D, speaker-disjoint)
  Stage 1B: Train MELD AudioExpertNet (scratch vs. CREMA-D pretrained transfer)
  Stage 1C: Train English TextExpertNet separately on MELD
  Stage 2:  Compare Late Weighted Fusion vs. ResidualGatedCrossAttentionNet across seeds

Usage:
    python -u scripts/train_two_stage.py --meld-dir data/meld --cremad-dir data/cremad --out-dir artifacts_v2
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
from sanjeevani.models.fusion import LateWeightedFusion
from sanjeevani.models.two_stage import (
    AudioExpertNet,
    ResidualGatedCrossAttentionNet,
    TextExpertNet,
)
from sanjeevani.training.trainer import predict_logits, set_seed, train_model


def _load_npz(path: Path) -> Dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def _softmax_t(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    return F.softmax(torch.tensor(logits / max(1e-3, temp), dtype=torch.float32), dim=-1).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-stage English Text+Audio training with CREMA-D audio pretraining.")
    parser.add_argument("--meld-dir", type=Path, default=Path("data/meld"))
    parser.add_argument("--cremad-dir", type=Path, default=Path("data/cremad"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts_v2"))
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 777])
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}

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

    # ── Stage 1A: Pretrain Audio Encoder on CREMA-D (if features exist) ──────
    cremad_state = None
    c_npz_tr = args.cremad_dir / "features_train.npz"
    if c_npz_tr.exists():
        print("[*] Stage 1A: Pretraining AudioExpertNet on CREMA-D (speaker-disjoint)...", flush=True)
        c_tr = _load_npz(c_npz_tr)
        c_va = _load_npz(args.cremad_dir / "features_dev.npz")
        c_te = _load_npz(args.cremad_dir / "features_test.npz")
        if c_tr["audio_features"].shape[1] != a_dim:
            raise ValueError(
                f"CREMA-D audio_dim ({c_tr['audio_features'].shape[1]}) must match MELD audio_dim ({a_dim})."
            )
        c_scaler = StandardScaler()
        ca_tr = c_scaler.fit_transform(c_tr["audio_features"]).astype(np.float32)
        ca_va = c_scaler.transform(c_va["audio_features"]).astype(np.float32)
        ca_te = c_scaler.transform(c_te["audio_features"]).astype(np.float32)
        cy_tr, cy_va, cy_te = c_tr["labels"], c_va["labels"], c_te["labels"]

        c_tr_loader = DataLoader(MultimodalFeatureDataset(np.zeros((len(cy_tr), 1), np.float32), ca_tr, cy_tr), batch_size=args.batch_size, shuffle=True)
        c_va_loader = DataLoader(MultimodalFeatureDataset(np.zeros((len(cy_va), 1), np.float32), ca_va, cy_va), batch_size=args.batch_size, shuffle=False)
        c_te_loader = DataLoader(MultimodalFeatureDataset(np.zeros((len(cy_te), 1), np.float32), ca_te, cy_te), batch_size=args.batch_size, shuffle=False)

        cremad_model = AudioExpertNet(a_dim, d_model=args.d_model, num_classes=n_cls, dropout=0.30)
        c_res = train_model(cremad_model, c_tr_loader, c_va_loader, n_cls, cy_tr, epochs=args.epochs, patience=6, lr=5e-4, unimodal_key="audio", seed=args.seeds[0])
        c_te_logits, _ = predict_logits(cremad_model, c_te_loader, unimodal_key="audio")
        # Evaluate over the 6 CREMA-D classes (0..5)
        c_metrics = compute_classification_metrics(cy_te, _softmax_t(c_te_logits[:, :6], c_res.temperature), MELD_EMOTIONS[:6])
        results["stage1a_cremad_audio_only"] = c_metrics
        cremad_state = {k: v.cpu().clone() for k, v in cremad_model.encoder.state_dict().items()}
        torch.save({"encoder_state_dict": cremad_state, "audio_dim": a_dim, "d_model": args.d_model}, args.out_dir / "audio_encoder_cremad.pt")
        print(f"[OK] CREMA-D test (6-class, speaker-disjoint): Acc={c_metrics['accuracy']:.4f} | Macro-F1={c_metrics['macro_f1']:.4f}", flush=True)

    # ── Stage 1B, 1C, & 2 across seeds ───────────────────────────────────────
    seed_runs: Dict[str, List[Dict[str, Any]]] = {
        "audio_scratch": [],
        "audio_cremad_pretrained": [],
        "text_expert": [],
        "late_weighted_fusion": [],
        "residual_gated_cross_attn": [],
    }

    best_fusion_metrics = None
    for seed in args.seeds:
        print(f"\n[*] Running seed={seed}...", flush=True)
        set_seed(seed)

        # Audio scratch on MELD
        a_scratch = AudioExpertNet(a_dim, d_model=args.d_model, num_classes=n_cls, dropout=0.30)
        tr_as = train_model(a_scratch, m_tr_loader, m_va_loader, n_cls, y_tr, epochs=args.epochs, patience=6, lr=3e-4, unimodal_key="audio", seed=seed)
        l_as_te, _ = predict_logits(a_scratch, m_te_loader, unimodal_key="audio")
        seed_runs["audio_scratch"].append(compute_classification_metrics(y_te, _softmax_t(l_as_te, tr_as.temperature), MELD_EMOTIONS))

        # Audio transferred from CREMA-D (if available)
        active_audio = a_scratch
        l_a_va, _ = predict_logits(a_scratch, m_va_loader, unimodal_key="audio")
        l_a_te = l_as_te
        if cremad_state is not None:
            a_trans = AudioExpertNet(a_dim, d_model=args.d_model, num_classes=n_cls, dropout=0.30)
            a_trans.encoder.load_state_dict(cremad_state)
            tr_at = train_model(a_trans, m_tr_loader, m_va_loader, n_cls, y_tr, epochs=args.epochs, patience=6, lr=1.5e-4, unimodal_key="audio", seed=seed)
            l_at_te, _ = predict_logits(a_trans, m_te_loader, unimodal_key="audio")
            l_at_va, _ = predict_logits(a_trans, m_va_loader, unimodal_key="audio")
            seed_runs["audio_cremad_pretrained"].append(compute_classification_metrics(y_te, _softmax_t(l_at_te, tr_at.temperature), MELD_EMOTIONS))
            active_audio, l_a_va, l_a_te = a_trans, l_at_va, l_at_te

        # Text expert on MELD
        t_expert = TextExpertNet(t_dim, d_model=args.d_model, num_classes=n_cls, dropout=0.25)
        tr_t = train_model(t_expert, m_tr_loader, m_va_loader, n_cls, y_tr, epochs=args.epochs, patience=6, lr=3e-4, unimodal_key="text", seed=seed)
        l_t_te, _ = predict_logits(t_expert, m_te_loader, unimodal_key="text")
        l_t_va, _ = predict_logits(t_expert, m_va_loader, unimodal_key="text")
        seed_runs["text_expert"].append(compute_classification_metrics(y_te, _softmax_t(l_t_te, tr_t.temperature), MELD_EMOTIONS))

        # Late weighted fusion on validation logits
        late = LateWeightedFusion(num_modalities=2)
        opt_l = torch.optim.Adam(late.parameters(), lr=0.05)
        va_lt, va_la, va_y_t = torch.tensor(l_t_va), torch.tensor(l_a_va), torch.tensor(y_va, dtype=torch.long)
        for _ in range(150):
            opt_l.zero_grad()
            loss = F.cross_entropy(late([va_lt, va_la]), va_y_t)
            loss.backward()
            opt_l.step()
        with torch.no_grad():
            te_late = late([torch.tensor(l_t_te), torch.tensor(l_a_te)]).numpy()
        seed_runs["late_weighted_fusion"].append(compute_classification_metrics(y_te, _softmax_t(te_late, 1.0), MELD_EMOTIONS))

        # Stage-2 Residual Gated Cross-Attention (experts frozen, ReZero gamma=0 start)
        res_xattn = ResidualGatedCrossAttentionNet(t_expert, active_audio, num_classes=n_cls, num_heads=4, dropout=0.25, freeze_experts=True)
        tr_rx = train_model(res_xattn, m_tr_loader, m_va_loader, n_cls, y_tr, epochs=25, patience=6, lr=5e-4, seed=seed)
        l_rx_te, _ = predict_logits(res_xattn, m_te_loader)
        rx_metrics = compute_classification_metrics(y_te, _softmax_t(l_rx_te, tr_rx.temperature), MELD_EMOTIONS)
        seed_runs["residual_gated_cross_attn"].append(rx_metrics)

        if best_fusion_metrics is None or rx_metrics["macro_f1"] > best_fusion_metrics["macro_f1"]:
            best_fusion_metrics = rx_metrics
            torch.save(
                {
                    "state_dict": res_xattn.state_dict(),
                    "text_dim": t_dim,
                    "audio_dim": a_dim,
                    "d_model": args.d_model,
                    "num_classes": n_cls,
                    "temperature": tr_rx.temperature,
                    "class_names": MELD_EMOTIONS,
                    "audio_scaler_mean": meld_scaler.mean_.tolist(),
                    "audio_scaler_scale": meld_scaler.scale_.tolist(),
                },
                args.out_dir / "residual_gated_cross_attn.pt",
            )

    summary: Dict[str, Any] = {"seeds": args.seeds}
    if "stage1a_cremad_audio_only" in results:
        summary["stage1a_cremad_audio_only"] = results["stage1a_cremad_audio_only"]

    print("\n=== TWO-STAGE MELD RESULTS (MEAN ± STD ACROSS SEEDS) ===")
    for name, runs in seed_runs.items():
        if not runs:
            continue
        accs = [r["accuracy"] for r in runs]
        f1s = [r["macro_f1"] for r in runs]
        wf1s = [r["weighted_f1"] for r in runs]
        eces = [r["ece"] for r in runs]
        summary[name] = {
            "accuracy_mean": round(float(np.mean(accs)), 4),
            "accuracy_std": round(float(np.std(accs)), 4),
            "macro_f1_mean": round(float(np.mean(f1s)), 4),
            "macro_f1_std": round(float(np.std(f1s)), 4),
            "weighted_f1_mean": round(float(np.mean(wf1s)), 4),
            "ece_mean": round(float(np.mean(eces)), 4),
            "runs": runs,
        }
        print(
            f"{name:28s} | Acc={np.mean(accs):.4f}±{np.std(accs):.4f} | "
            f"Macro-F1={np.mean(f1s):.4f}±{np.std(f1s):.4f} | ECE={np.mean(eces):.4f}"
        )

    save_metrics_json(summary, args.out_dir / "two_stage_summary.json")
    if best_fusion_metrics is not None:
        save_confusion_matrix_plot(
            best_fusion_metrics["confusion_matrix"],
            MELD_EMOTIONS,
            "Stage-2 Residual Gated Cross-Attention (MELD Test)",
            args.out_dir / "cm_residual_gated_cross_attn.png",
        )


if __name__ == "__main__":
    main()
