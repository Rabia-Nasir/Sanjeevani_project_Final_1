"""
Train & benchmark unimodal baselines vs. Early, Late, and Gated Cross-Attention Fusion
on cached Text + Audio feature arrays (.npz), saving real metrics & confusion matrices.

Usage:
    python scripts/train_and_eval.py --data-dir data/meld --out-dir artifacts
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from sanjeevani.data.meld_loader import MELD_EMOTIONS, MultimodalFeatureDataset
from sanjeevani.evaluation.metrics import (
    compute_classification_metrics,
    save_confusion_matrix_plot,
    save_metrics_json,
)
from sanjeevani.models.baselines import AudioProsodyBaseline, TextTfidfBaseline, UnimodalMLP
from sanjeevani.models.fusion import (
    EarlyConcatFusionNet,
    GatedCrossAttentionFusionNet,
    LateWeightedFusion,
)
from sanjeevani.training.trainer import predict_logits, set_seed, train_model
from sklearn.preprocessing import StandardScaler


def _load_npz(path: Path) -> Dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def _softmax_temp(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    t = torch.tensor(logits / max(1e-3, temp), dtype=torch.float32)
    return F.softmax(t, dim=-1).numpy()


def run_benchmark(data_dir: Path, out_dir: Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
    set_seed(int(cfg["seed"]))
    tr = _load_npz(data_dir / "features_train.npz")
    va = _load_npz(data_dir / "features_dev.npz")
    te = _load_npz(data_dir / "features_test.npz")

    y_tr, y_va, y_te = tr["labels"], va["labels"], te["labels"]
    num_classes = int(max(y_tr.max(), y_va.max(), y_te.max()) + 1)
    class_names = MELD_EMOTIONS[:num_classes] if num_classes <= len(MELD_EMOTIONS) else [str(i) for i in range(num_classes)]

    # Fit scaler strictly on training split audio features (zero dev/test leakage)
    audio_scaler = StandardScaler()
    a_tr = audio_scaler.fit_transform(tr["audio_features"]).astype(np.float32)
    a_va = audio_scaler.transform(va["audio_features"]).astype(np.float32)
    a_te = audio_scaler.transform(te["audio_features"]).astype(np.float32)

    train_ds = MultimodalFeatureDataset(tr["text_features"], a_tr, y_tr, text_mask=tr["text_mask"], audio_mask=tr["audio_mask"])
    val_ds = MultimodalFeatureDataset(va["text_features"], a_va, y_va, text_mask=va["text_mask"], audio_mask=va["audio_mask"])
    test_ds = MultimodalFeatureDataset(te["text_features"], a_te, y_te, text_mask=te["text_mask"], audio_mask=te["audio_mask"])

    bs = int(cfg["training"]["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False)

    t_dim = tr["text_features"].shape[1]
    a_dim = tr["audio_features"].shape[1]
    t_cfg = cfg["training"]
    f_cfg = cfg["fusion"]

    results: Dict[str, Any] = {}

    # 1. Baseline: TF-IDF + LogisticRegression
    if "texts" in tr and any(str(x).strip() for x in tr["texts"]):
        tfidf_bl = TextTfidfBaseline().fit([str(x) for x in tr["texts"]], y_tr)
        p_tfidf = tfidf_bl.predict_proba([str(x) for x in te["texts"]])
        results["text_tfidf_logreg"] = compute_classification_metrics(y_te, p_tfidf, class_names)

    # 2. Baseline: Audio Prosody + HistGradientBoosting
    prosody_bl = AudioProsodyBaseline(random_state=int(cfg["seed"])).fit(tr["prosody_features"], y_tr)
    p_pros = prosody_bl.predict_proba(te["prosody_features"])
    results["audio_prosody_histgb"] = compute_classification_metrics(y_te, p_pros, class_names)

    # 3. Unimodal Text MLP
    text_mlp = UnimodalMLP(t_dim, num_classes, hidden_dim=f_cfg["d_model"], dropout=f_cfg["dropout"])
    tr_text = train_model(
        text_mlp, train_loader, val_loader, num_classes, y_tr,
        epochs=t_cfg["epochs"], patience=t_cfg["patience"], lr=t_cfg["lr"],
        weight_decay=t_cfg["weight_decay"], unimodal_key="text", seed=cfg["seed"],
    )
    te_logits_t, _ = predict_logits(text_mlp, test_loader, unimodal_key="text")
    va_logits_t, _ = predict_logits(text_mlp, val_loader, unimodal_key="text")
    results["text_mlp"] = compute_classification_metrics(y_te, _softmax_temp(te_logits_t, tr_text.temperature), class_names)

    # 4. Unimodal Audio MLP
    audio_mlp = UnimodalMLP(a_dim, num_classes, hidden_dim=f_cfg["d_model"], dropout=f_cfg["dropout"])
    tr_audio = train_model(
        audio_mlp, train_loader, val_loader, num_classes, y_tr,
        epochs=t_cfg["epochs"], patience=t_cfg["patience"], lr=t_cfg["lr"],
        weight_decay=t_cfg["weight_decay"], unimodal_key="audio", seed=cfg["seed"],
    )
    te_logits_a, _ = predict_logits(audio_mlp, test_loader, unimodal_key="audio")
    va_logits_a, _ = predict_logits(audio_mlp, val_loader, unimodal_key="audio")
    results["audio_mlp"] = compute_classification_metrics(y_te, _softmax_temp(te_logits_a, tr_audio.temperature), class_names)

    # 5. Late Weighted Fusion (learned on validation logits)
    late_model = LateWeightedFusion(num_modalities=2)
    opt_late = torch.optim.Adam(late_model.parameters(), lr=0.05)
    va_lt = torch.tensor(va_logits_t, dtype=torch.float32)
    va_la = torch.tensor(va_logits_a, dtype=torch.float32)
    va_y_t = torch.tensor(y_va, dtype=torch.long)
    for _ in range(150):
        opt_late.zero_grad()
        loss = F.cross_entropy(late_model([va_lt, va_la]), va_y_t)
        loss.backward()
        opt_late.step()
    with torch.no_grad():
        te_late_logits = late_model([torch.tensor(te_logits_t), torch.tensor(te_logits_a)]).numpy()
    results["late_weighted_fusion"] = compute_classification_metrics(y_te, _softmax_temp(te_late_logits, 1.0), class_names)

    # 6. Early Concatenation Fusion
    early_model = EarlyConcatFusionNet(t_dim, a_dim, num_classes, d_model=f_cfg["d_model"], dropout=f_cfg["dropout"])
    tr_early = train_model(
        early_model, train_loader, val_loader, num_classes, y_tr,
        epochs=t_cfg["epochs"], patience=t_cfg["patience"], lr=t_cfg["lr"],
        weight_decay=t_cfg["weight_decay"], seed=cfg["seed"],
    )
    te_logits_early, _ = predict_logits(early_model, test_loader)
    results["early_concat_fusion"] = compute_classification_metrics(y_te, _softmax_temp(te_logits_early, tr_early.temperature), class_names)

    # 7. Proposed: Gated Cross-Attention Fusion
    xattn_model = GatedCrossAttentionFusionNet(
        text_dim=t_dim,
        audio_dim=a_dim,
        num_classes=num_classes,
        bio_dim=int(f_cfg.get("biosignal_dim", 0)),
        d_model=f_cfg["d_model"],
        num_heads=f_cfg["num_heads"],
        dropout=f_cfg["dropout"],
        modality_dropout=f_cfg["modality_dropout"],
    )
    tr_xattn = train_model(
        xattn_model, train_loader, val_loader, num_classes, y_tr,
        epochs=t_cfg["epochs"], patience=t_cfg["patience"], lr=t_cfg["lr"],
        weight_decay=t_cfg["weight_decay"], seed=cfg["seed"],
    )
    te_logits_xattn, _ = predict_logits(xattn_model, test_loader)
    results["gated_cross_attention_fusion"] = compute_classification_metrics(
        y_te, _softmax_temp(te_logits_xattn, tr_xattn.temperature), class_names
    )
    results["gated_cross_attention_fusion"]["temperature"] = tr_xattn.temperature
    results["gated_cross_attention_fusion"]["best_val_macro_f1"] = tr_xattn.best_val_macro_f1

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": xattn_model.state_dict(),
            "text_dim": t_dim,
            "audio_dim": a_dim,
            "num_classes": num_classes,
            "temperature": tr_xattn.temperature,
            "class_names": class_names,
            "audio_scaler_mean": audio_scaler.mean_.tolist(),
            "audio_scaler_scale": audio_scaler.scale_.tolist(),
            "config": cfg,
        },
        out_dir / "gated_cross_attn.pt",
    )
    save_metrics_json(results, out_dir / "eval_summary.json")
    save_confusion_matrix_plot(
        results["gated_cross_attention_fusion"]["confusion_matrix"],
        class_names,
        "Gated Cross-Attention Fusion (Test Split)",
        out_dir / "cm_gated_cross_attention.png",
    )

    print("\n=== REAL EVALUATION RESULTS (TEST SPLIT) ===")
    for name, m in results.items():
        print(f"{name:32s} | Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | ECE={m['ece']:.4f}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Text+Audio Multimodal Fusion models.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/meld"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--config", type=Path, default=Path("configs/multimodal_text_audio.yaml"))
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    run_benchmark(args.data_dir, args.out_dir, cfg)


if __name__ == "__main__":
    main()
