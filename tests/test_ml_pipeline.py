"""
Unit & Integration Tests for the Text + Audio (+ Biosignal-ready) ML Pipeline.
Verifies:
1. Leakage-free group splitting assertions
2. Audio prosody 38-dim feature extraction & F0 cycle jitter calculation
3. GatedCrossAttentionFusionNet forward/backward/gradient flow (2-modality & 3-modality)
4. Training loop convergence & temperature calibration on separable synthetic multimodal data
5. Evaluation metrics (Macro-F1, AUROC, ECE, confusion matrix)
"""

from pathlib import Path
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from sanjeevani.data.meld_loader import MultimodalFeatureDataset
from sanjeevani.data.splits import assert_disjoint_groups, group_train_val_test_split
from sanjeevani.evaluation.metrics import compute_classification_metrics, compute_ece
from sanjeevani.features.audio_features import PROSODY_FEATURE_NAMES, extract_prosody_features
from sanjeevani.models.baselines import AudioProsodyBaseline, TextTfidfBaseline
from sanjeevani.models.fusion import EarlyConcatFusionNet, GatedCrossAttentionFusionNet, LateWeightedFusion
from sanjeevani.models.two_stage import AudioExpertNet, ResidualGatedCrossAttentionNet, TextExpertNet
from sanjeevani.training.trainer import predict_logits, set_seed, train_model


def test_group_split_disjointness_and_leakage_guard():
    records = [
        {"id": i, "dialogue_id": f"dlg_{i // 3}", "label": i % 3}
        for i in range(60)
    ]
    tr, va, te = group_train_val_test_split(records, group_key="dialogue_id", val_size=0.2, test_size=0.2, seed=42)
    assert len(tr) + len(va) + len(te) == 60
    assert_disjoint_groups(
        [r["dialogue_id"] for r in tr],
        [r["dialogue_id"] for r in va],
        [r["dialogue_id"] for r in te],
    )

    with pytest.raises(AssertionError):
        assert_disjoint_groups(["d1", "d2"], ["d2", "d3"], ["d4"])


def test_prosody_feature_vector_shape_and_values():
    sr = 16000
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
    y = (0.12 * np.sin(2 * np.pi * 180.0 * t) + 0.01 * np.random.RandomState(0).randn(len(t))).astype(np.float32)

    summary, vec = extract_prosody_features(y, sr=sr)
    assert vec.shape == (len(PROSODY_FEATURE_NAMES),)
    assert vec.shape == (38,)
    assert np.all(np.isfinite(vec))
    assert 160.0 < summary["f0_mean_hz"] < 200.0
    assert "f0_cycle_jitter" in summary and "rms_flux_proxy" in summary


def test_fusion_models_forward_backward_2mod_and_3mod():
    set_seed(42)
    bsz, t_dim, a_dim, b_dim, n_cls = 8, 64, 38, 16, 4
    xt = torch.randn(bsz, t_dim)
    xa = torch.randn(bsz, a_dim)
    xb = torch.randn(bsz, b_dim)
    y = torch.randint(0, n_cls, (bsz,))

    # 2-modality (Text + Audio)
    m2 = GatedCrossAttentionFusionNet(t_dim, a_dim, n_cls, bio_dim=0, d_model=32, num_heads=4)
    logits2, aux2 = m2(xt, xa)
    assert logits2.shape == (bsz, n_cls)
    assert aux2["gates"].shape == (bsz, 2)
    assert torch.allclose(aux2["gates"].sum(dim=-1), torch.ones(bsz), atol=1e-5)

    loss2 = torch.nn.functional.cross_entropy(logits2, y)
    loss2.backward()
    assert all(p.grad is not None for p in m2.parameters() if p.requires_grad)

    # 3-modality (Text + Audio + Biosignal Phase 2 slot), including missing-modality masking
    m3 = GatedCrossAttentionFusionNet(t_dim, a_dim, n_cls, bio_dim=b_dim, d_model=32, num_heads=4)
    a_mask = torch.tensor([True, False, True, True, False, True, True, True])
    b_mask = torch.tensor([True, True, False, True, True, False, True, False])
    logits3, aux3 = m3(xt, xa, bio=xb, audio_mask=a_mask, bio_mask=b_mask)
    assert logits3.shape == (bsz, n_cls)
    assert aux3["gates"].shape == (bsz, 3)
    assert torch.all(aux3["gates"][~a_mask, 1] < 1e-4)
    assert torch.all(aux3["gates"][~b_mask, 2] < 1e-4)

    # EarlyConcatFusionNet & LateWeightedFusion sanity
    early = EarlyConcatFusionNet(t_dim, a_dim, n_cls, d_model=32)
    le, _ = early(xt, xa)
    assert le.shape == (bsz, n_cls)
    late = LateWeightedFusion(num_modalities=2)
    ll = late([logits2.detach(), le.detach()])
    assert ll.shape == (bsz, n_cls)


def test_training_pipeline_converges_and_evaluates():
    set_seed(7)
    rng = np.random.RandomState(7)
    n_tr, n_va, n_te = 120, 40, 40
    n_cls = 3
    t_dim, a_dim = 24, 16

    def _make_split(n):
        y = rng.randint(0, n_cls, size=n)
        xt = rng.randn(n, t_dim).astype(np.float32) * 0.4
        xa = rng.randn(n, a_dim).astype(np.float32) * 0.4
        for c in range(n_cls):
            xt[y == c, c * 4 : (c + 1) * 4] += 2.0
            xa[y == c, c * 4 : (c + 1) * 4] += 2.0
        return xt, xa, y

    xt_tr, xa_tr, y_tr = _make_split(n_tr)
    xt_va, xa_va, y_va = _make_split(n_va)
    xt_te, xa_te, y_te = _make_split(n_te)

    tr_loader = DataLoader(MultimodalFeatureDataset(xt_tr, xa_tr, y_tr), batch_size=16, shuffle=True)
    va_loader = DataLoader(MultimodalFeatureDataset(xt_va, xa_va, y_va), batch_size=16, shuffle=False)
    te_loader = DataLoader(MultimodalFeatureDataset(xt_te, xa_te, y_te), batch_size=16, shuffle=False)

    model = GatedCrossAttentionFusionNet(t_dim, a_dim, n_cls, d_model=32, num_heads=4, dropout=0.1, modality_dropout=0.1)
    res = train_model(model, tr_loader, va_loader, n_cls, y_tr, epochs=15, patience=5, lr=1e-2, seed=7)
    assert res.best_val_macro_f1 > 0.85
    assert 0.05 <= res.temperature <= 10.0

    te_logits, _ = predict_logits(model, te_loader)
    probs = torch.softmax(torch.tensor(te_logits) / res.temperature, dim=-1).numpy()
    metrics = compute_classification_metrics(y_te, probs, ["c0", "c1", "c2"])
    assert metrics["accuracy"] > 0.85
    assert metrics["macro_f1"] > 0.85
    assert metrics["auroc_ovr"] is not None and metrics["auroc_ovr"] > 0.90
    assert 0.0 <= compute_ece(y_te, probs) <= 1.0


def test_sklearn_baselines_run_cleanly():
    texts = ["happy good relief", "scared pain chemo", "angry shouting fight"] * 12
    y = np.array([0, 1, 2] * 12)
    tfidf = TextTfidfBaseline(max_features=100).fit(texts, y)
    p1 = tfidf.predict_proba(texts[:3])
    assert p1.shape == (3, 3)

    x_aud = np.random.RandomState(0).randn(36, 38).astype(np.float32)
    aud_bl = AudioProsodyBaseline(random_state=0).fit(x_aud, y)
    p2 = aud_bl.predict_proba(x_aud[:3])
    assert p2.shape == (3, 3)


def test_two_stage_residual_cross_attention():
    set_seed(42)
    bsz, t_dim, a_dim, b_dim, d_model, n_cls = 6, 32, 38, 12, 32, 7
    xt = torch.randn(bsz, t_dim)
    xa = torch.randn(bsz, a_dim)
    xb = torch.randn(bsz, b_dim)
    y = torch.randint(0, n_cls, (bsz,))

    t_exp = TextExpertNet(t_dim, d_model=d_model, num_classes=n_cls)
    a_exp = AudioExpertNet(a_dim, d_model=d_model, num_classes=n_cls)
    model = ResidualGatedCrossAttentionNet(t_exp, a_exp, num_classes=n_cls, num_heads=4, bio_dim=b_dim, freeze_experts=True)

    # Experts frozen
    assert all(not p.requires_grad for p in model.text_expert.parameters())
    assert all(not p.requires_grad for p in model.audio_expert.parameters())
    # ReZero gamma starts at 0
    assert float(model.gamma_attn.item()) == 0.0

    logits, aux = model(xt, xa, bio=xb)
    assert logits.shape == (bsz, n_cls)
    assert aux["gates"].shape == (bsz, 3)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    assert model.gamma_attn.grad is not None
    assert model.alpha_audio.grad is not None
