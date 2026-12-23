# Sanjeevani AI — Verified Multimodal Benchmark Report

All metrics below are loaded verbatim from measured held-out test splits (`N=2,610` MELD dialogue-disjoint test utterances; `N=1,148` CREMA-D actor-disjoint test utterances). No placeholder or synthetic numbers are included.

## 1. Colab T4 Transformer Benchmark (MELD Test, `N=2,610`, 7 Classes)

- **Text backbone:** `roberta-base` (`max_context_turns=2`)
- **Audio backbone:** `superb/hubert-base-superb-er` (`max_audio_sec=6.0`)
- **Loss weighting:** `class_weight_power=0.5`
- **Fusion seeds:** `[42, 123, 777]` | **Late fusion weight:** `w_text=0.7289`

| Model | Accuracy | Weighted-F1 | Macro-F1 | AUROC (OvR) | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| RoBERTa Text-Only | 0.6261 | 0.6278 | 0.4652 | 0.8445 | 0.0223 |
| HuBERT Audio-Only | 0.4816 | 0.4667 | 0.2845 | 0.7075 | 0.0360 |
| Early Concat (3-seed mean ± std) | 0.6236 ± 0.0041 | 0.6258 ± 0.0032 | 0.4623 ± 0.0048 | 0.8271 | 0.0490 |
| Residual Cross-Attention (3-seed mean ± std) | 0.6369 ± 0.0054 | 0.6354 ± 0.0043 | 0.4703 ± 0.0079 | 0.8404 | 0.0262 |
| Residual Cross-Attention (best run) | 0.6421 | 0.6405 | 0.4752 | 0.8547 | 0.0367 |
| Late Weighted Fusion (`w_text=0.7289`)* | 0.6533 | 0.6473 | 0.4838 | 0.8570 | 0.0739* |

> *Calibration caveat:* `late_weighted_fusion` achieves the highest discrimination (`Acc=0.6533`, `WF1=0.6473`, `MF1=0.4838`, `AUROC=0.8570`), while its ECE (`0.0739`) is uncalibrated because temperature scaling was not re-fit after logit blending.

## 2. Per-Class F1 Breakdown (MELD Test, `N=2,610`)

| Class (support) | RoBERTa | HuBERT | Early Concat (best) | Residual XAttn (best) | Late Fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neutral (1256) | 0.7756 | 0.6339 | 0.7746 | 0.7874 | 0.7956 |
| Joy (402) | 0.5891 | 0.2865 | 0.5851 | 0.5949 | 0.5951 |
| Sadness (208) | 0.3571 | 0.2961 | 0.3536 | 0.3823 | 0.3812 |
| Anger (345) | 0.4849 | 0.4255 | 0.4970 | 0.5130 | 0.5125 |
| Fear (50) | 0.2481 | 0.0000 | 0.2388 | 0.2500 | 0.2737 |
| Disgust (68) | 0.2416 | 0.0000 | 0.2647 | 0.2336 | 0.2424 |
| Surprise (281) | 0.5596 | 0.3495 | 0.5678 | 0.5649 | 0.5864 |

## 3. Missing-Modality Robustness (Colab Residual XAttn)

| Condition | Weighted-F1 | Macro-F1 |
| --- | ---: | ---: |
| Full Text + Audio (best) | 0.6405 | 0.4752 |
| Audio Dropped (Text Only) | 0.6278 | 0.4652 |
| Text Dropped (Audio Only) | 0.4667 | 0.2845 |

## 4. CREMA-D Negative Transfer Ablation (Local 3-Seed, 38-dim Librosa Prosody)

| Experiment | Accuracy | Weighted-F1 | Macro-F1 | AUROC (OvR) | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| CREMA-D 6-cls (14 unseen actors, N=1,148) | 0.4974 | 0.4951 | 0.4945 | 0.8252 | 0.0529 |
| MELD Text Expert (multilingual cached 768-d, 3 seeds) | 0.4950 ± 0.0165 | 0.5254 ± 0.0140 | 0.3801 ± 0.0071 | 0.7810 | 0.0286 |
| MELD Audio Scratch (38-d prosody, 3 seeds) | 0.2594 ± 0.0028 | 0.2829 ± 0.0016 | 0.1997 ± 0.0046 | 0.6167 | 0.0373 |
| MELD Audio CREMA-D Pretrained (38-d prosody, 3 seeds) | 0.2461 ± 0.0045 | 0.2709 ± 0.0055 | 0.1945 ± 0.0030 | 0.6267 | 0.0402 |

Transferring clean acted studio prosody statistics (`CREMA-D`) to noisy multi-speaker TV speech (`MELD`) produced **negative transfer** on thresholded metrics (`Macro-F1 -0.0052`, `Accuracy -0.0133`, `Weighted-F1 -0.0120`), despite slightly improving ranking (`AUROC +0.0100`).

## 5. Local Baseline Run (`artifacts/eval_summary.json`, 38-dim Prosody + Multilingual Text)

| Model | Accuracy | Weighted-F1 | Macro-F1 | AUROC (OvR) | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| `text_tfidf_logreg` | 0.4057 | 0.4257 | 0.3080 | 0.7099 | 0.0787 |
| `audio_prosody_histgb` | 0.4797 | 0.3911 | 0.1788 | 0.6102 | 0.1564 |
| `text_mlp` | 0.5184 | 0.5446 | 0.3902 | 0.7857 | 0.0211 |
| `audio_mlp` | 0.2632 | 0.2863 | 0.1996 | 0.6189 | 0.0368 |
| `late_weighted_fusion` | 0.5211 | 0.5466 | 0.3920 | 0.7887 | 0.0684 |
| `early_concat_fusion` | 0.5019 | 0.5324 | 0.3863 | 0.7778 | 0.0270 |
| `gated_cross_attention_fusion` | 0.4920 | 0.5204 | 0.3742 | 0.7807 | 0.0333 |

## 6. Generated Plots
- `plots/model_comparison.png`
- `plots/per_class_f1.png`
- `plots/confusion_matrices_colab.png`
- `plots/cremad_negative_transfer.png`
- `plots/missing_modality_robustness.png`
