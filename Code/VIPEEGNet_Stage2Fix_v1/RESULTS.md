# VIPEEGNet Replication — Results (VIPEEGNet_Stage2Fix_v1)

**Goal:** reproduce VIPEEGNet (EEG-only, EfficientNetV2-B3) on HMS. Paper 5-fold CV **KL ≈ 0.225**
(Kaggle public 0.223 / private 0.273).

## Setup
- Framework: PyTorch 2.8.0+cu128, timm 1.0.27, device `cuda`
- Backbone: `tf_efficientnetv2_b3.in1k` (ImageNet pretrained)
- CV: patient-grouped 5-fold (`FOLD_SOURCE=locked`), folds run: [0, 1, 2, 3, 4]
- Two-stage: stage1 15 ep (warmup 5, lr 0.0001->0.001->1e-05); stage2 5 ep on >= 10-vote (lr 0.0003->0.0003)
- Batch 16, AdamW wd 0.0001, dropout 0.5, AMP=True
- SMOKE_TEST=False

## OOF results
| metric | value |
|---|---|
| KL (expanded, 106,800-row weighted) | **0.6954** |
| KL (collapsed, per-record) | **0.5687** |
| KL (high-vote >= 10) | **0.2239** |
| macro F1 | 0.6457 |
| balanced acc | 0.6266 |
| records / high-vote | 20183 / 6350 |

### Per-fold best val KL
| fold | best val_kl |
|---|---|
| 0 | 0.2466 |
| 1 | 0.2114 |
| 2 | 0.2217 |
| 3 | 0.2228 |
| 4 | 0.2194 |

## Artifacts
- `artifacts/VIPEEGNet_Stage2Fix_v1/oof_predictions.parquet`
- `artifacts/VIPEEGNet_Stage2Fix_v1/metrics_summary.csv`, `per_class_metrics.csv`
- `artifacts/VIPEEGNet_Stage2Fix_v1/history_fold*.csv`
- `artifacts/VIPEEGNet_Stage2Fix_v1/figures/confusion_matrix.png`
- `Checkpoints/VIPEEGNet_Stage2Fix_v1/fold*_best.pt`

---

## Interpretation (final)

**Replication achieved.** OOF high-vote KL = **0.2239** vs the paper's **0.225** — matched (marginally under). This is the EEG-only VIPEEGNet (EfficientNetV2-B3, ~12.94M params) reproduced in PyTorch on the locked patient-grouped 5-fold split.

### How the gap from 0.30 was closed
Earlier faithful PyTorch runs plateaued at **high-vote KL ≈ 0.30**. We isolated the cause by running the **authors' verbatim TF/Keras notebook** on the *same* fold-0, *same* EEG cache, *same* `kaggle_kl` (`Code/VIPEEGNet_Authors_TF_fold0/`): it scored **0.2467** — proving the gap was in our training, not the data/split/metric.

The decisive clue: **stage 1 matched across both frameworks (~0.30 high-vote)**, which exonerated the pretrained-weights theory. All the paper-level gain came from **stage 2**, and the bug was the **checkpoint-selection metric**:

- Our stage-2 model was being selected on the **full-valid (collapsed) KL**, which *always* worsens during high-vote fine-tuning (collapsed 0.50 → 0.57 — the authors' TF shows the identical trade). So the stage-2 model was silently discarded and the final OOF fell back to the stage-1 model (~0.30).
- **Fix:** monitor stage-2 on the **high-vote valid subset** (as the authors do) and ship the stage-2 model. Fold-0 immediately went 0.3019 → **0.2466**, matching TF's 0.2467.

### Stage-2 effect
Stage-2 fine-tuning **trades collapsed accuracy for high-consensus accuracy** — exactly the right trade, since the Kaggle/paper metric is scored on high-vote (≥10) samples. Collapsed KL rises (~0.50→0.57) while high-vote KL falls (~0.30→0.22–0.25) on every fold.

### Which folds lagged
Fold-0 was hardest (best OOF high-vote ≈ 0.247); folds 1–4 landed ≈ 0.211–0.223. The 5-fold OOF average pulls to **0.2239**. Weakest class is **LRDA** (f1 ≈ 0.43); strongest are **Other** (recall 0.92) and **Seizure** (precision 0.94, but recall only 0.37 — the model is conservative about calling seizure).

### Next phase — extend to beat the public/private numbers
The replication is faithful, so further gains should be *separate, documented* experiments (deviating from the paper recipe is now fair game):
- Larger batch + scaled LR (also fixes the ~50% GPU-utilisation data-starvation at bs16/num_workers=0).
- Test-time augmentation / multi-window averaging; per-fold checkpoint ensembling.
- Longer / cosine-restart stage-2; tune the high-vote threshold.
- EEG + spectrogram fusion (other HMS SOTA notebooks) to push toward the leaderboard.
