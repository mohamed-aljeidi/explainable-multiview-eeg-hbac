# VIPEEGNet Replication — Results (Spectrogram_v1)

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
| KL (expanded, 106,800-row weighted) | **0.7333** |
| KL (collapsed, per-record) | **0.5869** |
| KL (high-vote >= 10) | **0.2714** |
| macro F1 | 0.6297 |
| balanced acc | 0.5985 |
| records / high-vote | 20183 / 6350 |

### Per-fold best val KL
| fold | best val_kl |
|---|---|
| 0 | 0.2899 |
| 1 | 0.2430 |
| 2 | 0.2876 |
| 3 | 0.2737 |
| 4 | 0.2643 |

## Artifacts
- `artifacts/Spectrogram_v1/oof_predictions.parquet`
- `artifacts/Spectrogram_v1/metrics_summary.csv`, `per_class_metrics.csv`
- `artifacts/Spectrogram_v1/history_fold*.csv`
- `artifacts/Spectrogram_v1/figures/confusion_matrix.png`
- `Checkpoints/Spectrogram_v1/fold*_best.pt`

## Notes / interpretation
_(fill in after the run: how close to 0.225, which folds lagged, stage-2 effect, ideas to improve)_
