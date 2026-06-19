# VIPEEGNet Replication — Results (VIPEEGNet_Replication_v1)

**Goal:** reproduce VIPEEGNet (EEG-only, EfficientNetV2-B3) on HMS. Paper 5-fold CV **KL ≈ 0.225**
(Kaggle public 0.223 / private 0.273).

## Setup
- Framework: PyTorch 2.8.0+cu128, timm 1.0.27, device `cuda`
- Backbone: `tf_efficientnetv2_b3.in1k` (ImageNet pretrained)
- CV: patient-grouped 5-fold (`FOLD_SOURCE=locked`), folds run: [0]
- Two-stage: stage1 30 ep (warmup 5, lr 0.0001->0.001->1e-05); stage2 4 ep on >= 10-vote (lr 5e-05->1e-06)
- Batch 16, AdamW wd 0.0001, dropout 0.5, AMP=True
- SMOKE_TEST=False

## OOF results
| metric | value |
|---|---|
| KL (expanded, 106,800-row weighted) | **0.6499** |
| KL (collapsed, per-record) | **0.4898** |
| KL (high-vote >= 10) | **0.3026** |
| macro F1 | 0.7005 |
| balanced acc | 0.6773 |
| records / high-vote | 3803 / 1161 |

### Per-fold best val KL
| fold | best val_kl |
|---|---|
| 0 | 0.4898 |

## Artifacts
- `artifacts/VIPEEGNet_Replication_v1/oof_predictions.parquet`
- `artifacts/VIPEEGNet_Replication_v1/metrics_summary.csv`, `per_class_metrics.csv`
- `artifacts/VIPEEGNet_Replication_v1/history_fold*.csv`
- `artifacts/VIPEEGNet_Replication_v1/figures/confusion_matrix.png`
- `Checkpoints/VIPEEGNet_Replication_v1/fold*_best.pt`

## Notes / interpretation
_(fill in after the run: how close to 0.225, which folds lagged, stage-2 effect, ideas to improve)_
