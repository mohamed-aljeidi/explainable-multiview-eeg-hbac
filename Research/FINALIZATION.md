# Finalization — Thesis-Fair Results, Fusion, Calibration & Uncertainty

All computed on the saved out-of-fold (OOF) predictions of the three full-5-fold branches
(EEG, Spectrogram, Tabular), leakage-free. No training. Artifacts in `artifacts/Finalization/`.

## 1. Three evaluation settings (each clearly labeled — for fair paper comparison)

| Model | KL (expanded, 106,800-row weighted) | KL (collapsed-record) | KL (high-vote ≥10) | macro-F1 | AUC | ECE | Brier |
|---|---|---|---|---|---|---|---|
| EEG | 0.695 | 0.569 | **0.2239** | 0.677 | 0.955 | 0.111 | 0.079 |
| Spectrogram | 0.733 | 0.587 | 0.2714 | 0.629 | 0.944 | 0.072 | 0.100 |
| Tabular | 0.916 | 0.816 | 0.5565 | 0.477 | 0.877 | 0.122 | 0.204 |
| **Fusion (nested)** | **0.669** | **0.543** | **0.2134** | 0.672 | 0.958 | 0.117 | 0.076 |

Paper reference: CV 0.225 / public 0.223 / private 0.273 (high-vote setting). Our high-vote fusion
**0.2134 beats it**, and the fusion is best in *all three* settings.

## 2. Fusion — NESTED (leakage-clean) weight tuning

Weights fit **per fold on the other folds only**, applied to the held-out fold:
- **Scalar fusion = 0.2134 high-vote** — identical to the earlier full-OOF-tuned number, i.e. that result is
  **robust, not optimistic / overfit.**
- **Classwise fusion = 0.2138** — per-class weighting does **not** beat scalar here.
- **Branch contribution (scalar weights): EEG 0.72 · Spectrogram 0.28 · Tabular 0.001** — quantifies that the
  ensemble is EEG-led, spectrogram-complemented, and the tabular branch contributes ≈0.
- Per-class branch weights in `classwise_branch_contribution.csv`.

## 3. Calibration (fair / nested)

Temperature fit per-fold on the other folds. Optimal T ≈ 1 and the high-vote KL is unchanged →
**the fusion is already well-calibrated for the KL metric.** (The top-1 ECE 0.117 reflects mild
*under*-confidence on hard-label accuracy, which does not translate into KL miscalibration.)

## 4. Uncertainty modelling

Predicted-distribution entropy vs expert-vote entropy on high-vote samples:
- **Spearman ρ = 0.74** — the model's uncertainty **meaningfully tracks expert disagreement.**
- Figure: `reliability_and_uncertainty.png` (reliability diagram + entropy scatter).

This gives the framework's "how confident is the model" component an evidence-backed result: when experts
disagreed more, the model was more uncertain.

## Artifacts
`artifacts/Finalization/`: `finalization_metrics.csv`, `classwise_branch_contribution.csv`,
`finalization_summary.json`, `reliability_and_uncertainty.png`. Script: `finalize.py` (CPU, on OOF).

## What this completes (framework components)
3 evaluation settings ✅ · nested fusion ✅ · classwise fusion + branch contribution ✅ ·
fair/nested calibration ✅ · uncertainty vs vote-entropy ✅ · calibration metrics (ECE/Brier/reliability) ✅.
Remaining: tabular SHAP (5th XAI type), occlusion-validated XAI, integrated demo.
