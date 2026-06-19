# An Explainable Multi-View Fusion Framework for Harmful Brain Activity Classification

Classifying six classes of harmful brain activity (HBA) — **Seizure, LPD, GPD, LRDA, GRDA, Other** — from EEG, by fusing three complementary views and learning directly from the **expert-vote distribution** rather than a single hard label.

> Graduation thesis project. Task: the HMS Harmful Brain Activity Classification benchmark. Metric: KL divergence on high-vote consensus records (lower is better).

## Highlights

- **Three complementary views** of each 50-second EEG window:
  1. **Learned EEG→image** — a trainable waveform-to-image front end + **EfficientNetV2-B3** (the "VIPEEGNet" branch).
  2. **STFT spectrogram** — read by **EfficientNetV2** and **ConvNeXt-Tiny**.
  3. **525 hand-crafted features** + **CatBoost**.
- **Soft-label learning** to the expert-vote distribution via **KL divergence**, with a **two-stage** schedule that fine-tunes on the high-vote consensus subset.
- **Calibrated, weight-tuned late fusion** of out-of-fold probabilities + **test-time augmentation**.
- **Explainability** (Grad-CAM + SHAP) and an **uncertainty** analysis whose entropy tracks expert disagreement.

## Results (high-vote KL, lower is better)

| Model | High-vote KL |
|---|---|
| EEG→image (EfficientNetV2-B3) | 0.2239 |
| Spectrogram (EfficientNetV2) | 0.2714 |
| Spectrogram (ConvNeXt-Tiny) | 0.4784 |
| Tabular (CatBoost) | 0.5565 |
| EEG + Spectrogram late fusion | 0.2134 |
| **+ Test-time augmentation (final)** | **0.2119** |

Final model: **high-vote KL 0.2119**, **macro-F1 0.674**, **macro-AUC 0.959**, uncertainty–disagreement **Spearman ρ = 0.74**. Beats a faithfully replicated single-view baseline (0.225). Evaluated under **strict patient-wise locked 5-fold cross-validation** with leakage-clean, out-of-fold fusion tuning.

## Repository structure

```
Code/        # experiment notebooks, one folder per model/ablation (+ RESULTS.md each)
  EDA/                     # exploratory data analysis
  VIPEEGNet_*/             # learned EEG→image branch + replications
  Spectrogram_*/ SpecConvNeXt_*/ KaggleSpec_*/   # spectrogram branches
  Tabular_v1/              # hand-crafted features + CatBoost
  ablations/               # one-factor ablation studies
Research/    # XAI scripts, finalization/demo scripts, planning & results notes
artifacts/   # figures (PNG) + out-of-fold prediction tables (parquet)
```

## Data

The **HMS Harmful Brain Activity Classification** dataset is **not included** (medical data; redistribution is restricted by the dataset terms). Download it from the official HMS / Kaggle source and place it under `data/`. Preprocessing produces a common `16 × 10,000` tensor (16 bipolar channels, 200 Hz, 50 s; band-pass 0.5–45 Hz, ±1024 µV clip, scaled 0–255).

Model weights, checkpoints, caches, and large intermediate arrays are also excluded from version control (see `.gitignore`).

## Method (summary)

`Raw EEG → shared preprocessing → 3 branches (learned image / spectrogram / features) → KL training with two-stage high-vote fine-tuning → temperature-calibrated, weight-tuned late fusion of OOF probabilities → TTA → 6-class distribution → Grad-CAM/SHAP + entropy-based uncertainty.`

## Acknowledgements

Inspired in part by the vision-inspired pre-trained HBA framework of Sun et al.; built on EfficientNetV2 (Tan & Le), ConvNeXt (Liu et al.), and CatBoost (Prokhorenkova et al.).
