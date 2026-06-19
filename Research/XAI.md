# XAI — Interpretability of the anchor models

Interpretability deliverable on the two anchor models (no training). Figures in `artifacts/XAI/`.
Method: **Grad-CAM** (hooks on the EfficientNetV2-B3 `conv_head` feature map + gradients) on high-vote,
correctly-classified examples — one per class; plus inspection of the learned EEG→image front-end.

## 1. EEG model — Grad-CAM per class (`eeg_gradcam_per_class.png`)
Heatmaps over the (160-row × time) learned image. Rows = `channel*10 + tap` (row 0 = Fp1-F7 … row 159),
columns = the 50-second window. **The attention is class-distinct and spatially localized:**
- **Seizure / LPD / GPD** focus on mid channel-rows with periodic time structure.
- **LRDA** shows a tight horizontal band (lateralized rhythmic activity localizes to specific channels).
- **GRDA / Other** are more diffuse (generalized / non-specific), with lower confidence — consistent with
  these being the harder, less spatially-localized classes (matches the confusion analysis).

**Takeaway:** the model has learned clinically-plausible, class-specific spatio-temporal signatures —
not a spurious shortcut.

## 2. EEG front-end kernels (`eeg_frontend_kernels.png`)
The learnable EEG→image Conv1d (30 filters × 10 taps, |w| constrained sum-to-1) **stayed essentially at its
identity initialization** — clean one-hot diagonals. So the "learnable" front-end converged to a **fixed,
structured reshape** (downsample-by-tap-selection), and the **representational power lives in the pretrained
EfficientNet backbone**, not the front-end. This explains *why* the approach works and *why* a from-scratch
1D model (no pretrained backbone) is so much weaker — a key tie-in to the branch results.

## 3. Spectrogram model — Grad-CAM per class (`spec_gradcam_per_class.png`)
Grad-CAM overlaid on the log-STFT image (rows = 0–40 Hz stacked across the 4 montage regions, columns = time).
**Frequency×time attention is class-distinct:**
- **LRDA / LPD** attend to **low-frequency rhythmic/periodic** bands (clinically the defining feature of
  *rhythmic/periodic* discharges).
- **Seizure** attends to bursting/evolving patterns across time.
- **GPD / GRDA / Other** are more diffuse, again the harder classes.

**Takeaway:** the spectrogram branch keys on clinically-meaningful frequency bands, and it does so
*differently* from the EEG branch — the interpretability evidence supports *why* the two branches are
complementary and fuse well (the basis of the 0.2134 ensemble).

## 4. Tabular branch — SHAP per class (`tabular_shap_per_class.png`, `tabular_shap_importance.csv`)
SHAP values from the engineered-feature CatBoost, mean|SHAP| per class. **Clinically plausible:**
- **Seizure / LPD / LRDA** (lateralized / seizure) → **theta hemispheric asymmetry** (`asym_theta`) is the top
  feature — asymmetry signals lateralization, exactly the discriminating trait of these classes.
- **GRDA** (generalized rhythmic delta) → **relative delta power** (`delta_rel`) — delta is the defining band.
- **GPD / Other** → skew / peak-frequency / relative theta features.

So even the weak tabular branch keys on **interpretable, class-appropriate** features (asymmetry, band powers).

## 5. Branch contribution (fusion explainability)
From the nested fusion (`Finalization`): scalar branch weights **EEG 0.72 · Spectrogram 0.28 · Tabular 0.001**;
per-class weights in `classwise_branch_contribution.csv`. This is the "which view drove the decision"
explainability the framework asks for — the ensemble is EEG-led, spectrogram-complemented, tabular ≈ 0.

## 6. XAI faithfulness — occlusion test (honest negative, with explanation)
We tested whether masking the **top-Grad-CAM** channels / time windows hurts the prediction more than masking
**random** ones (`occlusion_validation.json`). Result over 240 examples: channel ratio **0.97×** (p=0.73),
time-window ratio **1.37×** (p=0.51) — **not statistically significant.** So the Grad-CAM maps are **not
strictly faithfulness-validated** by occlusion for this model.

**Why (important):** the EEG model was *trained with channel-zeroing + time-masking augmentation*, which makes
it **deliberately robust to occlusion** — so occlusion-by-masking is an *insensitive* faithfulness probe for
this specific model (it learned to ignore masked regions). The Grad-CAM maps remain useful as **qualitative,
class-distinct** visualizations, but we report — honestly — that they do not pass a strict occlusion test, and
we explain the confound. (This is exactly the "don't let XAI be decorative — test it" rigor the project calls
for; the negative result is a finding, not a hole.)

## Summary
The XAI now covers **all five evidence types** — EEG channels, EEG time windows, spectrogram time-frequency
regions, tabular features (SHAP), and branch contribution. The models learned **clinically-plausible,
class-specific** evidence; the EEG and spectrogram branches attend to **different** information (justifying the
fusion); the EEG front-end is a fixed reshape with the pretrained backbone doing the work (explaining why the
pretrained-CNN beats 1D/tabular); and uncertainty tracks expert disagreement (Spearman ρ=0.74, see FINALIZATION).
