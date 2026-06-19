# HMS Project Plan v2 — Multi-Branch Ensemble + Anchored Ablation Study

**Design principle (user directive):** the two models that beat the paper are **ANCHORS** — locked,
never modified. Every ablation **orbits** them. Each branch ships **its best model + 5 ablations**
(the 5 are alternatives, *not* the best). Fusion ablations orbit the anchor fusion.

---

## 0. Anchors (LOCKED — full 5-fold OOF, beat the paper)
| ID | Model | OOF high-vote KL |
|----|-------|------------------|
| **E\*** | EEG VIPEEGNet (waveform→learned image→EffNetV2-B3) | **0.2239** |
| **S\*** | STFT spectrogram (EEG→log-STFT→EffNetV2-B3) | **0.2714** |
| **F\*** | **E\* + S\* late fusion (0.7/0.3)** — THE BASE ANCHOR | **0.2134** |

Paper reference: CV 0.225 / public 0.223 / private 0.273. All work uses the **locked patient 5-fold**,
**OOF**, leakage-free. Primary metric = **OOF high-vote (≥10) KL**.

---

## 1. Branches to build (new)
- **1D raw** (WaveNet / ResNet1D-GRU) — orthogonal architecture on the raw waveform → diversity pillar.
- **Tabular** (engineered features → CatBoost/LGBM/XGBoost) — classic HMS ensemble member (cheap, CPU).
- **XAI** — interpretability deliverable on the anchor models (NOT an ensemble model).
- **Final ensemble** — combine all branches; report best.

---

## 2. Per-branch ablation matrix (best + 5 each)  — ✅ = already have data, ⬜ = to run

### Branch EEG (best = E\* 0.2239)
1. ✅ EEG-ab1 — **stage-1 only** (drop stage-2 fine-tune): isolates the two-stage trick (~0.30; we have this).
2. ✅ EEG-ab2 — **EB-denoise loss** (κ=5): label-reliability target (0.307, done — negative).
3. ⬜ EEG-ab3 — **backbone swap** (ConvNeXt-T or EffNetV2-S) at fixed recipe.
4. ⬜ EEG-ab4 — **augmentation off** (no hemisphere-swap / masking): augmentation value.
5. ⬜ EEG-ab5 — **no ImageNet pretrain** (random init): pretraining value.

### Branch Spectrogram (best = S\* 0.2714)
1. ✅ SP-ab1 — **Kaggle provided spectrogram** input instead of STFT (0.389, done — input-source ablation).
2. ⬜ SP-ab2 — **STFT resolution** (n_fft=256/hop=25 vs 512/50): time–freq resolution.
3. ⬜ SP-ab3 — **backbone swap**.
4. ⬜ SP-ab4 — **layout** (in_chans=16 channels vs 4×4 grid image).
5. ⬜ SP-ab5 — **stage-1 only**.

### Branch 1D raw (best = TBD; pick winner of WaveNet vs ResNet1D-GRU)
1. ⬜ 1D-ab1 — the **non-winning architecture** of the two.
2. ⬜ 1D-ab2 — **depth/width** variant.
3. ⬜ 1D-ab3 — **stage-1 only**.
4. ⬜ 1D-ab4 — **augmentation off**.
5. ⬜ 1D-ab5 — **recurrence ablation** (GRU vs none / bidirectional).

### Branch Tabular (best = TBD; features → GBM)
1. ⬜ TB-ab1 — **CatBoost vs LGBM vs XGBoost** (non-winners as ablations).
2. ⬜ TB-ab2 — **feature subset** (spectral band-power only).
3. ⬜ TB-ab3 — **+ connectivity / asymmetry features**.
4. ⬜ TB-ab4 — **high-vote sample weighting** on/off.
5. ⬜ TB-ab5 — **tree depth / regularization** setting.

---

## 3. Fusion ablation matrix (orbit anchor F\* = 0.2134)
1. ⬜ FU-ab1 — **equal-weight** vs **OOF-tuned-weight** late blend.
2. ✅ FU-ab2 — **intermediate (feature-concat) fusion** — multi-scale joint model (0.2578, done; shows joint hurts).
3. ⬜ FU-ab3 — **early fusion** (input-level concat of representations).
4. ⬜ FU-ab4 — **stacked meta-learner** (logistic-reg / GBM on OOF predictions, per-fold CV → leakage-clean).
5. ⬜ FU-ab5 — **N-way ensemble** adding 1D and/or tabular to E\*+S\*.
- **Final:** best ensemble across all branches (reported number).

---

## 4. XAI deliverable (on anchor models — ~0 training)
- **Grad-CAM** on the spectrogram branch → which time–frequency bands drive each of the 6 classes.
- **Saliency / Integrated Gradients** on the EEG branch → which channels & time windows matter.
- **Learned front-end inspection** → what the EEG→image Conv1d kernels became.
- **Confusable-class case studies** (LRDA/GRDA, LPD/GPD) + per-class error analysis on OOF.
- Output: a figure set + short interpretation, ties to the clinical story.

---

## 5. Compute strategy (IMPORTANT — credit-aware)
- **Ablations run on the fold-0 gate** (~12 min each) for *relative* comparison — standard practice; we
  do NOT 5-fold every ablation (that would be ~30+ GPU-hours).
- **Full 5-fold OOF only for:** the anchors (done) + each branch's BEST model + the final ensemble members.
- **Tabular & fusion ablations are CPU/cheap.** XAI is ~free.
- Rough budget: 1D best (fold-0 ×~3 to pick + 1 full 5-fold) + tabular (cheap) + ~12 GPU ablations × 12 min
  ≈ **4–6 GPU-hours total**, most of it the two new full-5-fold branch winners.

---

## 6. Execution order — COMPLETE THE WHOLE PROJECT FIRST, THEN ABLATE (user directive)

### STAGE 1 — Complete the main project (all best models + ensemble + interpretability)
1. **1D branch** — build WaveNet + ResNet1D-GRU, fold-0 gate both → full **5-fold** the winner (best 1D model).
2. **Tabular branch** — feature extraction (band power, spectral entropy, time stats, hemispheric asymmetry) → GBM, **5-fold** OOF (CPU).
3. **Final ensemble** — fuse all branch-bests (E\* + S\* + 1D + tabular); OOF-tuned blend → the headline number.
4. **XAI** — interpretability on the anchors/final models (Grad-CAM, saliency/IG, front-end inspection, case studies).
   → **At this point the project is COMPLETE: 4 model branches + final ensemble + XAI.**

### STAGE 2 — Anchored ablation study (only after Stage 1 is done)
5. **Per-branch ablations** — fold-0 gates: EEG-ab3/4/5, SP-ab2/3/4/5, 1D-ab1..5, TB-ab1..5 (some ✅ already have data).
6. **Fusion ablations** — early / intermediate / late / stacked / N-way on OOF (CPU).
7. **Consolidate** — per-branch ablation tables (best + 5), final ablation matrix, results write-up update.

---

## 7. Deliverables
- `Code/<branch>_<variant>/` executed notebooks (proof) for every model + ablation.
- Per-branch **ablation tables** (best + 5) auto-generated from artifacts.
- Final **ensemble** result + fusion ablation table.
- **XAI** figure set + interpretation.
- Updated `RESULTS_SUMMARY.md` with the full matrix.

---

## Open decisions for you
- **Compute strategy** (§5): OK to run ablations on fold-0 and reserve full 5-fold for branch-bests + final
  ensemble? (Recommended — keeps it to ~4–6 GPU-hrs vs ~30+.)
- **1D pick:** build BOTH WaveNet and ResNet1D-GRU and let fold-0 decide the branch-best? (Recommended.)
- **Tabular GBM default:** start with CatBoost as the best-candidate? (Common HMS choice.)
- Any branch/ablation you want added, removed, or reprioritized.
