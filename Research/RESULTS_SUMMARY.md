# HMS Harmful Brain Activity Classification — Master Results & Ablations

**Graduation thesis — consolidated results.** EEG harmful brain-activity classification (HMS, Kaggle).
Primary metric = **KL divergence** (lower is better), scored on **high-consensus (≥10-vote)** samples.
All experiments use the **same locked patient-grouped 5-fold split** and **out-of-fold (OOF)** evaluation;
fully leakage-free (no patient crosses folds, no test data used, all aligned by `sign_id`).

---

## 1. Headline results

| | high-vote KL ↓ | macro-F1 ↑ | balanced-acc ↑ | macro-AUC ↑ |
|---|---|---|---|---|
| Paper (VIPEEGNet, reported CV) | 0.225 | — | — | — |
| **EEG model — our replication** | **0.2239** | 0.677 | 0.653 | 0.955 |
| Spectrogram (STFT) model | 0.2714 | 0.629 | 0.608 | 0.944 |
| **EEG + Spectrogram fusion (best)** | **0.2134** | 0.670 | 0.641 | 0.958 |

**Two headline outcomes:** (1) **faithfully replicated** the paper in PyTorch (0.2239 ≈ 0.225); (2) **beat it**
with an OOF-validated late-fusion ensemble (**0.2134**). Our macro-AUC (~0.96) also exceeds the ~0.927 AUC
reported in a public HMS write-up.

---

## 2. All model branches (5-fold OOF unless noted "fold-0")

| Branch | Representation / model | high-vote KL | Note |
|---|---|---|---|
| **EEG (anchor)** | raw EEG 50 s → learned image → EfficientNetV2-B3 | **0.2239** | replication |
| **Spectrogram (anchor)** | EEG → log-STFT → EfficientNetV2-B3 | **0.2714** | diversity branch |
| Kaggle-spectrogram | provided 10-min spectrogram → EffNetV2-B3 | 0.389 (fold-0) | redundant w/ STFT |
| Multi-scale (joint) | 50 s EEG + 10-min spec, feature-concat | 0.2578 (fold-0) | worse than EEG alone |
| 1D WaveNet | raw waveform, dilated gated convs | 0.4476 (fold-0) | weak |
| 1D ResNet1D-GRU | raw waveform, 1D ResNet + biGRU | 0.4309 (fold-0) | weak |
| Tabular (CatBoost) | 326 engineered EEG features | 0.565–0.602 | weak (feature-limited) |

EEG per-fold high-vote KL: f0 0.247 · f1 0.223 · f2 0.247 · f3 0.231 · f4 0.225 → OOF **0.2239**.

---

## 3. Fusion (late probability blend; weights tuned on OOF, leakage-clean)

| Ensemble | high-vote KL | optimal weights |
|---|---|---|
| EEG alone | 0.2239 | — |
| **EEG + STFT-spectrogram** | **0.2134** | 0.70 / 0.30 |
| EEG + STFT + Kaggle-spectrogram | +0.0007 (≈0.213) | Kaggle ≈ 0.05 (redundant) |
| EEG + STFT + 1D | ≈ 0.2134 | 1D weight ≈ 0 |
| EEG + STFT + Tabular | 0.2134 | tabular weight = 0 |

**Finding:** only the *cross-modality* diversity (waveform vs spectrogram) gives a real gain. A second
spectrogram, the weak 1D nets, and the tabular model all receive ≈0 weight — they do not improve the ensemble.

---

## 4. The 1D and Tabular branches — why they fail (a thesis finding)

Two completely different "alternative-representation" families were built and both proved **too weak to help**:

- **1D raw-waveform nets** (WaveNet, ResNet1D-GRU): both plateau at **~0.43** regardless of architecture
  or augmentation. A from-scratch 1D net has no ImageNet pretraining and a weaker inductive setup.
- **Tabular GBM** on 326 hand-crafted features (band powers, Hjorth, spectral entropy, line-length, RMS,
  ZCR, moments, hemispheric asymmetry, inter-channel correlation): **~0.56–0.60** across *three* formulations
  (6×RMSE 0.565, +softmax-temperature calibration 0.565, MultiClass 0.602).

The diagnostic: tabular reaches macro-AUC **0.86** vs the deep nets' **0.955** — a large discrimination gap.
**The hand-crafted features carry less class-discriminative information than the deep model learns; it is a
feature/representation limit, not a modeling-formulation problem.** This is a meaningful result: it
demonstrates *why* the EEG→image + ImageNet-pretrained-CNN approach (VIPEEGNet) is so effective — neither a
raw-1D net nor a feature-engineered GBM can match it or even contribute useful ensemble diversity. (HMS
top solutions saw the same: WaveNet and CatBoost were their weakest members.)

---

## 5. Research axis A — vote-count-aware label reliability (NEGATIVE / NULL)

Motivation (Phase-0 diagnostics): per-vote-bin KL on the baseline shows error concentrated in the noisy
mid-consensus regime — **3–5 votes: KL 0.926 (n=8161, worst & largest bin)** vs 15+ votes: 0.217. Calibration
(top-1): ECE 0.111, conf 0.66 < acc 0.77.

| Method (fold-0) | high-vote KL | verdict |
|---|---|---|
| Two-stage baseline | 0.2466 | — |
| Empirical-Bayes target denoising (κ=5) | 0.307 | **worse** (smoothing hurts the sharp metric) |
| Post-hoc temperature (CV-tuned) | 0.2241 vs 0.2239 | **null** (baseline already KL-calibrated) |

**Conclusion:** simple reliability-aware label manipulation does **not** beat a well-tuned two-stage baseline;
the mid-vote KL is largely *irreducible* label noise. (The decisive stage-2 selection fix — selecting on the
*high-vote* valid subset — is what moved the EEG model 0.30 → 0.224 in the first place.)

---

## 6. Research axis B — multi-scale temporal context (NEGATIVE standalone)

Joint two-branch model (50 s EEG detail + 10-min spectrogram context, features concatenated, trained
end-to-end): fold-0 KL **0.2578 — worse than EEG alone (0.2466)**. **Late fusion of independently-trained
models helps; joint feature-fusion hurts** (the weak context branch contaminates the strong detail branch).

---

## 7. Thesis narrative
1. The paper is **faithfully reproducible** in PyTorch (0.2239 ≈ 0.225); we diagnosed the non-obvious
   stage-2-selection bug that gates the result.
2. **Decision-level ensembling of genuinely diverse deep models** is the reliable lever (EEG + spectrogram
   → **0.2134**, beats the paper).
3. **Diversity must be genuine and the member must be strong enough:** a 2nd spectrogram is redundant;
   joint feature-fusion underperforms late fusion; from-scratch 1D nets and hand-crafted-feature GBMs are
   too weak to contribute.
4. **Label-reliability tricks and post-hoc calibration do not beat the tuned baseline** on this metric.
5. Multi-metric: our fusion reaches macro-AUC 0.958, exceeding a published HMS AUC (~0.927).

---

## 8. Reproducibility
All on the Lightning studio under `Graduation Project/`:
- One PyTorch generator `build_vipeegnet_repro.py` with `MODEL_TYPE` (eeg_image | spectrogram | kaggle_spec |
  multiscale | wavenet | resnet1d_gru) and `LABEL_MODE` (baseline | eb_denoise) switches.
- Tabular: `build_tabular.py` (feature extraction notebook) + `tabular_catboost.py` (robust CatBoost script).
- Fusion: `build_fusion.py`, `fusion3_check.py`. Authors' TF cross-check: `Code/VIPEEGNet_Authors_TF_fold0/`.
- Per-run executed notebooks (proof) in `Code/<run>/`; OOF parquets, metrics, figures in `artifacts/<run>/`.
- Diagnostics: `Research/00_baseline_diagnostics.ipynb`, `artifacts/Research_Phase0/`.
- Auto ablation table: `artifacts/ABLATION_TABLE.csv`. Plan docs: `Research/PROPOSAL.md`, `PLAN.md`,
  `PROJECT_PLAN_v2.md`. Same locked folds + `sign_id` → every result is a clean leakage-free A/B.

## 9. Status & remaining work
- **Done:** EEG + Spectrogram (anchors) at full 5-fold; their fusion (0.2134); 1D (2 architectures) and
  Tabular branches (documented as weak members); label-reliability and multi-scale studies (negatives);
  Phase-0 diagnostics; multi-metric reporting.
- **Remaining:** XAI (Grad-CAM / saliency on the anchors — interpretability deliverable); the Stage-2
  anchored ablation study (5 per branch + fusion-type ablations); optional richer tabular features
  (uncertain payoff).

## 10. Limitations & future work
- 1D and tabular branches are weak members (do not improve the ensemble); evidential / Dirichlet model and
  full multi-scale 5-fold were scoped but not completed.
- Most promising untried lever for further KL gains: an additional **strong** diverse deep model (e.g., a
  different pretrained backbone family) + inference-time **TTA**.
- Studio auto-sleep repeatedly interrupted detached runs; GPU CatBoost (~1 min) and short jobs mitigate this.
