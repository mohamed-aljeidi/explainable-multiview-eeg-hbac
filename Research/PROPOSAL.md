# Trust the Crowd, Proportionally:
## Vote-Count-Aware Label-Reliability Learning for Harmful Brain Activity Classification

**Project:** Graduation research, EEG harmful brain-activity classification (HMS dataset, Kaggle)
**Status:** Proposal. Builds directly on our completed work (faithful VIPEEGNet replication; EEG + spectrogram fusion).

---

### 1. Summary
In the HMS dataset every label is a set of **expert votes** on a 50-second EEG segment, and the number of voting experts (`n`) varies from 1 to 20+. The official metric is scored only on **high-consensus** samples (`n ≥ 10`). The dominant technique in the field — used by essentially every top solution, and by us so far — is a crude **two-stage heuristic**: train on all data, then fine-tune only on the `n ≥ 10` subset. This works (it took our model from 0.30 → 0.224 KL) but it is blunt: it **binarizes a continuous reliability signal** and discards the structure in `n`.

We propose to replace this heuristic with **principled, vote-count-aware learning**: treat the votes as a *generative annotation process* in which `n` experts are draws from a latent true class-distribution, and let the model learn each label *in proportion to how reliable it is*. This (a) subsumes the two-stage heuristic as a special case, (b) yields **calibrated uncertainty** (clinically meaningful), and (c) is a single end-to-end objective. To our knowledge no HMS solution has modeled the annotation process this way — the field treats it as an engineering trick, not a learning problem.

### 2. Background & gap
- Each record has a vote vector `v` (counts over 6 classes), `n = Σv`, and naive soft label `p = v/n`.
- Statistically, `v ~ Multinomial(n, π)` where `π` is the unknown *true* distribution; `p` is the MLE of `π` with **variance ∝ 1/n**. So low-`n` labels are noisy, high-`n` labels are reliable.
- Current practice ignores this structure: standard soft cross-entropy / KL to `p` treats a 2-vote label and a 20-vote label as equally certain; the two-stage heuristic only coarsely corrects for it by gating at `n ≥ 10`.
- **Gap:** a principled, continuous, reliability-aware objective that exploits `n` directly — and whether it beats the heuristic and produces useful uncertainty.

### 3. Research questions
- **RQ1.** Can a principled vote-count-aware objective **match or beat** the two-stage heuristic on high-vote KL, *without* a hard staged split?
- **RQ2.** Does explicitly modeling annotation reliability produce **better-calibrated** predictions (ECE / NLL on `n ≥ 10`)?
- **RQ3.** *Where* does the benefit come from — does it help most in the **low-`n` regime** the heuristic under-uses, measured by per-vote-bin KL?
- **RQ4.** Is the gain **complementary** to architecture and ensembling — does it still help on top of our EEG + spectrogram fusion?
- **RQ5 (second pillar, optional).** Does **multi-scale temporal context** (the 50 s segment + surrounding minutes) disambiguate the confusable rhythmic/periodic classes (LRDA/GRDA, LPD/GPD)?

### 4. Proposed methods (one change at a time, same architecture)
1. **Empirical-Bayes target denoising (stepping-stone).** Replace the noisy target `p = v/n` with a posterior mean `π̂ = (v + κ·m) / (n + κ)`, where `m` is a prior (global class frequency, or the model's EMA prediction = "soft bootstrapping") and `κ` is prior strength. As `n → ∞`, `π̂ → p`; for small `n` it shrinks toward the prior. Train standard KL to `π̂`. *One-line target change.*
2. **Continuous reliability-weighted single-stage objective.** Replace the two-stage split with one stage minimizing `Σ_i w(n_i)·KL(p_i ‖ f(x_i))`, with a smooth, tuned weight `w(n)` (e.g. `n/(n+κ)`). Ablate `w(n)` shape vs. the binary stage gate.
3. **Dirichlet–Multinomial evidential model (main contribution).** The network outputs Dirichlet evidence `α(x)`; train by the **marginal likelihood of the votes**, `−log DirMult(v | α)`. This is *automatically* reliability-weighted by `n` and the concentration `Σα` is a learned, calibrated confidence. Predict the Dirichlet mean `α/Σα` (drop-in for softmax).
4. **(RQ5) Two-scale context model.** Add a slow "context" branch (≈10-min view) fused by cross-attention with the 50 s "detail" branch; test specifically on the confusable classes.

### 5. Reuse of existing assets (this is a strength)
We already have a faithful, validated pipeline: the EEG (VIPEEGNet) and spectrogram models, the **locked patient-grouped 5-fold split**, the preprocessing cache, OOF prediction infrastructure, and the fusion harness. Every proposal above is a **drop-in change to the loss/head**, re-training the *same* architectures — giving a **clean A/B ablation** against strong, already-measured baselines (EEG OOF 0.2239; EEG+spectrogram fusion 0.2134; two-stage as the incumbent label method).

### 6. Evaluation & fairness (no leakage)
- **Primary metric:** OOF high-vote (`n ≥ 10`) KL divergence on the locked patient 5-fold (identical protocol to all prior runs).
- **Secondary:** calibration (ECE, NLL) on high-vote; **per-vote-bin KL** (RQ3); reliability diagrams; per-class.
- **Protocol:** change one component at a time, fixed seed/folds, report mean ± std across folds.
- **Fairness:** only training labels + provided vote counts are used; priors use training statistics only; patient-grouped folds prevent patient leakage; the test set is never touched. The setup is already leakage-clean.

### 7. Expected contributions
1. A principled reframing of HMS label noise as a **generative, vote-count-aware annotation model**, shown to subsume the field's two-stage heuristic.
2. An empirical comparison vs. that heuristic with a **calibration** analysis (uncertainty that's useful in a clinical setting).
3. Evidence on **where** reliability-aware learning helps (low- vs high-consensus regime).
4. (Optional) a **multi-scale context** model for ambiguous patterns.
5. A fully **reproducible** pipeline with honest OOF ablations.

### 8. Risks & honest expectations
The two-stage heuristic is strong and well-tuned; the principled methods may **match** rather than dominate it on raw KL. That is still a valid result — especially paired with the calibration and per-regime analysis, which the heuristic cannot provide. The contribution is the *principled framework + clean evidence*, not a guaranteed leaderboard jump.
