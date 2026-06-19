# Research Plan — Vote-Count-Aware Label-Reliability Learning (HMS)

Companion to `PROPOSAL.md`. This plan is for *understanding and executing* the research point.
Nothing here runs until you say "begin execution." All runs are in-place notebooks on the studio
(proof embedded), same locked 5-fold, gated on fold-0 before any full 5-fold.

---

## A. The idea in one paragraph (the thing we must fully understand)
Labels are expert votes; the vote count `n` is a per-sample reliability signal (label variance ∝ 1/n).
The field exploits this with a blunt two-stage gate (`n ≥ 10`). We replace the gate with a continuous,
principled, vote-count-aware objective — culminating in a Dirichlet–Multinomial evidential model that
learns each label proportionally to its reliability and outputs calibrated uncertainty. We test whether
this **matches/beats** the heuristic, **improves calibration**, and helps **most in the low-`n` regime**.

## B. Core concepts to lock down first (Phase 0 understanding)
1. **Vote → label statistics.** `v` (counts), `n=Σv`, `p=v/n`; `v ~ Multinomial(n, π_true)`; Var(p) ∝ 1/n.
2. **Why two-stage works** = crude reliability gating; we will quantify it (per-vote-bin KL of the baseline).
3. **Empirical-Bayes shrinkage:** `π̂ = (v + κ·m)/(n + κ)` — posterior mean under a Dirichlet(κ·m) prior.
4. **Dirichlet–Multinomial likelihood:** `log DirMult(v|α) = logΓ(Σα) − logΓ(Σα+n) + Σ_k[logΓ(α_k+v_k) − logΓ(α_k)]`;
   predictive mean `α/Σα`; concentration `Σα` = confidence. Numerics: use `lgamma`, work in log-space, `α = softplus(logits)+1`.
5. **Calibration metrics:** ECE, NLL, reliability diagrams — computed on high-vote OOF.
6. **Evaluation invariants:** locked patient 5-fold, OOF high-vote KL primary, change one thing at a time.

## C. Baselines we already have (no compute needed)
- EEG (VIPEEGNet) two-stage: **OOF high-vote KL 0.2239**.
- EEG + STFT-spectrogram fusion: **0.2134** (current best).
- These are the numbers every new method is measured against, on the same folds/OOF.

## D. Phased execution (each phase = gate fold-0 → if good, full 5-fold → record)
**Phase 0 — Evaluation harness & baseline diagnostics** *(cheap, mostly CPU)*
- Build a reusable analysis notebook: from existing OOF parquets compute **per-vote-bin KL**, **ECE/NLL**,
  reliability diagrams for the current two-stage model. This characterizes *where* the baseline fails.
- Deliverable: `Research/00_baseline_diagnostics.ipynb` + figures. Establishes RQ3 measurement.

**Phase 1 — Empirical-Bayes target denoising (RQ1, lowest risk)**
- Change only the training target to `π̂ = (v + κ·m)/(n+κ)` (m = global class freq). Sweep `κ ∈ {1,3,5,10}`.
- Keep architecture, folds, two-stage *or* single-stage (ablate both). Gate fold-0, then 5-fold.
- Compare OOF high-vote KL + calibration vs 0.2239 baseline.

**Phase 2 — Continuous reliability-weighted single stage (RQ1)**
- Replace the staged split with one stage minimizing `Σ w(n)·KL(p‖f)`, `w(n)=n/(n+κ)` (sweep). Ablate `w(n)` shape.
- Question: does a smooth weight match/beat the hard `n≥10` gate? Gate fold-0 → 5-fold.

**Phase 3 — Dirichlet–Multinomial evidential model (RQ1+RQ2, main contribution)**
- Swap the head to output `α(x)`; swap loss to `−log DirMult(v|α)`; predict `α/Σα`.
- Carefully validate numerics on fold-0 (loss finite, gradients stable, predictive mean sane), then 5-fold.
- Report KL **and** calibration; this is the headline method. Ablate vs Phases 1–2 and the two-stage baseline.

**Phase 4 — Complementarity with ensembling (RQ4)**
- Take the best label-method model and **fuse** it with the existing spectrogram OOF (reuse `build_fusion.py`).
- Does the principled method still add on top of 0.2134? Same OOF fusion protocol.

**Phase 5 — (Optional second pillar) Multi-scale context (RQ5)**
- Add a 10-min context branch + cross-attention to the 50 s branch; evaluate on confusable classes.
- Only if Phases 1–4 leave thesis room / time.

**Phase 6 — Write-up**
- Consolidate ablation table (method × {KL, ECE, NLL, low-n KL}), reliability diagrams, per-class.
- Final fused number. Honest discussion (matches vs beats; calibration value).

## E. How we reuse existing code
- All phases edit the **same generator** (`build_vipeegnet_repro.py`) — add a `LABEL_MODE`/`LOSS_MODE`
  switch alongside the existing `MODEL_TYPE`, exactly like we added `spectrogram` / `kaggle_spec`.
- Same locked folds, cache, OOF-by-`sign_id`, KL metric, fusion harness — guarantees clean A/B and OOF alignment.
- Each experiment = its own `Code/<RunName>/` folder with executed notebook + `RESULTS.md` (proof + interpretation).

## F. Decision gates (so we don't waste GPU)
- **Fold-0 gate before every full 5-fold.** If a method doesn't beat (or at least match-with-better-calibration)
  the baseline on fold-0, we don't run the full 5-fold — we iterate or drop it (same discipline that correctly
  killed the redundant kaggle_spec full run).
- One variable changed per run; mean ± std across folds reported.

## G. Success criteria
- **Primary:** a principled vote-count-aware method that **≥ matches** two-stage on OOF high-vote KL
  *and* improves calibration (ECE/NLL) — or **beats** it on KL.
- **Secondary:** measurable improvement in the low-`n` regime (per-vote-bin KL); the method stacks with fusion.
- **Thesis-level:** a clean framework + ablation + calibration story, fully reproducible, leakage-free.

## H. Open questions to resolve during execution
- Does denoising low-`n` targets help or hurt the high-vote KL (since the metric only scores high-vote)?
- Best prior `m` for EB: global freq vs EMA self-prediction (bootstrapping)?
- Does the evidential model need a KL/entropy regularizer to avoid over-confidence?
- Does reliability-aware single-stage remove the need for the two-stage entirely (simpler pipeline)?
