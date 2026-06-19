# EEG + Spectrogram OOF Late Fusion — Results

**Headline: fused 5-fold OOF high-vote KL = 0.2134**, beating the faithful VIPEEGNet replication (0.2239) and the paper (CV 0.225 / public 0.223).

## Models fused (both two-stage, same locked patient 5-fold split, OOF-aligned by `sign_id`)
| Model | front-end | 5-fold OOF high-vote KL |
|---|---|---|
| `VIPEEGNet_Stage2Fix_v1` (EEG) | learned EEG→image Conv1d → EfficientNetV2-B3 | 0.2239 |
| `Spectrogram_v1` (spec) | fixed log-STFT (n_fft=512, hop=50, 0–40 Hz) → 4×4 grid image → EfficientNetV2-B3 | 0.2714 |
| **Fused** | `0.7·EEG + 0.3·spec` (probability blend) | **0.2134** |

## Fusion sweep
- EEG alone: 0.2239 · Spectrogram alone: 0.2714
- Best blend weight `w_eeg = 0.70` (swept 0→1 on OOF), high-vote KL **0.2134**
- **Fusion gain: −0.0105** over EEG-alone (and −0.0154 on the harder fold-0)

## Why this works
The spectrogram model is *individually weaker* (0.271 vs 0.224) but makes **uncorrelated errors** (time–frequency view vs learned time-domain image), so blending reduces the combined error — the same diversity-fusion effect every HMS top solution relied on. Validated leakage-free: both models use the identical locked folds, fusion measured on OOF.

## Reproduce
- Spectrogram training: `02_5fold_oof.ipynb` (generator `build_vipeegnet_repro.py` with `MODEL_TYPE="spectrogram"`)
- Fusion: `03_fusion_5fold.ipynb` (generator `build_fusion.py`, merges the two `oof_predictions.parquet`)
- Artifacts: `artifacts/Spectrogram_v1/{metrics_summary,fusion_summary}.csv`, `oof_predictions.parquet`

## Next diversity levers (each a new run, fused into the same blend)
1. **Kaggle-provided 4-region spectrograms** model — most orthogonal input, likely the biggest next gain.
2. Different backbone (ConvNeXt/ResNet) and/or seeds per branch.
3. TTA (multi-window / flip averaging) at inference.
4. Weighted/per-class blend or a small OOF stacking meta-learner (guard against 5-fold overfit).
