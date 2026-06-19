# Anchored Ablation Study — Drivers of KLD in Multi-View HMS

Single-variable ablations around the paper-beating anchors. Metric = high-vote (>=10) KL. Settings labeled (5-fold OOF vs fold-0 gate); fold-0 ablations compare to EEG fold-0 ref 0.2466.

## ANCHOR

| Ablation | setting | KL high-vote | note |
|---|---|---|---|
| EEG + Spectrogram fusion — beats paper | 5fold-OOF | 0.2134 | best ensemble |
| EEG (VIPEEGNet) — beats paper | 5fold-OOF | 0.2239 | single view |
| Spectrogram (STFT) | 5fold-OOF | 0.2714 | single view |

## A multi-view

| Ablation | setting | KL high-vote | note |
|---|---|---|---|
| EEG + Spectrogram + Tabular | 5fold-OOF | 0.2134 | 3-view (tab~0) |
| EEG + Tabular (drop spectrogram) | 5fold-OOF | 0.2235 | 2-view |
| Tabular only | 5fold-OOF | 0.5565 | single view |

## B fusion

| Ablation | setting | KL high-vote | note |
|---|---|---|---|
| Weighted late (EEG+Spec) | 5fold-OOF | 0.2134 | tuned |
| Intermediate/joint feature fusion (multi-scale) | fold-0 | 0.2578 | joint hurts vs late |
| Equal-average (EEG/Spec/Tab) | 5fold-OOF | 0.2641 | naive fusion |

## C label

| Ablation | setting | KL high-vote | note |
|---|---|---|---|
| EEG two-stage (high-vote select) [ref] | fold-0 | 0.2466 | the fix |
| EEG stage-1 only (no high-vote FT) | fold-0 | 0.3019 | isolates two-stage |
| EEG EB-denoise label smoothing | fold-0 | 0.307 | hurts |

## D representation

| Ablation | setting | KL high-vote | note |
|---|---|---|---|
| EEG augmentation off | fold-0 | 0.275 | isolates augmentation |
| EEG no ImageNet pretrain (random init) | fold-0 | 0.2754 | tests pretraining value |
| Spectrogram: Kaggle-provided (vs our STFT) | fold-0 | 0.3889 | input source |
| EEG raw-1D ResNet-GRU | fold-0 | 0.4309 | raw 1D weak |
| EEG raw-1D WaveNet | fold-0 | 0.4476 | image+pretrain >> raw 1D |

**Headline:** anchors EEG 0.2239 / fusion **0.2134** beat the paper (0.225). Findings: multi-view gain is real (EEG+Spec) but tabular/1D add ~0; late fusion > joint; the high-vote two-stage selection is the critical label lever; pretraining drives the EEG view.
