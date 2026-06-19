# HMS — EDA Summary

_Auto-generated. Figures in `artifacts/EDA/figures/`._

## Inventory
| field | value |
|---|---|
| rows (labeled windows) | 106,800 |
| unique patients | 1,950 |
| unique eeg_ids | 17,089 |
| unique spectrogram_ids | 11,138 |
| train_eeg parquet files | 17,300 |
| train_spectrogram parquet files | 11,138 |
| votes/row (min/median/max) | 1 / 3.0 / 28 |
| rows with ≥10 votes (LB regime) | 39,946 |
| rows with ≥20 votes | 945 |

## Class distribution (by expert_consensus)
{
"seizure": 20933,
"lpd": 14856,
"gpd": 16702,
"lrda": 16640,
"grda": 18861,
"other": 18808
}

Vote-mass share: {"seizure": 0.121, "lpd": 0.157, "gpd": 0.1743, "lrda": 0.1307, "grda": 0.146, "other": 0.271}

High-vote (≥10) class share: {"seizure": 0.0149, "lpd": 0.1863, "gpd": 0.2523, "lrda": 0.156, "grda": 0.1348, "other": 0.2558}
→ the class mix **shifts** in the high-vote subset the private LB is scored on (see fig 03).

## Cross-validation safety
- Folds: 5, patient-grouped.
- Patients crossing folds: **0** (must be 0).
- Windows per patient up to **2215** → row-level splits would leak (fig 04).

## Raw EEG
- Channels: 20 (90.0s @200Hz).
- Median NaN fraction: 0.0; median 99th-pct |amp|: 457.8 µV (justifies ±1024 clip).

## Spectrograms (provided)
- 401 columns; regions ['LL', 'LP', 'RL', 'RP']; 320 time bins.

## Figures
01 class_distribution · 02 vote_distributions · 03 highvote_class_shift · 04 windows_per_group ·
05 fold_balance · 06 eeg_examples_by_class · 07 eeg_quality · 08 spectrogram_examples_by_class · 09 class_confusability
