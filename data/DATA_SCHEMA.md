# WESAD Data Schema

**Source**: Schmidt, P. & Reiss, A. (2018). WESAD (Wearable Stress and Affect Detection). UCI ML Repository.
**DOI**: [10.24432/C57K5T](https://doi.org/10.24432/C57K5T)

## File Structure

```
data/raw/WESAD/
├── S2/
│   ├── S2.pkl              # Main data (signals + labels)
│   ├── S2_quest.csv        # Self-report questionnaire
│   └── S2_readme.pdf       # Per-subject notes
├── S3/ ... S17/            # 15 subjects total (S12 excluded)
└── README
```

## Pickle Structure (`Sx.pkl`)

Each pickle file deserializes to a Python dict:

```python
{
    "subject": str,          # e.g. "S2"
    "signal": {
        "chest": { ... },    # RespiBAN device signals
        "wrist": { ... },    # Empatica E4 signals
    },
    "label": np.ndarray,     # Shape (N,) at 700 Hz
}
```

## Chest Signals (RespiBAN) — All at 700 Hz

| Signal | Key    | Shape      | Units        | Description                     |
|--------|--------|------------|--------------|---------------------------------|
| ACC    | `ACC`  | (N, 3)    | g            | 3-axis accelerometer            |
| ECG    | `ECG`  | (N, 1)    | mV           | Electrocardiogram               |
| EDA    | `EDA`  | (N, 1)    | μS           | Electrodermal activity          |
| EMG    | `EMG`  | (N, 1)    | mV           | Electromyogram                  |
| Resp   | `Resp` | (N, 1)    | % (relative) | Respiration (chest expansion)   |
| Temp   | `Temp` | (N, 1)    | °C           | Body temperature                |

## Wrist Signals (Empatica E4) — Mixed Rates

| Signal | Key    | Rate  | Shape   | Units | Description                  |
|--------|--------|-------|---------|-------|------------------------------|
| ACC    | `ACC`  | 32 Hz | (M, 3) | g     | 3-axis accelerometer         |
| BVP    | `BVP`  | 64 Hz | (K, 1) | –     | Blood volume pulse           |
| EDA    | `EDA`  | 4 Hz  | (L, 1) | μS    | Electrodermal activity       |
| TEMP   | `TEMP` | 4 Hz  | (L, 1) | °C    | Skin temperature             |

## Labels — 700 Hz (aligned with chest signals)

| Value | State         | Used in Project |
|-------|---------------|-----------------|
| 0     | Not defined / transient | No    |
| 1     | Baseline      | **Yes**         |
| 2     | Stress (TSST) | **Yes**         |
| 3     | Amusement     | **Yes**         |
| 4     | Meditation    | No              |
| 5     | Condition 5   | No              |
| 6     | Condition 6   | No              |
| 7     | Condition 7   | No              |

## Subjects

15 subjects: S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S13, S14, S15, S16, S17
(S12 excluded from original dataset)

## Key Facts for Preprocessing

- Chest and labels are time-aligned at 700 Hz
- Wrist signals are at different rates and must be resampled/aligned
- Typical recording duration: ~90–120 minutes per subject
- Class imbalance expected: baseline is ~50-60% of labeled time
- No missing values (NaN/Inf) reported in original dataset
- The stress condition uses the Trier Social Stress Test (TSST)
