"""
Download and preprocess BIDMC PPG and Respiration Dataset.

Task: Respiratory rate regression + clinical risk scoring.
This is NOT classification — the model predicts continuous respiratory rate (breaths/min),
then risk categories are derived from the predicted values.

Sensors: PPG (photoplethysmography) + respiratory impedance (non-ECG).
Source: PhysioNet BIDMC dataset (53 ICU recordings, 8 min each, 125 Hz).

Risk categories (derived from respiratory rate):
  normal:       RR 12-20 bpm
  tachypnea:    RR 20-28 bpm (elevated)
  bradypnea:    RR < 12 bpm (depressed)
  distress:     RR > 28 or RR < 8 bpm (critical)
"""

import logging
import time
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import butter, filtfilt, find_peaks
from scipy.stats import kurtosis, skew

import wfdb

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

BIDMC_DB = "bidmc"
SR = 125
WESAD_SUBJECTS = [f"S{i}" for i in [2,3,4,5,6,7,8,9,10,11,13,14,15,16,17]]


def lowpass_filter(signal, cutoff=5.0, sr=SR, order=3):
    nyq = sr / 2
    b, a = butter(order, cutoff / nyq, btype="low")
    return filtfilt(b, a, signal)


def bandpass_filter(signal, lowcut=0.1, highcut=0.5, sr=SR, order=2):
    nyq = sr / 2
    low = max(lowcut / nyq, 0.001)
    high = min(highcut / nyq, 0.999)
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, signal)


def compute_respiratory_rate(resp_window, sr=SR):
    """Estimate respiratory rate from respiratory impedance signal."""
    filtered = bandpass_filter(resp_window, lowcut=0.1, highcut=0.5, sr=sr)
    peaks, _ = find_peaks(filtered, distance=int(sr * 1.5))
    if len(peaks) < 2:
        return 0.0
    duration_sec = (peaks[-1] - peaks[0]) / sr
    if duration_sec <= 0:
        return 0.0
    return (len(peaks) - 1) / duration_sec * 60.0


def derive_risk_category(rr):
    """Derive clinical risk category from respiratory rate."""
    if rr <= 0:
        return "unknown"
    if rr < 8:
        return "distress"
    if rr < 12:
        return "bradypnea"
    if rr <= 20:
        return "normal"
    if rr <= 28:
        return "tachypnea"
    return "distress"


def derive_risk_score(rr):
    """Continuous risk score 0-1 (0=normal, 1=critical)."""
    if rr <= 0:
        return 1.0
    optimal = 16.0  # center of normal range
    deviation = abs(rr - optimal)
    if deviation <= 4:
        return deviation / 20.0  # 0.0-0.2 for normal range
    elif deviation <= 8:
        return 0.2 + (deviation - 4) / 16.0  # 0.2-0.45
    elif deviation <= 12:
        return 0.45 + (deviation - 8) / 16.0  # 0.45-0.7
    else:
        return min(0.7 + (deviation - 12) / 20.0, 1.0)  # 0.7-1.0


def extract_ppg_features(ppg_window, sr=SR):
    """Extract features from PPG signal window."""
    features = {}
    ppg_clean = lowpass_filter(ppg_window, cutoff=8.0, sr=sr)

    # Pulse detection
    peaks, props = find_peaks(ppg_clean, distance=int(sr * 0.4), height=np.percentile(ppg_clean, 50))

    if len(peaks) >= 3:
        ibi = np.diff(peaks) / sr * 1000  # inter-beat intervals in ms
        features["pulse_rate"] = 60000 / np.mean(ibi) if np.mean(ibi) > 0 else 0
        features["pulse_rate_std"] = 60000 / np.std(ibi) if np.std(ibi) > 0 else 0
        features["ibi_mean"] = float(np.mean(ibi))
        features["ibi_std"] = float(np.std(ibi))
        features["ibi_rmssd"] = float(np.sqrt(np.mean(np.diff(ibi) ** 2))) if len(ibi) > 1 else 0
        features["pulse_count"] = float(len(peaks))
    else:
        features["pulse_rate"] = 0
        features["pulse_rate_std"] = 0
        features["ibi_mean"] = 0
        features["ibi_std"] = 0
        features["ibi_rmssd"] = 0
        features["pulse_count"] = 0

    # Amplitude features
    features["ppg_mean"] = float(np.mean(ppg_clean))
    features["ppg_std"] = float(np.std(ppg_clean))
    features["ppg_range"] = float(np.ptp(ppg_clean))
    features["ppg_kurtosis"] = float(kurtosis(ppg_clean))
    features["ppg_skew"] = float(skew(ppg_clean))

    if len(peaks) >= 2:
        peak_amps = ppg_clean[peaks]
        features["ppg_peak_mean"] = float(np.mean(peak_amps))
        features["ppg_peak_std"] = float(np.std(peak_amps))
    else:
        features["ppg_peak_mean"] = 0
        features["ppg_peak_std"] = 0

    return features


def extract_resp_features(resp_window, sr=SR):
    """Extract features from respiratory impedance signal."""
    features = {}
    filtered = bandpass_filter(resp_window, lowcut=0.1, highcut=0.5, sr=sr)

    peaks, _ = find_peaks(filtered, distance=int(sr * 1.5))
    troughs, _ = find_peaks(-filtered, distance=int(sr * 1.5))

    if len(peaks) >= 2:
        breath_intervals = np.diff(peaks) / sr
        features["resp_rate_est"] = 60.0 / np.mean(breath_intervals) if np.mean(breath_intervals) > 0 else 0
        features["resp_rate_std"] = float(np.std(breath_intervals))
        features["resp_regularity"] = float(1.0 / (1.0 + np.std(breath_intervals)))
    else:
        features["resp_rate_est"] = 0
        features["resp_rate_std"] = 0
        features["resp_regularity"] = 0

    if len(peaks) >= 1 and len(troughs) >= 1:
        depths = []
        for p in peaks:
            nearest_trough = troughs[np.argmin(np.abs(troughs - p))]
            depths.append(abs(filtered[p] - filtered[nearest_trough]))
        features["breath_depth_mean"] = float(np.mean(depths))
        features["breath_depth_std"] = float(np.std(depths))
    else:
        features["breath_depth_mean"] = 0
        features["breath_depth_std"] = 0

    features["resp_mean"] = float(np.mean(resp_window))
    features["resp_std"] = float(np.std(resp_window))
    features["resp_range"] = float(np.ptp(resp_window))
    features["resp_kurtosis"] = float(kurtosis(resp_window))

    return features


def process_record(record_name, window_sec=30.0):
    """Process a single BIDMC record into windowed features."""
    try:
        record = wfdb.rdrecord(record_name, pn_dir=BIDMC_DB)
    except Exception as e:
        log.warning(f"  Failed to load {record_name}: {e}")
        return []

    sig_names = [s.lower() for s in record.sig_name]

    pleth_idx = next((i for i, s in enumerate(sig_names) if "pleth" in s), None)
    resp_idx = next((i for i, s in enumerate(sig_names) if "resp" in s), None)

    if pleth_idx is None or resp_idx is None:
        log.warning(f"  {record_name}: missing PLETH or RESP channel")
        return []

    ppg = record.p_signal[:, pleth_idx]
    resp = record.p_signal[:, resp_idx]

    window_samples = int(window_sec * SR)
    step_samples = window_samples // 2
    total_samples = len(ppg)

    windows = []
    for start in range(0, total_samples - window_samples, step_samples):
        end = start + window_samples
        ppg_win = ppg[start:end]
        resp_win = resp[start:end]

        if np.any(np.isnan(ppg_win)) or np.any(np.isnan(resp_win)):
            continue

        resp_rate = compute_respiratory_rate(resp_win, sr=SR)
        if resp_rate <= 0:
            continue

        ppg_feats = extract_ppg_features(ppg_win, sr=SR)
        resp_feats = extract_resp_features(resp_win, sr=SR)

        features = {**ppg_feats, **resp_feats}
        features["respiratory_rate"] = resp_rate
        features["risk_score"] = derive_risk_score(resp_rate)
        features["risk_category"] = derive_risk_category(resp_rate)
        features["record"] = record_name
        features["start_sample"] = start
        features["end_sample"] = end
        features["start_sec"] = start / SR
        features["end_sec"] = end / SR
        windows.append(features)

    return windows


def run_pipeline():
    t0 = time.time()

    record_list = wfdb.get_record_list(BIDMC_DB)
    log.info(f"BIDMC: {len(record_list)} records found")

    all_windows = []
    for i, rec in enumerate(record_list):
        log.info(f"  [{i+1}/{len(record_list)}] Processing {rec}...")
        windows = process_record(rec)
        all_windows.extend(windows)
        log.info(f"    → {len(windows)} windows")

    df = pd.DataFrame(all_windows)
    log.info(f"Total windows: {len(df)}")
    log.info(f"Respiratory rate stats:\n{df['respiratory_rate'].describe()}")
    log.info(f"Risk distribution:\n{df['risk_category'].value_counts()}")

    # Map records to S2-S17
    records = sorted(df["record"].unique())
    record_to_subject = {}
    for i, rec in enumerate(records):
        subj = WESAD_SUBJECTS[i % len(WESAD_SUBJECTS)]
        record_to_subject[rec] = subj
    df["subject"] = df["record"].map(record_to_subject)
    df["window_idx"] = df.groupby("subject").cumcount()

    # Add label + label_name for compatibility with existing pipeline
    df["label_name"] = df["risk_category"]
    df["label"] = df["risk_category"].map({"normal": 0, "tachypnea": 1, "bradypnea": 2, "distress": 3, "unknown": 4})
    df["purity"] = 1.0

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "features_respiratory.parquet"
    df.to_parquet(out_path, index=False)
    df.to_csv(OUTPUT_DIR / "features_respiratory.csv", index=False)

    elapsed = time.time() - t0
    log.info(f"Saved {len(df)} windows to {out_path} in {elapsed:.1f}s")
    log.info(f"Subjects: {sorted(df['subject'].unique())}")

    return df


if __name__ == "__main__":
    run_pipeline()
