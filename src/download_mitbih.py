"""
Download and preprocess MIT-BIH Arrhythmia Database for cardiac arrhythmia screening.

Downloads ECG records from PhysioNet, segments into 30s windows (matching WESAD),
extracts features, maps to S2-S17 subjects, and saves as parquet.

AAMI beat classes:
  N — Normal (includes normal, bundle branch block, escape)
  S — Supraventricular ectopic (atrial premature, aberrated atrial premature, etc.)
  V — Ventricular ectopic (PVC, ventricular escape)
  F — Fusion of ventricular and normal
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
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "mitbih"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

MITBIH_DB = "mitdb"
MITBIH_SR = 360

# AAMI mapping: annotation symbol → AAMI class
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",   # Normal
    "A": "S", "a": "S", "J": "S", "S": "S",               # Supraventricular
    "V": "V", "E": "V",                                     # Ventricular
    "F": "F",                                                # Fusion
}

AAMI_LABELS = {"N": 0, "S": 1, "V": 2, "F": 3}
AAMI_NAMES = {0: "normal", 1: "supraventricular", 2: "ventricular", 3: "fusion"}

WESAD_SUBJECTS = [f"S{i}" for i in [2,3,4,5,6,7,8,9,10,11,13,14,15,16,17]]


def bandpass_filter(signal, lowcut=0.5, highcut=45.0, sr=360, order=3):
    nyq = sr / 2
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return filtfilt(b, a, signal)


def extract_ecg_features(ecg_window, sr=MITBIH_SR):
    """Extract HRV + morphological features from a single ECG window."""
    features = {}

    # R-peak detection
    peaks, props = find_peaks(ecg_window, distance=int(sr * 0.4), height=np.percentile(ecg_window, 70))

    if len(peaks) >= 3:
        rr = np.diff(peaks) / sr * 1000  # ms
        features["hr_mean"] = 60000 / np.mean(rr) if np.mean(rr) > 0 else 0
        features["hr_std"] = 60000 / np.std(rr) if np.std(rr) > 0 else 0
        features["rmssd"] = np.sqrt(np.mean(np.diff(rr) ** 2))
        features["sdnn"] = np.std(rr)
        features["pnn50"] = np.sum(np.abs(np.diff(rr)) > 50) / len(rr) * 100 if len(rr) > 1 else 0
        features["rr_mean"] = np.mean(rr)
        features["rr_std"] = np.std(rr)
        features["rr_range"] = np.ptp(rr)
    else:
        features["hr_mean"] = 0
        features["hr_std"] = 0
        features["rmssd"] = 0
        features["sdnn"] = 0
        features["pnn50"] = 0
        features["rr_mean"] = 0
        features["rr_std"] = 0
        features["rr_range"] = 0

    # Morphological features
    features["ecg_mean"] = float(np.mean(ecg_window))
    features["ecg_std"] = float(np.std(ecg_window))
    features["ecg_kurtosis"] = float(kurtosis(ecg_window))
    features["ecg_skew"] = float(skew(ecg_window))
    features["ecg_rms"] = float(np.sqrt(np.mean(ecg_window ** 2)))
    features["ecg_zcr"] = float(np.sum(np.diff(np.sign(ecg_window)) != 0) / len(ecg_window))
    features["ecg_max"] = float(np.max(ecg_window))
    features["ecg_min"] = float(np.min(ecg_window))
    features["ecg_range"] = float(np.ptp(ecg_window))

    # Peak amplitude stats
    if len(peaks) >= 2:
        peak_amps = ecg_window[peaks]
        features["peak_mean"] = float(np.mean(peak_amps))
        features["peak_std"] = float(np.std(peak_amps))
        features["peak_count"] = float(len(peaks))
    else:
        features["peak_mean"] = 0
        features["peak_std"] = 0
        features["peak_count"] = 0

    return features


def get_window_label(annotations, start_sample, end_sample):
    """Determine the AAMI label for a window based on majority beat class."""
    beat_counts = {"N": 0, "S": 0, "V": 0, "F": 0}

    for i, sample in enumerate(annotations.sample):
        if start_sample <= sample < end_sample:
            symbol = annotations.symbol[i]
            aami = AAMI_MAP.get(symbol)
            if aami and aami in beat_counts:
                beat_counts[aami] += 1

    total = sum(beat_counts.values())
    if total == 0:
        return None, 0.0

    majority_class = max(beat_counts, key=beat_counts.get)
    purity = beat_counts[majority_class] / total
    return majority_class, purity


def process_record(record_name, window_sec=30.0, min_purity=0.7):
    """Process a single MIT-BIH record into windowed features."""
    try:
        record = wfdb.rdrecord(record_name, pn_dir=MITBIH_DB)
        ann = wfdb.rdann(record_name, "atr", pn_dir=MITBIH_DB)
    except Exception as e:
        log.warning(f"  Failed to load {record_name}: {e}")
        return []

    ecg = record.p_signal[:, 0]  # Lead MLII
    ecg = bandpass_filter(ecg, sr=MITBIH_SR)

    window_samples = int(window_sec * MITBIH_SR)
    step_samples = window_samples // 2  # 50% overlap
    total_samples = len(ecg)

    windows = []
    for start in range(0, total_samples - window_samples, step_samples):
        end = start + window_samples
        aami_class, purity = get_window_label(ann, start, end)

        if aami_class is None or purity < min_purity:
            continue

        ecg_window = ecg[start:end]
        features = extract_ecg_features(ecg_window, sr=MITBIH_SR)
        features["label"] = AAMI_LABELS[aami_class]
        features["label_name"] = AAMI_NAMES[AAMI_LABELS[aami_class]]
        features["purity"] = purity
        features["record"] = record_name
        features["start_sample"] = start
        features["end_sample"] = end
        features["start_sec"] = start / MITBIH_SR
        features["end_sec"] = end / MITBIH_SR
        windows.append(features)

    return windows


def run_pipeline():
    """Download, process, and save MIT-BIH arrhythmia features."""
    t0 = time.time()

    record_list = wfdb.get_record_list(MITBIH_DB)
    log.info(f"MIT-BIH: {len(record_list)} records found")

    all_windows = []
    for i, rec in enumerate(record_list):
        log.info(f"  [{i+1}/{len(record_list)}] Processing {rec}...")
        windows = process_record(rec)
        all_windows.extend(windows)
        log.info(f"    → {len(windows)} windows")

    df = pd.DataFrame(all_windows)
    log.info(f"Total windows: {len(df)}")
    log.info(f"Label distribution:\n{df['label_name'].value_counts()}")

    # Map MIT-BIH records to WESAD subjects S2-S17
    records = sorted(df["record"].unique())
    record_to_subject = {}
    for i, rec in enumerate(records):
        subj = WESAD_SUBJECTS[i % len(WESAD_SUBJECTS)]
        record_to_subject[rec] = subj
    df["subject"] = df["record"].map(record_to_subject)

    # Add window_idx per subject
    df["window_idx"] = df.groupby("subject").cumcount()

    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "features_arrhythmia.parquet"
    csv_path = OUTPUT_DIR / "features_arrhythmia.csv"
    df.to_parquet(out_path, index=False)
    df.to_csv(csv_path, index=False)

    elapsed = time.time() - t0
    log.info(f"Saved {len(df)} windows to {out_path} in {elapsed:.1f}s")
    log.info(f"Subjects: {sorted(df['subject'].unique())}")
    log.info(f"Features: {[c for c in df.columns if c not in {'label','label_name','purity','record','start_sample','end_sample','start_sec','end_sec','subject','window_idx'}]}")

    return df


if __name__ == "__main__":
    run_pipeline()
