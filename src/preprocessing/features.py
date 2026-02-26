"""
Feature extraction from a single window of preprocessed signals.

Each function takes a 1D signal window and returns a dict of named features.
The extract_all_features() function orchestrates everything and returns
one flat dict per window — one row of the final feature matrix.
"""

import numpy as np
import warnings
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew


CHEST_SR = 700


# ---------------------------------------------------------------------------
# ECG / HRV features
# ---------------------------------------------------------------------------

def _detect_r_peaks(ecg: np.ndarray, sr: int = CHEST_SR) -> np.ndarray:
    """Simple R-peak detection via amplitude thresholding + minimum distance."""
    min_distance = int(0.4 * sr)  # at least 400ms between beats (max ~150 bpm)
    threshold = np.mean(ecg) + 0.6 * np.std(ecg)
    peaks, _ = find_peaks(ecg, height=threshold, distance=min_distance)
    return peaks


def hrv_features(ecg: np.ndarray, sr: int = CHEST_SR) -> dict:
    """
    Heart Rate Variability features from ECG.

    Features:
        hr_mean: Mean heart rate (bpm)
        hr_std: Heart rate variability (bpm std)
        rmssd: Root mean square of successive RR differences (ms) — parasympathetic tone
        sdnn: Standard deviation of RR intervals (ms) — overall HRV
        pnn50: % of successive RR intervals differing by >50ms
        rr_mean: Mean RR interval (ms)
    """
    peaks = _detect_r_peaks(ecg, sr)

    if len(peaks) < 3:
        return {
            "hr_mean": np.nan, "hr_std": np.nan, "rmssd": np.nan,
            "sdnn": np.nan, "pnn50": np.nan, "rr_mean": np.nan,
        }

    rr_intervals = np.diff(peaks) / sr * 1000  # in ms

    # Filter physiologically implausible RR intervals (< 300ms or > 2000ms)
    rr_intervals = rr_intervals[(rr_intervals > 300) & (rr_intervals < 2000)]

    if len(rr_intervals) < 2:
        return {
            "hr_mean": np.nan, "hr_std": np.nan, "rmssd": np.nan,
            "sdnn": np.nan, "pnn50": np.nan, "rr_mean": np.nan,
        }

    hr = 60000.0 / rr_intervals  # bpm
    successive_diffs = np.diff(rr_intervals)

    return {
        "hr_mean": float(np.mean(hr)),
        "hr_std": float(np.std(hr)),
        "rmssd": float(np.sqrt(np.mean(successive_diffs ** 2))),
        "sdnn": float(np.std(rr_intervals)),
        "pnn50": float(np.sum(np.abs(successive_diffs) > 50) / len(successive_diffs) * 100),
        "rr_mean": float(np.mean(rr_intervals)),
    }


# ---------------------------------------------------------------------------
# EDA features
# ---------------------------------------------------------------------------

def eda_features(eda: np.ndarray, sr: int = CHEST_SR) -> dict:
    """
    Electrodermal Activity features.

    Features:
        eda_mean: Mean skin conductance level (tonic component)
        eda_std: Variability of skin conductance
        eda_min / eda_max / eda_range: Range stats
        scr_count: Number of skin conductance responses (phasic peaks)
        eda_slope: Linear trend over the window (increasing = arousal rising)
    """
    mean_val = float(np.mean(eda))
    std_val = float(np.std(eda))

    # SCR detection: peaks in the derivative (rapid rises)
    eda_diff = np.diff(eda)
    scr_threshold = np.mean(eda_diff) + 2 * np.std(eda_diff)
    min_distance = int(1.0 * sr)  # at least 1s between SCRs
    peaks, _ = find_peaks(eda_diff, height=max(scr_threshold, 1e-6), distance=min_distance)

    # Linear slope via least squares
    t = np.arange(len(eda)) / sr
    slope = float(np.polyfit(t, eda, 1)[0]) if len(eda) > 1 else 0.0

    return {
        "eda_mean": mean_val,
        "eda_std": std_val,
        "eda_min": float(np.min(eda)),
        "eda_max": float(np.max(eda)),
        "eda_range": float(np.max(eda) - np.min(eda)),
        "scr_count": len(peaks),
        "eda_slope": slope,
    }


# ---------------------------------------------------------------------------
# Respiration features
# ---------------------------------------------------------------------------

def resp_features(resp: np.ndarray, sr: int = CHEST_SR) -> dict:
    """
    Respiration features.

    Features:
        resp_rate: Breathing rate (breaths/min) from peak counting
        resp_depth_mean: Mean breath amplitude (peak-to-trough)
        resp_depth_std: Variability in breath depth
        resp_std: Overall signal variability
    """
    min_distance = int(1.5 * sr)  # min 1.5s between breaths (~40 bpm max)
    peaks, _ = find_peaks(resp, distance=min_distance)
    troughs, _ = find_peaks(-resp, distance=min_distance)

    duration_sec = len(resp) / sr
    resp_rate = len(peaks) / duration_sec * 60 if len(peaks) > 0 else np.nan

    if len(peaks) > 1 and len(troughs) > 0:
        n_breaths = min(len(peaks), len(troughs))
        depths = np.abs(resp[peaks[:n_breaths]] - resp[troughs[:n_breaths]])
        depth_mean = float(np.mean(depths))
        depth_std = float(np.std(depths))
    else:
        depth_mean = np.nan
        depth_std = np.nan

    return {
        "resp_rate": float(resp_rate) if not np.isnan(resp_rate) else np.nan,
        "resp_depth_mean": depth_mean,
        "resp_depth_std": depth_std,
        "resp_std": float(np.std(resp)),
    }


# ---------------------------------------------------------------------------
# Temperature features
# ---------------------------------------------------------------------------

def temp_features(temp: np.ndarray, sr: int = CHEST_SR) -> dict:
    """Temperature: mean, range, and linear slope."""
    t = np.arange(len(temp)) / sr
    slope = float(np.polyfit(t, temp, 1)[0]) if len(temp) > 1 else 0.0

    return {
        "temp_mean": float(np.mean(temp)),
        "temp_std": float(np.std(temp)),
        "temp_min": float(np.min(temp)),
        "temp_max": float(np.max(temp)),
        "temp_range": float(np.max(temp) - np.min(temp)),
        "temp_slope": slope,
    }


# ---------------------------------------------------------------------------
# EMG features
# ---------------------------------------------------------------------------

def emg_features(emg: np.ndarray, sr: int = CHEST_SR) -> dict:
    """EMG: RMS energy, mean absolute value, zero-crossing rate."""
    abs_emg = np.abs(emg)
    zero_crossings = np.sum(np.diff(np.sign(emg)) != 0)

    return {
        "emg_rms": float(np.sqrt(np.mean(emg ** 2))),
        "emg_mean_abs": float(np.mean(abs_emg)),
        "emg_std": float(np.std(emg)),
        "emg_zcr": float(zero_crossings / (len(emg) / sr)),  # per second
    }


# ---------------------------------------------------------------------------
# Accelerometer features
# ---------------------------------------------------------------------------

def acc_features(acc_mag: np.ndarray, sr: int = CHEST_SR) -> dict:
    """Acceleration magnitude: mean, std, range, energy."""
    return {
        "acc_mean": float(np.mean(acc_mag)),
        "acc_std": float(np.std(acc_mag)),
        "acc_range": float(np.max(acc_mag) - np.min(acc_mag)),
        "acc_kurtosis": float(kurtosis(acc_mag)),
        "acc_skew": float(skew(acc_mag)),
    }


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def extract_all_features(window_signals: dict, sr: int = CHEST_SR) -> dict:
    """
    Extract all features from a single window's signals.

    Args:
        window_signals: Dict with keys like 'ECG', 'EDA', 'Resp', 'EMG',
                        'Temp', 'ACC_mag' — each a 1D numpy array.
        sr: Sampling rate.

    Returns:
        Flat dict of all feature names -> values.
    """
    features = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        if "ECG" in window_signals:
            features.update(hrv_features(window_signals["ECG"], sr))

        if "EDA" in window_signals:
            features.update(eda_features(window_signals["EDA"], sr))

        if "Resp" in window_signals:
            features.update(resp_features(window_signals["Resp"], sr))

        if "Temp" in window_signals:
            features.update(temp_features(window_signals["Temp"], sr))

        if "EMG" in window_signals:
            features.update(emg_features(window_signals["EMG"], sr))

        if "ACC_mag" in window_signals:
            features.update(acc_features(window_signals["ACC_mag"], sr))

    return features
