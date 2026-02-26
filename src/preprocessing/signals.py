"""
Signal-level preprocessing for WESAD chest and wrist data.

Operates on raw numpy arrays from the pickle files.
Each function takes a 1D signal and returns a cleaned 1D signal
of the same length (no windowing here).
"""

import numpy as np
from scipy.signal import butter, filtfilt, medfilt


CHEST_SR = 700  # Hz


def bandpass_filter(signal: np.ndarray, lowcut: float, highcut: float,
                    sr: int = CHEST_SR, order: int = 4) -> np.ndarray:
    nyq = sr / 2
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return filtfilt(b, a, signal)


def lowpass_filter(signal: np.ndarray, cutoff: float,
                   sr: int = CHEST_SR, order: int = 4) -> np.ndarray:
    nyq = sr / 2
    b, a = butter(order, cutoff / nyq, btype="low")
    return filtfilt(b, a, signal)


def clean_ecg(ecg: np.ndarray, sr: int = CHEST_SR) -> np.ndarray:
    """Bandpass filter ECG to 0.5–40 Hz (removes baseline wander + high-freq noise)."""
    return bandpass_filter(ecg, lowcut=0.5, highcut=40.0, sr=sr)


def clean_eda(eda: np.ndarray, sr: int = CHEST_SR) -> np.ndarray:
    """Low-pass filter EDA at 5 Hz (EDA is a slow signal, anything above is noise)."""
    return lowpass_filter(eda, cutoff=5.0, sr=sr)


def clean_resp(resp: np.ndarray, sr: int = CHEST_SR) -> np.ndarray:
    """
    Low-pass filter respiration at 1 Hz then downsample to 10 Hz for feature extraction.
    Bandpass at 0.1 Hz / 700 Hz Nyquist is numerically unstable, so we downsample first,
    then apply the bandpass at a manageable ratio.
    """
    ds_factor = sr // 10  # 700 -> 10 Hz
    resp_ds = resp[::ds_factor]
    # At 10 Hz, bandpass 0.1–1 Hz is stable (normalized: 0.01–0.1)
    filtered = bandpass_filter(resp_ds, lowcut=0.1, highcut=1.0, sr=10, order=2)
    # Upsample back to original rate via linear interpolation
    x_ds = np.arange(len(filtered))
    x_full = np.linspace(0, len(filtered) - 1, len(resp))
    return np.interp(x_full, x_ds, filtered)


def clean_emg(emg: np.ndarray, sr: int = CHEST_SR) -> np.ndarray:
    """Bandpass filter EMG to 20–450 Hz (standard EMG frequency band)."""
    highcut = min(450.0, sr / 2 - 1)
    return bandpass_filter(emg, lowcut=20.0, highcut=highcut, sr=sr)


def acc_magnitude(acc: np.ndarray) -> np.ndarray:
    """Convert 3-axis acceleration (N,3) to scalar magnitude (N,)."""
    return np.sqrt(np.sum(acc ** 2, axis=1))


def preprocess_chest(chest_signals: dict, sr: int = CHEST_SR) -> dict:
    """Apply all cleaning to a subject's chest signals. Returns same-shaped dict."""
    return {
        "ECG": clean_ecg(chest_signals["ECG"].flatten(), sr),
        "EDA": clean_eda(chest_signals["EDA"].flatten(), sr),
        "Resp": clean_resp(chest_signals["Resp"].flatten(), sr),
        "EMG": clean_emg(chest_signals["EMG"].flatten(), sr),
        "Temp": chest_signals["Temp"].flatten().astype(np.float64),
        "ACC_mag": acc_magnitude(chest_signals["ACC"]),
        "ACC_x": chest_signals["ACC"][:, 0],
        "ACC_y": chest_signals["ACC"][:, 1],
        "ACC_z": chest_signals["ACC"][:, 2],
    }


def preprocess_wrist(wrist_signals: dict) -> dict:
    """Minimal cleaning for wrist signals (lower sample rates, less filtering needed)."""
    return {
        "BVP": wrist_signals["BVP"].flatten(),
        "EDA": wrist_signals["EDA"].flatten(),
        "TEMP": wrist_signals["TEMP"].flatten(),
        "ACC_mag": acc_magnitude(wrist_signals["ACC"]),
    }
