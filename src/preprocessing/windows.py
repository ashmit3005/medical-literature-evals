"""
Windowing logic for segmenting continuous signals into fixed-length windows.

Each window gets a single label (majority vote from the per-sample labels).
Windows where the majority label is not a target class are discarded.
"""

import numpy as np
from typing import Optional


TARGET_LABELS = {1, 2, 3}  # baseline, stress, amusement
CHEST_SR = 700


def compute_windows(
    n_samples: int,
    sr: int = CHEST_SR,
    window_sec: float = 30.0,
    step_sec: Optional[float] = None,
) -> list[tuple[int, int]]:
    """
    Compute (start, end) index pairs for sliding windows.

    Args:
        n_samples: Total number of samples in the signal.
        sr: Sampling rate in Hz.
        window_sec: Window duration in seconds.
        step_sec: Step size in seconds (defaults to window_sec / 2 for 50% overlap).

    Returns:
        List of (start_idx, end_idx) tuples.
    """
    if step_sec is None:
        step_sec = window_sec / 2

    window_len = int(window_sec * sr)
    step_len = int(step_sec * sr)

    windows = []
    start = 0
    while start + window_len <= n_samples:
        windows.append((start, start + window_len))
        start += step_len

    return windows


def majority_label(labels: np.ndarray) -> int:
    """Return the most frequent label in a window."""
    values, counts = np.unique(labels, return_counts=True)
    return int(values[np.argmax(counts)])


def label_purity(labels: np.ndarray) -> float:
    """Fraction of samples in the window that match the majority label."""
    _, counts = np.unique(labels, return_counts=True)
    return float(np.max(counts) / len(labels))


def window_signals(
    signals: dict[str, np.ndarray],
    labels: np.ndarray,
    sr: int = CHEST_SR,
    window_sec: float = 30.0,
    step_sec: Optional[float] = None,
    min_purity: float = 0.8,
) -> list[dict]:
    """
    Segment preprocessed signals into labeled windows.

    Args:
        signals: Dict of signal_name -> 1D array (all same length, all at `sr`).
        labels: 1D label array aligned with signals.
        sr: Sampling rate.
        window_sec: Window length in seconds.
        step_sec: Step size (default: 50% overlap).
        min_purity: Discard windows where majority label covers less than this fraction.
                    Prevents training on ambiguous transition windows.

    Returns:
        List of dicts, each with keys: 'signals' (dict of windowed arrays),
        'label', 'purity', 'start_idx', 'end_idx'.
    """
    ref_sig = next(iter(signals.values()))
    n_samples = len(ref_sig)
    assert len(labels) == n_samples, f"Label/signal length mismatch: {len(labels)} vs {n_samples}"

    win_indices = compute_windows(n_samples, sr, window_sec, step_sec)
    windows = []

    for start, end in win_indices:
        win_labels = labels[start:end]
        lbl = majority_label(win_labels)

        if lbl not in TARGET_LABELS:
            continue

        purity = label_purity(win_labels)
        if purity < min_purity:
            continue

        win_signals = {name: sig[start:end] for name, sig in signals.items()}
        windows.append({
            "signals": win_signals,
            "label": lbl,
            "purity": purity,
            "start_idx": start,
            "end_idx": end,
        })

    return windows
