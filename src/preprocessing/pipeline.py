"""
End-to-end preprocessing pipeline.

Loads raw WESAD pickle files → cleans signals → windows → extracts features
→ produces a single DataFrame (one row per window) saved as parquet.
"""

import pickle
import logging
import time
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

from src.preprocessing.signals import preprocess_chest, CHEST_SR
from src.preprocessing.windows import window_signals
from src.preprocessing.features import extract_all_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "WESAD"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

LABEL_MAP = {1: "baseline", 2: "stress", 3: "amusement"}


def load_subject(subject_id: str) -> dict:
    pkl_path = DATA_DIR / subject_id / f"{subject_id}.pkl"
    with open(pkl_path, "rb") as f:
        data = pickle.load(f, encoding="latin1")
    return data


def process_subject(
    subject_id: str,
    window_sec: float = 30.0,
    step_sec: Optional[float] = None,
    min_purity: float = 0.8,
) -> pd.DataFrame:
    """
    Full pipeline for one subject: load → clean → window → extract features.

    Returns a DataFrame with one row per window, columns = features + metadata.
    """
    t0 = time.time()
    log.info(f"[{subject_id}] Loading pickle...")
    raw = load_subject(subject_id)

    log.info(f"[{subject_id}] Preprocessing chest signals...")
    cleaned = preprocess_chest(raw["signal"]["chest"])
    labels = raw["label"].flatten()

    log.info(f"[{subject_id}] Windowing ({window_sec}s, purity >= {min_purity})...")
    windows = window_signals(
        signals=cleaned,
        labels=labels,
        sr=CHEST_SR,
        window_sec=window_sec,
        step_sec=step_sec,
        min_purity=min_purity,
    )
    log.info(f"[{subject_id}] {len(windows)} target windows extracted")

    log.info(f"[{subject_id}] Extracting features...")
    rows = []
    for i, win in enumerate(windows):
        feats = extract_all_features(win["signals"], sr=CHEST_SR)
        feats["subject"] = subject_id
        feats["label"] = win["label"]
        feats["label_name"] = LABEL_MAP[win["label"]]
        feats["purity"] = win["purity"]
        feats["window_idx"] = i
        feats["start_sample"] = win["start_idx"]
        feats["end_sample"] = win["end_idx"]
        feats["start_sec"] = win["start_idx"] / CHEST_SR
        feats["end_sec"] = win["end_idx"] / CHEST_SR
        rows.append(feats)

    elapsed = time.time() - t0
    log.info(f"[{subject_id}] Done in {elapsed:.1f}s — {len(rows)} windows")
    return pd.DataFrame(rows)


def run_pipeline(
    subjects: Optional[list[str]] = None,
    window_sec: float = 30.0,
    step_sec: Optional[float] = None,
    min_purity: float = 0.8,
    output_name: str = "features",
) -> pd.DataFrame:
    """
    Run the full pipeline across all (or selected) subjects.

    Saves results to data/processed/{output_name}.parquet and .csv.
    """
    if subjects is None:
        subjects = sorted([
            d.name for d in DATA_DIR.iterdir()
            if d.is_dir() and d.name.startswith("S")
        ])

    log.info(f"Running pipeline for {len(subjects)} subjects: {subjects}")
    log.info(f"  window_sec={window_sec}, step_sec={step_sec}, min_purity={min_purity}")

    all_dfs = []
    for subj in subjects:
        df = process_subject(subj, window_sec, step_sec, min_purity)
        all_dfs.append(df)

    df_all = pd.concat(all_dfs, ignore_index=True)

    # Report
    log.info("=" * 60)
    log.info(f"PIPELINE COMPLETE")
    log.info(f"  Total windows: {len(df_all)}")
    log.info(f"  Label distribution:")
    for lbl_name, count in df_all["label_name"].value_counts().items():
        pct = count / len(df_all) * 100
        log.info(f"    {lbl_name:>12s}: {count:>5d} ({pct:.1f}%)")

    feature_cols = [c for c in df_all.columns if c not in {
        "subject", "label", "label_name", "purity", "window_idx",
        "start_sample", "end_sample", "start_sec", "end_sec"
    }]
    nan_counts = df_all[feature_cols].isna().sum()
    if nan_counts.any():
        log.warning(f"  Features with NaN values:")
        for feat, cnt in nan_counts[nan_counts > 0].items():
            log.warning(f"    {feat}: {cnt} NaN ({cnt/len(df_all)*100:.1f}%)")
    else:
        log.info(f"  No NaN values in any features")

    log.info(f"  Feature columns: {len(feature_cols)}")

    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    parquet_path = OUTPUT_DIR / f"{output_name}.parquet"
    csv_path = OUTPUT_DIR / f"{output_name}.csv"
    df_all.to_parquet(parquet_path, index=False)
    df_all.to_csv(csv_path, index=False)
    log.info(f"  Saved: {parquet_path}")
    log.info(f"  Saved: {csv_path}")

    return df_all


if __name__ == "__main__":
    run_pipeline()
