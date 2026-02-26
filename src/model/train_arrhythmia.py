"""
Train arrhythmia classifier on MIT-BIH features.

Same approach as stress classifier: XGBoost + LOSO CV + Platt calibration.
Saves artifacts to models/arrhythmia_classifier/.
"""

import json
import logging
import time
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score, accuracy_score, classification_report
from xgboost import XGBClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features_arrhythmia.parquet"
MODEL_DIR = PROJECT_ROOT / "models" / "arrhythmia_classifier"

META_COLS = {
    "subject", "label", "label_name", "purity", "record",
    "start_sample", "end_sample", "start_sec", "end_sec", "window_idx",
}

LABEL_NAMES = ["normal", "supraventricular", "ventricular"]


def train():
    t0 = time.time()
    df = pd.read_parquet(FEATURES_PATH)
    log.info(f"Loaded {len(df)} windows, labels: {df['label_name'].value_counts().to_dict()}")

    # Drop fusion (too few samples) — keep N, S, V
    df = df[df["label_name"].isin(LABEL_NAMES)].copy()

    # Remap labels to 0-indexed
    label_remap = {"normal": 0, "supraventricular": 1, "ventricular": 2}
    label_unremap = {v: k for k, v in label_remap.items()}
    df["label_idx"] = df["label_name"].map(label_remap)

    feature_cols = sorted([c for c in df.columns if c not in META_COLS and c != "label_idx"])
    log.info(f"Features: {len(feature_cols)}")

    X = df[feature_cols].values
    y = df["label_idx"].values
    subjects = df["subject"].values

    # Replace NaN/Inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # Class weights (inverse frequency)
    unique, counts = np.unique(y, return_counts=True)
    total = len(y)
    weights = {int(c): total / (len(unique) * cnt) for c, cnt in zip(unique, counts)}
    sample_weights = np.array([weights[yi] for yi in y])

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # LOSO CV
    unique_subjects = sorted(set(subjects))
    log.info(f"Running LOSO CV across {len(unique_subjects)} subjects...")

    all_y_true, all_y_pred, all_y_proba = [], [], []
    fold_metrics = []

    for fold_subj in unique_subjects:
        mask = subjects == fold_subj
        X_train, y_train, w_train = X_scaled[~mask], y[~mask], sample_weights[~mask]
        X_test, y_test = X_scaled[mask], y[mask]

        if len(np.unique(y_test)) < 1:
            continue

        model = XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            use_label_encoder=False,
            eval_metric="mlogloss",
            verbosity=0,
        )
        model.fit(X_train, y_train, sample_weight=w_train)

        preds = model.predict(X_test)
        proba = model.predict_proba(X_test)

        all_y_true.extend(y_test)
        all_y_pred.extend(preds)
        all_y_proba.extend(proba)

        acc = accuracy_score(y_test, preds)
        fold_metrics.append({"subject": fold_subj, "accuracy": acc, "n_windows": int(mask.sum())})
        log.info(f"  {fold_subj}: acc={acc:.1%} ({mask.sum()} windows)")

    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)

    overall_acc = accuracy_score(all_y_true, all_y_pred)
    overall_f1 = f1_score(all_y_true, all_y_pred, average="macro")
    log.info(f"\nOverall: acc={overall_acc:.1%}, F1-macro={overall_f1:.3f}")
    log.info(f"\n{classification_report(all_y_true, all_y_pred, target_names=LABEL_NAMES)}")

    # Train final model on all data
    log.info("Training final model on all data...")
    final_model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric="mlogloss",
        verbosity=0,
    )
    final_model.fit(X_scaled, y, sample_weight=sample_weights)

    # Platt calibration
    log.info("Calibrating probabilities...")
    cal_model = CalibratedClassifierCV(final_model, cv=3, method="sigmoid")
    cal_model.fit(X_scaled.astype(np.float64), y)

    # Feature importances
    importances = final_model.feature_importances_
    fi = sorted(
        [{"feature": f, "importance": float(imp)} for f, imp in zip(feature_cols, importances)],
        key=lambda x: -x["importance"],
    )

    # Save
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_DIR / "xgb_model.joblib")
    joblib.dump(cal_model, MODEL_DIR / "calibrated_model.joblib")
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")

    metadata = {
        "task": "arrhythmia_classification",
        "dataset": "MIT-BIH Arrhythmia Database",
        "label_names": LABEL_NAMES,
        "label_remap": label_remap,
        "label_unremap": {str(k): v for k, v in label_unremap.items()},
        "feature_columns": feature_cols,
        "feature_importances": fi,
        "cv_accuracy": float(overall_acc),
        "cv_f1_macro": float(overall_f1),
        "fold_metrics": fold_metrics,
        "n_windows": int(len(df)),
    }
    with open(MODEL_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    log.info(f"Artifacts saved to {MODEL_DIR}")
    log.info(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    train()
