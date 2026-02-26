"""
Train respiratory rate regressor on BIDMC PPG/Resp features.

Unlike the stress/arrhythmia tasks which are classifiers, this is
XGBoost REGRESSION + LOSO CV. The model predicts continuous respiratory
rate (breaths/min), and risk categories are derived post-prediction.

Saves artifacts to models/respiratory_regressor/.
"""

import json
import logging
import time
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
)
from xgboost import XGBRegressor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features_respiratory.parquet"
MODEL_DIR = PROJECT_ROOT / "models" / "respiratory_regressor"

META_COLS = {
    "subject", "label", "label_name", "purity", "record",
    "start_sample", "end_sample", "start_sec", "end_sec",
    "window_idx", "risk_category", "risk_score", "respiratory_rate",
}

RISK_THRESHOLDS = {
    "distress_low": 8,
    "bradypnea": 12,
    "normal_high": 20,
    "tachypnea": 28,
}


def derive_risk_category(rr):
    if rr < 8:
        return "distress"
    if rr < 12:
        return "bradypnea"
    if rr <= 20:
        return "normal"
    if rr <= 28:
        return "tachypnea"
    return "distress"


def train():
    t0 = time.time()
    df = pd.read_parquet(FEATURES_PATH)
    log.info(f"Loaded {len(df)} windows")

    target_col = "respiratory_rate"
    feature_cols = sorted([
        c for c in df.columns
        if c not in META_COLS and c != target_col
    ])
    log.info(f"Features: {len(feature_cols)}")
    log.info(f"Target stats:\n{df[target_col].describe()}")

    X = df[feature_cols].values
    y = df[target_col].values
    subjects = df["subject"].values

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # LOSO cross-validation
    unique_subjects = sorted(set(subjects))
    log.info(f"Running LOSO CV across {len(unique_subjects)} subjects...")

    all_y_true, all_y_pred = [], []
    fold_metrics = []

    for fold_subj in unique_subjects:
        mask = subjects == fold_subj
        X_train, y_train = X_scaled[~mask], y[~mask]
        X_test, y_test = X_scaled[mask], y[mask]

        model = XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            verbosity=0,
        )
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        all_y_true.extend(y_test)
        all_y_pred.extend(preds)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds) if len(y_test) > 1 else 0
        fold_metrics.append({
            "subject": fold_subj,
            "mae": float(mae),
            "rmse": float(rmse),
            "r2": float(r2),
            "n_windows": int(mask.sum()),
        })
        log.info(f"  {fold_subj}: MAE={mae:.2f} bpm, RMSE={rmse:.2f}, R²={r2:.3f} ({mask.sum()} windows)")

    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)

    overall_mae = mean_absolute_error(all_y_true, all_y_pred)
    overall_rmse = np.sqrt(mean_squared_error(all_y_true, all_y_pred))
    overall_r2 = r2_score(all_y_true, all_y_pred)

    # Risk category accuracy (derived from predicted RR)
    true_cats = [derive_risk_category(rr) for rr in all_y_true]
    pred_cats = [derive_risk_category(rr) for rr in all_y_pred]
    risk_accuracy = np.mean([t == p for t, p in zip(true_cats, pred_cats)])

    log.info(f"\nOverall: MAE={overall_mae:.2f} bpm, RMSE={overall_rmse:.2f}, R²={overall_r2:.3f}")
    log.info(f"Risk category accuracy: {risk_accuracy:.1%}")

    # Prediction residual distribution (for confidence intervals)
    residuals = all_y_pred - all_y_true
    residual_std = float(np.std(residuals))
    residual_mean = float(np.mean(residuals))
    log.info(f"Residual: mean={residual_mean:.3f}, std={residual_std:.3f}")

    # Train final model on all data
    log.info("Training final model on all data...")
    final_model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        verbosity=0,
    )
    final_model.fit(X_scaled, y)

    # Feature importances
    importances = final_model.feature_importances_
    fi = sorted(
        [{"feature": f, "importance": float(imp)} for f, imp in zip(feature_cols, importances)],
        key=lambda x: -x["importance"],
    )
    log.info("Top-5 features:")
    for f in fi[:5]:
        log.info(f"  {f['feature']}: {f['importance']:.4f}")

    # Save
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_DIR / "regressor.joblib")
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")

    metadata = {
        "task": "respiratory_rate_regression",
        "task_type": "regression",
        "dataset": "BIDMC PPG and Respiration Dataset",
        "target": "respiratory_rate",
        "target_unit": "breaths/min",
        "risk_categories": ["normal", "tachypnea", "bradypnea", "distress"],
        "risk_thresholds": RISK_THRESHOLDS,
        "feature_columns": feature_cols,
        "feature_importances": fi,
        "cv_mae": float(overall_mae),
        "cv_rmse": float(overall_rmse),
        "cv_r2": float(overall_r2),
        "cv_risk_category_accuracy": float(risk_accuracy),
        "residual_mean": residual_mean,
        "residual_std": residual_std,
        "fold_metrics": fold_metrics,
        "n_windows": int(len(df)),
    }
    with open(MODEL_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    log.info(f"Artifacts saved to {MODEL_DIR}")
    log.info(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    train()
