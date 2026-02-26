"""
Stress classifier training with LOSO cross-validation and W&B logging.

Model: XGBoost (gradient-boosted trees — the standard for tabular classification).
Evaluation: Leave-One-Subject-Out CV with per-fold and aggregate metrics.
Tracking: All metrics, confusion matrices, and artifacts logged to Weights & Biases.
"""

import json
import logging
import time
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from pathlib import Path
from collections import Counter

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

import wandb

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

LABEL_MAP = {1: "baseline", 2: "stress", 3: "amusement"}
LABEL_NAMES = ["baseline", "stress", "amusement"]


def load_data():
    df = pd.read_parquet(DATA_DIR / "features.parquet")
    with open(DATA_DIR / "phase2_config.json") as f:
        config = json.load(f)
    feature_cols = config["feature_columns"]
    return df, feature_cols, config


def compute_class_weights(y: np.ndarray) -> dict:
    counts = Counter(y)
    total = len(y)
    n_classes = len(counts)
    return {lbl: total / (n_classes * cnt) for lbl, cnt in counts.items()}


def train_loso(
    df: pd.DataFrame,
    feature_cols: list[str],
    xgb_params: dict = None,
    calibrate: bool = True,
) -> dict:
    """
    Train XGBoost with Leave-One-Subject-Out cross-validation.

    Returns dict with per-fold results, aggregate metrics, and the final model.
    """
    X = df[feature_cols].values
    y = df["label"].values
    groups = df["subject"].values

    class_weights = compute_class_weights(y)
    sample_weights = np.array([class_weights[lbl] for lbl in y])

    if xgb_params is None:
        xgb_params = {
            "n_estimators": 300,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 3,
            "gamma": 0.1,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "objective": "multi:softprob",
            "num_class": 3,
            "eval_metric": "mlogloss",
            "random_state": 42,
            "n_jobs": -1,
        }

    logo = LeaveOneGroupOut()
    fold_results = []
    all_y_true = []
    all_y_pred = []
    all_y_proba = []

    log.info(f"Starting LOSO CV ({logo.get_n_splits(X, y, groups)} folds)...")

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
        test_subj = groups[test_idx[0]]
        t0 = time.time()

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        w_train = sample_weights[train_idx]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        # Remap labels to 0,1,2 for XGBoost
        label_remap = {1: 0, 2: 1, 3: 2}
        label_unremap = {0: 1, 1: 2, 2: 3}
        y_train_r = np.array([label_remap[l] for l in y_train])
        y_test_r = np.array([label_remap[l] for l in y_test])

        clf = xgb.XGBClassifier(**xgb_params)
        clf.fit(X_train_s, y_train_r, sample_weight=w_train, verbose=False)

        y_pred_r = clf.predict(X_test_s)
        y_proba = clf.predict_proba(X_test_s)

        y_pred = np.array([label_unremap[p] for p in y_pred_r])

        acc = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro")
        f1_weighted = f1_score(y_test, y_pred, average="weighted")

        try:
            auroc = roc_auc_score(
                y_test_r, y_proba, multi_class="ovr", average="macro"
            )
        except ValueError:
            auroc = float("nan")

        elapsed = time.time() - t0

        fold_result = {
            "fold": fold_idx,
            "test_subject": test_subj,
            "accuracy": acc,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
            "auroc": auroc,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "elapsed_sec": elapsed,
        }
        fold_results.append(fold_result)
        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(y_pred.tolist())
        all_y_proba.extend(y_proba.tolist())

        log.info(
            f"  Fold {fold_idx:2d} [{test_subj}]: "
            f"acc={acc:.3f}  F1={f1_macro:.3f}  AUROC={auroc:.3f}  ({elapsed:.1f}s)"
        )

        wandb.log({
            f"fold/{test_subj}/accuracy": acc,
            f"fold/{test_subj}/f1_macro": f1_macro,
            f"fold/{test_subj}/auroc": auroc,
        })

    # Aggregate metrics
    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)
    all_y_proba = np.array(all_y_proba)

    agg_acc = accuracy_score(all_y_true, all_y_pred)
    agg_f1_macro = f1_score(all_y_true, all_y_pred, average="macro")
    agg_f1_weighted = f1_score(all_y_true, all_y_pred, average="weighted")
    agg_cm = confusion_matrix(all_y_true, all_y_pred, labels=[1, 2, 3])
    agg_report = classification_report(
        all_y_true, all_y_pred, labels=[1, 2, 3],
        target_names=LABEL_NAMES, output_dict=True,
    )

    try:
        all_y_true_r = np.array([label_remap[l] for l in all_y_true])
        agg_auroc = roc_auc_score(all_y_true_r, all_y_proba, multi_class="ovr", average="macro")
    except ValueError:
        agg_auroc = float("nan")

    log.info("=" * 60)
    log.info("LOSO CV AGGREGATE RESULTS")
    log.info(f"  Accuracy:    {agg_acc:.4f}")
    log.info(f"  F1 (macro):  {agg_f1_macro:.4f}")
    log.info(f"  F1 (weighted): {agg_f1_weighted:.4f}")
    log.info(f"  AUROC:       {agg_auroc:.4f}")
    log.info(f"\n  Confusion Matrix (rows=true, cols=pred):")
    log.info(f"  {'':>12s}  {'baseline':>10s}  {'stress':>10s}  {'amusement':>10s}")
    for i, name in enumerate(LABEL_NAMES):
        log.info(f"  {name:>12s}  {agg_cm[i,0]:>10d}  {agg_cm[i,1]:>10d}  {agg_cm[i,2]:>10d}")

    log.info(f"\n  Classification Report:")
    for cls_name in LABEL_NAMES:
        r = agg_report[cls_name]
        log.info(
            f"    {cls_name:>12s}: precision={r['precision']:.3f}  "
            f"recall={r['recall']:.3f}  f1={r['f1-score']:.3f}  "
            f"support={r['support']}"
        )

    # Log aggregate to W&B
    wandb.log({
        "aggregate/accuracy": agg_acc,
        "aggregate/f1_macro": agg_f1_macro,
        "aggregate/f1_weighted": agg_f1_weighted,
        "aggregate/auroc": agg_auroc,
    })

    # W&B confusion matrix expects 0-indexed labels matching class_names
    cm_y_true = [label_remap[l] for l in all_y_true]
    cm_y_pred = [label_remap[l] for l in all_y_pred]
    wandb.log({
        "confusion_matrix": wandb.plot.confusion_matrix(
            probs=None,
            y_true=cm_y_true,
            preds=cm_y_pred,
            class_names=LABEL_NAMES,
        )
    })

    # --- Train final model on ALL data ---
    log.info("\nTraining final model on all data...")
    scaler_final = StandardScaler()
    X_all_s = scaler_final.fit_transform(X)
    y_all_r = np.array([label_remap[l] for l in y])

    final_clf = xgb.XGBClassifier(**xgb_params)
    final_clf.fit(X_all_s, y_all_r, sample_weight=sample_weights, verbose=False)

    # Feature importances
    importances = final_clf.feature_importances_
    feat_imp = sorted(
        zip(feature_cols, importances),
        key=lambda x: -x[1],
    )
    log.info("\nTop 10 Feature Importances (gain):")
    for fname, imp in feat_imp[:10]:
        log.info(f"  {fname:>20s}: {imp:.4f}")

    feat_imp_table = wandb.Table(
        columns=["feature", "importance"],
        data=[[f, float(i)] for f, i in feat_imp],
    )
    wandb.log({"feature_importances": feat_imp_table})

    return {
        "fold_results": fold_results,
        "aggregate": {
            "accuracy": agg_acc,
            "f1_macro": agg_f1_macro,
            "f1_weighted": agg_f1_weighted,
            "auroc": agg_auroc,
            "confusion_matrix": agg_cm.tolist(),
            "classification_report": agg_report,
        },
        "all_y_true": all_y_true,
        "all_y_pred": all_y_pred,
        "all_y_proba": all_y_proba,
        "final_model": final_clf,
        "final_scaler": scaler_final,
        "feature_importances": feat_imp,
        "xgb_params": xgb_params,
        "label_remap": label_remap,
        "label_unremap": label_unremap,
    }


def calibrate_model(
    results: dict,
    df: pd.DataFrame,
    feature_cols: list[str],
) -> dict:
    """
    Apply Platt scaling (sigmoid calibration) to the final model.
    Uses 3-fold CV internally for calibration fitting.
    """
    log.info("\nCalibrating probabilities (Platt scaling)...")

    X = df[feature_cols].values
    y = df["label"].values
    label_remap = results["label_remap"]
    y_r = np.array([label_remap[l] for l in y])

    X_s = results["final_scaler"].transform(X)

    calibrated = CalibratedClassifierCV(
        results["final_model"],
        method="sigmoid",
        cv=5,
    )
    calibrated.fit(X_s, y_r)

    # Compare raw vs calibrated on the LOSO predictions
    y_cal_proba = calibrated.predict_proba(X_s)
    y_raw_proba = results["final_model"].predict_proba(X_s)

    log.info("  Calibration complete.")
    log.info(f"  Raw  proba mean confidence: {y_raw_proba.max(axis=1).mean():.3f}")
    log.info(f"  Cal. proba mean confidence: {y_cal_proba.max(axis=1).mean():.3f}")

    results["calibrated_model"] = calibrated
    return results


def save_artifacts(results: dict, feature_cols: list[str], config: dict):
    """Save model, scaler, and metadata for serving."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    artifact_path = MODEL_DIR / "stress_classifier"
    artifact_path.mkdir(exist_ok=True)

    # Save model + scaler + calibrator
    joblib.dump(results["final_model"], artifact_path / "xgb_model.joblib")
    joblib.dump(results["final_scaler"], artifact_path / "scaler.joblib")
    joblib.dump(results["calibrated_model"], artifact_path / "calibrated_model.joblib")

    # Save metadata
    metadata = {
        "feature_columns": feature_cols,
        "label_map": {str(k): v for k, v in LABEL_MAP.items()},
        "label_remap": {str(k): v for k, v in results["label_remap"].items()},
        "label_unremap": {str(k): v for k, v in results["label_unremap"].items()},
        "xgb_params": results["xgb_params"],
        "aggregate_metrics": results["aggregate"],
        "feature_importances": [
            {"feature": f, "importance": float(i)}
            for f, i in results["feature_importances"]
        ],
    }
    # Convert numpy types for JSON serialization
    metadata["aggregate_metrics"].pop("classification_report", None)

    with open(artifact_path / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    log.info(f"\nArtifacts saved to {artifact_path}/")
    log.info(f"  xgb_model.joblib       — raw XGBoost model")
    log.info(f"  scaler.joblib          — StandardScaler (fit on all data)")
    log.info(f"  calibrated_model.joblib — calibrated probability model")
    log.info(f"  metadata.json          — feature list, params, metrics")

    # Log to W&B as artifact
    artifact = wandb.Artifact("stress-classifier", type="model")
    artifact.add_dir(str(artifact_path))
    wandb.log_artifact(artifact)
    log.info("  Artifacts logged to W&B.")

    return artifact_path


def run_training():
    """Full training pipeline."""

    df, feature_cols, config = load_data()

    run = wandb.init(
        project="stress-triage-copilot",
        name=f"xgboost-loso-{time.strftime('%Y%m%d-%H%M%S')}",
        config={
            "model": "XGBoost",
            "cv_strategy": "LOSO",
            "n_subjects": df["subject"].nunique(),
            "n_windows": len(df),
            "n_features": len(feature_cols),
            "window_sec": config["window_sec"],
            "step_sec": config["step_sec"],
        },
        tags=["phase3", "xgboost", "loso"],
    )

    results = train_loso(df, feature_cols)
    results = calibrate_model(results, df, feature_cols)
    artifact_path = save_artifacts(results, feature_cols, config)

    wandb.finish()
    log.info("\nW&B run complete. Check dashboard for full metrics.")

    return results, artifact_path


if __name__ == "__main__":
    run_training()
