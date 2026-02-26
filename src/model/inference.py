"""
Multi-task inference: loads model artifacts for multiple clinical tasks
and provides a unified prediction interface.

Tasks:
  - stress: Stress triage (WESAD) — baseline/stress/amusement  [classification]
  - arrhythmia: Cardiac arrhythmia screening (MIT-BIH) — normal/supraventricular/ventricular  [classification]
  - respiratory: Respiratory rate monitoring (BIDMC) — continuous RR → risk category  [regression]
"""

import json
import joblib
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


MODEL_ROOT = Path(__file__).resolve().parent.parent.parent / "models"

TASK_CONFIGS = {
    "stress": {
        "model_dir": MODEL_ROOT / "stress_classifier",
        "label_map": {0: "baseline", 1: "stress", 2: "amusement"},
        "escalation_class": "stress",
        "display_name": "Stress Triage",
        "task_type": "classification",
    },
    "arrhythmia": {
        "model_dir": MODEL_ROOT / "arrhythmia_classifier",
        "label_map": {0: "normal", 1: "supraventricular", 2: "ventricular"},
        "escalation_class": "ventricular",
        "display_name": "Cardiac Arrhythmia",
        "task_type": "classification",
    },
    "respiratory": {
        "model_dir": MODEL_ROOT / "respiratory_regressor",
        "escalation_classes": ["tachypnea", "bradypnea", "distress"],
        "display_name": "Respiratory Monitoring",
        "task_type": "regression",
        "target_name": "respiratory_rate",
        "target_unit": "breaths/min",
    },
}


@dataclass
class PredictionResult:
    task: str
    predicted_state: str
    confidence: float
    probabilities: dict[str, float]
    escalation_risk: bool
    escalation_reason: Optional[str]
    top_features: list[dict]
    raw_features: dict[str, float]


def _compute_feature_contributions(feature_columns, feature_importances, features, z_scores, top_n=5):
    contributions = []
    for i, col in enumerate(feature_columns):
        imp = feature_importances.get(col, 0)
        contributions.append({
            "feature": col,
            "value": float(features.get(col, 0)),
            "z_score": float(z_scores[i]),
            "importance": float(imp),
            "contribution": float(abs(z_scores[i]) * imp),
        })
    contributions.sort(key=lambda x: -x["contribution"])
    return contributions[:top_n]


class TaskClassifier:
    """Single-task classifier that loads saved model artifacts."""

    def __init__(self, task: str):
        config = TASK_CONFIGS[task]
        self.task = task
        self.label_map = config["label_map"]
        self.escalation_class = config["escalation_class"]
        self.display_name = config["display_name"]

        model_dir = config["model_dir"]
        self.model = joblib.load(model_dir / "calibrated_model.joblib")
        self.scaler = joblib.load(model_dir / "scaler.joblib")

        with open(model_dir / "metadata.json") as f:
            self.metadata = json.load(f)

        self.feature_columns = self.metadata["feature_columns"]
        self.feature_importances = {
            fi["feature"]: fi["importance"]
            for fi in self.metadata["feature_importances"]
        }

    def predict(
        self,
        features: dict[str, float],
        escalation_threshold: float = 0.85,
        consecutive_alert_count: int = 0,
        consecutive_alert_trigger: int = 3,
    ) -> PredictionResult:
        X = np.array([[features.get(col, 0.0) for col in self.feature_columns]])
        X_scaled = self.scaler.transform(X)

        proba = self.model.predict_proba(X_scaled)[0]
        pred_class_idx = int(np.argmax(proba))
        confidence = float(proba[pred_class_idx])
        predicted_state = self.label_map[pred_class_idx]

        probabilities = {self.label_map[i]: float(p) for i, p in enumerate(proba)}

        top_features = _compute_feature_contributions(
            self.feature_columns, self.feature_importances, features, X_scaled[0],
        )

        alert_prob = probabilities.get(self.escalation_class, 0)
        escalation_risk = False
        escalation_reason = None

        if alert_prob >= escalation_threshold:
            escalation_risk = True
            escalation_reason = f"High {self.escalation_class} probability ({alert_prob:.0%})"

        if consecutive_alert_count >= consecutive_alert_trigger:
            escalation_risk = True
            reason = f"Sustained {self.escalation_class} ({consecutive_alert_count} consecutive windows)"
            escalation_reason = f"{escalation_reason}; {reason}" if escalation_reason else reason

        return PredictionResult(
            task=self.task,
            predicted_state=predicted_state,
            confidence=confidence,
            probabilities=probabilities,
            escalation_risk=escalation_risk,
            escalation_reason=escalation_reason,
            top_features=top_features,
            raw_features=features,
        )


class TaskRegressor:
    """Single-task regressor for continuous-value prediction with derived risk categories."""

    def __init__(self, task: str):
        config = TASK_CONFIGS[task]
        self.task = task
        self.display_name = config["display_name"]
        self.escalation_classes = config.get("escalation_classes", [])
        self.target_name = config.get("target_name", "value")
        self.target_unit = config.get("target_unit", "")

        model_dir = config["model_dir"]
        self.model = joblib.load(model_dir / "regressor.joblib")
        self.scaler = joblib.load(model_dir / "scaler.joblib")

        with open(model_dir / "metadata.json") as f:
            self.metadata = json.load(f)

        self.feature_columns = self.metadata["feature_columns"]
        self.feature_importances = {
            fi["feature"]: fi["importance"]
            for fi in self.metadata["feature_importances"]
        }
        self.residual_std = self.metadata.get("residual_std", 1.0)

    def predict(
        self,
        features: dict[str, float],
        consecutive_alert_count: int = 0,
        consecutive_alert_trigger: int = 3,
        **kwargs,
    ) -> PredictionResult:
        X = np.array([[features.get(col, 0.0) for col in self.feature_columns]])
        X_scaled = self.scaler.transform(X)

        predicted_value = float(self.model.predict(X_scaled)[0])
        risk_category = self._derive_risk_category(predicted_value)
        risk_score = self._derive_risk_score(predicted_value)

        confidence = max(0.0, min(1.0, 1.0 - self.residual_std / 10.0))

        probabilities = {
            self.target_name: round(predicted_value, 2),
            "risk_score": round(risk_score, 3),
            "prediction_std": round(self.residual_std, 3),
        }

        top_features = _compute_feature_contributions(
            self.feature_columns, self.feature_importances, features, X_scaled[0],
        )

        escalation_risk = risk_category in self.escalation_classes
        escalation_reason = None

        if escalation_risk:
            escalation_reason = (
                f"Respiratory rate {predicted_value:.1f} {self.target_unit} ({risk_category})"
            )

        if consecutive_alert_count >= consecutive_alert_trigger:
            reason = f"Sustained abnormal respiratory rate ({consecutive_alert_count} consecutive windows)"
            escalation_reason = f"{escalation_reason}; {reason}" if escalation_reason else reason
            escalation_risk = True

        return PredictionResult(
            task=self.task,
            predicted_state=risk_category,
            confidence=confidence,
            probabilities=probabilities,
            escalation_risk=escalation_risk,
            escalation_reason=escalation_reason,
            top_features=top_features,
            raw_features=features,
        )

    @staticmethod
    def _derive_risk_category(rr):
        if rr < 8:
            return "distress"
        if rr < 12:
            return "bradypnea"
        if rr <= 20:
            return "normal"
        if rr <= 28:
            return "tachypnea"
        return "distress"

    @staticmethod
    def _derive_risk_score(rr):
        if rr <= 0:
            return 1.0
        optimal = 16.0
        deviation = abs(rr - optimal)
        if deviation <= 4:
            return deviation / 20.0
        elif deviation <= 8:
            return 0.2 + (deviation - 4) / 16.0
        elif deviation <= 12:
            return 0.45 + (deviation - 8) / 16.0
        return min(0.7 + (deviation - 12) / 20.0, 1.0)


class MultiTaskClassifier:
    """Loads all available task models (classifiers and regressors) and routes predictions."""

    def __init__(self):
        self.classifiers: dict = {}
        for task, config in TASK_CONFIGS.items():
            try:
                if config.get("task_type") == "regression":
                    self.classifiers[task] = TaskRegressor(task)
                else:
                    self.classifiers[task] = TaskClassifier(task)
            except FileNotFoundError:
                pass

    @property
    def available_tasks(self) -> list[str]:
        return list(self.classifiers.keys())

    def predict(self, task: str, features: dict[str, float], **kwargs) -> PredictionResult:
        if task not in self.classifiers:
            raise ValueError(f"Unknown task '{task}'. Available: {self.available_tasks}")
        return self.classifiers[task].predict(features, **kwargs)


# Backward compatibility
def load_classifier(model_dir=None):
    return TaskClassifier("stress")

StressClassifier = lambda: TaskClassifier("stress")
