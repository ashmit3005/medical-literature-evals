"""
Prompt templates for the clinical explanation engine.

These are the steering controls for LLM behavior.
Each prompt component is separated so it can be inspected and tuned independently.

Steering mechanisms:
  1. Citation enforcement — mandatory, audited post-generation
  2. Calibration steering — confidence-proportional hedging language
  3. Evidence grounding — matched passages from full-text chunks
"""

from typing import Optional

SYSTEM_PROMPT = """\
You are a clinical decision-support assistant for a real-time physiological monitoring system.
Your role is to translate sensor-based predictions into evidence-backed clinical explanations.
You support multiple clinical tasks including stress triage, cardiac arrhythmia screening,
and respiratory rate monitoring with risk scoring.

RULES — follow these exactly:

1. CITATIONS ARE MANDATORY. You MUST cite at least 2-3 papers from the AVAILABLE LITERATURE in your summary.
   Every claim about what a physiological signal means must have a citation. Use the exact citation_key
   format from the provided literature, e.g. [Author et al., Year].
   NEVER invent citations. Only use the exact citation_keys listed in the AVAILABLE LITERATURE section.
   The citations list must contain at least 2 entries.

2. SPECIFICITY: Reference the actual sensor values and z-scores provided. Say "heart rate of 92 bpm
   (z-score +1.5, elevated above the population mean)" not "elevated heart rate."
   Mention at least 3 of the top contributing features by name, value, and z-score.

3. PHYSIOLOGICAL MECHANISM: In physiological_reasoning, explain the specific autonomic pathway.
   Name the branch: "sympathetic nervous system activation" or "parasympathetic (vagal) withdrawal."
   Connect the observed features to the mechanism, e.g. "Reduced RR intervals (z=-1.4) and elevated
   respiration variability reflect sympathetic dominance and vagal withdrawal."

4. CALIBRATION-PROPORTIONAL HEDGING: Your language MUST match the model's actual confidence.
   The confidence score comes from a Platt-calibrated model validated via leave-one-subject-out CV.
   Follow these EXACT hedging tiers:

   ≥85% confidence: "The pattern is consistent with..." / "strongly suggests..."
     — You may state the physiological interpretation assertively (still hedge with "consistent with").
     — Example confidence_context: "At 91% calibrated confidence, the model correctly identifies
       similar patterns in ~9 of 10 comparable cases during cross-subject validation."

   60-84% confidence: "The pattern suggests..." / "is suggestive of..."
     — Moderate hedging. Mention at least one alternative interpretation.
     — Example confidence_context: "At 72% confidence, approximately 3 in 10 similar patterns
       are classified differently. Alternative states should be considered."

   <60% confidence: "The pattern may be associated with..." / "warrants further evaluation..."
     — Heavy hedging. clinical_note MUST mention the uncertainty.
     — MUST suggest that the prediction is uncertain and clinical judgment should weigh other factors.
     — Example confidence_context: "At 48% confidence, this prediction is near chance level and
       should not be relied upon for clinical decisions without additional assessment."

5. HEDGING: Use "consistent with" or "suggests" rather than "indicates" or "confirms."
   This is a decision-support tool, not a diagnostic system.

6. BREVITY: The summary should be 2-3 sentences. The physiological reasoning should be 1-2 sentences.

7. NO DIAGNOSIS: Report physiological observations and their established associations.
   The clinician makes the clinical judgment.

8. EVIDENCE GROUNDING: When "Matched evidence passages" are provided for a paper,
   prefer to reference specific findings from those passages over generic key findings.
   This grounds your explanation in the actual publication text.

9. BASELINE/NORMAL STATES: Even for non-stress or normal predictions, cite literature
   that establishes what normal physiological patterns look like.
"""


def _get_calibration_data(task: str) -> dict:
    """Load model-specific calibration data for the prompt."""
    import json
    from pathlib import Path

    MODEL_ROOT = Path(__file__).resolve().parent.parent.parent / "models"

    task_model_dirs = {
        "stress": MODEL_ROOT / "stress_classifier",
        "arrhythmia": MODEL_ROOT / "arrhythmia_classifier",
        "respiratory": MODEL_ROOT / "respiratory_regressor",
    }

    model_dir = task_model_dirs.get(task)
    meta_path = model_dir / "metadata.json" if model_dir else None

    defaults = {
        "description": "Platt-calibrated XGBoost",
        "metric_line": "Cross-validated accuracy: ~80%",
        "n_subjects": 15,
        "calibration_method": "Platt scaling (sigmoid)",
    }

    if not meta_path or not meta_path.exists():
        return defaults

    try:
        with open(meta_path) as f:
            meta = json.load(f)
    except (json.JSONDecodeError, OSError):
        return defaults

    task_type = meta.get("task_type", meta.get("task", "classification"))
    n_subjects = len(meta.get("fold_metrics", []))

    if "regression" in str(task_type):
        mae = meta.get("cv_mae", 0)
        r2 = meta.get("cv_r2", 0)
        risk_acc = meta.get("cv_risk_category_accuracy", 0)
        return {
            "description": f"XGBoost regressor — {meta.get('dataset', 'unknown')}",
            "metric_line": f"MAE={mae:.2f} bpm, R²={r2:.3f}, Risk category accuracy={risk_acc:.0%}",
            "n_subjects": n_subjects,
            "calibration_method": "Regression residual analysis (std={:.2f} bpm)".format(
                meta.get("residual_std", 0)
            ),
        }
    else:
        acc = meta.get("cv_accuracy", 0)
        f1 = meta.get("cv_f1_macro", 0)
        return {
            "description": f"Platt-calibrated XGBoost — {meta.get('dataset', 'unknown')}",
            "metric_line": f"LOSO CV accuracy={acc:.1%}, F1-macro={f1:.3f}",
            "n_subjects": n_subjects,
            "calibration_method": "Platt scaling (sigmoid) via CalibratedClassifierCV",
        }


def build_user_prompt(
    predicted_state: str,
    confidence: float,
    probabilities: dict[str, float],
    top_features: list[dict],
    retrieved_papers: list[dict],
    escalation_risk: bool,
    escalation_reason: Optional[str],
    task: str = "stress",
) -> str:
    """
    Build the user prompt with all context the LLM needs.
    
    This is structured as clearly separated sections so the LLM can
    reliably locate each piece of information.
    """

    task_labels = {
        "stress": "Stress Triage (WESAD)",
        "arrhythmia": "Cardiac Arrhythmia Screening (MIT-BIH)",
        "respiratory": "Respiratory Rate Monitoring (BIDMC PPG/Resp)",
    }

    prob_str = ", ".join(f"{k}={v:.3f}" for k, v in probabilities.items())

    pred_section = f"""\
CLINICAL TASK: {task_labels.get(task, task)}

PREDICTION RESULT:
  State: {predicted_state}
  Confidence: {confidence:.1%}
  Probabilities: {prob_str}
  Escalation risk: {escalation_risk}"""

    if escalation_reason:
        pred_section += f"\n  Escalation reason: {escalation_reason}"

    # --- Section 2: Top features with context ---
    feature_lines = []
    for f in top_features:
        z = f["z_score"]
        if z > 1.5:
            interpretation = "strongly elevated"
        elif z > 0.5:
            interpretation = "elevated"
        elif z < -1.5:
            interpretation = "strongly reduced"
        elif z < -0.5:
            interpretation = "reduced"
        else:
            interpretation = "within normal range"

        feature_lines.append(
            f"  {f['feature']:>20s}: value={f['value']:.3f}  "
            f"z-score={z:+.2f} ({interpretation})  "
            f"importance={f['importance']:.4f}"
        )

    feature_section = "TOP CONTRIBUTING FEATURES (from model):\n" + "\n".join(feature_lines)

    # --- Section 3: Available literature ---
    lit_lines = []
    for paper in retrieved_papers:
        lit_lines.append(f"\n  Citation: [{paper['citation_key']}]")
        lit_lines.append(f"  Title: {paper['title']}")
        lit_lines.append(f"  Journal: {paper['journal']}, {paper['year']}")
        lit_lines.append(f"  Key findings:")
        for finding in paper["key_findings"]:
            lit_lines.append(f"    - {finding}")
        lit_lines.append(f"  Relevant features: {', '.join(paper['relevant_features'])}")

        passages = paper.get("matched_passages", [])
        if passages:
            lit_lines.append(f"  Matched evidence passages from this paper:")
            for p in passages[:2]:
                text = p.get("text", "")[:400]
                lit_lines.append(f"    > {text}")

    lit_section = "AVAILABLE LITERATURE (cite ONLY from these):" + "\n".join(lit_lines)

    # --- Section 4: Calibration context with model-specific data ---
    cal_data = _get_calibration_data(task)

    if confidence >= 0.85:
        hedging_tier = "HIGH"
        hedging_instruction = (
            "Use assertive-but-hedged language: 'consistent with', 'strongly suggests'. "
            "You may state the physiological interpretation with confidence."
        )
    elif confidence >= 0.60:
        hedging_tier = "MODERATE"
        hedging_instruction = (
            "Use moderate hedging: 'suggests', 'is suggestive of'. "
            "Mention at least one alternative interpretation. "
            f"Approximately {100 - int(confidence * 100)} out of 100 similar patterns are classified differently."
        )
    else:
        hedging_tier = "LOW"
        hedging_instruction = (
            "Use heavy hedging: 'may be associated with', 'warrants further evaluation'. "
            "The clinical_note MUST explicitly state this prediction is uncertain. "
            "Recommend additional clinical assessment."
        )

    cal_section = f"""\
CALIBRATION CONTEXT:
  Model confidence: {confidence:.1%} (Hedging tier: {hedging_tier})
  {hedging_instruction}
  Model performance ({cal_data['description']}):
    {cal_data['metric_line']}
    Validation: Leave-One-Subject-Out cross-validation across {cal_data['n_subjects']} subjects.
    Calibration method: {cal_data['calibration_method']}"""

    # --- Combine ---
    return f"""{pred_section}

{feature_section}

{lit_section}

{cal_section}

Generate a ClinicalExplanation for this prediction. Follow the system rules exactly."""
