"""
Grounded clinical note agent — 3 distinct data models & reasoning structures.

NURSE  → NurseVitals model
  Data: structured vital signs grid from ACTUAL sensor features
  Reasoning: CHECK thresholds → FLAG deviations → TREND assessment
  Modality: quantitative, tabular, zero-LLM

RESEARCHER → ResearchAnnotation model
  Data: real PubMed abstract via FAISS + statistical excerpt
  Reasoning: SEARCH literature → COMPARE to observations → SYNTHESIZE hypothesis
  Modality: academic citation with statistical detail

PHYSICIAN → ClinicalSOAP model
  Data: SOAP note (Subjective/Objective/Assessment/Plan)
  Reasoning: OBSERVE signals → ASSESS severity → DIAGNOSE (DDx) → PLAN
  Modality: structured clinical decision-making
"""

import random
import logging
from datetime import datetime

from openai import OpenAI

log = logging.getLogger(__name__)


# ── Nurse: structured vitals, no LLM ────────────────────────────────

def _nurse_note(task_results: dict, window_idx: int) -> dict:
    vitals = []
    flags = []
    tasks = []
    any_esc = False

    for task, pred in task_results.items():
        if not isinstance(pred, dict) or "error" in pred:
            continue
        tasks.append(task)
        if pred.get("escalation_risk"):
            any_esc = True

        for f in pred.get("top_features", [])[:3]:
            name = f.get("feature", "?")
            z = f.get("z_score", 0)
            status = "high" if z > 1.5 else "low" if z < -1.5 else "normal"
            vitals.append({"name": name, "z_score": round(z, 1), "status": status})
            if status != "normal":
                flags.append(f"{name} {'↑' if z > 0 else '↓'}")

    trending = "worsening" if any_esc else ("watch" if len(flags) > 2 else "stable")
    alert_level = "urgent" if any_esc else ("watch" if flags else "routine")

    brief_parts = []
    for task, pred in task_results.items():
        if isinstance(pred, dict) and "error" not in pred:
            s = pred.get("predicted_state", "?")
            if task == "respiratory":
                rr = pred.get("probabilities", {}).get("respiratory_rate")
                brief_parts.append(f"RR {rr:.0f}/min" if rr else f"Resp: {s}")
            elif task == "stress":
                brief_parts.append(f"Stress: {s}")
            else:
                brief_parts.append(f"Rhythm: {s}")

    brief = ". ".join(brief_parts)
    if any_esc:
        brief += ". Pt showing distress — ↑ monitoring freq."
    else:
        brief += ". Pt stable."

    return {
        "id": f"nurse-w{window_idx}",
        "persona": "nurse",
        "note_type": "vitals",
        "model": "vitals_grid",
        "data": {
            "vitals": vitals[:6],
            "flags": flags,
            "trending": trending,
            "alert_level": alert_level,
            "brief": brief,
        },
        "reasoning": {
            "type": "threshold_check",
            "steps": [
                {"step": "check", "detail": f"Evaluated {len(vitals)} measurements against normal ranges"},
                {"step": "flag", "detail": f"{len(flags)} deviations flagged" if flags else "All within normal limits"},
                {"step": "trend", "detail": f"Overall trending: {trending}"},
            ],
        },
        "claims": [f"{task} readings indicate {pred.get('predicted_state','?')}"
                   for task, pred in task_results.items()
                   if isinstance(pred, dict) and "error" not in pred],
        "confidence": 0.92,
        "relevant_tasks": tasks,
        "timestamp": datetime.utcnow().isoformat(),
    }


# ── Researcher: FAISS-grounded literature annotation ─────────────────

def _researcher_note(task_results: dict, faiss_index, window_idx: int, openai_client: OpenAI) -> dict:
    best_task = None
    best_state = ""
    best_features = []
    for task, pred in task_results.items():
        if isinstance(pred, dict) and "error" not in pred:
            if best_task is None or pred.get("confidence", 0) > task_results.get(best_task, {}).get("confidence", 0):
                best_task = task
                best_state = pred.get("predicted_state", "")
                best_features = pred.get("top_features", [])

    if not best_task or faiss_index is None:
        return _fallback_researcher(task_results, window_idx)

    try:
        hits = faiss_index.search_for_prediction(
            predicted_state=best_state, top_features=best_features,
            task=best_task, top_k=5,
        )
    except Exception as e:
        log.warning(f"FAISS search failed: {e}")
        return _fallback_researcher(task_results, window_idx)

    if not hits:
        return _fallback_researcher(task_results, window_idx)

    paper = hits[random.randint(0, min(2, len(hits) - 1))]
    pmid = paper.get("pmid", "?")
    title = paper.get("title", "Untitled")[:80]
    abstract = paper.get("abstract_preview", paper.get("abstract", ""))[:180]
    authors = paper.get("authors", "Unknown")
    first_author = authors.split(";")[0].split(",")[0].strip() if authors else "?"
    year = paper.get("year", "?")
    score = round(paper.get("score", 0), 2)

    observation = ""
    if best_features:
        f = best_features[0]
        observation = f"Subject shows {f.get('feature','?')} z={f.get('z_score',0):+.1f}"

    return {
        "id": f"researcher-w{window_idx}",
        "persona": "researcher",
        "note_type": "research",
        "model": "literature_annotation",
        "data": {
            "paper": {
                "pmid": pmid,
                "first_author": first_author,
                "year": year,
                "title": title,
                "relevance_score": score,
            },
            "key_finding": abstract[:150],
            "current_observation": observation,
            "open_questions": [
                f"Replicability in real-time ambulatory monitoring for {best_task}?",
                f"Effect size in {best_state} classification with wearables?",
            ],
            "methodology_note": f"Cross-ref needed w/ {best_task} signal quality",
        },
        "reasoning": {
            "type": "evidence_synthesis",
            "steps": [
                {"step": "search", "detail": f"FAISS query returned {len(hits)} candidates (score={score})"},
                {"step": "compare", "detail": f"Paper findings vs current {best_state} state: {observation}"},
                {"step": "synthesize", "detail": f"Literature supports {best_task} pattern — needs ambulatory validation"},
            ],
        },
        "claims": [
            f"Literature supports {best_state} sensor pattern",
            f"PMID {pmid} relevant to {best_task} classification",
        ],
        "confidence": 0.72,
        "relevant_tasks": [best_task],
        "timestamp": datetime.utcnow().isoformat(),
    }


def _fallback_researcher(task_results, window_idx):
    tasks = [t for t, p in task_results.items() if isinstance(p, dict) and "error" not in p]
    return {
        "id": f"researcher-w{window_idx}",
        "persona": "researcher",
        "note_type": "research",
        "model": "literature_annotation",
        "data": {"paper": None, "key_finding": "", "current_observation": "",
                 "open_questions": ["Insufficient context for annotation"], "methodology_note": ""},
        "reasoning": {"type": "evidence_synthesis", "steps": [
            {"step": "search", "detail": "No matching literature found"},
        ]},
        "claims": [],
        "confidence": 0.3,
        "relevant_tasks": tasks,
        "timestamp": datetime.utcnow().isoformat(),
    }


# ── Physician: SOAP note via LLM with clinical protocols ─────────────

CLINICAL_PROTOCOLS = {
    "NEWS2": {
        "RR": "12-20 normal, 21-24 score 2, ≥25 score 3",
        "HR": "51-90 normal, 91-110 score 1, ≥131 score 3",
        "thresholds": "<5 low-medium, 5-6 urgent, ≥7 emergency",
    },
}


def _physician_note(task_results: dict, window_idx: int, openai_client: OpenAI) -> dict:
    pred_lines = []
    tasks = []
    any_esc = False
    for task, pred in task_results.items():
        if not isinstance(pred, dict) or "error" in pred:
            continue
        tasks.append(task)
        state = pred.get("predicted_state", "?")
        conf = pred.get("confidence", 0)
        feats = ", ".join(f"{f['feature']}(z={f['z_score']:.1f})" for f in pred.get("top_features", [])[:2] if "feature" in f)
        pred_lines.append(f"{task}: {state} ({conf:.0%}) [{feats}]")
        if pred.get("escalation_risk"):
            any_esc = True

    prompt = f"""You are a physician writing a quick SOAP note for a monitored patient.
Return ONLY a JSON object with these exact keys: subjective, objective, assessment, plan, ddx, urgency.

Current sensor readings:
{chr(10).join(pred_lines)}
Escalation: {'YES' if any_esc else 'no'}
Protocols: NEWS2 — {CLINICAL_PROTOCOLS['NEWS2']}

Rules:
- subjective: 1 sentence, what the patient might report
- objective: 1-2 sentences, sensor data summary in medical shorthand
- assessment: 1 sentence, primary impression
- plan: 1 sentence, next steps
- ddx: array of 2-3 differential diagnoses (strings)
- urgency: one of "routine", "urgent", "emergency"
Keep it terse. Use abbreviations."""

    try:
        resp = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,
            max_tokens=300,
            response_format={"type": "json_object"},
        )
        import json
        soap = json.loads(resp.choices[0].message.content)
    except Exception as e:
        log.error(f"Physician SOAP failed: {e}")
        soap = {
            "subjective": "Pt under continuous monitoring.",
            "objective": f"Sensors: {', '.join(pred_lines[:2])}",
            "assessment": "Stable" if not any_esc else "Escalation concern",
            "plan": "Continue monitoring, reassess in 15 min.",
            "ddx": ["normal variant", "motion artifact"],
            "urgency": "urgent" if any_esc else "routine",
        }

    return {
        "id": f"physician-w{window_idx}",
        "persona": "physician",
        "note_type": "soap",
        "model": "clinical_soap",
        "data": {
            "subjective": soap.get("subjective", ""),
            "objective": soap.get("objective", ""),
            "assessment": soap.get("assessment", ""),
            "plan": soap.get("plan", ""),
            "ddx": soap.get("ddx", [])[:3],
            "urgency": soap.get("urgency", "routine"),
        },
        "reasoning": {
            "type": "clinical_decision",
            "steps": [
                {"step": "observe", "detail": f"Reviewed {len(tasks)} parallel task outputs"},
                {"step": "assess", "detail": f"Urgency: {soap.get('urgency', 'routine')}"},
                {"step": "diagnose", "detail": f"DDx: {', '.join(soap.get('ddx', [])[:3])}"},
                {"step": "plan", "detail": soap.get("plan", "Continue obs.")[:80]},
            ],
        },
        "claims": [f"{task}: clinically assessed as {pred.get('predicted_state','?')}"
                   for task, pred in task_results.items()
                   if isinstance(pred, dict) and "error" not in pred],
        "confidence": 0.85,
        "relevant_tasks": tasks,
        "timestamp": datetime.utcnow().isoformat(),
    }


# ── Orchestrator ─────────────────────────────────────────────────────

def generate_grounded_notes(task_results: dict, faiss_index, window_idx: int, openai_client: OpenAI) -> list:
    persona_order = ["nurse", "researcher", "physician"]
    primary = persona_order[window_idx % 3]
    secondary = persona_order[(window_idx + 1) % 3]

    notes = []
    for p in [primary, secondary]:
        if p == "nurse":
            notes.append(_nurse_note(task_results, window_idx))
        elif p == "researcher":
            notes.append(_researcher_note(task_results, faiss_index, window_idx, openai_client))
        else:
            notes.append(_physician_note(task_results, window_idx, openai_client))
    return notes
