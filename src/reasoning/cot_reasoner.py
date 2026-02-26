"""
Two-stage chain-of-thought reasoning engine for clinical note processing.

Architecture:
  Stage 1 (REASON): Send the full clinical context to a reasoning model
    (DeepSeek-R1 / o3-mini) and get deep, multi-step analysis with
    explicit thinking traces.

  Stage 2 (STRUCTURE): Extract structured graph edges (source→target
    with confidence + conditions) from the reasoning output using a
    fast model (gpt-4o-mini).

Steering mechanisms:
  1. Source credibility weighting (physician > researcher > nurse)
  2. Specificity guard — rejects vague claims
  3. Grounding enforcement — reasoning must reference the KG or data
  4. Contradiction flagging — conflicts are preserved, not suppressed
"""

import json
import logging
from typing import Optional, List

from openai import OpenAI
from pydantic import BaseModel, Field

from src.reasoning.model_config import get_reasoning_config, CLINICAL_REASONING_FRAMEWORK

log = logging.getLogger(__name__)

CREDIBILITY = {"physician": 0.95, "researcher": 0.85, "nurse": 0.80}
NOTE_WEIGHT = {"diagnosis": 1.0, "observation": 0.9, "research": 0.85, "vitals": 0.8, "care": 0.7}


class GraphEdge(BaseModel):
    source: str = Field(description="Source concept: abstract clinical term, max 4 words, no numbers or variable names")
    target: str = Field(description="Target concept: abstract clinical term, max 4 words, no numbers or variable names")
    confidence: float = Field(description="How confident in this relationship 0-1")
    conditions: List[str] = Field(description="Scenarios/conditions under which this holds")
    task: str = Field(description="Clinical task: stress | arrhythmia | respiratory | cross-task")
    reasoning_steps: List[str] = Field(description="Key reasoning steps (2-4 steps)")
    is_contradiction: bool = Field(default=False, description="Whether this contradicts existing knowledge")


class ExtractionResult(BaseModel):
    edges: List[GraphEdge]
    overall_quality: float = Field(description="Quality of the source note 0-1")
    model_used: str = Field(default="", description="Which model produced the reasoning")


_reasoning_config = None


def _get_config(openai_client=None):
    global _reasoning_config
    if _reasoning_config is None:
        _reasoning_config = get_reasoning_config(openai_client)
    return _reasoning_config


def _build_reasoning_prompt(note: dict, kg_data: dict, task_results: dict, existing_insights: list) -> str:
    pred_lines = []
    for task, pred in task_results.items():
        if isinstance(pred, dict) and "error" not in pred:
            state = pred.get("predicted_state", "?")
            conf = pred.get("confidence", 0)
            feats = pred.get("top_features", [])[:4]
            feat_str = ", ".join(f"{f['feature']}(z={f['z_score']:.1f})" for f in feats if "feature" in f)
            pred_lines.append(f"  {task}: {state} ({conf:.0%}) — {feat_str}")

    kg_nodes = kg_data.get("nodes", [])[:15]
    kg_edges = kg_data.get("edges", [])[:20]
    kg_str = ""
    if kg_nodes:
        kg_str = f"\nExisting knowledge graph ({len(kg_nodes)} nodes, {len(kg_edges)} edges):\n"
        for e in kg_edges[:12]:
            src = next((n["label"] for n in kg_nodes if n["id"] == e["source"]), "?")
            tgt = next((n["label"] for n in kg_nodes if n["id"] == e["target"]), "?")
            kg_str += f"  {src} → {tgt} (conf={e['confidence']:.2f})\n"

    prev_str = ""
    if existing_insights:
        lines = []
        for ins in existing_insights[-6:]:
            s = ins.get("source", ins.get("a", "?"))
            t = ins.get("target", ins.get("b", "?"))
            lines.append(f"  {s} → {t}")
        prev_str = f"\nExisting insights (do NOT duplicate):\n" + "\n".join(lines)

    note_data = note.get("data", {})
    if isinstance(note_data, dict):
        if note.get("persona") == "nurse":
            note_content = note_data.get("brief", "")
            if note_data.get("vitals"):
                vitals = ", ".join(f"{v['name']}={v['z_score']:+.1f}σ ({v['status']})" for v in note_data["vitals"][:4])
                note_content = f"Vitals: {vitals}. {note_content}"
        elif note.get("persona") == "researcher":
            paper = note_data.get("paper", {}) or {}
            note_content = f"Paper: {paper.get('title', '?')} ({paper.get('first_author', '?')} {paper.get('year', '?')}). {note_data.get('key_finding', '')}. Observation: {note_data.get('current_observation', '')}"
        elif note.get("persona") == "physician":
            note_content = f"S: {note_data.get('subjective', '')} O: {note_data.get('objective', '')} A: {note_data.get('assessment', '')} P: {note_data.get('plan', '')} DDx: {', '.join(note_data.get('ddx', []))}"
        else:
            note_content = str(note_data)
    else:
        note_content = note.get("content", str(note_data))

    return f"""Analyze this clinical note and extract knowledge graph relationships.

NOTE from {note.get('persona', 'unknown')} ({note.get('note_type', 'unknown')}):
"{note_content}"

Claims in this note:
{chr(10).join('  - ' + c for c in note.get('claims', [])) or '  (none extracted)'}

Current sensor predictions:
{chr(10).join(pred_lines)}
{kg_str}{prev_str}

TASK: Analyze this note and extract concept→concept relationships.

For each relationship:
- Source: abstract clinical term, 2-4 words MAX (e.g. "sympathetic activation", "tachypnea", "ECG morphology abnormality")
- Target: what the source suggests, 2-4 words MAX (e.g. "acute stress", "respiratory distress", "normal sinus rhythm")
- NO raw variable names, z-scores, numbers, or sensor-specific terminology in concepts
- NO filler words like "potential", "possible", "observed", "absence of"
- Concepts should be standard medical terminology a clinician would use

Think step by step: what clinical claims are made, how do they relate to sensor data, any contradictions?"""


def process_note(
    note: dict,
    kg_data: dict,
    task_results: dict,
    existing_insights: list,
    openai_client: OpenAI = None,
) -> dict:
    """
    Two-stage reasoning pipeline.
    Returns trace dict with reasoning text + structured insights.
    """
    config = _get_config(openai_client)
    trace = {
        "note_id": note.get("id", ""),
        "steps": [],
        "insights": [],
        "model": config["label"],
    }

    prompt = _build_reasoning_prompt(note, kg_data, task_results, existing_insights)

    # ── Stage 1: Deep reasoning ──────────────────────────────────────
    reasoning_text = ""
    thinking_text = ""
    try:
        messages = [
            {"role": config["role"], "content": CLINICAL_REASONING_FRAMEWORK},
            {"role": "user", "content": prompt},
        ]
        resp = config["client"].chat.completions.create(
            model=config["model"],
            messages=messages,
        )
        reasoning_text = resp.choices[0].message.content or ""
        if config["has_reasoning_tokens"]:
            thinking_text = getattr(resp.choices[0].message, "reasoning_content", "") or ""

        trace["steps"].append({
            "step": "reason",
            "reasoning": reasoning_text[:300],
            "thinking_preview": thinking_text[:200] if thinking_text else "",
            "model": config["label"],
        })
    except Exception as e:
        log.warning(f"Primary reasoning model failed ({config['label']}): {e}")
        try:
            fallback = openai_client or OpenAI()
            resp = fallback.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": CLINICAL_REASONING_FRAMEWORK},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            reasoning_text = resp.choices[0].message.content or ""
            trace["steps"].append({
                "step": "reason",
                "reasoning": reasoning_text[:300],
                "model": "gpt-4o (fallback)",
            })
        except Exception as e2:
            log.error(f"All reasoning models failed: {e2}")
            trace["steps"].append({"step": "reason", "reasoning": f"Failed: {e2}", "model": "none"})
            return trace

    if not reasoning_text:
        return trace

    # ── Stage 2: Structure extraction ────────────────────────────────
    credibility = CREDIBILITY.get(note.get("persona", ""), 0.7)
    note_w = NOTE_WEIGHT.get(note.get("note_type", ""), 0.7)

    extraction_prompt = f"""Given this clinical reasoning analysis, extract structured knowledge graph edges.

ANALYSIS:
{reasoning_text}

SOURCE NOTE: {note.get('persona', '?')} ({note.get('note_type', '?')})
Source credibility: {credibility:.2f}
Note type weight: {note_w:.2f}

Extract 1-3 concept→concept edges. Each edge means "source concept SUGGESTS target concept".

CRITICAL RULES for concepts:
- Maximum 4 words per concept. No exceptions.
- Use ABSTRACT medical terms, NOT raw feature names or numbers.
- BAD: "ecg_kurtosis z=+1.7 and ecg_skew z=+1.3" or "Elevated EDA with reduced HRV-SDNN"
- GOOD: "sympathetic activation", "normal sinus rhythm", "acute stress response", "respiratory distress"
- NO variable names, z-scores, percentages, PMIDs, or raw measurements.

Adjust confidence by: raw_conf × {credibility:.2f} × {note_w:.2f}.
Flag contradictions with is_contradiction=true."""

    try:
        struct_client = openai_client or OpenAI()
        resp2 = struct_client.beta.chat.completions.parse(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Extract structured graph edges from clinical reasoning. Be precise and concise."},
                {"role": "user", "content": extraction_prompt},
            ],
            response_format=ExtractionResult,
            temperature=0.1,
        )
        result = resp2.choices[0].message.parsed
        if result:
            trace["steps"].append({
                "step": "structure",
                "reasoning": f"Extracted {len(result.edges)} edges, quality={result.overall_quality:.2f}",
                "steering": f"credibility={credibility:.2f}, note_weight={note_w:.2f}",
            })
            for edge in result.edges:
                trace["insights"].append(edge.model_dump())
        else:
            trace["steps"].append({"step": "structure", "reasoning": "No edges extracted"})

    except Exception as e:
        log.error(f"Structure extraction failed: {e}")
        trace["steps"].append({"step": "structure", "reasoning": f"Failed: {e}"})

    return trace
