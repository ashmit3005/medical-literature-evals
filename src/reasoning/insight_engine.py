"""
Multi-step reasoning engine that produces structured clinical insights.

Takes prediction results + retrieved documents and produces insights of the form:
  "A suggests B when C unless D also true"

Uses gpt-4o-mini for reasoning with structured output.
"""

import json
import hashlib
import logging
from typing import Optional
from datetime import datetime

from openai import OpenAI
from pydantic import BaseModel, Field

log = logging.getLogger(__name__)


class Insight(BaseModel):
    """Structured clinical insight: A suggests B when C unless D."""
    id: str = Field(description="Unique hash-based ID for deduplication")
    a: str = Field(description="The observed evidence (signal/feature/finding)")
    b: str = Field(description="The suggested clinical implication")
    c: str = Field(description="The condition/context under which this holds")
    d: str = Field(description="The exception or confound that could invalidate this")
    task: str = Field(description="Which clinical task this insight relates to")
    confidence: float = Field(description="Confidence in this insight 0-1")
    source_pmids: list[str] = Field(description="PMIDs of supporting documents")
    source_citations: list[str] = Field(description="Short citation keys")
    reasoning_chain: list[str] = Field(description="Steps of reasoning that led to this insight")
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    window_idx: int = Field(default=0)


class InsightBatch(BaseModel):
    insights: list[Insight]


SYSTEM_PROMPT = """\
You are a clinical reasoning engine that synthesizes physiological sensor predictions
with medical literature into structured clinical insights.

For each insight you produce, follow this exact structure:
  A suggests B when C unless D

Where:
  A = an observed evidence (e.g., "Elevated EDA with reduced HRV")
  B = a clinical implication (e.g., "acute sympathetic stress response")
  C = the context/condition (e.g., "sustained over multiple consecutive windows")
  D = an exception/confound (e.g., "physical exertion or caffeine intake explains the pattern")

Rules:
1. Each insight must be grounded in BOTH the sensor data AND at least one cited paper.
2. Include the reasoning chain: what observations led to what conclusions and why.
3. Be specific about physiological mechanisms, not vague.
4. Confidence should reflect how well the evidence supports the claim.
5. Produce 1-3 insights per task, not more. Quality over quantity.
6. Do NOT repeat insights that appear in previous_insights.
"""


def _compute_insight_id(a: str, b: str, c: str, d: str, task: str) -> str:
    """Deterministic ID from the core claim structure."""
    content = f"{task}::{a.lower().strip()}::{b.lower().strip()}::{c.lower().strip()}"
    return hashlib.sha256(content.encode()).hexdigest()[:12]


def generate_insights(
    task_results: dict,
    documents_by_task: dict,
    previous_insights: list[dict],
    window_idx: int = 0,
    openai_client: Optional[OpenAI] = None,
) -> list[Insight]:
    """
    Generate structured insights from prediction results and retrieved documents.

    Args:
        task_results: {task: prediction_dict} for all tasks in this window
        documents_by_task: {task: [document_dicts]} from FAISS + S2 retrieval
        previous_insights: list of existing insight dicts for dedup context
        window_idx: current simulation window
        openai_client: OpenAI client instance
    """
    if openai_client is None:
        openai_client = OpenAI()

    prev_summaries = []
    for ins in previous_insights[-10:]:
        prev_summaries.append(f"  - {ins.get('a', '?')} suggests {ins.get('b', '?')} when {ins.get('c', '?')}")

    task_sections = []
    for task, pred in task_results.items():
        if isinstance(pred, dict) and "error" not in pred:
            state = pred.get("predicted_state", "?")
            conf = pred.get("confidence", 0)
            features = pred.get("top_features", [])[:5]
            feat_str = ", ".join(f"{f['feature']}(z={f['z_score']:.1f})" for f in features if 'feature' in f)
            escalation = "YES" if pred.get("escalation_risk") else "no"

            docs = documents_by_task.get(task, [])
            doc_lines = []
            for doc in docs[:5]:
                citation = f"{doc.get('authors', '').split(';')[0].strip()} ({doc.get('year', '?')})"
                abstract = doc.get("abstract", doc.get("abstract_preview", ""))[:300]
                doc_lines.append(f"    [{citation}] {doc.get('title', '')}\n      {abstract}")

            section = f"""TASK: {task}
  Predicted state: {state} (confidence: {conf:.0%})
  Escalation: {escalation}
  Top features: {feat_str}
  Retrieved documents:
{chr(10).join(doc_lines) if doc_lines else '    (none)'}"""
            task_sections.append(section)

    user_prompt = f"""Window #{window_idx + 1} — Analyze the following parallel predictions and supporting literature.

{chr(10).join(task_sections)}

{"PREVIOUS INSIGHTS (do NOT duplicate):" + chr(10) + chr(10).join(prev_summaries) if prev_summaries else "No previous insights yet."}

Produce 1-3 structured insights. Each insight should synthesize information across
the prediction and the literature. Focus on clinically actionable observations."""

    try:
        resp = openai_client.beta.chat.completions.parse(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format=InsightBatch,
            temperature=0.3,
        )
        batch = resp.choices[0].message.parsed
        if not batch:
            return []

        for insight in batch.insights:
            insight.id = _compute_insight_id(insight.a, insight.b, insight.c, insight.d, insight.task)
            insight.window_idx = window_idx

        return batch.insights

    except Exception as e:
        log.error(f"Insight generation failed: {e}")
        return []


def deduplicate_insights(new_insights: list[Insight], existing: list[dict]) -> list[Insight]:
    """Filter out insights that are too similar to existing ones."""
    existing_ids = {ins.get("id") for ins in existing}
    existing_cores = set()
    for ins in existing:
        core = f"{ins.get('a', '').lower().strip()}::{ins.get('b', '').lower().strip()}"
        existing_cores.add(core)

    unique = []
    for ins in new_insights:
        if ins.id in existing_ids:
            continue
        core = f"{ins.a.lower().strip()}::{ins.b.lower().strip()}"
        if core in existing_cores:
            continue
        existing_ids.add(ins.id)
        existing_cores.add(core)
        unique.append(ins)

    return unique
