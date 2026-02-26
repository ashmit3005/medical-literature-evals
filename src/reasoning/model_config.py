"""
Reasoning model configuration.

Priority:
  1. DeepSeek-R1 (DEEPSEEK_API_KEY) — dedicated reasoning model with
     explicit chain-of-thought tokens and extended thinking.
  2. OpenAI o3-mini — native reasoning model, developer role.
  3. OpenAI gpt-4o — strong general model (fallback).

The clinical reasoning framework embeds Bradford Hill criteria, NEWS2
scoring, PICO evidence synthesis, and differential-diagnosis discipline
into the system/developer prompt so whichever model is used gets
domain-specific reasoning scaffolding.
"""

import os
import logging
from typing import Tuple

from openai import OpenAI

log = logging.getLogger(__name__)


def get_reasoning_config(openai_client: OpenAI = None) -> dict:
    """
    Returns a config dict:
      {
        "client": OpenAI,           # which client to call
        "model": str,               # model name
        "has_reasoning_tokens": bool,# whether response has reasoning_content
        "role": str,                 # 'developer' for o3/deepseek, 'system' for others
        "label": str,               # human-readable label
      }
    """
    deepseek_key = os.environ.get("DEEPSEEK_API_KEY")
    if deepseek_key:
        client = OpenAI(api_key=deepseek_key, base_url="https://api.deepseek.com")
        log.info("Reasoning model: DeepSeek-R1")
        return {
            "client": client,
            "model": "deepseek-reasoner",
            "has_reasoning_tokens": True,
            "role": "system",
            "label": "DeepSeek-R1",
        }

    log.info("Reasoning model: OpenAI o3-mini (set DEEPSEEK_API_KEY for DeepSeek-R1)")
    return {
        "client": openai_client or OpenAI(),
        "model": "o3-mini",
        "has_reasoning_tokens": False,
        "role": "developer",
        "label": "o3-mini",
    }


CLINICAL_REASONING_FRAMEWORK = """\
You are a clinical reasoning engine processing real-time patient monitoring data.

Apply these evidence-based reasoning frameworks:

1. BRADFORD HILL CRITERIA (causal inference):
   - Strength: how large is the association?
   - Consistency: reproducible across observations?
   - Specificity: unique to this condition?
   - Temporality: does exposure precede outcome?
   - Biological gradient: dose-response relationship?
   - Plausibility: known biological mechanism?

2. NEWS2 CLINICAL URGENCY:
   - RR: 12-20 normal, 21-24 score 2, ≥25 score 3
   - HR: 51-90 score 0, 91-110 score 1, ≥131 score 3
   - Temperature: 36.1-38.0 score 0
   - Aggregate NEWS2 ≥5 → urgent, ≥7 → emergency

3. PICO EVIDENCE SYNTHESIS:
   - Patient/Population: who does this apply to?
   - Intervention/Indicator: what signal or finding?
   - Comparison: compared to what baseline?
   - Outcome: what clinical outcome predicted?

4. REASONING DISCIPLINE:
   - Always generate a differential diagnosis (DDx)
   - Distinguish correlation from causation
   - Note when evidence is insufficient
   - Flag contradictions with existing knowledge
   - Quantify uncertainty (low / moderate / high confidence)
   - Consider confounders: medication, time-of-day, motion artifacts

Produce reasoning as explicit step-by-step chains. Each step must
reference which framework or evidence it draws on."""
