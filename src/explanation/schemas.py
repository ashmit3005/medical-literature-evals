"""
Pydantic schemas for the explanation engine's structured output.

These define the exact JSON shape the LLM must produce,
and are used for OpenAI's structured output (response_format).
"""

from pydantic import BaseModel, Field
from typing import Optional


class CitationRef(BaseModel):
    citation_key: str = Field(
        description="Short citation like 'Schmidt P et al., 2018'"
    )
    finding: str = Field(
        description="The specific finding from this paper that supports the explanation"
    )


class ClinicalExplanation(BaseModel):
    summary: str = Field(
        description=(
            "2-3 sentence clinically grounded explanation of the predicted state. "
            "Must reference specific physiological observations from the sensor data. "
            "Must include inline citations in [Author et al., Year] format."
        )
    )
    physiological_reasoning: str = Field(
        description=(
            "1-2 sentence explanation of the underlying physiological mechanism. "
            "e.g., 'Elevated EDA reflects increased sympathetic nervous system activation "
            "via eccrine sweat gland innervation.'"
        )
    )
    confidence_context: str = Field(
        description=(
            "1 sentence contextualizing the confidence score. "
            "e.g., 'A confidence of 75% means the model correctly classifies similar "
            "patterns approximately 3 out of 4 times in cross-subject validation.'"
        )
    )
    citations: list[CitationRef] = Field(
        description="List of citations used in the explanation, with the specific finding referenced"
    )
    clinical_note: Optional[str] = Field(
        default=None,
        description=(
            "Optional brief note if escalation risk is flagged, "
            "or if the prediction confidence is low and warrants caution."
        )
    )


class FullPredictionResponse(BaseModel):
    """The complete response returned by the API."""
    task: str = "stress"
    predicted_state: str
    confidence: float
    probabilities: dict[str, float]
    escalation_risk: bool
    escalation_reason: Optional[str]
    explanation: ClinicalExplanation
    top_features: list[dict]
    timestamp: str
