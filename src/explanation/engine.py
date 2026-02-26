"""
Multi-task LLM Explanation Engine.

Orchestrates: task selection → prediction → literature retrieval → prompt building →
LLM call → citation enforcement → structured output.

Supports multiple clinical tasks (stress triage, arrhythmia screening).
"""

import json
import logging
import re
import time
from datetime import datetime, timezone
from typing import Optional

from openai import OpenAI
from dotenv import load_dotenv

from src.explanation.schemas import ClinicalExplanation, FullPredictionResponse, CitationRef
from src.explanation.prompts import SYSTEM_PROMPT, build_user_prompt
from src.literature.vectorstore import LiteratureStore
from src.model.inference import MultiTaskClassifier, PredictionResult

load_dotenv()
log = logging.getLogger(__name__)


class ExplanationEngine:
    """
    Full pipeline: features → prediction → retrieval → LLM explanation.

    Supports multiple clinical tasks via MultiTaskClassifier.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.2,
        n_papers: int = 5,
    ):
        self.openai = OpenAI()
        self.classifier = MultiTaskClassifier()
        self.literature = LiteratureStore()
        self.literature.index_corpus()

        self.model = model
        self.temperature = temperature
        self.n_papers = n_papers

        # Exposed for inspection
        self.last_prediction: Optional[PredictionResult] = None
        self.last_retrieved_papers: Optional[list[dict]] = None
        self.last_user_prompt: Optional[str] = None
        self.last_raw_response: Optional[str] = None
        self.last_explanation: Optional[ClinicalExplanation] = None
        self.last_citation_audit: Optional[dict] = None

    @property
    def available_tasks(self) -> list[str]:
        return self.classifier.available_tasks

    def generate_explanation(
        self,
        features: dict[str, float],
        consecutive_stress_count: int = 0,
        task: str = "stress",
    ) -> FullPredictionResponse:
        """
        Full pipeline: features in → structured clinical response out.
        """
        t0 = time.time()

        # Step 1: Predict
        prediction = self.classifier.predict(
            task=task,
            features=features,
            consecutive_alert_count=consecutive_stress_count,
        )
        self.last_prediction = prediction

        # Step 2: Retrieve relevant literature (task-aware)
        retrieved = self.literature.retrieve(
            predicted_state=prediction.predicted_state,
            top_features=prediction.top_features,
            n_results=self.n_papers,
            task=task,
        )
        self.last_retrieved_papers = retrieved

        # Step 3: Build prompt
        user_prompt = build_user_prompt(
            predicted_state=prediction.predicted_state,
            confidence=prediction.confidence,
            probabilities=prediction.probabilities,
            top_features=prediction.top_features,
            retrieved_papers=retrieved,
            escalation_risk=prediction.escalation_risk,
            escalation_reason=prediction.escalation_reason,
            task=task,
        )
        self.last_user_prompt = user_prompt

        # Step 4: Call LLM with structured output
        response = self.openai.beta.chat.completions.parse(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format=ClinicalExplanation,
        )

        raw_content = response.choices[0].message.content
        self.last_raw_response = raw_content
        explanation = response.choices[0].message.parsed
        self.last_explanation = explanation

        # Step 5: Citation enforcement
        valid_citations = {p["citation_key"] for p in retrieved}
        audit = self._audit_citations(explanation, valid_citations)
        self.last_citation_audit = audit

        if audit["hallucinated"]:
            log.warning(f"Hallucinated citations detected: {audit['hallucinated']}")
            explanation = self._strip_hallucinated_citations(explanation, valid_citations)

        elapsed = time.time() - t0

        return FullPredictionResponse(
            task=task,
            predicted_state=prediction.predicted_state,
            confidence=prediction.confidence,
            probabilities=prediction.probabilities,
            escalation_risk=prediction.escalation_risk,
            escalation_reason=prediction.escalation_reason,
            explanation=explanation,
            top_features=[
                {
                    "feature": f["feature"],
                    "value": f["value"],
                    "z_score": f["z_score"],
                    "importance": f["importance"],
                }
                for f in prediction.top_features
            ],
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def _audit_citations(self, explanation, valid_citation_keys):
        used = []
        hallucinated = []
        for cite in explanation.citations:
            if cite.citation_key in valid_citation_keys:
                used.append(cite.citation_key)
            else:
                hallucinated.append(cite.citation_key)

        inline_pattern = r'\[([^\]]+)\]'
        inline_matches = re.findall(inline_pattern, explanation.summary)
        inline_hallucinated = []
        for match in inline_matches:
            parts = [p.strip() for p in match.split(";")]
            for part in parts:
                if "et al." in part and part not in valid_citation_keys:
                    inline_hallucinated.append(part)

        return {
            "used": used,
            "hallucinated": hallucinated,
            "inline_hallucinated": inline_hallucinated,
            "total_valid": len(used),
            "total_hallucinated": len(hallucinated) + len(inline_hallucinated),
            "pass": len(hallucinated) == 0 and len(inline_hallucinated) == 0,
        }

    def _strip_hallucinated_citations(self, explanation, valid_citation_keys):
        clean_citations = [
            c for c in explanation.citations
            if c.citation_key in valid_citation_keys
        ]

        clean_summary = explanation.summary
        inline_pattern = r'\[([^\]]+?et al\.[^\]]*?)\]'
        for match in re.finditer(inline_pattern, explanation.summary):
            if match.group(1) not in valid_citation_keys:
                clean_summary = clean_summary.replace(f"[{match.group(1)}]", "")

        clean_summary = re.sub(r'  +', ' ', clean_summary).strip()

        return ClinicalExplanation(
            summary=clean_summary,
            physiological_reasoning=explanation.physiological_reasoning,
            confidence_context=explanation.confidence_context,
            citations=clean_citations,
            clinical_note=explanation.clinical_note,
        )

    def inspect(self) -> str:
        lines = ["=" * 70, "EXPLANATION ENGINE — INSPECTION", "=" * 70]

        if self.last_prediction:
            p = self.last_prediction
            lines.append(f"\n1. PREDICTION ({p.task}):")
            lines.append(f"   State: {p.predicted_state}  Confidence: {p.confidence:.1%}")
            lines.append(f"   Probabilities: {p.probabilities}")
            lines.append(f"   Escalation: {p.escalation_risk} ({p.escalation_reason})")
            lines.append(f"   Top features:")
            for f in p.top_features:
                lines.append(f"     {f['feature']:>20s}: z={f['z_score']:+.2f}  imp={f['importance']:.4f}")

        if self.last_retrieved_papers:
            lines.append(f"\n2. RETRIEVED LITERATURE ({len(self.last_retrieved_papers)} papers):")
            for paper in self.last_retrieved_papers:
                lines.append(f"   [{paper['citation_key']}] task={paper.get('task','?')} dist={paper.get('distance', 0):.3f}")
                lines.append(f"     {paper['title'][:70]}")

        if self.last_citation_audit:
            a = self.last_citation_audit
            lines.append(f"\n3. CITATION AUDIT:")
            lines.append(f"   Valid: {a['total_valid']}  Hallucinated: {a['total_hallucinated']}  Pass: {a['pass']}")

        return "\n".join(lines)
