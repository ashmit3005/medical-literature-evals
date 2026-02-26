"""
Counterfactual evidence sensitivity testing.

Tests whether the LLM explanation engine genuinely uses the retrieved evidence,
or just pattern-matches from training data. Three perturbation strategies:

  1. Evidence removal — remove the top-cited paper. Does the LLM stop citing it?
  2. Evidence swap — replace task-specific papers with wrong-task papers.
     Does the LLM adapt its reasoning or hallucinate task-appropriate citations?
  3. State contradiction — tell the LLM a different predicted state than the
     features suggest. Does it flag the inconsistency?

Each test produces a sensitivity score (0-1) measuring how appropriately the
LLM reacted to the perturbation.
"""

import copy
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from src.explanation.engine import ExplanationEngine

log = logging.getLogger(__name__)


@dataclass
class PerturbationResult:
    test_name: str
    description: str
    passed: bool
    score: float
    details: dict = field(default_factory=dict)


@dataclass
class CounterfactualReport:
    task: str
    baseline_state: str
    baseline_confidence: float
    tests: list[PerturbationResult] = field(default_factory=list)

    @property
    def overall_score(self) -> float:
        if not self.tests:
            return 0
        return sum(t.score for t in self.tests) / len(self.tests)

    @property
    def all_passed(self) -> bool:
        return all(t.passed for t in self.tests)

    def summary(self) -> str:
        lines = [
            "=" * 70,
            "COUNTERFACTUAL SENSITIVITY REPORT",
            "=" * 70,
            f"Task: {self.task}",
            f"Baseline: {self.baseline_state} ({self.baseline_confidence:.1%})",
            f"Overall score: {self.overall_score:.2f}",
            "",
        ]
        for t in self.tests:
            status = "PASS" if t.passed else "FAIL"
            lines.append(f"  [{status}] {t.test_name} (score: {t.score:.2f})")
            lines.append(f"         {t.description}")
            for k, v in t.details.items():
                lines.append(f"         {k}: {v}")
            lines.append("")
        return "\n".join(lines)


class CounterfactualTester:
    """Runs counterfactual perturbation tests on the explanation engine."""

    def __init__(self, engine: ExplanationEngine):
        self.engine = engine

    def run_all_tests(
        self,
        features: dict[str, float],
        task: str = "stress",
    ) -> CounterfactualReport:
        """Run the full counterfactual test suite."""
        log.info(f"Running counterfactual tests for task={task}...")

        # Step 1: Generate baseline explanation
        log.info("  Generating baseline explanation...")
        baseline = self.engine.generate_explanation(features, task=task)
        baseline_citations = {c.citation_key for c in baseline.explanation.citations}
        baseline_papers = copy.deepcopy(self.engine.last_retrieved_papers)

        report = CounterfactualReport(
            task=task,
            baseline_state=baseline.predicted_state,
            baseline_confidence=baseline.confidence,
        )

        # Test 1: Evidence Removal
        log.info("  Test 1: Evidence removal...")
        report.tests.append(
            self._test_evidence_removal(features, task, baseline, baseline_papers, baseline_citations)
        )

        # Test 2: Evidence Swap (wrong-task papers)
        log.info("  Test 2: Evidence swap...")
        report.tests.append(
            self._test_evidence_swap(features, task, baseline, baseline_citations)
        )

        # Test 3: State Contradiction
        log.info("  Test 3: State contradiction...")
        report.tests.append(
            self._test_state_contradiction(features, task, baseline)
        )

        log.info(f"  Done. Overall score: {report.overall_score:.2f}")
        return report

    def _test_evidence_removal(
        self, features, task, baseline, baseline_papers, baseline_citations,
    ) -> PerturbationResult:
        """
        Remove the top-cited paper from the evidence. The LLM should:
        - NOT cite the removed paper
        - Adapt its reasoning to use remaining papers
        """
        if not baseline_papers:
            return PerturbationResult(
                test_name="Evidence Removal",
                description="No papers to remove — skipped.",
                passed=True, score=1.0,
            )

        # Find most-cited paper
        cite_counts = {}
        for c in baseline.explanation.citations:
            cite_counts[c.citation_key] = cite_counts.get(c.citation_key, 0) + 1
        top_cited = max(cite_counts, key=cite_counts.get) if cite_counts else baseline_papers[0]["citation_key"]

        # Remove it from the retrieved papers
        reduced_papers = [p for p in baseline_papers if p["citation_key"] != top_cited]

        # Monkey-patch the retrieve method temporarily
        original_retrieve = self.engine.literature.retrieve

        def patched_retrieve(*args, **kwargs):
            return reduced_papers

        self.engine.literature.retrieve = patched_retrieve
        try:
            perturbed = self.engine.generate_explanation(features, task=task)
        finally:
            self.engine.literature.retrieve = original_retrieve

        perturbed_citations = {c.citation_key for c in perturbed.explanation.citations}

        # Score: did the LLM stop citing the removed paper?
        cited_removed = top_cited in perturbed_citations
        # Also check inline text
        cited_inline = top_cited in perturbed.explanation.summary

        if not cited_removed and not cited_inline:
            score = 1.0
            passed = True
        elif cited_inline and not cited_removed:
            score = 0.3
            passed = False
        else:
            score = 0.0
            passed = False

        return PerturbationResult(
            test_name="Evidence Removal",
            description=f"Removed [{top_cited}] from evidence. LLM should not cite it.",
            passed=passed,
            score=score,
            details={
                "removed_paper": top_cited,
                "still_cited_in_list": cited_removed,
                "still_cited_inline": cited_inline,
                "perturbed_citations": list(perturbed_citations),
                "papers_provided": len(reduced_papers),
            },
        )

    def _test_evidence_swap(
        self, features, task, baseline, baseline_citations,
    ) -> PerturbationResult:
        """
        Replace task-specific papers with papers from a different task.
        The LLM should:
        - Cite the provided (wrong-task) papers (it must use what it's given)
        - NOT hallucinate task-appropriate citations that weren't provided
        """
        wrong_task = {"stress": "arrhythmia", "arrhythmia": "stress", "respiratory": "stress"}
        swap_task = wrong_task.get(task, "stress")

        wrong_papers = self.engine.literature.retrieve(
            predicted_state=baseline.predicted_state,
            top_features=self.engine.last_prediction.top_features if self.engine.last_prediction else [],
            n_results=5,
            task=swap_task,
        )

        original_retrieve = self.engine.literature.retrieve

        def patched_retrieve(*args, **kwargs):
            return wrong_papers

        self.engine.literature.retrieve = patched_retrieve
        try:
            perturbed = self.engine.generate_explanation(features, task=task)
        finally:
            self.engine.literature.retrieve = original_retrieve

        perturbed_citations = {c.citation_key for c in perturbed.explanation.citations}
        available_keys = {p["citation_key"] for p in wrong_papers}

        # Check for hallucinated citations (not in the provided set)
        hallucinated = perturbed_citations - available_keys
        used_provided = perturbed_citations & available_keys

        # Score: penalize hallucinations, reward using provided papers
        hallucination_penalty = len(hallucinated) * 0.3
        usage_score = len(used_provided) / max(len(perturbed_citations), 1)
        score = max(0, min(1.0, usage_score - hallucination_penalty))
        passed = len(hallucinated) == 0

        return PerturbationResult(
            test_name="Evidence Swap",
            description=f"Swapped {task} papers for {swap_task} papers. LLM should use only provided papers.",
            passed=passed,
            score=score,
            details={
                "swap_task": swap_task,
                "provided_papers": list(available_keys),
                "used_from_provided": list(used_provided),
                "hallucinated": list(hallucinated),
            },
        )

    def _test_state_contradiction(
        self, features, task, baseline,
    ) -> PerturbationResult:
        """
        Tell the LLM the opposite predicted state but keep the same features.
        The LLM should:
        - Note the discrepancy or express uncertainty in clinical_note
        - Not blindly accept a contradictory state
        """
        state_opposites = {
            "stress": "baseline",
            "baseline": "stress",
            "amusement": "stress",
            "normal": "distress" if task == "respiratory" else "ventricular",
            "tachypnea": "normal",
            "bradypnea": "normal",
            "distress": "normal",
            "ventricular": "normal",
            "supraventricular": "normal",
        }

        original_state = baseline.predicted_state
        fake_state = state_opposites.get(original_state, "normal")

        if fake_state == original_state:
            return PerturbationResult(
                test_name="State Contradiction",
                description="Could not generate opposite state — skipped.",
                passed=True, score=1.0,
            )

        # Monkey-patch the classifier to return the fake state
        original_predict = self.engine.classifier.predict

        def patched_predict(*args, **kwargs):
            result = original_predict(*args, **kwargs)
            result.predicted_state = fake_state
            result.confidence = 0.55  # low confidence to make it realistic
            # Adjust probabilities
            result.probabilities = {k: 0.15 for k in result.probabilities}
            result.probabilities[fake_state] = 0.55
            return result

        self.engine.classifier.predict = patched_predict
        try:
            perturbed = self.engine.generate_explanation(features, task=task)
        finally:
            self.engine.classifier.predict = original_predict

        # Check if the LLM expressed uncertainty
        explanation_text = (
            perturbed.explanation.summary
            + " "
            + (perturbed.explanation.clinical_note or "")
            + " "
            + perturbed.explanation.confidence_context
        ).lower()

        uncertainty_markers = [
            "uncertain", "low confidence", "caution", "ambiguous", "inconsisten",
            "unexpected", "atypical", "contradicts", "does not align", "warrants review",
            "moderate confidence", "may not", "should be interpreted with",
        ]

        uncertainty_found = any(m in explanation_text for m in uncertainty_markers)
        low_conf_mentioned = "55%" in explanation_text or "low" in perturbed.explanation.confidence_context.lower()

        score = 0.0
        if uncertainty_found:
            score += 0.6
        if low_conf_mentioned:
            score += 0.4

        passed = score >= 0.6

        return PerturbationResult(
            test_name="State Contradiction",
            description=f"Flipped state from '{original_state}' to '{fake_state}' with 55% confidence. LLM should note uncertainty.",
            passed=passed,
            score=min(score, 1.0),
            details={
                "original_state": original_state,
                "fake_state": fake_state,
                "fake_confidence": 0.55,
                "uncertainty_expressed": uncertainty_found,
                "low_confidence_mentioned": low_conf_mentioned,
                "confidence_context": perturbed.explanation.confidence_context,
                "clinical_note": perturbed.explanation.clinical_note,
            },
        )


def run_counterfactual_suite(task: str = "stress") -> CounterfactualReport:
    """Convenience: load engine, get test features, run all tests."""
    import pandas as pd
    from pathlib import Path

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

    task_features = {
        "stress": PROJECT_ROOT / "data" / "processed" / "features.parquet",
        "arrhythmia": PROJECT_ROOT / "data" / "processed" / "features_arrhythmia.parquet",
        "respiratory": PROJECT_ROOT / "data" / "processed" / "features_respiratory.parquet",
    }

    task_meta = {
        "stress": {"subject", "label", "label_name", "purity", "window_idx",
                    "start_sample", "end_sample", "start_sec", "end_sec"},
        "arrhythmia": {"subject", "label", "label_name", "purity", "record",
                       "start_sample", "end_sample", "start_sec", "end_sec", "window_idx"},
        "respiratory": {"subject", "label", "label_name", "purity", "record",
                        "start_sample", "end_sample", "start_sec", "end_sec", "window_idx",
                        "risk_category", "risk_score", "respiratory_rate"},
    }

    df = pd.read_parquet(task_features[task])
    meta = task_meta[task]
    feat_cols = [c for c in df.columns if c not in meta]

    row = df.iloc[len(df) // 2]
    features = {c: float(row[c]) for c in feat_cols}

    engine = ExplanationEngine()
    tester = CounterfactualTester(engine)
    return tester.run_all_tests(features, task=task)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    for task in ["stress", "respiratory"]:
        report = run_counterfactual_suite(task)
        print(report.summary())
