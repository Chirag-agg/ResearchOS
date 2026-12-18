from typing import Dict, Any
from .base import BaseEvaluator, EvaluatorResult
from .text_match import covered_items
from benchmarks.core.dataset import BenchmarkDataset


class FindingRecallEvaluator(BaseEvaluator):
    """Fraction of the dataset's required findings stated by at least one validated claim."""

    @property
    def name(self) -> str: return "finding_recall"

    async def evaluate(self, run_artifacts: Dict[str, Any], dataset: BenchmarkDataset) -> EvaluatorResult:
        claims = [c.get("claim_text", "") for c in run_artifacts.get("validated_claims", [])]
        required = dataset.background.required_findings if dataset.background else []
        if not required:
            return EvaluatorResult(score=0.0, details={"note": "dataset defines no required findings"})
        hits = covered_items(required, claims)
        return EvaluatorResult(
            score=sum(hits) / len(required),
            details={
                "validated_claims": len(claims),
                "found": [f for f, hit in zip(required, hits) if hit],
                "missing": [f for f, hit in zip(required, hits) if not hit],
            },
        )
