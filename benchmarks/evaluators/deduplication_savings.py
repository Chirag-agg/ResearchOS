from typing import Dict, Any
from .base import BaseEvaluator, EvaluatorResult
from benchmarks.core.dataset import BenchmarkDataset


class DeduplicationSavingsEvaluator(BaseEvaluator):
    """Share of gathered candidates removed as duplicates before ranking (informational)."""

    @property
    def name(self) -> str: return "deduplication_savings"

    async def evaluate(self, run_artifacts: Dict[str, Any], dataset: BenchmarkDataset) -> EvaluatorResult:
        pools = run_artifacts.get("candidate_pools", [])
        gathered = sum(len(p.get("candidates", [])) for p in pools)
        removed = sum(p.get("duplicates_removed", 0) for p in pools)
        if not gathered:
            return EvaluatorResult(score=0.0, details={"candidates_gathered": 0})
        return EvaluatorResult(
            score=removed / gathered,
            details={"candidates_gathered": gathered, "duplicates_removed": removed},
        )
