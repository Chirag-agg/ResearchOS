from typing import Dict, Any
from .base import BaseEvaluator, EvaluatorResult
from benchmarks.core.dataset import BenchmarkDataset


class ProcessRetentionEvaluator(BaseEvaluator):
    """How much validated evidence each fetched page yielded (3 claims per page counts as full)."""

    @property
    def name(self) -> str: return "process_retention"

    async def evaluate(self, run_artifacts: Dict[str, Any], dataset: BenchmarkDataset) -> EvaluatorResult:
        pages = [p for p in run_artifacts.get("fetched_pages", []) if p.get("fetch_status") == "success"]
        claims = run_artifacts.get("validated_claims", [])
        nodes = run_artifacts.get("knowledge_nodes", [])
        if not pages:
            return EvaluatorResult(score=0.0, details={"pages": 0, "validated_claims": len(claims), "nodes": len(nodes)})
        claims_per_page = len(claims) / len(pages)
        return EvaluatorResult(
            score=min(1.0, claims_per_page / 3.0),
            details={
                "pages": len(pages),
                "validated_claims": len(claims),
                "claims_per_page": round(claims_per_page, 2),
                "nodes": len(nodes),
            },
        )
