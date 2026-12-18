from itertools import combinations
from typing import Dict, Any
from .base import BaseEvaluator, EvaluatorResult
from .text_match import content_terms
from benchmarks.core.dataset import BenchmarkDataset


class QueryDiversityEvaluator(BaseEvaluator):
    """1 minus the mean pairwise Jaccard similarity of the generated queries' terms."""

    @property
    def name(self) -> str: return "query_diversity"

    async def evaluate(self, run_artifacts: Dict[str, Any], dataset: BenchmarkDataset) -> EvaluatorResult:
        queries = [q for q in run_artifacts.get("generated_queries", []) if isinstance(q, str) and q.strip()]
        if len(queries) < 2:
            return EvaluatorResult(score=0.0, details={"queries_generated": len(queries)})
        term_sets = [content_terms(q) for q in queries]
        similarities = [
            len(a & b) / len(a | b) if (a | b) else 1.0
            for a, b in combinations(term_sets, 2)
        ]
        mean_similarity = sum(similarities) / len(similarities)
        return EvaluatorResult(
            score=1.0 - mean_similarity,
            details={"queries_generated": len(queries), "mean_jaccard": round(mean_similarity, 3), "queries": queries},
        )
