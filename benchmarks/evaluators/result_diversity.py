from typing import Dict, Any
from urllib.parse import urlparse
from .base import BaseEvaluator, EvaluatorResult
from benchmarks.core.dataset import BenchmarkDataset


class ResultDiversityEvaluator(BaseEvaluator):
    """Distinct domains among successfully fetched pages, divided by the number of pages."""

    @property
    def name(self) -> str: return "result_diversity"

    async def evaluate(self, run_artifacts: Dict[str, Any], dataset: BenchmarkDataset) -> EvaluatorResult:
        pages = [p for p in run_artifacts.get("fetched_pages", []) if p.get("fetch_status") == "success"]
        if not pages:
            return EvaluatorResult(score=0.0, details={"pages": 0})
        domains = {urlparse(p.get("url", "")).netloc.removeprefix("www.") for p in pages}
        return EvaluatorResult(
            score=len(domains) / len(pages),
            details={"pages": len(pages), "distinct_domains": len(domains), "domains": sorted(domains)},
        )
