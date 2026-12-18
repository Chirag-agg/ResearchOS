from collections import defaultdict
from typing import Dict, Any
from .base import BaseEvaluator, EvaluatorResult
from benchmarks.core.dataset import BenchmarkDataset


class ConnectorPerformanceEvaluator(BaseEvaluator):
    """Fraction of configured search connectors that returned results in at least one round."""

    @property
    def name(self) -> str: return "connector_performance"

    async def evaluate(self, run_artifacts: Dict[str, Any], dataset: BenchmarkDataset) -> EvaluatorResult:
        from app.services.research_factory import build_connectors

        configured = [c.name for c in build_connectors()]
        returned = defaultdict(int)
        for pool in run_artifacts.get("candidate_pools", []):
            for connector, count in (pool.get("connector_metrics") or {}).items():
                returned[connector] += count
        working = [c for c in configured if returned.get(c, 0) > 0]
        return EvaluatorResult(
            score=len(working) / len(configured) if configured else 0.0,
            details={"results_by_connector": {c: returned.get(c, 0) for c in configured}},
        )
