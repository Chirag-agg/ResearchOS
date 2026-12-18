from .base import BaseEvaluator, EvaluatorResult
from .finding_recall import FindingRecallEvaluator
from .process_retention import ProcessRetentionEvaluator
from .query_diversity import QueryDiversityEvaluator
from .result_diversity import ResultDiversityEvaluator
from .deduplication_savings import DeduplicationSavingsEvaluator
from .connector_performance import ConnectorPerformanceEvaluator
from .answer_quality import AnswerFactRecallEvaluator, CitationCoverageEvaluator, RunHealthEvaluator


def default_evaluators():
    """Evaluators run for every benchmark question, headline answer metrics first."""
    return [
        RunHealthEvaluator(),
        AnswerFactRecallEvaluator(),
        CitationCoverageEvaluator(),
        FindingRecallEvaluator(),
        ProcessRetentionEvaluator(),
        QueryDiversityEvaluator(),
        ResultDiversityEvaluator(),
        DeduplicationSavingsEvaluator(),
        ConnectorPerformanceEvaluator(),
    ]
