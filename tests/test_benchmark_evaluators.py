from pathlib import Path

import pytest

from benchmarks.core.dataset import load_dataset
from benchmarks.evaluators import default_evaluators
from benchmarks.evaluators.answer_quality import AnswerFactRecallEvaluator, CitationCoverageEvaluator
from benchmarks.evaluators.query_diversity import QueryDiversityEvaluator

pytestmark = pytest.mark.asyncio

DATASET_DIR = Path("benchmarks/datasets/core")

GOOD_ANSWER = """The Transformer relies entirely on attention, dispensing with recurrence and convolutions [1].

### Components
- Encoder and decoder stacks: the base model stacks 6 encoder layers and 6 decoder layers [1].
- Self-attention mechanism using scaled dot-product attention, which divides query-key dot products by the square root of the key dimension [1].
- Multi-head attention runs several attention heads in parallel [2].
- Position-wise feed-forward networks are applied to each position [1].
- Positional encoding uses sine and cosine functions to inject token order [2].

### Gaps and uncertainties
The sources do not discuss training cost in detail.
"""


def test_all_core_datasets_load():
    files = sorted(DATASET_DIR.glob("*.yaml"))
    assert len(files) >= 10
    for path in files:
        dataset = load_dataset(path)
        assert dataset.question.endswith("?")
        assert dataset.background.required_findings
        assert dataset.ground_truth


async def test_empty_run_scores_zero_on_every_evaluator():
    dataset = load_dataset(DATASET_DIR / "01_transformer.yaml")
    for evaluator in default_evaluators():
        result = await evaluator.evaluate({}, dataset)
        assert result.score == 0.0, f"{evaluator.name} scored an empty run {result.score}"


async def test_good_answer_scores_high_and_citations_count():
    dataset = load_dataset(DATASET_DIR / "01_transformer.yaml")
    artifacts = {"answer": [{
        "answer_markdown": GOOD_ANSWER,
        "citations": [{"number": 1, "url": "https://arxiv.org/abs/1706.03762"}, {"number": 2, "url": "https://x.org"}],
    }]}

    recall = await AnswerFactRecallEvaluator().evaluate(artifacts, dataset)
    assert recall.score == 1.0, recall.details["missing"]

    citations = await CitationCoverageEvaluator().evaluate(artifacts, dataset)
    assert citations.score == 1.0


async def test_off_topic_answer_scores_low():
    dataset = load_dataset(DATASET_DIR / "01_transformer.yaml")
    artifacts = {"answer": [{"answer_markdown": "Recurrent networks process tokens one at a time [1].", "citations": []}]}

    recall = await AnswerFactRecallEvaluator().evaluate(artifacts, dataset)
    assert recall.score < 0.2


async def test_query_diversity_penalizes_near_duplicate_queries():
    dataset = load_dataset(DATASET_DIR / "01_transformer.yaml")
    repetitive = await QueryDiversityEvaluator().evaluate(
        {"generated_queries": ["transformer architecture", "transformer architecture paper", "the transformer architecture"]},
        dataset,
    )
    varied = await QueryDiversityEvaluator().evaluate(
        {"generated_queries": ["transformer self-attention", "positional encoding sinusoidal", "multi-head attention heads"]},
        dataset,
    )
    assert varied.score > repetitive.score
