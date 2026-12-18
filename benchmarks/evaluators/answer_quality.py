import re
from typing import Dict, Any, List
from .base import BaseEvaluator, EvaluatorResult
from .text_match import covered_items
from app.utils.text_ranking import split_sentences
from benchmarks.core.dataset import BenchmarkDataset


def _answer(run_artifacts: Dict[str, Any]) -> Dict[str, Any]:
    answers = run_artifacts.get("answer") or []
    return answers[0] if answers else {}


class AnswerFactRecallEvaluator(BaseEvaluator):
    """
    Importance-weighted fraction of ground-truth and required findings that the final answer
    states. This is the headline quality metric: it scores what the user actually reads.
    """

    @property
    def name(self) -> str: return "answer_fact_recall"

    async def evaluate(self, run_artifacts: Dict[str, Any], dataset: BenchmarkDataset) -> EvaluatorResult:
        text = _answer(run_artifacts).get("answer_markdown", "")
        expected = [(gt.finding, gt.importance) for gt in dataset.ground_truth]
        expected += [(f, 3) for f in (dataset.background.required_findings if dataset.background else [])]
        if not expected:
            return EvaluatorResult(score=0.0, details={"note": "dataset defines no expected findings"})
        if not text:
            return EvaluatorResult(score=0.0, details={"note": "no answer was produced"})

        # Match against single sentences (and the whole answer for short list-style findings)
        sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
        hits = covered_items([e for e, _ in expected], sentences + [text], threshold=0.6)
        total_weight = sum(w for _, w in expected)
        score = sum(w for (_, w), hit in zip(expected, hits) if hit) / total_weight

        stretch = dataset.background.stretch_findings if dataset.background else []
        stretch_hits = covered_items(stretch, [text]) if stretch else []
        return EvaluatorResult(
            score=score,
            details={
                "covered": [e for (e, _), hit in zip(expected, hits) if hit],
                "missing": [e for (e, _), hit in zip(expected, hits) if not hit],
                "stretch_covered": [f for f, hit in zip(stretch, stretch_hits) if hit],
            },
        )


class CitationCoverageEvaluator(BaseEvaluator):
    """Fraction of the answer's factual sentences that carry at least one valid citation."""

    @property
    def name(self) -> str: return "citation_coverage"

    async def evaluate(self, run_artifacts: Dict[str, Any], dataset: BenchmarkDataset) -> EvaluatorResult:
        answer = _answer(run_artifacts)
        text = answer.get("answer_markdown", "")
        if not text:
            return EvaluatorResult(score=0.0, details={"note": "no answer was produced"})
        valid_numbers = {c["number"] for c in answer.get("citations", [])}

        sentences: List[str] = []
        for line in text.splitlines():
            line = line.strip()
            # The gaps section describes missing information, which has nothing to cite
            if line.lower().lstrip("#").strip().startswith("gaps"):
                break
            if not line or line.startswith("#"):
                continue
            sentences.extend(s for s in split_sentences(line) if len(s.split()) >= 5)
        if not sentences:
            return EvaluatorResult(score=0.0, details={"sentences": 0})

        cited = [
            s for s in sentences
            if any(int(n) in valid_numbers for n in re.findall(r"\[(\d+)\]", s))
        ]
        return EvaluatorResult(
            score=len(cited) / len(sentences),
            details={"sentences": len(sentences), "cited_sentences": len(cited), "distinct_sources": len(valid_numbers)},
        )


class RunHealthEvaluator(BaseEvaluator):
    """1.0 when the run completed and produced an answer, else 0.0. Details say why it stopped."""

    @property
    def name(self) -> str: return "run_health"

    async def evaluate(self, run_artifacts: Dict[str, Any], dataset: BenchmarkDataset) -> EvaluatorResult:
        outcome = (run_artifacts.get("run_outcome") or [{}])[0]
        has_answer = bool(_answer(run_artifacts).get("answer_markdown"))
        healthy = outcome.get("status") == "completed" and has_answer
        return EvaluatorResult(score=1.0 if healthy else 0.0, details={**outcome, "answer_produced": has_answer})
