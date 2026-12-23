"""
Score the system on public question sets, so changes can be compared with published results.

    python -m benchmarks.public --download                          # fetch the question sets (once)
    python -m benchmarks.public simpleqa --limit 20 --system agent
    python -m benchmarks.public browsecomp --limit 20 --system agent

Systems: "agent" (research agent), "pipeline" (fixed research rounds) and "model" (the language model
alone, without searching: what it already knows). Questions are a fixed random sample, so two systems run
with the same --limit and --seed answer the same questions. Results are written after every question and a
repeated command carries on where the last one stopped.

A language model grades the answers, as in the original benchmarks. A small local grader makes mistakes, and
these scores come from a sample, so treat them as comparable with each other, not with published numbers,
unless a strong grader (--grader) and the full set are used.
"""
import argparse
import asyncio
import base64
import csv
import hashlib
import json
import logging
import math
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from app.core.config import settings
from app.services.llm import LLMService

DATA_DIR = Path("benchmarks/datasets/public")
RESULTS_DIR = Path("benchmarks/results/public")
SOURCES = {
    # Short factual questions with one undisputed answer
    "simpleqa": "https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv",
    # Facts that are easy to check and very hard to find
    "browsecomp": "https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv",
}
VERDICTS = ("correct", "incorrect", "not_attempted")


@dataclass
class Question:
    id: str
    question: str
    answer: str


def decrypt(ciphertext: str, password: str) -> str:
    """BrowseComp is published encrypted, to keep its answers out of training data."""
    data = base64.b64decode(ciphertext)
    key = hashlib.sha256(password.encode()).digest()
    return bytes(b ^ key[i % len(key)] for i, b in enumerate(data)).decode()


def load_questions(name: str, limit: Optional[int] = None, seed: int = 0) -> List[Question]:
    path = DATA_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python -m benchmarks.public --download")
    questions = []
    with open(path, encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            problem, answer = row["problem"], row["answer"]
            if row.get("canary"):
                problem, answer = decrypt(problem, row["canary"]), decrypt(answer, row["canary"])
            questions.append(Question(f"{name}-{i}", problem.strip(), answer.strip()))
    if limit and limit < len(questions):
        questions = random.Random(seed).sample(questions, limit)
    return questions


def download() -> None:
    import httpx

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        path = DATA_DIR / f"{name}.csv"
        if path.exists():
            print(f"{name}: already there")
            continue
        response = httpx.get(url, timeout=120, follow_redirects=True)
        response.raise_for_status()
        path.write_bytes(response.content)
        print(f"{name}: {len(load_questions(name))} questions, {len(response.content) / 1e6:.1f} MB")


def _normal(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


async def grade(llm, item: Question, response: str) -> str:
    if not response.strip():
        return "not_attempted"
    if _normal(response) == _normal(item.answer):
        return "correct"
    raw = await llm.generate_response(
        f"Question: {item.question}\n\nCorrect answer: {item.answer}\n\nResponse to grade: {response[:2000]}\n\n"
        "Compare the response's final answer with the correct answer.\n"
        '- "correct": it gives the correct answer. Differences in wording, format, extra detail or a partial '
        "name that is still unmistakable do not matter. Numbers must match to the last digit given in the "
        "correct answer.\n"
        '- "incorrect": its final answer differs from the correct answer in any way that matters.\n'
        '- "not_attempted": it gives no answer or says it does not know.\n'
        "Judge only against the correct answer above, not your own knowledge. Reply as JSON.",
        schema={"type": "object", "properties": {
            "answer_given": {"type": "string"}, "verdict": {"type": "string", "enum": list(VERDICTS)}},
            "required": ["answer_given", "verdict"]},
        stage="grading", max_tokens=200,
    )
    verdict = json.loads(raw).get("verdict")
    if verdict not in VERDICTS:
        raise ValueError(f"grader returned {verdict!r}")
    return verdict


class Systems:
    """Answers one question at a time with the chosen system, keeping the browser open between questions."""

    def __init__(self, system: str, rounds: Optional[int]):
        self.system, self.rounds = system, rounds
        self.llm = LLMService(api_url=settings.OLLAMA_API_URL, model_name=settings.LLM_MODEL)
        self._scraper = None

    async def answer(self, question: str) -> Tuple[str, Dict]:
        if self.system == "model":
            reply = await self.llm.generate_response(
                f"{question}\n\nAnswer as briefly as possible. If you do not know, say so.", max_tokens=300)
            return reply, {}

        from app.services.research_factory import build_retrieval_pipeline, build_scraper

        if self._scraper is None:
            self._scraper = build_scraper()
        if self.system == "agent":
            from app.services.research_agent import ResearchAgent
            from app.services.validator import ClaimValidator

            agent = ResearchAgent(self.llm, build_retrieval_pipeline(self._scraper),
                                  ClaimValidator(settings.OLLAMA_API_URL, settings.LLM_MODEL))
            result = await agent.run(question, self.rounds)
            return result.short_answer or result.answer_markdown, {
                "kind": result.kind, "confidence": result.confidence, "rounds": result.rounds,
                "stopped": result.stopped_reason, "pages": len(result.pages), "facts": len(result.findings),
                "searches": sum(len(t.queries) for t in result.tasks),
                "tasks": [{"question": t.question, "status": t.status} for t in result.tasks],
            }
        return await self._pipeline(question)

    async def _pipeline(self, question: str) -> Tuple[str, Dict]:
        from app.core.db import async_session_maker, init_db
        from app.events.bus import EventBus
        from app.services.research_factory import build_iterative_coordinator

        await init_db()
        async with async_session_maker() as db:
            coordinator = build_iterative_coordinator(db_session=db, event_bus=EventBus(), scraper=self._scraper)
            coordinator.strategy_service = coordinator.strategy_repo = None  # no memory between questions
            result = await coordinator.run_iterative_research(question, max_rounds=self.rounds)
            return result.answer_markdown or "", {
                "rounds": result.rounds_executed, "stopped": result.stopped_reason,
                "facts": len(coordinator.accumulated_validated_claims)}

    async def close(self) -> None:
        if self._scraper is not None:
            await self._scraper.stop()


def margin(correct: int, total: int) -> Tuple[float, float]:
    """95% range for an accuracy measured on a sample (Wilson interval)."""
    if not total:
        return 0.0, 0.0
    z, p = 1.96, correct / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize(rows: List[Dict]) -> Dict:
    counts = {v: sum(r.get("verdict") == v for r in rows) for v in VERDICTS}
    low, high = margin(counts["correct"], len(rows))
    return {
        "questions": len(rows), **counts, "errors": sum(r.get("verdict") == "error" for r in rows),
        "accuracy": round(counts["correct"] / len(rows), 3) if rows else 0.0,
        "range_95": [round(low, 3), round(high, 3)],
        "mean_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 1) if rows else 0.0,
    }


async def run(name: str, system: str, limit: Optional[int], seed: int, rounds: Optional[int], grader: str) -> Dict:
    questions = load_questions(name, limit, seed)
    model = re.sub(r"[^\w.-]+", "_", settings.LLM_MODEL)
    path = RESULTS_DIR / f"{name}_{system}_{model}_r{rounds or 'default'}_n{limit or 'all'}_s{seed}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    # Errors are tried again; everything else is kept
    rows = [r for r in rows if r["verdict"] != "error"]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    finished = {r["id"] for r in rows}

    judge = LLMService(api_url=settings.OLLAMA_API_URL, model_name=grader)
    systems = Systems(system, rounds)
    try:
        for i, item in enumerate(questions, 1):
            if item.id in finished:
                continue
            started = time.perf_counter()
            row = {"id": item.id, "question": item.question, "expected": item.answer}
            try:
                response, details = await systems.answer(item.question)
                row.update(response=response, details=details, verdict=await grade(judge, item, response))
            except Exception as e:
                row.update(response="", details={}, verdict="error", error=f"{type(e).__name__}: {e}")
            row["seconds"] = round(time.perf_counter() - started, 1)
            rows.append(row)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(questions)}] {row['verdict']:<13} {row['seconds']:>6.0f}s  {item.question[:80]}", flush=True)
    finally:
        await systems.close()

    summary = summarize(rows)
    print(f"\n{name}, {system}, {settings.LLM_MODEL}, graded by {grader}")
    print(f"  accuracy {summary['accuracy']:.1%} ({summary['correct']}/{summary['questions']}), "
          f"95% range {summary['range_95'][0]:.0%} to {summary['range_95'][1]:.0%}")
    print(f"  incorrect {summary['incorrect']}, not attempted {summary['not_attempted']}, errors {summary['errors']}, "
          f"{summary['mean_seconds']:.0f}s per question\n  {path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the system on public question sets.")
    parser.add_argument("name", nargs="?", choices=sorted(SOURCES))
    parser.add_argument("--download", action="store_true", help="Fetch the question sets and exit.")
    parser.add_argument("--system", choices=["agent", "pipeline", "model"], default="agent")
    parser.add_argument("--limit", type=int, default=20, help="Questions to sample; 0 runs all of them.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--grader", default=settings.LLM_MODEL, help="Model that grades the answers.")
    args = parser.parse_args()
    if args.download:
        download()
        return
    if not args.name:
        parser.error("choose a question set or use --download")
    logging.basicConfig(level=logging.WARNING)
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(run(args.name, args.system, args.limit or None, args.seed, args.rounds, args.grader))


if __name__ == "__main__":
    main()
