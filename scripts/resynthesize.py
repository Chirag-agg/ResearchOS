"""
Re-run only the answer-writing stage on stored research sessions and score the result.

Research rounds take 10+ minutes each; answer synthesis takes about one. This replays the
pages, verified claims and sub-questions a session already collected through the current
AnswerSynthesizer, then scores the new answer with the benchmark evaluators when the
question matches a dataset. Nothing is written to the database.

Usage:
    python -m scripts.resynthesize                       # every session with a matching dataset
    python -m scripts.resynthesize SESSION_ID [...]      # specific sessions
    python -m scripts.resynthesize --show                # also print each answer
"""
import argparse
import asyncio
import json
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional
from uuid import UUID

from app.core.config import settings
from app.services.answer_synthesizer import AnswerSynthesizer
from app.services.llm import LLMService
from app.services.retrieval_pipeline import RetrievalPipeline
from benchmarks.core.dataset import BenchmarkDataset, load_dataset
from benchmarks.evaluators.answer_quality import AnswerFactRecallEvaluator, CitationCoverageEvaluator

DB_PATH = settings.DATABASE_URL.split("///")[-1]
DATASETS = Path("benchmarks/datasets/core")


@dataclass
class StoredClaim:
    claim_text: str
    evidence_snippet: str
    confidence_score: float
    support_score: float
    validation_status: str
    page_id: UUID


def _datasets_by_question() -> Dict[str, BenchmarkDataset]:
    return {load_dataset(p).question: load_dataset(p) for p in sorted(DATASETS.glob("*.yaml"))}


def load_session(db: sqlite3.Connection, session_hex: str) -> Optional[dict]:
    row = db.execute("select question from research_sessions where id=?", (session_hex,)).fetchone()
    if not row:
        return None
    pages = [
        SimpleNamespace(id=UUID(r[0]), url=r[1], title=r[2], content=r[3])
        for r in db.execute(
            """select fp.id, fp.url, fp.title, fp.content from fetched_pages fp
               join search_results sr on sr.id = fp.search_result_id
               join generated_queries q on q.id = sr.query_id
               where q.session_id=? and fp.fetch_status='success'""",
            (session_hex,),
        )
    ]
    claims = [
        StoredClaim(r[0], r[1], r[2], r[3], r[4], UUID(r[5]))
        for r in db.execute(
            """select e.claim_text, e.evidence_snippet, e.confidence_score, v.support_score,
                      v.validation_status, e.page_id
               from extracted_claims e join claim_validations v on v.claim_id = e.id
               where e.session_id=? and v.validation_status != 'UNSUPPORTED'""",
            (session_hex,),
        )
    ]
    plan = db.execute(
        """select metadata_json from telemetry_events where session_id=? and event_type='RESEARCH_PLAN_GENERATED'
           order by timestamp desc limit 1""",
        (session_hex,),
    ).fetchone()
    sub_questions = json.loads(plan[0]).get("sub_questions", []) if plan and plan[0] else []
    grades = db.execute(
        """select metadata_json from telemetry_events where session_id=? and metadata_json like '%sub_question_status%'
           order by timestamp desc limit 1""",
        (session_hex,),
    ).fetchone()
    status = json.loads(grades[0]).get("sub_question_status", []) if grades and grades[0] else []
    return {"question": row[0], "pages": pages, "claims": claims, "sub_questions": sub_questions, "status": status}


async def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sessions", nargs="*", help="Session ids (hex or UUID). Default: all with a dataset.")
    parser.add_argument("--show", action="store_true", help="Print each regenerated answer.")
    parser.add_argument("--out", default=None, help="Directory to save answers and scores as JSON.")
    args = parser.parse_args()

    datasets = _datasets_by_question()
    db = sqlite3.connect(DB_PATH)
    if args.sessions:
        session_ids = [s.replace("-", "") for s in args.sessions]
    else:
        session_ids = [
            r[0] for r in db.execute(
                "select distinct s.id from research_sessions s join research_answers a on a.session_id=s.id "
                "order by s.created_at"
            )
            if db.execute("select question from research_sessions where id=?", (r[0],)).fetchone()[0] in datasets
        ]

    llm = LLMService(api_url=settings.OLLAMA_API_URL, model_name=settings.LLM_MODEL)
    pipeline = RetrievalPipeline(connectors=[], scraper=None)
    synthesizer = AnswerSynthesizer(llm, pair_scorer=pipeline.score_pairs)
    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    totals: Dict[str, List[float]] = {"answer_fact_recall": [], "citation_coverage": []}
    for sid in session_ids:
        session = load_session(db, sid)
        if session is None:
            print(f"{sid}: not found")
            continue
        started = time.perf_counter()
        result = await synthesizer.synthesize(
            question=session["question"],
            sub_questions=session["sub_questions"],
            pages=session["pages"],
            validated_claims=session["claims"],
            sub_question_status=session["status"],
        )
        elapsed = time.perf_counter() - started
        line = f"{sid[:8]} {elapsed:5.0f}s  pages={len(session['pages'])} claims={len(session['claims'])} cited={len(result['citations'])}"

        dataset = datasets.get(session["question"])
        scores = {}
        if dataset:
            artifacts = {"answer": [result]}
            for evaluator in (AnswerFactRecallEvaluator(), CitationCoverageEvaluator()):
                r = await evaluator.evaluate(artifacts, dataset)
                scores[evaluator.name] = {"score": r.score, "details": r.details}
                totals[evaluator.name].append(r.score)
            line += "  " + "  ".join(f"{k}={v['score']:.2f}" for k, v in scores.items())
            missing = scores["answer_fact_recall"]["details"].get("missing") or []
            if missing:
                line += f"\n         missing: {missing}"
        print(f"{line}  | {session['question'][:60]}")
        if args.show:
            print(result["answer_markdown"], "\n")
        if out_dir:
            (out_dir / f"{sid}.json").write_text(json.dumps({"result": result, "scores": scores}, indent=2, default=str))

    if totals["answer_fact_recall"]:
        print("\nmean " + "  ".join(f"{k}={sum(v) / len(v):.3f}" for k, v in totals.items() if v))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
