import json
import logging
import time

from app.core.db import async_session_maker, init_db
from app.events.bus import EventBus
from app.services.agent_runner import run_agent_session
from app.services.research_factory import build_iterative_coordinator, build_retrieval_pipeline, build_scraper
from app.services.telemetry import TelemetryService

from app.repositories.answer import AnswerRepository
from app.repositories.session import SessionRepository
from app.repositories.query import QueryRepository
from app.repositories.fetched_page import FetchedPageRepository
from app.repositories.knowledge import KnowledgeRepository

from benchmarks.core.dataset import BenchmarkDataset
from benchmarks.core.collector import BenchmarkCollector

logger = logging.getLogger(__name__)


class BenchmarkRunner:
    """
    Executes a benchmark run for a specific dataset using the actual backend pipeline.
    Builds the coordinator through the same factory the API uses, so benchmarks measure
    exactly what users get.
    """

    def __init__(self, run_id: str, collector: BenchmarkCollector, engine: str = "pipeline"):
        self.run_id = run_id
        self.engine = engine
        self.collector = collector

    async def run(self, dataset: BenchmarkDataset):
        """Run the research session and collect artifacts."""
        from app.core.config import settings

        logger.info(f"Starting benchmark for dataset {dataset.dataset_id}")
        self.collector.collect("config_snapshot", {
            "engine": self.engine,
            "model": settings.LLM_MODEL,
            "max_rounds": settings.MAX_RESEARCH_ROUNDS,
            "confidence_threshold": settings.CONFIDENCE_THRESHOLD,
            "pages_per_round": settings.PAGES_PER_ROUND,
            "reranker_model": settings.RERANKER_MODEL,
            "dataset_id": dataset.dataset_id,
        })

        # Create any tables added since the database was first made (the API does this at startup)
        await init_db()

        scraper = build_scraper()
        try:
            async with async_session_maker() as db_session:
                session_record = await SessionRepository(db_session).create_session(question=dataset.question)
                session_id = session_record.id

                coordinator = build_iterative_coordinator(
                    db_session=db_session,
                    event_bus=EventBus(),
                    telemetry=TelemetryService(session_maker=async_session_maker),
                    scraper=scraper,
                )
                # Strategy memory carries state between runs; disable it so runs are comparable
                coordinator.strategy_service = None
                coordinator.strategy_repo = None

                run_outcome = {"status": "failed", "error": None}
                started = time.perf_counter()
                try:
                    if self.engine == "agent":
                        await self._run_agent(db_session, session_id, dataset.question, scraper, coordinator, run_outcome)
                    else:
                        await self._run_pipeline(coordinator, session_id, dataset.question, run_outcome)
                except Exception as e:
                    logger.error(f"Benchmark run failed during execution: {e}", exc_info=True)
                    run_outcome["error"] = str(e)
                run_outcome["runtime_seconds"] = round(time.perf_counter() - started, 1)
                self.collector.set_artifacts("run_outcome", [run_outcome])

                queries = await QueryRepository(db_session).get_by_session(session_id)
                self.collector.set_artifacts("generated_queries", [q.query_text for q in queries])

                pages = await FetchedPageRepository(db_session).get_by_session(session_id)
                self.collector.set_artifacts("fetched_pages", [
                    {"url": p.url, "title": p.title, "fetch_status": p.fetch_status, "content_length": p.content_length}
                    for p in pages
                ])

                self.collector.set_artifacts("validated_claims", [
                    {"claim_text": c.claim_text, "validation_status": c.validation_status, "support_score": c.support_score}
                    for c in coordinator.accumulated_validated_claims
                ])

                nodes = await KnowledgeRepository(db_session).get_nodes_by_session(session_id)
                self.collector.set_artifacts("knowledge_nodes", [{"concept": n.concept} for n in nodes])

                self.collector.set_artifacts("candidate_pools", [p.model_dump() for p in coordinator.pipeline_pools])

                answer = await AnswerRepository(db_session).get_latest_by_session(session_id)
                self.collector.set_artifacts("answer", [{
                    "answer_markdown": answer.answer_markdown,
                    "citations": json.loads(answer.citations_json or "[]"),
                    "sub_questions": json.loads(answer.sub_questions_json or "[]"),
                    "coverage": answer.coverage,
                }] if answer else [])

                from pathlib import Path
                self.collector.extract_prompts_from_services(Path("app/services"))
        finally:
            try:
                await scraper.stop()
            except Exception:
                pass

        logger.info(
            f"Finished benchmark {dataset.dataset_id}: {len(self.collector.artifacts.get('fetched_pages', []))} pages, "
            f"{len(self.collector.artifacts.get('validated_claims', []))} validated claims."
        )

    @staticmethod
    async def _run_pipeline(coordinator, session_id, question: str, run_outcome: dict) -> None:
        result = await coordinator.run_iterative_research(session_id=session_id, question=question)
        run_outcome.update({
            "status": "completed",
            "rounds_executed": result.rounds_executed,
            "stopped_reason": result.stopped_reason,
            "final_coverage": result.final_coverage_score,
            "sub_questions": result.sub_questions,
        })

    @staticmethod
    async def _run_agent(db_session, session_id, question: str, scraper, coordinator, run_outcome: dict) -> None:
        result = await run_agent_session(
            db_session, question, session_id, build_retrieval_pipeline(scraper),
            event_bus=EventBus(), telemetry=TelemetryService(session_maker=async_session_maker),
        )
        # The evaluators read the claims from the coordinator
        coordinator.accumulated_validated_claims = result.findings
        run_outcome.update({
            "status": "completed",
            "rounds_executed": result.rounds,
            "stopped_reason": result.stopped_reason,
            "final_coverage": result.coverage,
            "sub_questions": [t.question for t in result.tasks],
        })
