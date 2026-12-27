"""
Runs the research agent for a session: saves its searches, pages, facts and answer in the same tables the
fixed pipeline uses, and reports progress through telemetry, so the session page works for both.
"""
import asyncio
import json
import logging
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.models.answer import ResearchAnswer
from app.models.claim import ExtractedClaim
from app.models.event import EventType
from app.models.fetched_page import FetchedPage
from app.models.search import SearchCandidate, SearchResult
from app.models.session import SessionStatus
from app.models.telemetry import TelemetryStage
from app.models.validation import ClaimValidation, ValidationStatus
from app.repositories.answer import AnswerRepository
from app.repositories.claim import ClaimRepository
from app.repositories.fetched_page import FetchedPageRepository
from app.repositories.query import QueryRepository
from app.repositories.search_result import SearchResultRepository
from app.repositories.session import SessionRepository
from app.repositories.validation import ValidationRepository
from app.services.answer_synthesizer import AnswerSynthesizer
from app.services.iterative_coordinator import ValidatedClaim, _claim_hash
from app.services.llm import LLMService
from app.services.research_agent import AgentObserver, AgentResult, ResearchAgent, ResearchTask
from app.services.validator import ClaimValidator

logger = logging.getLogger(__name__)


class SessionObserver(AgentObserver):
    """Researchers run in parallel but share one database session, so every write takes the lock."""

    def __init__(self, db: AsyncSession, session_id: UUID, telemetry=None):
        self.db, self.session_id, self.telemetry = db, session_id, telemetry
        self._lock = asyncio.Lock()
        self._query_ids: Dict[str, UUID] = {}
        self._pages: Dict[UUID, Tuple[FetchedPage, UUID]] = {}
        self._round = 0
        self._writing_started = None

    async def round_started(self, number: int, total: int, tasks: List[ResearchTask]) -> None:
        self._round = number - 1
        await self._progress(TelemetryStage.SESSION, f"Round {number}/{total} started")
        await self._progress(TelemetryStage.PLANNING, f"Researching {len(tasks)} tasks",
                             {"tasks": [t.question for t in tasks]})

    async def searching(self, query: str) -> None:
        await self._progress(TelemetryStage.SEARCH, f"Searching: {query}")

    async def fetch(self, pipeline, query: str, candidates: List[SearchCandidate]) -> List[FetchedPage]:
        pages = await pipeline.fetch(candidates, self.telemetry, self.session_id)
        by_url = {c.url: c for c in candidates}
        async with self._lock:
            if query not in self._query_ids:
                record = await QueryRepository(self.db).create_query(session_id=self.session_id, query_text=query)
                self._query_ids[query] = record.id
            query_id = self._query_ids[query]
            for page in pages:
                candidate = by_url[page.url]
                result = SearchResult(query_id=query_id, title=candidate.title, url=candidate.url,
                                      snippet=candidate.snippet, engine=candidate.source, score=candidate.final_score)
                await SearchResultRepository(self.db).create_many([result])
                page.search_result_id = result.id
                await FetchedPageRepository(self.db).create_many([page])
                self._pages[page.id] = (page, query_id)
        return pages

    async def page_read(self, page: FetchedPage, found: int) -> None:
        await self._progress(TelemetryStage.CLAIM_EXTRACTION, f"Read {page.title or page.url}: {found} facts")

    async def claims_checked(self, checked: List[Tuple[ValidatedClaim, bool]]) -> None:
        claims, validations = [], []
        for claim, _ in checked:
            page, query_id = self._pages[claim.page_id]
            row = ExtractedClaim(
                page_id=page.id, session_id=self.session_id, query_id=query_id, claim_text=claim.claim_text,
                claim_hash=_claim_hash(claim.claim_text), evidence_snippet=claim.evidence_snippet,
                confidence_score=claim.confidence_score, source_url=page.url,
                source_domain=urlparse(page.url).netloc, source_chunk_index=0, source_chunk_hash="",
            )
            claims.append(row)
            validations.append(ClaimValidation(claim_id=row.id, support_score=claim.support_score,
                                               validation_status=ValidationStatus(claim.validation_status),
                                               reason=claim.reason))
        async with self._lock:
            await ClaimRepository(self.db).create_many(claims)
            await ValidationRepository(self.db).create_many(validations)
        if self.telemetry:
            supported = sum(1 for _, ok in checked if ok)
            await self.telemetry.track_metric(
                self.session_id, TelemetryStage.VALIDATION, research_round=self._round,
                message=f"{supported} of {len(checked)} facts confirmed by their source",
                metadata={"claims_extracted": len(checked), "claims_supported": supported, "claims_weak_support": 0,
                          "claims_rejected": len(checked) - supported},
            )

    async def reviewing(self) -> None:
        await self._progress(TelemetryStage.GAP_DISCOVERY, "Looking for gaps")

    async def writing(self) -> None:
        if self.telemetry:
            self._writing_started = await self.telemetry.track_start(
                self.session_id, TelemetryStage.REPORT_GENERATION, message=f"Writing answer from {len(self._pages)} sources")

    async def written(self, citations: int) -> None:
        if self.telemetry and self._writing_started:
            await self.telemetry.track_end(self.session_id, TelemetryStage.REPORT_GENERATION, self._writing_started,
                                           message=f"Answer written with {citations} cited sources")

    async def _progress(self, stage: TelemetryStage, message: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        if self.telemetry:
            await self.telemetry.track_progress(self.session_id, stage, message=message,
                                                research_round=self._round, metadata=metadata)


async def run_agent_session(
    db: AsyncSession, question: str, session_id: UUID, pipeline, event_bus=None, telemetry=None,
    max_rounds: Optional[int] = None, llm_service=None, validator=None,
) -> AgentResult:
    """Research a question with the agent and save everything under an existing session."""
    writer = None
    if llm_service is None:
        llm_service = LLMService(api_url=settings.OLLAMA_API_URL, model_name=settings.LLM_MODEL)
        if settings.SYNTHESIS_LLM_MODEL:
            writer = LLMService(api_url=settings.OLLAMA_API_URL, model_name=settings.SYNTHESIS_LLM_MODEL)
    synthesizer = AnswerSynthesizer(writer, pair_scorer=pipeline.score_pairs) if writer else None
    validator = validator or ClaimValidator(api_url=settings.OLLAMA_API_URL, model_name=settings.LLM_MODEL)
    sessions = SessionRepository(db)

    async def publish(event_type: EventType, payload: Dict[str, Any]) -> None:
        if event_bus is not None:
            await event_bus.publish(event_type, session_id=session_id, payload=payload)

    async def save_llm_metrics() -> None:
        for service, stage in ((llm_service, TelemetryStage.SESSION), (validator, TelemetryStage.VALIDATION),
                               (writer, TelemetryStage.REPORT_GENERATION)):
            if service is None:
                continue
            metrics = list(getattr(service, "last_llm_metrics", []) or [])
            service.last_llm_metrics = []
            if telemetry:
                for m in metrics:
                    await telemetry.track_llm_call(session_id=session_id, stage=stage, llm_metrics=m)

    await publish(EventType.RESEARCH_STARTED, {"question": question, "engine": "agent"})
    await sessions.update_status(session_id, SessionStatus.RUNNING)
    started = None
    if telemetry:
        started = await telemetry.track_start(session_id, TelemetryStage.SESSION, message=f"Agent research started: {question}")
    observer = SessionObserver(db, session_id, telemetry)
    try:
        result = await ResearchAgent(llm_service, pipeline, validator, synthesizer, observer=observer).run(question, max_rounds)
        await AnswerRepository(db).create(ResearchAnswer(
            session_id=session_id, question=question, answer_markdown=result.answer_markdown,
            citations_json=json.dumps(result.citations),
            sub_questions_json=json.dumps([
                {"sub_question": t.question, "status": ResearchAgent._grade(t)} for t in result.tasks]),
            coverage=result.coverage, sources_considered=len(result.pages),
            model_name=getattr(llm_service, "model_name", "") or "",
        ))
        await observer.written(len(result.citations))
        await sessions.update_status(session_id, SessionStatus.COMPLETED)
        await save_llm_metrics()
        if telemetry and started:
            await telemetry.track_end(
                session_id, TelemetryStage.SESSION, started,
                message=f"Agent research completed: {result.rounds} rounds, {len(result.pages)} pages, {len(result.findings)} facts",
                metadata={"engine": "agent", "rounds": result.rounds, "stopped_reason": result.stopped_reason,
                          "final_coverage": result.coverage, "pages": len(result.pages),
                          "validated_claims": len(result.findings)},
            )
        await publish(EventType.SESSION_COMPLETED, {"result": "agent_research_completed"})
        return result
    except Exception as e:
        logger.error("Agent research for session %s failed: %s", session_id, e, exc_info=True)
        try:
            await db.rollback()
        except Exception:
            pass
        await sessions.update_status(session_id, SessionStatus.FAILED)
        if telemetry and started:
            await telemetry.track_failed(session_id, TelemetryStage.SESSION, started, str(e))
        await publish(EventType.SESSION_FAILED, {"error": str(e), "phase": "agent_research_run"})
        raise
