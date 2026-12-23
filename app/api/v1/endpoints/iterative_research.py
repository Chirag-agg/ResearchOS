import asyncio
import json
import logging
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import async_session_maker
from app.models.answer import ResearchAnswerRead
from app.models.coordinator import (
    IterativeResearchRequest,
    IterativeResearchRunResult,
    IterativeResearchLaunchResponse,
)
from app.repositories.answer import AnswerRepository
from app.repositories.session import SessionRepository
from app.services.iterative_coordinator import IterativeResearchCoordinator, IterativeCoordinatorError
from app.services.agent_runner import run_agent_session
from app.services.research_factory import build_iterative_coordinator, build_retrieval_pipeline, build_scraper
from app.api.deps import get_db, get_event_bus, get_iterative_research_coordinator, get_session_repository

logger = logging.getLogger(__name__)
router = APIRouter()

# asyncio only keeps weak references to tasks; hold them so a running research
# session cannot be garbage-collected mid-flight.
_background_tasks: set = set()


async def _run_iterative_research_background(
    session_id: UUID,
    question: str,
    max_rounds: int | None,
    confidence_threshold: float | None,
    event_bus,
    telemetry,
    engine: str = "pipeline",
) -> None:
    scraper = build_scraper()
    try:
        async with async_session_maker() as session:
            if engine == "agent":
                await run_agent_session(
                    session, question, session_id, build_retrieval_pipeline(scraper),
                    event_bus=event_bus, telemetry=telemetry, max_rounds=max_rounds,
                )
                return
            coordinator = build_iterative_coordinator(
                db_session=session,
                event_bus=event_bus,
                telemetry=telemetry,
                scraper=scraper,
            )
            await coordinator.run_iterative_research(
                question=question,
                max_rounds=max_rounds,
                confidence_threshold=confidence_threshold,
                session_id=session_id,
            )
    except Exception as exc:
        logger.error("Background iterative research failed for session %s: %s", session_id, exc, exc_info=True)
    finally:
        # Each run starts its own Chromium; shut it down so browsers don't pile up
        try:
            await scraper.stop()
        except Exception as exc:
            logger.warning("Failed to stop browser for session %s: %s", session_id, exc)


@router.post(
    "/research/run-iterative",
    response_model=IterativeResearchRunResult,
    status_code=status.HTTP_200_OK,
    summary="Execute multi-round iterative autonomous research"
)
async def run_iterative_research_loop(
    payload: IterativeResearchRequest,
    coordinator: IterativeResearchCoordinator = Depends(get_iterative_research_coordinator),
) -> IterativeResearchRunResult:
    """
    Triggers the multi-round autonomous research pipeline loop.
    Repeatedly searches, fetches pages, updates knowledge, evaluates coverage gaps,
    refines subsequent search queries until stop conditions are met, then writes
    a cited answer.
    """
    try:
        result = await coordinator.run_iterative_research(
            question=payload.question,
            max_rounds=payload.max_rounds,
            confidence_threshold=payload.confidence_threshold,
        )
        return result
    except IterativeCoordinatorError as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Iterative research loop failed: {e}"
        )
    except Exception as e:
        logger.error(f"Unexpected error in iterative research endpoint: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred during iterative research: {e}"
        )
    finally:
        try:
            await coordinator.retrieval_pipeline.scraper.stop()
        except Exception:
            pass


@router.post(
    "/research/run-iterative/start",
    response_model=IterativeResearchLaunchResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start iterative research in the background",
)
async def start_iterative_research_loop(
    payload: IterativeResearchRequest,
    request: Request,
    event_bus=Depends(get_event_bus),
    session_repo: SessionRepository = Depends(get_session_repository),
) -> IterativeResearchLaunchResponse:
    """
    Starts the iterative pipeline without waiting for completion so the UI can
    attach to live telemetry while the run is still in progress.
    """
    if payload.session_id is not None:
        session = await session_repo.get_session(payload.session_id)
        if session is None:
            session = await session_repo.create_session(question=payload.question)
    else:
        session = await session_repo.create_session(question=payload.question)

    telemetry = getattr(request.app.state, "telemetry_service", None)
    if telemetry is None:
        from app.services.telemetry import TelemetryService

        telemetry = TelemetryService(session_maker=async_session_maker)

    task = asyncio.create_task(
        _run_iterative_research_background(
            session_id=session.id,
            question=payload.question,
            max_rounds=payload.max_rounds,
            confidence_threshold=payload.confidence_threshold,
            event_bus=event_bus,
            telemetry=telemetry,
            engine=payload.engine,
        )
    )
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)

    return IterativeResearchLaunchResponse(
        session_id=session.id,
        question=payload.question,
        status="running",
    )


@router.get(
    "/research/{session_id}/answer",
    response_model=ResearchAnswerRead,
    summary="Get the final cited answer for a research session",
)
async def get_research_answer(
    session_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> ResearchAnswerRead:
    answer = await AnswerRepository(db).get_latest_by_session(session_id)
    if answer is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No answer has been generated for this session yet.",
        )
    return ResearchAnswerRead(
        id=answer.id,
        session_id=answer.session_id,
        question=answer.question,
        answer_markdown=answer.answer_markdown,
        citations=json.loads(answer.citations_json or "[]"),
        sub_questions=json.loads(answer.sub_questions_json or "[]"),
        coverage=answer.coverage,
        sources_considered=answer.sources_considered,
        model_name=answer.model_name,
        created_at=answer.created_at,
    )
