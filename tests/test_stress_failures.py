"""
Failure-mode and concurrency stress tests for the research loop. Each test breaks one
dependency (search, extraction, grading, validation, the model) and checks the run degrades
the way it should: keep going where possible, always end in a definite state, never mix
data between sessions.
"""
import asyncio
from unittest.mock import AsyncMock, patch
from uuid import UUID

import pytest
from sqlmodel import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.events.bus import EventBus
from app.models.answer import ResearchAnswer
from app.models.claim import ExtractedClaim
from app.models.session import SessionStatus
from app.services.research_factory import build_iterative_coordinator
from app.services.validator import ClaimValidator, ClaimValidatorError
from tests.conftest import test_async_session_maker
from tests.test_iterative_coordinator import Mocks, discovery, empty_retrieval_result, get_session_status

pytestmark = pytest.mark.asyncio


async def run(client, **payload):
    payload.setdefault("question", "How good are dense retrievers?")
    return await client.post("/api/v1/research/run-iterative", json=payload)


async def test_search_down_from_the_start_still_completes_with_explanation(client, db_session: AsyncSession):
    with Mocks() as m:
        m.retrieve.side_effect = empty_retrieval_result
        response = await run(client)

    data = response.json()
    assert response.status_code == 200
    assert data["stopped_reason"] == "no_new_sources"
    assert "No sources could be fetched" in data["answer_markdown"]
    # No model call is wasted on writing an answer from nothing
    m.answer.assert_not_called()
    assert await get_session_status(db_session, UUID(data["session_id"])) == SessionStatus.COMPLETED


async def test_claim_extraction_failing_everywhere_does_not_stop_research(client):
    with Mocks() as m:
        m.discover.side_effect = discovery(0.9)
        m.extract.side_effect = RuntimeError("model returned garbage")
        response = await run(client)

    data = response.json()
    assert response.status_code == 200
    assert data["stopped_reason"] == "threshold_reached"
    # The answer is written from page passages even without claims
    assert data["answer_markdown"]


async def test_grading_failure_ends_loop_but_still_answers(client):
    with Mocks() as m:
        m.discover.side_effect = RuntimeError("gap discovery crashed")
        response = await run(client, max_rounds=3)

    data = response.json()
    assert response.status_code == 200
    assert data["stopped_reason"] == "analysis_failed"
    assert data["answer_markdown"]
    m.followups.assert_not_called()


async def test_knowledge_graph_failure_keeps_going(client):
    with Mocks() as m:
        m.discover.side_effect = discovery(0.9)
        m.build.side_effect = RuntimeError("graph builder crashed")
        response = await run(client)

    assert response.status_code == 200
    assert response.json()["stopped_reason"] == "threshold_reached"


async def test_validation_outage_rejects_claims_instead_of_trusting_them(client, db_session: AsyncSession):
    with Mocks() as m:
        m.discover.side_effect = discovery(0.9)
        m.validate.side_effect = RuntimeError("validator down")
        response = await run(client)

    data = response.json()
    assert response.status_code == 200
    # Nothing unverified is persisted as a claim or shown to the model as verified
    claims = (await db_session.execute(
        select(ExtractedClaim).where(ExtractedClaim.session_id == UUID(data["session_id"]))
    )).scalars().all()
    assert claims == []
    section_prompts = [c.args[0] for c in m.answer.call_args_list if "This section answers:" in c.args[0]]
    assert section_prompts
    assert all("Verified claims extracted from these sources:\n- (none)" in p for p in section_prompts)


@pytest.mark.parametrize("question", ["", "   ", "hi", "x" * 2001])
async def test_invalid_questions_are_rejected_before_any_work(client, question):
    with Mocks() as m:
        response = await run(client, question=question)
        start = await client.post("/api/v1/research/run-iterative/start", json={"question": question})

    assert response.status_code == 422
    assert start.status_code == 422
    m.plan.assert_not_called()


async def test_invalid_round_and_threshold_settings_are_rejected(client):
    assert (await run(client, max_rounds=0)).status_code == 422
    assert (await run(client, max_rounds=50)).status_code == 422
    assert (await run(client, confidence_threshold=1.5)).status_code == 422


async def test_concurrent_sessions_keep_their_data_separate():
    """Several research runs at once, each with its own DB session, as the background runner does."""
    from app.main import app

    if not hasattr(app.state, "event_bus"):
        app.state.event_bus = EventBus()
    questions = [f"Question number {i} about retrieval?" for i in range(4)]

    async def one_run(question):
        async with test_async_session_maker() as session:
            coordinator = build_iterative_coordinator(db_session=session, event_bus=EventBus())
            return await coordinator.run_iterative_research(question=question)

    with Mocks() as m:
        m.discover.side_effect = discovery(0.9)
        def answer_for(prompt, **kw):
            if "Research question: " in prompt:
                return "Answer for: " + prompt.split("Research question: ")[1].split("\n")[0] + " [1]"
            return "Overview for: " + prompt.split("answering: ")[1].split("\n")[0] + " [1]"

        m.answer.side_effect = answer_for
        results = await asyncio.gather(*(one_run(q) for q in questions))

    assert len({r.session_id for r in results}) == 4
    async with test_async_session_maker() as session:
        for question, result in zip(questions, results):
            # Every part of the answer belongs to this session's question
            assert result.answer_markdown.startswith(f"Overview for: {question} [1]")
            assert f"Answer for: {question} [1]" in result.answer_markdown
            other_questions = [q for q in questions if q != question]
            assert not any(q in result.answer_markdown for q in other_questions)
            answers = (await session.execute(
                select(ResearchAnswer).where(ResearchAnswer.session_id == result.session_id)
            )).scalars().all()
            assert len(answers) == 1 and answers[0].question == question
            claims = (await session.execute(
                select(ExtractedClaim).where(ExtractedClaim.session_id == result.session_id)
            )).scalars().all()
            assert len(claims) == 1


async def test_batch_validation_fills_in_items_the_model_skipped():
    validator = ClaimValidator(api_url="http://ollama.invalid", model_name="m")
    items = [(f"claim {i}", f"evidence {i}") for i in range(3)]
    graded = {0: {"support_score": 1.0, "validation_status": "SUPPORTED", "reason": "ok"}}
    single = {"support_score": 0.4, "validation_status": "WEAK_SUPPORT", "reason": "partial"}

    with patch.object(ClaimValidator, "_validate_batch", AsyncMock(return_value=graded)), \
         patch.object(ClaimValidator, "validate_claim", AsyncMock(side_effect=[single, ClaimValidatorError("boom")])):
        results = await validator.validate_claims_batch(items)

    assert [r["validation_status"] for r in results] == ["SUPPORTED", "WEAK_SUPPORT", "UNSUPPORTED"]


async def test_batch_validation_survives_a_whole_batch_failing():
    validator = ClaimValidator(api_url="http://ollama.invalid", model_name="m")
    items = [("claim a", "evidence a"), ("claim b", "evidence b")]
    ok = {"support_score": 0.9, "validation_status": "SUPPORTED", "reason": "ok"}

    with patch.object(ClaimValidator, "_validate_batch", AsyncMock(side_effect=ClaimValidatorError("bad json"))), \
         patch.object(ClaimValidator, "validate_claim", AsyncMock(return_value=ok)):
        results = await validator.validate_claims_batch(items)

    assert results == [ok, ok]


async def test_answer_storage_failure_still_returns_the_answer(client, db_session: AsyncSession):
    from sqlalchemy.exc import OperationalError

    with Mocks() as m, patch(
        "app.repositories.answer.AnswerRepository.create",
        AsyncMock(side_effect=OperationalError("INSERT", {}, Exception("no such table: research_answers"))),
    ):
        m.discover.side_effect = discovery(0.9)
        response = await run(client)

    data = response.json()
    assert response.status_code == 200
    assert data["answer_markdown"].startswith("Dense retrievers beat BM25")
    assert await get_session_status(db_session, UUID(data["session_id"])) == SessionStatus.COMPLETED


async def test_off_topic_followups_are_dropped_and_check_failures_keep_everything():
    import json as _json
    from types import SimpleNamespace
    from app.services.iterative_coordinator import IterativeResearchCoordinator

    coord = IterativeResearchCoordinator.__new__(IterativeResearchCoordinator)
    coord.question = "How does RAG work?"
    queries = ["RAG retriever architecture", "RAG in the nursing industry", "RAG vs fine-tuning"]

    coord.llm_service = SimpleNamespace(generate_response=AsyncMock(return_value=_json.dumps({"keep": [0, 2, 7]})))
    assert await coord._on_topic_followups(queries, ["How is retrieval done?"]) == ["RAG retriever architecture", "RAG vs fine-tuning"]

    coord.llm_service = SimpleNamespace(generate_response=AsyncMock(side_effect=RuntimeError("down")))
    assert await coord._on_topic_followups(queries, ["How is retrieval done?"]) == queries


async def test_stalled_ollama_request_is_abandoned_and_retried_with_varied_sampling(monkeypatch):
    import httpx
    from app.services import ollama_utils

    seen_temperatures = []

    class StallingClient:
        async def post(self, url, json=None, timeout=None):
            seen_temperatures.append(json["options"]["temperature"])
            if len(seen_temperatures) == 1:
                await asyncio.sleep(3600)  # the pathological stall
            return "ok"

    # Shrink the deadline: post_generate allows timeout + 15 s, so pass a negative base
    payload = {"model": "m", "prompt": "p", "options": {"temperature": 0.0}}
    result = await ollama_utils.post_generate(StallingClient(), "http://x/api/generate", payload, -14.9)
    assert result == "ok"
    assert seen_temperatures == [0.0, 0.2], "the retry must not repeat the identical deterministic request"

    class AlwaysStalls:
        async def post(self, url, json=None, timeout=None):
            await asyncio.sleep(3600)

    with pytest.raises(httpx.ReadTimeout):
        await ollama_utils.post_generate(AlwaysStalls(), "http://x/api/generate", payload, -14.9)
