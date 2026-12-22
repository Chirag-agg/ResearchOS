"""Regressions found in live runs: empty model replies, stuck statuses and a monitor stuck at zero."""
import json
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
import pytest
from sqlmodel import select

from app.models.session import ResearchSession, SessionStatus
from app.models.telemetry import TelemetryEvent, TelemetryEventType as T, TelemetryStage as S
from app.services.live_progress import LiveProgress
from app.services.llm import LLMError, LLMService

PLAN = json.dumps({
    "entities": ["ResNet"], "timeframe": "irrelevant", "intents": ["paper"],
    "sub_questions": ["What is ResNet?"], "queries": ["ResNet architecture"], "confidence": 0.9,
})


def _reply(text, status=200):
    return httpx.Response(status, json={"response": text}, request=httpx.Request("POST", "http://ollama"))


def _service():
    return LLMService(api_url="http://localhost:11434", model_name="qwen3.5:4b")


async def test_planning_retries_an_empty_reply_and_disables_thinking():
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as post:
        post.side_effect = [_reply(""), _reply(PLAN)]
        plan = await _service().plan_queries("what is ResNet")
    assert plan.sub_questions == ["What is ResNet?"]
    first, second = (call.kwargs["json"] for call in post.call_args_list)
    assert first["think"] is False and second["think"] is False
    # An identical deterministic retry would fail the same way
    assert first["options"]["temperature"] != second["options"]["temperature"]


async def test_planning_gives_up_after_repeated_empty_replies():
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as post:
        post.return_value = _reply("")
        with pytest.raises(LLMError, match="empty response"):
            await _service().plan_queries("what is ResNet")
    assert post.call_count == 3


async def test_missing_model_error_says_how_to_fix_it():
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as post:
        post.return_value = _reply("", status=404)
        with pytest.raises(LLMError, match="ollama pull qwen3.5:4b"):
            await _service().plan_queries("what is ResNet")
    assert post.call_count == 1


async def test_generate_response_retries_an_empty_reply():
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as post:
        post.side_effect = [_reply(""), _reply("A section.")]
        assert await _service().generate_response("Write") == "A section."


@pytest.mark.parametrize("error,http_status,expected", [
    (None, 200, SessionStatus.COMPLETED),
    (LLMError("boom"), 502, SessionStatus.FAILED),
    (RuntimeError("boom"), 500, SessionStatus.FAILED),
])
async def test_query_only_endpoint_finishes_its_session(client, db_session, error, http_status, expected):
    question = f"status check {uuid4()}"
    with patch("app.services.llm.LLMService.generate_queries", new_callable=AsyncMock) as generate:
        generate.return_value = ["q"]
        generate.side_effect = error
        response = await client.post("/research", json={"question": question})
    assert response.status_code == http_status
    row = (await db_session.execute(select(ResearchSession).where(ResearchSession.question == question))).scalars().one()
    assert row.status == expected


def _event(stage, kind, message="", url=None, **meta):
    return TelemetryEvent(
        session_id=uuid4(), stage=stage, event_type=kind, message=message, url=url,
        metadata_json=json.dumps(meta) if meta else None,
    )


def _round(number, total):
    return [
        _event(S.SESSION, T.PROGRESS, f"Round {number}/{total} started"),
        _event(S.QUERY_GENERATION, T.STARTED),
        _event(S.SEARCH, T.STARTED),
        _event(S.FETCH, "PIPELINE_GATHER", url="candidates"),
        _event(S.FETCH, T.URL_QUEUED, url="https://a.com"),
        _event(S.FETCH, T.URL_QUEUED, url="https://b.com"),
        _event(S.FETCH, T.URL_FETCH_COMPLETED, url="https://a.com", fetch_status="success"),
        _event(S.FETCH, T.URL_FETCH_COMPLETED, url="https://b.com", fetch_status="failed"),
        _event(S.CLAIM_EXTRACTION, T.PROGRESS, "Page 1/1: 5 claims found", claims_found=5),
        _event(S.VALIDATION, T.STARTED),
        _event(S.SESSION, T.METRIC, claims_extracted=4, claims_supported=2, claims_weak_support=1, claims_rejected=1),
        _event(S.FETCH, T.URL_ANALYSIS_STARTED, url="https://a.com"),
        _event(S.KNOWLEDGE_BUILDING, T.STARTED),
        _event(S.GAP_DISCOVERY, T.COMPLETED),
        _event(S.SESSION, T.METRIC, f"Round {number} completed"),
    ]


def test_iterative_run_reports_counts_and_progress_that_never_goes_back():
    progress, seen = LiveProgress(), []
    for event in _round(1, 2) + _round(2, 2) + [_event(S.REPORT_GENERATION, T.STARTED)]:
        progress.apply(event)
        seen.append(progress.percent)
    assert seen == sorted(seen) and seen[-1] == 98.0
    assert max(seen[:15]) < 50 < seen[20]  # the first of two rounds fills less than half the bar
    assert (progress.pages_completed, progress.pages_total) == (2, 4)
    assert (progress.claims_extracted, progress.validated_claims) == (8, 6)
    assert (progress.current_round, progress.total_rounds) == (2, 2)
    assert progress.current_url == "https://a.com" and progress.state == "running"

    progress.apply(_event(S.SESSION, T.COMPLETED))
    assert (progress.percent, progress.state) == (100.0, "completed")


def test_analysis_events_do_not_look_like_fetching_and_repeats_are_ignored():
    progress = LiveProgress()
    progress.apply(_event(S.FETCH, T.URL_ANALYSIS_STARTED, url="https://a.com"))
    assert progress.stage == S.PAGE_ANALYSIS
    queued = _event(S.FETCH, T.URL_QUEUED, url="https://a.com")
    progress.apply(queued)
    progress.apply(queued)
    assert progress.pages_total == 1


async def test_pipeline_reports_each_page_it_queues_and_fetches():
    from types import SimpleNamespace
    from app.models.search import SearchCandidate
    from app.services.retrieval_pipeline import RetrievalPipeline

    async def fetch(url):
        if "bad" in url:
            raise RuntimeError("blocked")
        return SimpleNamespace(content="x" * 500, canonical_url=url, title="t", content_hash="h", content_length=500,
                               raw_html_path=None, extraction_quality_score=1.0, fetch_status="success",
                               error_message=None, metadata_=None)

    pipeline = RetrievalPipeline.__new__(RetrievalPipeline)
    pipeline.scraper = SimpleNamespace(fetch_and_extract=fetch)
    telemetry = SimpleNamespace(track_url_event=AsyncMock())
    candidates = [
        SearchCandidate(title="t", url=u, snippet="", source="searxng", connector="searxng", generated_query="q")
        for u in ("https://ok.com/1", "https://bad.com/2")
    ]
    pages = await pipeline._fetch_pages(candidates, telemetry, uuid4())
    assert [p.url for p in pages] == ["https://ok.com/1"]
    calls = [(c.args[1], c.kwargs.get("metadata")) for c in telemetry.track_url_event.call_args_list]
    assert [k for k, _ in calls].count(T.URL_QUEUED) == 2
    assert sorted(m["fetch_status"] for k, m in calls if k == T.URL_FETCH_COMPLETED) == ["failed", "success"]
