import itertools
from contextlib import ExitStack
from unittest.mock import patch, AsyncMock
from uuid import UUID, uuid4

import pytest
from sqlmodel import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.main import app
from app.models.claim import ClaimCandidate, ExtractedClaim
from app.models.event import EventType
from app.models.fetched_page import FetchedPage
from app.models.followup import FollowupQuery, FollowupPriority
from app.models.gap import ResearchGap, GapPriority
from app.models.knowledge import KnowledgeNode, KnowledgeEdge, RelationshipType
from app.models.query import ResearchIntentPlan
from app.models.search import SearchCandidate, CandidatePool
from app.models.session import ResearchSession, SessionStatus
from app.models.validation import ClaimValidation
from app.services.retrieval_pipeline import RetrievalPipelineResult

pytestmark = pytest.mark.asyncio

PAGE_TEXT = (
    "Dense retrievers encode queries and documents into vectors. "
    "In our benchmark, ColBERTv2 reached 0.397 MRR@10 on MS MARCO while BM25 reached 0.187. "
) * 10


# --- Helpers ---

_page_counter = itertools.count()


def make_retrieval_result(queries, **kwargs) -> RetrievalPipelineResult:
    """A fresh candidate + fetched page for every retrieval call, as new URLs would be."""
    n = next(_page_counter)
    url = f"https://example.com/page-{n}"
    candidate = SearchCandidate(
        url=url, title=f"Page {n}", snippet="Snippet", source="searxng",
        connector="SearXNGConnector", generated_query=queries[0], final_score=0.9,
    )
    page = FetchedPage(
        search_result_id=uuid4(), url=url, canonical_url=url, title=f"Page {n}",
        content=PAGE_TEXT, content_hash=f"hash-{n}", content_length=len(PAGE_TEXT),
        extraction_quality_score=1.0, fetch_status="success",
    )
    return RetrievalPipelineResult(candidates=[candidate], fetched_pages=[page], pool=CandidatePool(candidates=[candidate]))


def empty_retrieval_result(queries, **kwargs) -> RetrievalPipelineResult:
    return RetrievalPipelineResult(candidates=[], fetched_pages=[], pool=CandidatePool(candidates=[]))


PLAN = ResearchIntentPlan(
    entities=["dense retrievers"],
    timeframe="2020-2026",
    intents=["benchmark"],
    queries=["dense retriever benchmark"],
    sub_questions=["How do dense retrievers work?", "How do they compare to BM25?"],
    confidence=0.9,
)

UNDERSTANDING = {
    "summary": "Benchmark of dense retrievers",
    "key_points": ["ColBERTv2 beats BM25"],
    "main_topics": ["Dense Retrieval"],
    "entities": ["ColBERTv2", "BM25"],
    "importance_score": 0.9,
}


def build_graph(session_id, page_knowledges, validated_claims=None, **kwargs):
    a, b = uuid4(), uuid4()
    nodes = [
        KnowledgeNode(id=a, session_id=session_id, concept="Dense Retrieval", description="d", confidence=0.9, source_count=1),
        KnowledgeNode(id=b, session_id=session_id, concept="BM25", description="d", confidence=0.8, source_count=1),
    ]
    edges = [KnowledgeEdge(session_id=session_id, source_node=a, target_node=b, relationship=RelationshipType.CONTRASTS_WITH)]
    return nodes, edges


def discovery(coverage, status="partial"):
    def _discover(session_id, question, nodes, edges, validated_claims=None, sub_questions=None, **kwargs):
        return {
            "known_topics": ["Dense Retrieval"],
            "missing_topics": ["Latency"],
            "confidence": coverage,
            "coverage": coverage,
            "sub_question_status": [{"sub_question": q, "status": status} for q in (sub_questions or [])],
            "gaps": [ResearchGap(session_id=session_id, topic="Latency", reason="No latency numbers", priority=GapPriority.HIGH)],
        }
    return _discover


def planner(queries):
    def _plan(session_id, question, nodes, edges, gaps, *args, **kwargs):
        return [
            FollowupQuery(session_id=session_id, query=q, reason="Address gap", priority=FollowupPriority.HIGH)
            for q in queries
        ]
    return _plan


class Mocks:
    """Patches every external dependency of the coordinator (Ollama, search, browser, reranker)."""

    def __init__(self):
        self._stack = ExitStack()

    def __enter__(self):
        def p(target, **kwargs):
            return self._stack.enter_context(patch(target, new_callable=AsyncMock, **kwargs))

        self.plan = p("app.services.llm.LLMService.plan_queries", return_value=PLAN)
        self.answer = p("app.services.llm.LLMService.generate_response",
                        return_value="Dense retrievers beat BM25 on MS MARCO [1].\n\n## References\n[1] Page")
        self.first_url = None

        def _retrieve(queries, **kwargs):
            result = make_retrieval_result(queries, **kwargs)
            if self.first_url is None:
                self.first_url = result.candidates[0].url
            return result

        self.retrieve = p("app.services.retrieval_pipeline.RetrievalPipeline.retrieve_and_fetch",
                          side_effect=_retrieve)
        self.extract = p("app.services.claim_extractor.ClaimExtractor.extract_claims", side_effect=self._claims)
        self.validate = p("app.services.validator.ClaimValidator.validate_claims_batch",
                          side_effect=lambda items, **kw: [
                              {"support_score": 0.9, "validation_status": "SUPPORTED", "reason": "Stated directly"}
                              for _ in items
                          ])
        self.understand = p("app.services.page_understanding.PageUnderstandingService.analyze_page",
                            return_value=UNDERSTANDING)
        self.build = p("app.services.knowledge_builder.KnowledgeBuilderService.build_knowledge_graph",
                       side_effect=build_graph)
        self.discover = p("app.services.gap_discovery.GapDiscoveryService.find_research_gaps",
                          side_effect=discovery(0.5))
        self.followups = p("app.services.research_planner.ResearchPlannerV2.generate_followup_queries",
                           side_effect=planner(["dense retriever latency"]))
        p("app.services.strategy_learning.StrategyLearningEngine.consult_and_adapt", return_value={})
        p("app.services.strategy_learning.StrategyLearningEngine.learn_strategy", return_value=None)
        p("app.services.scraper.ScraperService.stop", return_value=None)
        # No cross-encoder in tests: passage selection falls back to BM25
        self._stack.enter_context(patch(
            "app.services.retrieval_pipeline.RetrievalPipeline.score_pairs", return_value=None
        ))
        self.publish = self._stack.enter_context(
            patch.object(app.state.event_bus, "publish", wraps=app.state.event_bus.publish)
        )
        return self

    @staticmethod
    def _claims(page_content, source_url, research_question=None, **kwargs):
        claim = ClaimCandidate(
            claim_text=f"ColBERTv2 reached 0.397 MRR@10 on MS MARCO ({source_url})",
            evidence_snippet="ColBERTv2 reached 0.397 MRR@10 on MS MARCO",
            confidence_score=0.9,
        )
        return [(claim, 0, "chunkhash")]

    def published_types(self):
        return [c.kwargs.get("event_type") or c.args[0] for c in self.publish.call_args_list]

    def __exit__(self, *exc):
        return self._stack.__exit__(*exc)


def first_call_url(mocks) -> str:
    # URL of the page returned by the first retrieval call
    return mocks.first_url


async def get_session_status(db_session: AsyncSession, session_id: UUID):
    db_session.expire_all()
    result = await db_session.execute(select(ResearchSession).where(ResearchSession.id == session_id))
    return result.scalars().first().status


# --- Tests ---

async def test_stops_when_sub_question_coverage_reaches_threshold(client, db_session: AsyncSession):
    with Mocks() as m:
        m.discover.side_effect = discovery(0.85)
        response = await client.post(
            "/api/v1/research/run-iterative",
            json={"question": "How good are dense retrievers?", "confidence_threshold": 0.8},
        )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["rounds_executed"] == 1
    assert data["stopped_reason"] == "threshold_reached"
    assert data["final_coverage_score"] == 0.85
    assert data["sub_questions"] == PLAN.sub_questions
    # Follow-ups are not planned once the threshold is reached
    m.followups.assert_not_called()

    # Long pages are narrowed to the parts relevant to the question and its sub-questions
    assert "How do they compare to BM25?" in m.extract.call_args.kwargs["focus"]
    assert "How do they compare to BM25?" in m.understand.call_args.kwargs["focus"]

    # Sub-questions reach gap discovery, and retrieval is scored against the question
    assert m.discover.call_args.kwargs["sub_questions"] == PLAN.sub_questions
    assert m.retrieve.call_args.kwargs["question"] == "How good are dense retrievers?"

    session_id = UUID(data["session_id"])
    assert await get_session_status(db_session, session_id) == SessionStatus.COMPLETED

    published = m.published_types()
    for expected in (EventType.RESEARCH_ROUND_STARTED, EventType.RESEARCH_ROUND_COMPLETED,
                     EventType.RESEARCH_STOPPED, EventType.SESSION_COMPLETED):
        assert expected in published


async def test_claims_and_validations_are_persisted(client, db_session: AsyncSession):
    with Mocks() as m:
        m.discover.side_effect = discovery(0.9)
        response = await client.post("/api/v1/research/run-iterative", json={"question": "What is dense retrieval?"})

    session_id = UUID(response.json()["session_id"])
    claims = (await db_session.execute(
        select(ExtractedClaim).where(ExtractedClaim.session_id == session_id)
    )).scalars().all()
    assert len(claims) == 1
    assert claims[0].claim_text.startswith("ColBERTv2 reached 0.397")

    validations = (await db_session.execute(
        select(ClaimValidation).where(ClaimValidation.claim_id == claims[0].id)
    )).scalars().all()
    assert len(validations) == 1
    assert validations[0].validation_status.value == "SUPPORTED"


async def test_answer_is_synthesized_with_validated_citations(client, db_session: AsyncSession):
    with Mocks() as m:
        m.discover.side_effect = discovery(0.9)
        response = await client.post("/api/v1/research/run-iterative", json={"question": "What is dense retrieval?"})

    data = response.json()
    answer_md = data["answer_markdown"]
    # Overview first, then one section per sub-question, then gaps from the sub-question grades
    assert answer_md.startswith("Dense retrievers beat BM25 on MS MARCO [1].")
    for sub_question in PLAN.sub_questions:
        assert f"### {sub_question}" in answer_md
    assert "### Gaps and uncertainties" in answer_md
    assert "Only partly answered by the sources read: How do they compare to BM25?" in answer_md
    # The model's own references list is stripped; citations come from real sources
    assert "## References" not in answer_md
    assert data["answer_id"] is not None

    answer = await client.get(f"/api/v1/research/{data['session_id']}/answer")
    assert answer.status_code == 200
    body = answer.json()
    assert body["citations"][0]["number"] == 1
    assert body["citations"][0]["url"].startswith("https://example.com/page-")
    assert body["sub_questions"][0]["sub_question"] == PLAN.sub_questions[0]

    # Each section prompt numbers its sources and includes the relevant verified claims;
    # the last call writes the overview from the sections
    prompts = [c.args[0] for c in m.answer.call_args_list]
    section_prompts = [p for p in prompts if "This section answers:" in p]
    assert len(section_prompts) == len(PLAN.sub_questions)
    assert all("[1] Page" in p for p in section_prompts)
    assert any("ColBERTv2 reached 0.397 MRR@10" in p for p in section_prompts)
    assert any("Below are the sections of a research report" in p for p in prompts)


async def test_runs_until_max_rounds_with_followups_and_new_urls(client, db_session: AsyncSession):
    with Mocks() as m:
        response = await client.post(
            "/api/v1/research/run-iterative",
            json={"question": "Test rounds?", "max_rounds": 2, "confidence_threshold": 0.9},
        )

    data = response.json()
    assert data["rounds_executed"] == 2
    assert data["stopped_reason"] == "max_rounds_reached"
    assert [r["round_number"] for r in data["round_metrics"]] == [0, 1]

    first_call, second_call = m.retrieve.call_args_list
    assert first_call.args[0] == PLAN.queries
    # Round 2 searches the sub-questions still open, then the planned follow-ups...
    assert second_call.args[0] == PLAN.sub_questions + ["dense retriever latency"]
    # ...and skips URLs already attempted
    assert first_call.kwargs["exclude_urls"] == set()
    assert second_call.kwargs["exclude_urls"] == {first_call_url(m)}
    # Follow-ups are only planned when another round can use them
    assert m.followups.call_count == 1


async def test_stops_when_followups_repeat_earlier_queries(client):
    with Mocks() as m:
        # Every sub-question answered (but below threshold), and the only follow-up repeats round 0
        m.discover.side_effect = discovery(0.5, status="answered")
        m.followups.side_effect = planner(["Dense Retriever Benchmark"])  # same as round 0, different case
        response = await client.post(
            "/api/v1/research/run-iterative",
            json={"question": "What is dense retrieval?", "max_rounds": 3, "confidence_threshold": 0.9},
        )

    data = response.json()
    assert data["rounds_executed"] == 1
    assert data["stopped_reason"] == "no_more_queries"
    assert m.retrieve.call_count == 1
    # An answer is still written from what was found
    assert data["answer_markdown"]


async def test_stops_when_a_round_finds_no_new_sources(client):
    with Mocks() as m:
        m.retrieve.side_effect = [make_retrieval_result(["q"]), empty_retrieval_result(["q"])]
        response = await client.post(
            "/api/v1/research/run-iterative",
            json={"question": "What is dense retrieval?", "max_rounds": 3, "confidence_threshold": 0.9},
        )

    data = response.json()
    assert data["rounds_executed"] == 1
    assert data["stopped_reason"] == "no_new_sources"
    assert data["answer_markdown"]


async def test_answer_failure_does_not_fail_the_session(client, db_session: AsyncSession):
    with Mocks() as m:
        m.discover.side_effect = discovery(0.9)
        m.answer.side_effect = RuntimeError("Ollama crashed")
        response = await client.post("/api/v1/research/run-iterative", json={"question": "What is dense retrieval?"})

    assert response.status_code == 200
    data = response.json()
    assert data["answer_markdown"] is None
    assert await get_session_status(db_session, UUID(data["session_id"])) == SessionStatus.COMPLETED

    answer = await client.get(f"/api/v1/research/{data['session_id']}/answer")
    assert answer.status_code == 404


async def test_page_analysis_failure_skips_only_that_page(client):
    with Mocks() as m:
        m.discover.side_effect = discovery(0.9)
        m.understand.side_effect = RuntimeError("bad page")
        response = await client.post("/api/v1/research/run-iterative", json={"question": "What is dense retrieval?"})

    assert response.status_code == 200
    assert response.json()["stopped_reason"] == "threshold_reached"


async def test_fails_gracefully_when_planning_fails(client, db_session: AsyncSession):
    with Mocks() as m:
        m.plan.side_effect = RuntimeError("Ollama server down")
        response = await client.post("/api/v1/research/run-iterative", json={"question": "What is dense retrieval?"})

    assert response.status_code == 502
    assert "Iterative research loop failed" in response.json()["detail"]

    session_id = (await db_session.execute(
        select(ResearchSession.id).order_by(ResearchSession.created_at.desc())
    )).scalars().first()
    assert await get_session_status(db_session, session_id) == SessionStatus.FAILED

    published = m.published_types()
    assert EventType.RESEARCH_FAILED in published
    assert EventType.SESSION_FAILED in published


async def test_minimum_rounds_run_even_when_round_one_looks_complete(client, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "MIN_RESEARCH_ROUNDS", 2)
    with Mocks() as m:
        m.discover.side_effect = discovery(0.9)
        response = await client.post(
            "/api/v1/research/run-iterative", json={"question": "What is dense retrieval?", "max_rounds": 3}
        )

    data = response.json()
    assert data["rounds_executed"] == 2
    assert data["stopped_reason"] == "threshold_reached"
    assert m.followups.call_count == 1
