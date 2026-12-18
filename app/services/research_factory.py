"""
Builds the iterative research coordinator with all of its services and repositories.
Shared by the background runner, the synchronous endpoint and the benchmark harness so
they all run the same pipeline.
"""
from typing import List, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.repositories.answer import AnswerRepository
from app.repositories.claim import ClaimRepository
from app.repositories.fetched_page import FetchedPageRepository
from app.repositories.followup import FollowupQueryRepository
from app.repositories.gap import GapRepository
from app.repositories.knowledge import KnowledgeRepository
from app.repositories.page_knowledge import PageKnowledgeRepository
from app.repositories.query import QueryRepository
from app.repositories.search_result import SearchResultRepository
from app.repositories.session import SessionRepository
from app.repositories.strategy import StrategyRepository
from app.repositories.validation import ValidationRepository
from app.services.claim_extractor import ClaimExtractor
from app.services.connectors.arxiv import ArxivConnector
from app.services.connectors.base import BaseConnector
from app.services.connectors.searxng import SearXNGConnector
from app.services.connectors.semantic_scholar import SemanticScholarConnector
from app.services.gap_discovery import GapDiscoveryService
from app.services.iterative_coordinator import IterativeResearchCoordinator
from app.services.knowledge_builder import KnowledgeBuilderService
from app.services.llm import LLMService
from app.services.page_understanding import PageUnderstandingService
from app.services.research_planner import ResearchPlannerV2
from app.services.retrieval_pipeline import RetrievalPipeline
from app.services.scraper import ScraperService
from app.services.strategy_learning import StrategyLearningEngine
from app.services.validator import ClaimValidator


def build_connectors() -> List[BaseConnector]:
    connectors: List[BaseConnector] = [
        SearXNGConnector(
            api_url=settings.SEARXNG_URL,
            categories=settings.SEARXNG_CATEGORIES.split(","),
            max_concurrent_searches=settings.SEARXNG_MAX_CONCURRENT,
        )
    ]
    if settings.ENABLE_ARXIV:
        connectors.append(ArxivConnector())
    if settings.ENABLE_SEMANTIC_SCHOLAR:
        connectors.append(SemanticScholarConnector())
    return connectors


def build_scraper() -> ScraperService:
    return ScraperService(
        timeout_ms=settings.PLAYWRIGHT_TIMEOUT_MS,
        html_storage_dir=settings.HTML_STORAGE_DIR,
    )


def build_retrieval_pipeline(scraper: Optional[ScraperService] = None) -> RetrievalPipeline:
    return RetrievalPipeline(connectors=build_connectors(), scraper=scraper or build_scraper())


def build_iterative_coordinator(
    db_session: AsyncSession,
    event_bus,
    telemetry=None,
    scraper: Optional[ScraperService] = None,
) -> IterativeResearchCoordinator:
    api_url, model = settings.OLLAMA_API_URL, settings.LLM_MODEL
    return IterativeResearchCoordinator(
        llm_service=LLMService(api_url=api_url, model_name=model),
        retrieval_pipeline=build_retrieval_pipeline(scraper),
        page_understanding_service=PageUnderstandingService(api_url=api_url, model_name=model),
        knowledge_builder_service=KnowledgeBuilderService(api_url=api_url, model_name=model),
        gap_discovery_service=GapDiscoveryService(api_url=api_url, model_name=model),
        research_planner_service=ResearchPlannerV2(api_url=api_url, model_name=model),
        strategy_service=StrategyLearningEngine(api_url=api_url, model_name=model),
        claim_extractor=ClaimExtractor(api_url=api_url, model_name=model),
        claim_validator=ClaimValidator(api_url=api_url, model_name=model),
        event_bus=event_bus,
        session_repo=SessionRepository(db_session),
        query_repo=QueryRepository(db_session),
        search_result_repo=SearchResultRepository(db_session),
        fetched_page_repo=FetchedPageRepository(db_session),
        page_knowledge_repo=PageKnowledgeRepository(db_session),
        knowledge_repo=KnowledgeRepository(db_session),
        gap_repo=GapRepository(db_session),
        followup_repo=FollowupQueryRepository(db_session),
        strategy_repo=StrategyRepository(db_session),
        claim_repo=ClaimRepository(db_session),
        validation_repo=ValidationRepository(db_session),
        answer_repo=AnswerRepository(db_session),
        telemetry=telemetry,
    )
