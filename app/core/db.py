from typing import AsyncGenerator
from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlmodel import SQLModel
from app.core.config import settings
from app.models.session import ResearchSession
from app.models.query import GeneratedQuery
from app.models.search import SearchResult
from app.models.fetched_page import FetchedPage
from app.models.step import ResearchStep
from app.models.event import ResearchEvent
from app.models.claim import Claim, ExtractedClaim
from app.models.validation import ClaimValidation
from app.models.page_knowledge import PageKnowledge
from app.models.knowledge import KnowledgeNode, KnowledgeEdge
from app.models.gap import ResearchGap
from app.models.followup import FollowupQuery
from app.models.strategy import ResearchStrategyMemory
from app.models.telemetry import TelemetryEvent
from app.models.answer import ResearchAnswer
from app.models.mention import Mention, MentionSearch

# SQLite requires check_same_thread=False when sharing connections across threads (default FastAPI behavior)
is_sqlite = settings.DATABASE_URL.startswith("sqlite")
connect_args = {"check_same_thread": False, "timeout": 30} if is_sqlite else {}

engine = create_async_engine(
    settings.DATABASE_URL,
    connect_args=connect_args,
    echo=False
)

if is_sqlite:
    @event.listens_for(engine.sync_engine, "connect")
    def _configure_sqlite(dbapi_connection, connection_record):
        # WAL lets telemetry writers proceed while the research loop holds a read transaction;
        # busy_timeout makes concurrent writers wait instead of failing with "database is locked".
        cursor = dbapi_connection.cursor()
        if ":memory:" not in settings.DATABASE_URL:
            cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA busy_timeout=30000")
        cursor.close()

async_session_maker = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def init_db() -> None:
    """
    Initializes the database schema. Under an async engine, SQLAlchemy requires
    running metadata creation via the run_sync helper.
    """
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
