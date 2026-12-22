from datetime import datetime
from enum import Enum
from typing import Dict, List, Literal, Optional
from uuid import UUID, uuid4

from pydantic import field_validator
from sqlmodel import SQLModel, Field

from app.models.base import get_utc_now


class MentionSearchState(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class MentionStatus(str, Enum):
    CONFIRMED = "confirmed"      # the page was opened and contains the term
    PREVIEW = "preview"          # only the search engine's title, link or preview shows the term
    ABSENT = "absent"            # the page was opened and does not contain the term
    UNREACHABLE = "unreachable"  # the page could not be read and its preview does not show the term


class MentionSearch(SQLModel, table=True):
    """
    One "find every mention" search for a term.
    """
    __tablename__ = "mention_searches"

    id: UUID = Field(default_factory=uuid4, primary_key=True, index=True, nullable=False)
    term: str = Field(nullable=False)
    # JSON list of other names searched for and accepted as a mention
    aliases_json: str = Field(default="[]", nullable=False)
    depth: str = Field(default="deep", nullable=False)
    state: str = Field(default=MentionSearchState.RUNNING.value, index=True, nullable=False)
    # Why it ended: "saturated", "search_limit", "queries_exhausted", "engines_blocked", "stopped"
    stop_reason: Optional[str] = Field(default=None)
    error: Optional[str] = Field(default=None)
    queries_run: int = Field(default=0, nullable=False)
    searches_run: int = Field(default=0, nullable=False)
    urls_found: int = Field(default=0, nullable=False)
    # JSON object: search engine -> last problem it reported
    engine_problems_json: str = Field(default="{}", nullable=False)
    created_at: datetime = Field(default_factory=get_utc_now, nullable=False)
    finished_at: Optional[datetime] = Field(default=None)


class Mention(SQLModel, table=True):
    """
    One page returned by a mention search, with the outcome of checking it.
    """
    __tablename__ = "mentions"

    id: UUID = Field(default_factory=uuid4, primary_key=True, nullable=False)
    search_id: UUID = Field(foreign_key="mention_searches.id", index=True, nullable=False)
    site: str = Field(index=True, nullable=False)
    url: str = Field(nullable=False)
    title: str = Field(default="", nullable=False)
    status: str = Field(nullable=False)
    excerpt: str = Field(default="", nullable=False)
    mention_count: int = Field(default=0, nullable=False)
    found_by: str = Field(default="", nullable=False)
    created_at: datetime = Field(default_factory=get_utc_now, nullable=False)


class MentionSearchRequest(SQLModel):
    term: str = Field(min_length=2, max_length=200)
    aliases: List[str] = Field(default_factory=list, max_length=5)
    depth: Literal["quick", "deep", "max"] = "deep"

    @field_validator("term")
    @classmethod
    def _clean_term(cls, value: str) -> str:
        value = " ".join(value.replace('"', " ").split())
        if len(value) < 2 or not any(ch.isalnum() for ch in value):
            raise ValueError("term must contain at least 2 characters, including a letter or digit")
        return value

    @field_validator("aliases")
    @classmethod
    def _clean_aliases(cls, value: List[str]) -> List[str]:
        cleaned = [" ".join(v.replace('"', " ").split())[:200] for v in value]
        return [v for v in cleaned if len(v) >= 2 and any(ch.isalnum() for ch in v)]


class MentionSearchRead(SQLModel):
    id: UUID
    term: str
    aliases: List[str]
    depth: str
    state: str
    stop_reason: Optional[str] = None
    error: Optional[str] = None
    queries_run: int
    searches_run: int
    urls_found: int
    urls_checked: int
    sites_confirmed: int
    sites_preview: int
    engine_problems: Dict[str, str]
    created_at: datetime
    finished_at: Optional[datetime] = None


class MentionPageRead(SQLModel):
    url: str
    title: str
    status: str
    excerpt: str
    mention_count: int


class MentionSiteRead(SQLModel):
    site: str
    status: str
    pages: List[MentionPageRead]


class MentionResults(SQLModel):
    search: MentionSearchRead
    sites: List[MentionSiteRead]
