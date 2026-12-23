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
    PREVIEW = "preview"          # only the search preview, or a link to the page, shows the term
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
    # What the term means, given by the user or worked out from the pages; used to spot other meanings
    about: str = Field(default="", nullable=False)
    check_meaning: bool = Field(default=True, nullable=False)
    # Why sites could not all be checked for other meanings
    meaning_error: Optional[str] = Field(default=None)
    # While running: "searching" or "checking_meaning"
    phase: str = Field(default="searching", nullable=False)
    depth: str = Field(default="deep", nullable=False)
    state: str = Field(default=MentionSearchState.RUNNING.value, index=True, nullable=False)
    # Why it ended: "saturated", "search_limit", "queries_exhausted", "engines_blocked", "stopped"
    stop_reason: Optional[str] = Field(default=None)
    error: Optional[str] = Field(default=None)
    queries_run: int = Field(default=0, nullable=False)
    searches_run: int = Field(default=0, nullable=False)
    urls_found: int = Field(default=0, nullable=False)
    urls_checked: int = Field(default=0, nullable=False)
    links_followed: int = Field(default=0, nullable=False)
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
    # Whether the site means the same thing: "same", "different", "unsure", or empty if not checked
    meaning: str = Field(default="", nullable=False)
    created_at: datetime = Field(default_factory=get_utc_now, nullable=False)


class MentionSearchRequest(SQLModel):
    term: str = Field(min_length=2, max_length=200)
    aliases: List[str] = Field(default_factory=list, max_length=5)
    about: str = Field(default="", max_length=300)
    check_meaning: bool = True
    depth: Literal["quick", "deep", "max"] = "deep"

    @field_validator("about")
    @classmethod
    def _clean_about(cls, value: str) -> str:
        return " ".join(value.split())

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
    about: str
    check_meaning: bool
    meaning_error: Optional[str] = None
    depth: str
    state: str
    phase: str
    stop_reason: Optional[str] = None
    error: Optional[str] = None
    queries_run: int
    searches_run: int
    urls_found: int
    urls_checked: int
    links_followed: int
    sites_confirmed: int
    sites_preview: int
    # Sites that use the name for something else; not included in the two counts above
    sites_different: int
    sites_meaning_checked: int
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
    meaning: str
    found_by: str
    pages: List[MentionPageRead]


class MentionResults(SQLModel):
    search: MentionSearchRead
    sites: List[MentionSiteRead]
