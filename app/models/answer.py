from datetime import datetime
from typing import List, Optional
from uuid import UUID, uuid4

from sqlmodel import SQLModel, Field

from app.models.base import get_utc_now


class ResearchAnswer(SQLModel, table=True):
    """
    Final cited answer synthesized at the end of a research session.
    """
    __tablename__ = "research_answers"

    id: UUID = Field(default_factory=uuid4, primary_key=True, index=True, nullable=False)
    session_id: UUID = Field(foreign_key="research_sessions.id", index=True, nullable=False)
    question: str = Field(nullable=False)
    answer_markdown: str = Field(nullable=False)
    # JSON list of AnswerCitation dicts, numbered as referenced in answer_markdown
    citations_json: str = Field(default="[]", nullable=False)
    # JSON list of {"sub_question", "status"} from the final gap analysis
    sub_questions_json: str = Field(default="[]", nullable=False)
    coverage: float = Field(default=0.0, nullable=False)
    sources_considered: int = Field(default=0, nullable=False)
    model_name: str = Field(default="", nullable=False)
    created_at: datetime = Field(default_factory=get_utc_now, nullable=False)


class AnswerCitation(SQLModel):
    number: int
    url: str
    title: Optional[str] = None
    page_id: Optional[UUID] = None
    passage: str


class SubQuestionStatus(SQLModel):
    sub_question: str
    status: str


class ResearchAnswerRead(SQLModel):
    id: UUID
    session_id: UUID
    question: str
    answer_markdown: str
    citations: List[AnswerCitation]
    sub_questions: List[SubQuestionStatus]
    coverage: float
    sources_considered: int
    model_name: str
    created_at: datetime
