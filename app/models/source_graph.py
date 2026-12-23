from typing import List, Optional
from uuid import UUID

from sqlmodel import SQLModel


class GraphSource(SQLModel):
    """A page the research read."""
    id: str
    url: str
    title: str
    site: str
    facts: List[str]
    # Its number in the report, when the report cites it
    citation: Optional[int] = None


class GraphTopic(SQLModel):
    id: str
    name: str
    description: str = ""


class GraphTopicLine(SQLModel):
    """A source mentions a topic; the sentence shows where."""
    source: str
    topic: str
    count: int
    sentence: str


class GraphFactPair(SQLModel):
    source_fact: str
    target_fact: str


class GraphAgreement(SQLModel):
    """Two sites state the same facts."""
    source: str
    target: str
    facts: List[GraphFactPair]


class GraphLink(SQLModel):
    """One source's page links to the other."""
    source: str
    target: str


class SourceGraphRead(SQLModel):
    session_id: UUID
    sources: List[GraphSource]
    topics: List[GraphTopic]
    topic_lines: List[GraphTopicLine]
    links: List[GraphLink]
    # Null while they are still being worked out; ask again shortly
    agreements: Optional[List[GraphAgreement]] = None
