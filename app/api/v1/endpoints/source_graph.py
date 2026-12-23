"""The graph of how a run's sources connect."""
import asyncio
import json
import logging
from collections import OrderedDict, defaultdict
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db
from app.models.source_graph import (
    GraphAgreement, GraphFactPair, GraphLink, GraphSource, GraphTopic, GraphTopicLine, SourceGraphRead,
)
from app.models.validation import ValidationStatus
from app.repositories.answer import AnswerRepository
from app.repositories.claim import ClaimRepository
from app.repositories.fetched_page import FetchedPageRepository
from app.repositories.knowledge import KnowledgeRepository
from app.repositories.page_knowledge import PageKnowledgeRepository
from app.repositories.session import SessionRepository
from app.repositories.validation import ValidationRepository
from app.services.scraper import is_refusal
from app.services.source_graph import Fact, Source, build_source_graph, find_agreements
from app.utils.deduplication import canonicalize_url

logger = logging.getLogger(__name__)
router = APIRouter(tags=["workspace"])

CACHED_GRAPHS = 12
MIN_PAGE_CHARS = 200

_graphs: "OrderedDict[Tuple, SourceGraphRead]" = OrderedDict()
_comparing: Dict[Tuple, asyncio.Task] = {}
# Building a graph is CPU work, so several open tabs should wait for one result instead of each making it
_lock = asyncio.Lock()


def _strings(value: str) -> List[str]:
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return []
    return [str(item) for item in parsed] if isinstance(parsed, list) else []


async def _compare_facts(key: Tuple, sources: List[Source]) -> None:
    found = []
    try:
        found = await asyncio.to_thread(find_agreements, sources)
    except Exception as e:
        logger.warning("Could not compare facts between sources: %s", e)
    finally:
        _comparing.pop(key, None)
    if key in _graphs:
        _graphs[key].agreements = [
            GraphAgreement(source=a.source, target=a.target,
                           facts=[GraphFactPair(source_fact=x, target_fact=y) for x, y in a.pairs])
            for a in found
        ]


@router.get("/research/{session_id}/graph", response_model=SourceGraphRead,
            summary="How the sources of a run connect: shared topics, matching facts and links")
async def get_source_graph(session_id: UUID, db: AsyncSession = Depends(get_db)) -> SourceGraphRead:
    session = await SessionRepository(db).get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found.")

    pages = {}
    for page in await FetchedPageRepository(db).get_by_session(session_id):
        if page.fetch_status == "success" and len(page.content or "") >= MIN_PAGE_CHARS and not is_refusal(page.content):
            pages.setdefault(canonicalize_url(page.canonical_url or page.url), page)
    claims = await ClaimRepository(db).get_by_session(session_id)
    rejected = {
        v.claim_id for v in await ValidationRepository(db).get_by_session(session_id)
        if v.validation_status == ValidationStatus.UNSUPPORTED
    }
    nodes = await KnowledgeRepository(db).get_nodes_by_session(session_id)
    answer = await AnswerRepository(db).get_latest_by_session(session_id)

    # Everything the graph is made from only ever grows or is replaced during a run
    key = (session_id, len(pages), len(claims), len(rejected), str(nodes[0].id) if nodes else "", str(answer.id) if answer else "")
    async with _lock:
        if key not in _graphs:
            facts: Dict[UUID, List[Fact]] = defaultdict(list)
            for claim in claims:
                if claim.id not in rejected:
                    facts[claim.page_id].append(Fact(claim.claim_text, claim.evidence_snippet))
            names = {
                k.page_id: _strings(k.main_topics) + _strings(k.entities)
                for k in await PageKnowledgeRepository(db).get_by_session(session_id)
            }
            sources = [
                Source(str(p.id), p.url, p.title or "", p.content, facts[p.id], p.raw_html_path, names.get(p.id, ()))
                for p in pages.values()
            ]
            graph = await asyncio.to_thread(
                build_source_graph, sources, session.question, {n.concept: n.description for n in nodes})
            cited = _citations(answer)
            _graphs[key] = SourceGraphRead(
                session_id=session_id,
                sources=[
                    GraphSource(id=s.id, url=s.url, title=s.title, facts=[f.text for f in s.facts],
                                site=(urlparse(s.url).hostname or s.url).removeprefix("www."),
                                citation=cited.get(canonicalize_url(s.url)))
                    for s in sources
                ],
                topics=[GraphTopic(id=t.id, name=t.name, description=t.description) for t in graph.topics],
                topic_lines=[GraphTopicLine(**vars(line)) for line in graph.topic_lines],
                links=[GraphLink(source=a, target=b) for a, b in graph.links],
            )
            _comparing[key] = asyncio.create_task(_compare_facts(key, sources))
            while len(_graphs) > CACHED_GRAPHS:
                _graphs.popitem(last=False)
        _graphs.move_to_end(key)
        return _graphs[key]


def _citations(answer) -> Dict[str, Optional[int]]:
    if not answer:
        return {}
    try:
        return {canonicalize_url(c["url"]): c["number"] for c in json.loads(answer.citations_json)}
    except (TypeError, ValueError, KeyError):
        return {}
