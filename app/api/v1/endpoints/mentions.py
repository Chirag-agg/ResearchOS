import asyncio
import csv
import io
import json
import logging
import re
from typing import Dict, List
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db
from app.core.config import settings
from app.core.db import async_session_maker
from app.models.base import get_utc_now
from app.models.mention import (
    Mention,
    MentionPageRead,
    MentionResults,
    MentionSearch,
    MentionSearchRead,
    MentionSearchRequest,
    MentionSearchState,
    MentionSiteRead,
)
from app.repositories.mention import MentionRepository
from app.services.mention_finder import FoundPage, MentionFinder
from app.services.mention_meaning import MeaningChecker, MeaningError, SitePassage, check_meanings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/mentions", tags=["mentions"])

# Searches running in this process, so they can be stopped. Holding the tasks also keeps asyncio
# from garbage-collecting them mid-flight.
_running: Dict[UUID, MentionFinder] = {}
_tasks: set = set()
_start_lock = asyncio.Lock()


async def _run_search(search: MentionSearch, session_maker=None) -> None:
    session_maker = session_maker or async_session_maker

    async def save_progress(**values) -> None:
        async with session_maker() as session:
            await MentionRepository(session).update_search(search.id, **values)

    async def save_pages(pages: List[FoundPage]) -> None:
        async with session_maker() as session:
            await MentionRepository(session).add_mentions([
                Mention(search_id=search.id, site=p.site, url=p.url, title=p.title, status=p.status,
                        excerpt=p.excerpt, mention_count=p.mention_count, found_by=p.found_by)
                for p in pages
            ])

    finder = MentionFinder(
        term=search.term,
        aliases=json.loads(search.aliases_json),
        depth=search.depth,
        searxng_url=settings.SEARXNG_URL,
        save_progress=save_progress,
        save_pages=save_pages,
        extra_engines=settings.MENTION_EXTRA_ENGINES,
    )
    _running[search.id] = finder
    try:
        reason = await finder.run()
        outcome = {"state": MentionSearchState.COMPLETED.value, "stop_reason": reason}
        if not finder.urls_found and reason != "stopped":
            problems = "; ".join(f"{k}: {v}" for k, v in finder.engine_problems.items())
            outcome = {"state": MentionSearchState.FAILED.value, "stop_reason": reason,
                       "error": "No source returned any results" + (f" ({problems})" if problems else "") + "."}
        elif search.check_meaning and reason != "stopped":
            await _check_meaning(search, finder, session_maker, save_progress)
    except Exception as e:
        logger.error("Mention search %s failed: %s", search.id, e, exc_info=True)
        outcome = {"state": MentionSearchState.FAILED.value, "error": f"{type(e).__name__}: {e}"[:500]}
    finally:
        _running.pop(search.id, None)
    await save_progress(finished_at=get_utc_now(), **outcome)


def _passages(mentions: List[Mention]) -> List[SitePassage]:
    """One passage per site, from its best page (list_mentions puts those first)."""
    best: Dict[str, SitePassage] = {}
    for m in mentions:
        best.setdefault(m.site, SitePassage(m.site, m.title, m.excerpt))
    return list(best.values())


async def _check_meaning(search: MentionSearch, finder: MentionFinder, session_maker, save_progress) -> None:
    """Label sites that use the name for something else. The list stays complete if this fails."""
    async with session_maker() as session:
        mentions = await MentionRepository(session).list_mentions(search.id)
    if not mentions:
        return

    async def save(verdicts: Dict[str, str]) -> None:
        async with session_maker() as session:
            await MentionRepository(session).set_meanings(search.id, verdicts)

    checker = MeaningChecker(settings.OLLAMA_API_URL, settings.LLM_MODEL, search.term)
    await save_progress(phase="checking_meaning")
    try:
        about = search.about
        if not about:
            # The earliest results are the engines' best matches, so they show the usual meaning
            about = await checker.describe(_passages(sorted(mentions, key=lambda m: m.created_at)))
            await save_progress(about=about)
        await check_meanings(checker, about, _passages(mentions), save, lambda: finder.stop_requested)
    except MeaningError as e:
        await save_progress(meaning_error=str(e))


async def _read(repo: MentionRepository, search: MentionSearch) -> MentionSearchRead:
    return MentionSearchRead(
        **search.model_dump(exclude={"aliases_json", "engine_problems_json"}),
        aliases=json.loads(search.aliases_json),
        engine_problems=json.loads(search.engine_problems_json),
        **await repo.site_counts(search.id),
    )


async def _get_or_404(repo: MentionRepository, search_id: UUID) -> MentionSearch:
    search = await repo.get_search(search_id)
    if search is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Mention search not found.")
    return search


@router.post("", response_model=MentionSearchRead, status_code=status.HTTP_202_ACCEPTED,
             summary="Find the websites that mention a term")
async def start_mention_search(payload: MentionSearchRequest, db: AsyncSession = Depends(get_db)) -> MentionSearchRead:
    repo = MentionRepository(db)
    async with _start_lock:
        if _tasks:
            # Two at once only get the search engines to block us sooner
            raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                                detail="Another mention search is still running. Stop it or wait for it to finish.")
        search = await repo.create_search(MentionSearch(
            term=payload.term, aliases_json=json.dumps(payload.aliases), depth=payload.depth,
            about=payload.about, check_meaning=payload.check_meaning,
        ))
        task = asyncio.create_task(_run_search(search))
        _tasks.add(task)
        task.add_done_callback(_tasks.discard)
    return await _read(repo, search)


@router.get("", response_model=List[MentionSearchRead], summary="List recent mention searches")
async def list_mention_searches(db: AsyncSession = Depends(get_db)) -> List[MentionSearchRead]:
    repo = MentionRepository(db)
    return [await _read(repo, search) for search in await repo.list_searches()]


@router.get("/{search_id}", response_model=MentionResults, summary="Progress and sites found so far")
async def get_mention_search(search_id: UUID, db: AsyncSession = Depends(get_db)) -> MentionResults:
    repo = MentionRepository(db)
    search = await _get_or_404(repo, search_id)
    sites: Dict[str, MentionSiteRead] = {}
    # Confirmed pages come first, so a site takes the status of its best page
    for m in await repo.list_mentions(search_id):
        site = sites.setdefault(m.site, MentionSiteRead(site=m.site, status=m.status, meaning=m.meaning,
                                                         found_by=m.found_by, pages=[]))
        site.pages.append(MentionPageRead(url=m.url, title=m.title, status=m.status,
                                          excerpt=m.excerpt, mention_count=m.mention_count))
    ordered = sorted(sites.values(), key=lambda s: (s.status, -sum(p.mention_count for p in s.pages), s.site))
    return MentionResults(search=await _read(repo, search), sites=ordered)


@router.post("/{search_id}/stop", response_model=MentionSearchRead, summary="Stop a running mention search")
async def stop_mention_search(search_id: UUID, db: AsyncSession = Depends(get_db)) -> MentionSearchRead:
    repo = MentionRepository(db)
    search = await _get_or_404(repo, search_id)
    finder = _running.get(search_id)
    if finder is not None:
        finder.stop()
    return await _read(repo, search)


def _csv_safe(value: str) -> str:
    """Page text is untrusted: stop spreadsheets from running a cell that looks like a formula."""
    return f"'{value}" if value[:1] in ("=", "+", "-", "@", "\t", "\r") else value


@router.get("/{search_id}/export.csv", summary="Download every page found as CSV")
async def export_mentions(search_id: UUID, db: AsyncSession = Depends(get_db)) -> Response:
    repo = MentionRepository(db)
    search = await _get_or_404(repo, search_id)
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["site", "url", "title", "status", "mentions", "meaning", "found_by", "excerpt"])
    for m in sorted(await repo.list_mentions(search_id), key=lambda m: (m.site, m.url)):
        writer.writerow([_csv_safe(m.site), _csv_safe(m.url), _csv_safe(m.title), m.status, m.mention_count,
                         m.meaning, _csv_safe(m.found_by), _csv_safe(m.excerpt)])
    name = re.sub(r"[^A-Za-z0-9]+", "-", search.term).strip("-")[:60] or "search"
    # The byte order mark makes Excel read the file as UTF-8
    return Response(content="\ufeff" + out.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="mentions-{name}.csv"'})
