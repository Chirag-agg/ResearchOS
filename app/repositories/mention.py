from typing import Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy import func, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.models.base import get_utc_now
from app.models.mention import Mention, MentionSearch, MentionSearchState, MentionStatus


class MentionRepository:
    """
    Persistence for mention searches and the pages they found.
    """

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create_search(self, search: MentionSearch) -> MentionSearch:
        self.session.add(search)
        await self.session.commit()
        await self.session.refresh(search)
        return search

    async def get_search(self, search_id: UUID) -> Optional[MentionSearch]:
        return await self.session.get(MentionSearch, search_id)

    async def list_searches(self, limit: int = 20) -> List[MentionSearch]:
        result = await self.session.execute(
            select(MentionSearch).order_by(MentionSearch.created_at.desc()).limit(limit)
        )
        return list(result.scalars().all())

    async def update_search(self, search_id: UUID, **values) -> None:
        await self.session.execute(update(MentionSearch).where(MentionSearch.id == search_id).values(**values))
        await self.session.commit()

    async def add_mentions(self, mentions: List[Mention]) -> None:
        self.session.add_all(mentions)
        await self.session.commit()

    async def list_mentions(self, search_id: UUID) -> List[Mention]:
        """Pages that mention the term (confirmed first, then most mentions)."""
        result = await self.session.execute(
            select(Mention)
            .where(
                Mention.search_id == search_id,
                Mention.status.in_([MentionStatus.CONFIRMED.value, MentionStatus.PREVIEW.value]),
            )
            .order_by(Mention.status, Mention.mention_count.desc(), Mention.url)
        )
        return list(result.scalars().all())

    async def counts(self, search_id: UUID) -> Tuple[int, int, int]:
        """(pages checked, sites confirmed, sites known only from a search preview)"""
        checked = (await self.session.execute(
            select(func.count()).select_from(Mention).where(Mention.search_id == search_id)
        )).scalar_one()
        rows = (await self.session.execute(
            select(Mention.site, Mention.status).where(Mention.search_id == search_id).distinct()
        )).all()
        by_status: Dict[str, set] = {}
        for site, status in rows:
            by_status.setdefault(status, set()).add(site)
        confirmed = by_status.get(MentionStatus.CONFIRMED.value, set())
        preview = by_status.get(MentionStatus.PREVIEW.value, set()) - confirmed
        return checked, len(confirmed), len(preview)

    async def fail_interrupted_searches(self) -> int:
        """Searches still RUNNING at startup were cut off when the previous server stopped."""
        result = await self.session.execute(
            update(MentionSearch)
            .where(MentionSearch.state == MentionSearchState.RUNNING.value)
            .values(
                state=MentionSearchState.FAILED.value,
                error="The server stopped while this search was running.",
                finished_at=get_utc_now(),
            )
        )
        await self.session.commit()
        return result.rowcount or 0
