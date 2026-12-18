from uuid import UUID
from typing import Optional
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select
from app.models.answer import ResearchAnswer


class AnswerRepository:
    """
    Repository class providing access to ResearchAnswer persistence storage.
    """

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, answer: ResearchAnswer) -> ResearchAnswer:
        """
        Persist a synthesized answer.
        """
        self.session.add(answer)
        await self.session.commit()
        await self.session.refresh(answer)
        return answer

    async def get_latest_by_session(self, session_id: UUID) -> Optional[ResearchAnswer]:
        """
        Retrieve the most recent answer synthesized for a research session.
        """
        statement = (
            select(ResearchAnswer)
            .where(ResearchAnswer.session_id == session_id)
            .order_by(ResearchAnswer.created_at.desc())
            .limit(1)
        )
        result = await self.session.execute(statement)
        return result.scalars().first()
