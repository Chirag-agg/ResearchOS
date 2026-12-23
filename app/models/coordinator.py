from uuid import UUID
from typing import List, Literal, Optional
from pydantic import field_validator
from sqlmodel import SQLModel, Field
from app.models.claim import ClaimRead


class ResearchRunResult(SQLModel):
    """
    Response DTO containing summary stats and top claims from a research pipeline run.
    """
    session_id: UUID
    question: str
    queries_generated: int
    results_found: int
    pages_fetched: int
    claims_extracted: int
    claims_supported: int
    claims_weak_support: int
    claims_unsupported: int
    top_claims: List[ClaimRead]


class IterativeResearchRequest(SQLModel):
    """
    Request DTO payload to trigger iterative loop research.
    """
    question: str = Field(min_length=3, max_length=2000)
    max_rounds: Optional[int] = Field(default=None, ge=1, le=10)
    confidence_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    session_id: Optional[UUID] = None
    # "pipeline" runs fixed steps each round; "agent" decides for itself what to search next
    engine: Literal["pipeline", "agent"] = "pipeline"

    @field_validator("question")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        value = " ".join(value.split())
        if len(value) < 3:
            raise ValueError("question must contain at least 3 non-space characters")
        return value



class IterativeResearchRoundMetrics(SQLModel):
    """
    DTO wrapping summary metrics for a single loop round.
    """
    round_number: int
    queries_generated: int
    results_found: int
    pages_fetched: int
    concepts_added: int
    coverage_score: float
    confidence_score: float
    knowledge_growth: int


class IterativeResearchRunResult(SQLModel):
    """
    Response DTO containing overall synthesis stats and loop round metrics.
    """
    session_id: UUID
    question: str
    rounds_executed: int
    final_coverage_score: float
    final_confidence_score: float
    total_concepts: int
    # "threshold_reached", "max_rounds_reached", "no_more_queries", "no_new_sources", "analysis_failed"
    stopped_reason: str
    round_metrics: List[IterativeResearchRoundMetrics]
    sub_questions: List[str] = []
    answer_id: Optional[UUID] = None
    answer_markdown: Optional[str] = None


class IterativeResearchLaunchResponse(SQLModel):
    """
    Response DTO returned when the iterative pipeline is launched in the background.
    """
    session_id: UUID
    question: str
    status: str = "running"
