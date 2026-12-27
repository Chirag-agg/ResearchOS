import asyncio
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse
from uuid import UUID

from app.core.config import settings
from app.models.answer import ResearchAnswer
from app.models.claim import ExtractedClaim
from app.models.coordinator import (
    IterativeResearchRoundMetrics,
    IterativeResearchRunResult,
)
from app.models.event import EventType
from app.models.fetched_page import FetchedPage
from app.models.page_knowledge import PageKnowledge
from app.models.search import SearchResult
from app.models.session import SessionStatus
from app.models.telemetry import TelemetryStage, TelemetryEventType
from app.models.validation import ClaimValidation, ValidationStatus
from app.services.answer_synthesizer import AnswerSynthesizer
from app.utils.embeddings import keep_distinct
from app.utils.text_ranking import tokens as text_tokens


@dataclass
class ValidatedClaim:
    claim_text: str
    evidence_snippet: str
    confidence_score: float
    support_score: float
    validation_status: str
    reason: str
    page_id: UUID
    chunk_index: int
    chunk_hash: str
    # How many sites make this point, when that was counted
    sites: int = 1


logger = logging.getLogger(__name__)



class IterativeCoordinatorError(Exception):
    """Base exception for IterativeResearchCoordinator failures."""
    pass


def _jaccard(a: Set[str], b: Set[str]) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


def _claim_hash(claim_text: str) -> str:
    normalized = " ".join(claim_text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class IterativeResearchCoordinator:
    """
    Orchestration service that coordinates the multi-round iterative research loop.

    Each round searches, fetches new pages, extracts and validates claims, analyses pages,
    updates the knowledge graph, grades the planned sub-questions against the evidence and
    plans follow-up queries for whatever is still unanswered. The loop stops when enough
    sub-questions are answered, when no new queries or sources turn up, or after max rounds.
    A cited answer is then synthesized from the most relevant passages of every fetched page.
    """

    def __init__(
        self,
        llm_service,
        retrieval_pipeline,
        page_understanding_service,
        knowledge_builder_service,
        gap_discovery_service,
        research_planner_service,
        event_bus,
        session_repo,
        query_repo,
        search_result_repo,
        fetched_page_repo,
        page_knowledge_repo,
        knowledge_repo,
        gap_repo,
        followup_repo,
        claim_extractor,
        claim_validator,
        strategy_service=None,
        strategy_repo=None,
        claim_repo=None,
        validation_repo=None,
        telemetry=None,
        answer_synthesizer: Optional[AnswerSynthesizer] = None,
        answer_repo=None,
    ):
        self.llm_service = llm_service
        self.retrieval_pipeline = retrieval_pipeline
        self.page_understanding_service = page_understanding_service
        self.knowledge_builder_service = knowledge_builder_service
        self.gap_discovery_service = gap_discovery_service
        self.research_planner_service = research_planner_service
        self.event_bus = event_bus
        self.session_repo = session_repo
        self.query_repo = query_repo
        self.search_result_repo = search_result_repo
        self.fetched_page_repo = fetched_page_repo
        self.page_knowledge_repo = page_knowledge_repo
        self.knowledge_repo = knowledge_repo
        self.gap_repo = gap_repo
        self.followup_repo = followup_repo
        self.claim_extractor = claim_extractor
        self.claim_validator = claim_validator
        self.strategy_service = strategy_service
        self.strategy_repo = strategy_repo
        self.claim_repo = claim_repo
        self.validation_repo = validation_repo
        self.telemetry = telemetry
        self.answer_repo = answer_repo
        if answer_synthesizer is None:
            pair_scorer = getattr(retrieval_pipeline, "score_pairs", None)
            answer_synthesizer = AnswerSynthesizer(llm_service, pair_scorer=pair_scorer)
        self.answer_synthesizer = answer_synthesizer
        self.accumulated_validated_claims: List[ValidatedClaim] = []
        self.pipeline_pools = []
        self.sub_questions: List[str] = []
        self.question: str = ""

    async def _flush_llm_metrics(self, service, session_id, stage, research_round=None):
        """Drain last_llm_metrics from a service and record each via telemetry."""
        if not hasattr(service, 'last_llm_metrics'):
            return
        metrics_list = service.last_llm_metrics[:]
        service.last_llm_metrics.clear()
        if not self.telemetry:
            return
        for m in metrics_list:
            await self.telemetry.track_llm_call(
                session_id=session_id,
                stage=stage,
                llm_metrics=m,
                research_round=research_round,
            )

    async def run_iterative_research(
        self,
        question: str,
        max_rounds: int = None,
        confidence_threshold: float = None,
        session_id=None
    ) -> IterativeResearchRunResult:
        """
        Runs the iterative research loop for the given question.
        """
        # Resolve configurations
        if max_rounds is None:
            max_rounds = settings.MAX_RESEARCH_ROUNDS
        if confidence_threshold is None:
            confidence_threshold = settings.CONFIDENCE_THRESHOLD

        # 1. Resolve Session
        if session_id is None:
            session = await self.session_repo.create_session(question=question)
            session_id = session.id
        else:
            session = await self.session_repo.get_session(session_id)
            if not session:
                session = await self.session_repo.create_session(question=question)
                session_id = session.id

        await self.event_bus.publish(
            EventType.SESSION_CREATED, session_id,
            {"question": question},
        )
        await self.event_bus.publish(
            EventType.RESEARCH_STARTED, session_id,
            {"question": question},
        )

        # Update status to RUNNING
        await self.session_repo.update_status(session_id, SessionStatus.RUNNING)

        # Telemetry: Session start
        t_session = None
        if self.telemetry:
            t_session = await self.telemetry.track_start(
                session_id, TelemetryStage.SESSION,
                message=f"Iterative research started: {question}"
            )

        # Per-run state
        self.question = question
        self._seen_claim_terms: List[Set[str]] = []
        self._claim_texts: List[str] = []
        self.accumulated_validated_claims = []
        self.pipeline_pools = []
        self.sub_questions = []
        all_pages: List[FetchedPage] = []
        attempted_urls: Set[str] = set()
        executed_queries: Set[str] = set()
        seen_claim_hashes: Set[str] = set()
        pending_queries: List[str] = []
        sub_question_status: List[Dict[str, str]] = []

        # LLM requests in flight at once (Ollama queues anything beyond OLLAMA_NUM_PARALLEL)
        llm_slots = asyncio.Semaphore(max(1, settings.LLM_CONCURRENCY))

        # Consult strategy memory to adapt search
        adapted_instructions = None
        if self.strategy_service and self.strategy_repo:
            try:
                adaptation = await self.strategy_service.consult_and_adapt(
                    question=question,
                    strategy_repo=self.strategy_repo,
                    event_bus=self.event_bus,
                    session_id=session_id
                )
                adapted_instructions = adaptation.get("adapted_instructions")
                await self._flush_llm_metrics(
                    self.strategy_service, session_id, TelemetryStage.SESSION
                )
            except Exception as e:
                logger.warning(f"Strategy consultation failed: {e}")

        round_metrics: List[IterativeResearchRoundMetrics] = []
        stopped_reason = "max_rounds_reached"
        final_confidence = 0.0
        final_coverage = 0.0

        try:
            for round_idx in range(max_rounds):
                if self.telemetry:
                    await self.telemetry.track_progress(
                        session_id, TelemetryStage.SESSION,
                        message=f"Round {round_idx + 1}/{max_rounds} started",
                        research_round=round_idx,
                    )

                # Fetch node count before starting the round to measure growth
                nodes_before = await self.knowledge_repo.get_nodes_by_session(session_id)
                node_count_before = len(nodes_before)

                # ---- Step 1: Resolve search queries ----
                t_qgen = None
                if self.telemetry:
                    t_qgen = await self.telemetry.track_start(
                        session_id, TelemetryStage.QUERY_GENERATION,
                        message=f"Round {round_idx}: generating queries",
                        research_round=round_idx,
                    )

                if round_idx == 0:
                    try:
                        research_plan = await self.llm_service.plan_queries(
                            question, adapted_instructions=adapted_instructions
                        )
                    except Exception as e:
                        if self.telemetry and t_qgen:
                            await self.telemetry.track_failed(session_id, TelemetryStage.QUERY_GENERATION, t_qgen, str(e), research_round=round_idx)
                        raise IterativeCoordinatorError(f"Query generation step failed in round 0: {e}")
                    await self._flush_llm_metrics(self.llm_service, session_id, TelemetryStage.QUERY_GENERATION, round_idx)

                    current_queries = list(research_plan.queries)
                    self.sub_questions = list(getattr(research_plan, "sub_questions", []) or [])

                    if self.telemetry:
                        await self.telemetry.track_url_event(
                            session_id, TelemetryEventType.RESEARCH_PLAN_GENERATED, "plan",
                            message=(
                                f"Intents: {len(research_plan.intents)} | Entities: {len(research_plan.entities)} | "
                                f"Sub-questions: {len(self.sub_questions)} | Confidence: {research_plan.confidence:.2f}"
                            ),
                            metadata={
                                "intents": [i.value for i in research_plan.intents],
                                "entities": research_plan.entities,
                                "sub_questions": self.sub_questions,
                                "timeframe": research_plan.timeframe,
                                "confidence": research_plan.confidence,
                                "generated_queries_count": len(current_queries)
                            }
                        )
                        covered_entities = sum(
                            1 for e in research_plan.entities
                            if any(e.lower() in q.lower() for q in current_queries)
                        )
                        entity_coverage = covered_entities / len(research_plan.entities) if research_plan.entities else 1.0
                        await self.telemetry.track_url_event(
                            session_id, TelemetryEventType.RESEARCH_PLAN_COVERAGE, "coverage",
                            message=f"Entity Coverage: {entity_coverage:.0%}",
                            metadata={"entity_coverage": entity_coverage}
                        )
                else:
                    # Follow-up queries planned at the end of the previous round, minus repeats
                    current_queries = []
                    for q in pending_queries:
                        key = q.strip().lower()
                        if key and key not in executed_queries and q.strip() not in current_queries:
                            current_queries.append(q.strip())

                if not current_queries:
                    logger.info("No new queries to search in this round. Stopping.")
                    stopped_reason = "no_more_queries"
                    if self.telemetry and t_qgen:
                        await self.telemetry.track_end(
                            session_id, TelemetryStage.QUERY_GENERATION, t_qgen,
                            message=f"Round {round_idx}: no new queries", research_round=round_idx,
                        )
                    break

                executed_queries.update(q.lower() for q in current_queries)

                if self.telemetry and t_qgen:
                    await self.telemetry.track_end(
                        session_id, TelemetryStage.QUERY_GENERATION, t_qgen,
                        message=f"Round {round_idx}: {len(current_queries)} queries",
                        research_round=round_idx,
                    )

                await self.event_bus.publish(
                    EventType.RESEARCH_ROUND_STARTED,
                    session_id=session_id,
                    payload={"round": round_idx, "queries": current_queries}
                )

                # Persist queries as GeneratedQuery records
                query_records = []
                for query_text in current_queries:
                    q_rec = await self.query_repo.create_query(session_id=session_id, query_text=query_text)
                    query_records.append(q_rec)
                query_text_to_id = {q.query_text: q.id for q in query_records}

                # ---- Step 2: Retrieve and fetch ----
                t_search = None
                if self.telemetry:
                    t_search = await self.telemetry.track_start(
                        session_id, TelemetryStage.SEARCH,
                        message=f"Round {round_idx}: executing retrieval pipeline for {len(query_records)} queries",
                        research_round=round_idx,
                    )

                pipeline_result = await self.retrieval_pipeline.retrieve_and_fetch(
                    current_queries,
                    session_id=session_id,
                    telemetry=self.telemetry,
                    question=question,
                    exclude_urls=set(attempted_urls),
                )
                self.pipeline_pools.append(pipeline_result.pool)
                selected_candidates = pipeline_result.candidates
                attempted_urls.update(c.url for c in selected_candidates)

                # Map candidates to SearchResult rows for provenance
                search_results_db = []
                search_result_by_url: Dict[str, SearchResult] = {}
                for c in selected_candidates:
                    sr = SearchResult(
                        query_id=query_text_to_id.get(c.generated_query, query_records[0].id),
                        title=c.title,
                        url=c.url,
                        snippet=c.snippet,
                        engine=c.source,
                        score=c.final_score
                    )
                    search_results_db.append(sr)
                    search_result_by_url[c.url] = sr
                await self.search_result_repo.create_many(search_results_db)

                # Link each fetched page to the candidate it came from (matched by URL, since
                # failed fetches are dropped and the two lists are not aligned)
                candidate_by_url = {c.url: c for c in selected_candidates}
                rank_by_url = {c.url: idx + 1 for idx, c in enumerate(selected_candidates)}
                fetched_pages_db: List[FetchedPage] = []
                page_query_ids: Dict[UUID, UUID] = {}
                for fp in pipeline_result.fetched_pages:
                    c = candidate_by_url.get(fp.url)
                    sr = search_result_by_url.get(fp.url)
                    if c is None or sr is None:
                        logger.warning(f"Fetched page {fp.url} has no matching candidate; skipping")
                        continue
                    fp.search_result_id = sr.id
                    page_query_ids[fp.id] = sr.query_id

                    provenance_metadata = {
                        "connector": c.connector,
                        "source": c.source,
                        "generated_query": c.generated_query,
                        "candidate_rank": rank_by_url[fp.url],
                        "scores": c.scores,
                        "final_score": c.final_score
                    }
                    existing_meta = {}
                    if fp.metadata_:
                        try:
                            existing_meta = json.loads(fp.metadata_) or {}
                        except (TypeError, ValueError):
                            existing_meta = {}
                    existing_meta.update(provenance_metadata)
                    fp.metadata_ = json.dumps(existing_meta)
                    fetched_pages_db.append(fp)

                await self.fetched_page_repo.create_many(fetched_pages_db)

                await self.event_bus.publish(
                    EventType.FETCH_COMPLETED,
                    session_id=session_id,
                    payload={"fetched_count": len(fetched_pages_db)}
                )

                successful_pages = [fp for fp in fetched_pages_db if fp.fetch_status == "success"]
                all_pages.extend(successful_pages)

                if self.telemetry and t_search:
                    await self.telemetry.track_end(
                        session_id, TelemetryStage.SEARCH, t_search,
                        message=(
                            f"Round {round_idx}: fetched {len(successful_pages)} pages "
                            f"from {len(selected_candidates)} attempted candidates"
                        ),
                        research_round=round_idx,
                    )

                if not successful_pages:
                    logger.info(f"Round {round_idx} produced no new pages. Stopping.")
                    stopped_reason = "no_new_sources"
                    break

                # Most relevant pages first for the expensive per-page LLM stages (extraction quality
                # is a coarse word-count bucket, so it only breaks ties)
                analysis_pages = sorted(
                    successful_pages,
                    key=lambda p: (
                        candidate_by_url[p.url].final_score if p.url in candidate_by_url else 0.0,
                        p.extraction_quality_score or 0.0,
                    ),
                    reverse=True,
                )[:settings.MAX_CLAIM_EXTRACTION_PAGES]

                # ---- Step 3: Extract and validate claims ----
                validated_claims = await self._extract_and_validate_claims(
                    session_id, question, analysis_pages, page_query_ids, seen_claim_hashes,
                    llm_slots, round_idx,
                )
                self.accumulated_validated_claims.extend(validated_claims)

                # ---- Step 4: Analyze pages (PageKnowledge) ----
                round_knowledges = await self._analyze_pages(session_id, analysis_pages, llm_slots, round_idx)
                await self.page_knowledge_repo.create_many(round_knowledges)

                await self.event_bus.publish(
                    EventType.PAGE_ANALYSIS_COMPLETED,
                    session_id=session_id,
                    payload={"pages_analyzed": len(round_knowledges)}
                )

                # ---- Step 5: Update the knowledge graph ----
                persisted_nodes, persisted_edges = await self._update_knowledge_graph(session_id, round_idx)

                # ---- Step 6: Grade coverage and find gaps ----
                discovery_result = await self._discover_gaps(
                    session_id, question, persisted_nodes, persisted_edges, round_idx
                )
                if discovery_result is None:
                    stopped_reason = "analysis_failed"
                    break

                await self.gap_repo.clear_session_gaps(session_id)
                persisted_gaps = await self.gap_repo.create_many(discovery_result["gaps"])
                sub_question_status = discovery_result.get("sub_question_status") or []

                known_count = len(discovery_result["known_topics"])
                missing_count = len(discovery_result["missing_topics"])
                topic_coverage = known_count / (known_count + missing_count) if (known_count + missing_count) else 0.0
                coverage = discovery_result.get("coverage", topic_coverage)
                confidence = discovery_result["confidence"]
                growth = len(persisted_nodes) - node_count_before
                final_confidence = confidence
                final_coverage = coverage

                round_metrics.append(IterativeResearchRoundMetrics(
                    round_number=round_idx,
                    queries_generated=len(current_queries),
                    results_found=len(selected_candidates),
                    pages_fetched=len(successful_pages),
                    concepts_added=len(persisted_nodes),
                    coverage_score=coverage,
                    confidence_score=confidence,
                    knowledge_growth=growth
                ))

                if self.telemetry:
                    await self.telemetry.track_metric(
                        session_id, TelemetryStage.SESSION,
                        message=f"Round {round_idx + 1} completed: coverage={round(coverage, 2)}, confidence={round(confidence, 2)}",
                        research_round=round_idx,
                        metadata={
                            "round": round_idx,
                            "coverage": coverage,
                            "confidence": confidence,
                            "knowledge_growth": growth,
                            "sub_question_status": sub_question_status,
                        }
                    )

                await self.event_bus.publish(
                    EventType.RESEARCH_ROUND_COMPLETED,
                    session_id=session_id,
                    payload={
                        "round": round_idx,
                        "coverage_score": coverage,
                        "confidence_score": confidence,
                        "knowledge_growth": growth,
                    }
                )

                # Stop once enough of the planned sub-questions are answered, but not before the
                # minimum number of rounds: a self-graded first round is optimistic, and a follow-up
                # round on what is still partial or missing is what makes the research deep
                if coverage >= confidence_threshold and round_idx + 1 >= min(settings.MIN_RESEARCH_ROUNDS, max_rounds):
                    stopped_reason = "threshold_reached"
                    break

                # ---- Step 7: Plan follow-up queries for the next round ----
                if round_idx + 1 < max_rounds:
                    planned = await self._plan_followups(
                        session_id, question, persisted_nodes, persisted_edges, persisted_gaps,
                        adapted_instructions, round_idx,
                    )
                    # Sub-questions still unanswered are the most direct follow-up searches
                    open_sub_questions = [
                        item["sub_question"] for item in sub_question_status if item.get("status") != "answered"
                    ]
                    # Gap analysis tends to propose tangents (other industries, biases, robustness) that
                    # the question never asked about; keep only follow-ups that serve an open
                    # sub-question, or the question itself when every sub-question is answered
                    planned = await self._on_topic_followups(planned, open_sub_questions or [question])
                    # Open sub-questions first; planned follow-ups only fill the remaining slots
                    pending_queries = (open_sub_questions + planned)[:settings.MAX_FOLLOWUP_QUERIES]

            # ---- Final: synthesize the cited answer ----
            answer_record = await self._synthesize_answer(
                session_id, question, all_pages, sub_question_status, final_coverage
            )

            await self.session_repo.update_status(session_id, SessionStatus.COMPLETED)

            # Learn from this session's strategy outcomes
            if self.strategy_service and self.strategy_repo:
                try:
                    await self.strategy_service.learn_strategy(
                        session_id=session_id,
                        question=question,
                        session_repo=self.session_repo,
                        query_repo=self.query_repo,
                        search_result_repo=self.search_result_repo,
                        fetched_page_repo=self.fetched_page_repo,
                        claim_repo=self.claim_repo,
                        validation_repo=self.validation_repo,
                        knowledge_repo=self.knowledge_repo,
                        strategy_repo=self.strategy_repo,
                        event_bus=self.event_bus
                    )
                    await self._flush_llm_metrics(
                        self.strategy_service, session_id, TelemetryStage.SESSION
                    )
                except Exception as e:
                    # Strategy memory is an optimisation; the research result is already saved
                    logger.error(f"Failed to learn strategy for session {session_id}: {e}", exc_info=True)
                    if self.telemetry:
                        await self.telemetry.track_progress(
                            session_id, TelemetryStage.SESSION,
                            message=f"Strategy learning skipped: {e}"
                        )

            if self.telemetry and t_session:
                await self.telemetry.track_end(
                    session_id, TelemetryStage.SESSION, t_session,
                    message=f"Iterative research completed: {len(round_metrics)} rounds, coverage={round(final_coverage, 2)}",
                    metadata={
                        "rounds": len(round_metrics),
                        "final_confidence": final_confidence,
                        "final_coverage": final_coverage,
                        "stopped_reason": stopped_reason,
                        "pages": len(all_pages),
                        "validated_claims": len(self.accumulated_validated_claims),
                    }
                )

            await self.event_bus.publish(
                EventType.RESEARCH_STOPPED,
                session_id=session_id,
                payload={
                    "reason": stopped_reason,
                    "final_confidence": final_confidence,
                    "final_coverage": final_coverage,
                }
            )
            await self.event_bus.publish(
                EventType.SESSION_COMPLETED,
                session_id=session_id,
                payload={"result": "iterative_research_completed"}
            )

            total_nodes = await self.knowledge_repo.get_nodes_by_session(session_id)

            return IterativeResearchRunResult(
                session_id=session_id,
                question=question,
                rounds_executed=len(round_metrics),
                final_coverage_score=final_coverage,
                final_confidence_score=final_confidence,
                total_concepts=len(total_nodes),
                stopped_reason=stopped_reason,
                round_metrics=round_metrics,
                sub_questions=self.sub_questions,
                answer_id=answer_record.id if answer_record else None,
                answer_markdown=answer_record.answer_markdown if answer_record else None,
            )

        except Exception as e:
            logger.error(f"Iterative research pipeline for session {session_id} failed: {e}", exc_info=True)
            try:
                await self.session_repo.session.rollback()
            except Exception:
                pass
            await self.session_repo.update_status(session_id, SessionStatus.FAILED)

            if self.telemetry and t_session:
                await self.telemetry.track_failed(session_id, TelemetryStage.SESSION, t_session, str(e))

            await self.event_bus.publish(
                EventType.RESEARCH_FAILED,
                session_id=session_id,
                payload={"error": str(e)}
            )
            await self.event_bus.publish(
                EventType.SESSION_FAILED,
                session_id=session_id,
                payload={"error": str(e), "phase": "iterative_research_run"}
            )
            raise IterativeCoordinatorError(f"Iterative research execution failed: {e}")

    # ------------------------------------------------------------------
    # Round stages
    # ------------------------------------------------------------------

    async def _on_topic_followups(self, queries: List[str], targets: List[str]) -> List[str]:
        """
        Keep the follow-up queries that help answer at least one target (an open sub-question, or
        the question itself). The model judges by index only, a narrow task small models handle far
        better than the open-ended gap analysis that proposed the queries. Keeps every query if
        the check fails.
        """
        if not queries or not targets:
            return queries
        target_list = "\n".join(f"- {t}" for t in targets)
        query_list = "\n".join(f"[{i}] {q}" for i, q in enumerate(queries))
        prompt = (
            f"Research question: {self.question}\n\n"
            f"Questions still to answer:\n{target_list}\n\n"
            f"Candidate web searches:\n{query_list}\n\n"
            "Which searches would directly help answer the questions still to answer? Exclude searches "
            "about other topics, other industries or domains, applications, biases, robustness or the future "
            "unless a question above asks about them.\n\n"
            'Respond ONLY with JSON: {"keep": [indices]}\n'
        )
        schema = {
            "type": "object",
            "properties": {"keep": {"type": "array", "maxItems": len(queries), "items": {"type": "integer"}}},
            "required": ["keep"],
        }
        try:
            raw = await self.llm_service.generate_response(prompt, schema=schema, stage="followup_filter", max_tokens=80)
            keep = {i for i in json.loads(raw).get("keep", []) if isinstance(i, int) and 0 <= i < len(queries)}
        except Exception as e:
            logger.warning(f"Follow-up relevance check failed, keeping all follow-ups: {e}")
            return queries
        for i, query in enumerate(queries):
            if i not in keep:
                logger.info(f"Dropping off-topic follow-up query: {query!r}")
        return [q for i, q in enumerate(queries) if i in keep]

    def _focus_text(self, question: str) -> str:
        """Text used to pick the relevant parts of long pages: the question plus its sub-questions."""
        return " ".join([question] + list(self.sub_questions))

    async def _extract_and_validate_claims(
        self,
        session_id: UUID,
        question: str,
        pages: List[FetchedPage],
        page_query_ids: Dict[UUID, UUID],
        seen_claim_hashes: Set[str],
        llm_slots: asyncio.Semaphore,
        round_idx: int,
    ) -> List[ValidatedClaim]:
        """
        Extract claims from each page and validate them against their evidence, running
        LLM calls concurrently. Supported claims are persisted and returned.
        """
        await self.event_bus.publish(
            EventType.CLAIM_EXTRACTION_STARTED,
            session_id=session_id,
            payload={"page_count": len(pages)}
        )
        t_extract = None
        if self.telemetry:
            t_extract = await self.telemetry.track_start(
                session_id, TelemetryStage.CLAIM_EXTRACTION,
                message=f"Round {round_idx}: extracting claims from {len(pages)} pages",
                research_round=round_idx,
            )

        pages_done = 0

        async def _extract(page: FetchedPage):
            nonlocal pages_done
            found: List[Any] = []
            try:
                async with llm_slots:
                    found = await self.claim_extractor.extract_claims(
                        page_content=page.content,
                        source_url=page.url,
                        research_question=question,
                        max_chunks=settings.CLAIM_CHUNKS_PER_PAGE,
                        focus=self._focus_text(question),
                    )
                return found
            finally:
                pages_done += 1
                if self.telemetry:
                    await self.telemetry.track_progress(
                        session_id, TelemetryStage.CLAIM_EXTRACTION,
                        message=f"Page {pages_done}/{len(pages)}: {len(found)} claims found",
                        research_round=round_idx,
                        url=page.url,
                        page_id=str(page.id),
                        metadata={"claims_found": len(found)},
                    )

        extraction_results = await asyncio.gather(*(_extract(p) for p in pages), return_exceptions=True)

        # (candidate, chunk_index, chunk_hash, page), deduplicated across the whole session
        extracted: List[Tuple[Any, int, str, FetchedPage]] = []
        for page, result in zip(pages, extraction_results):
            if isinstance(result, Exception):
                logger.warning(f"Claim extraction failed for page {page.url}: {result}")
                continue
            for candidate, chunk_index, chunk_hash in result:
                h = _claim_hash(candidate.claim_text)
                if h in seen_claim_hashes:
                    continue
                # Pages repeat the same facts in different words; keep one phrasing of each
                terms = set(text_tokens(candidate.claim_text))
                if any(_jaccard(terms, seen) >= 0.6 for seen in self._seen_claim_terms):
                    continue
                seen_claim_hashes.add(h)
                self._seen_claim_terms.append(terms)
                extracted.append((candidate, chunk_index, chunk_hash, page))

        # Paraphrased repeats of claims already collected cost a validation call each and crowd
        # later prompts; drop them (same meaning and same numbers) before validating
        if extracted:
            keep = await asyncio.to_thread(
                keep_distinct,
                [item[0].claim_text for item in extracted],
                self._claim_texts,
                0.9,
                0.9,
            )
            if keep is not None:
                if len(keep) < len(extracted):
                    logger.info(f"Dropped {len(extracted) - len(keep)} paraphrased duplicate claims")
                extracted = [extracted[i] for i in keep]
            self._claim_texts.extend(item[0].claim_text for item in extracted)

        await self._flush_llm_metrics(self.claim_extractor, session_id, TelemetryStage.CLAIM_EXTRACTION, round_idx)
        if self.telemetry and t_extract:
            await self.telemetry.track_end(
                session_id, TelemetryStage.CLAIM_EXTRACTION, t_extract,
                message=f"Round {round_idx}: extracted {len(extracted)} new claims",
                research_round=round_idx,
            )

        t_validate = None
        if self.telemetry:
            t_validate = await self.telemetry.track_start(
                session_id, TelemetryStage.VALIDATION,
                message=f"Round {round_idx}: validating {len(extracted)} claims",
                research_round=round_idx,
            )
        validation_start = time.perf_counter()

        # Several claims per LLM call; one call per claim dominated run time on small GPUs
        try:
            validation_results = await self.claim_validator.validate_claims_batch(
                [(item[0].claim_text, item[0].evidence_snippet) for item in extracted]
            )
        except Exception as e:
            logger.warning(f"Claim validation failed for round {round_idx}: {e}")
            validation_results = [e] * len(extracted)

        validated: List[ValidatedClaim] = []
        claim_rows: List[ExtractedClaim] = []
        validation_rows: List[ClaimValidation] = []
        counts = {"SUPPORTED": 0, "WEAK_SUPPORT": 0, "UNSUPPORTED": 0}
        for (candidate, chunk_index, chunk_hash, page), result in zip(extracted, validation_results):
            if isinstance(result, Exception):
                logger.warning(f"Claim validation failed for claim {candidate.claim_text[:50]}: {result}")
                counts["UNSUPPORTED"] += 1
                continue
            status = result["validation_status"]
            counts[status] = counts.get(status, 0) + 1

            claim_row = ExtractedClaim(
                page_id=page.id,
                session_id=session_id,
                query_id=page_query_ids[page.id],
                claim_text=candidate.claim_text,
                claim_hash=_claim_hash(candidate.claim_text),
                evidence_snippet=candidate.evidence_snippet,
                confidence_score=candidate.confidence_score,
                source_url=page.url,
                source_domain=urlparse(page.url).netloc,
                source_chunk_index=chunk_index,
                source_chunk_hash=chunk_hash,
            )
            claim_rows.append(claim_row)
            validation_rows.append(ClaimValidation(
                claim_id=claim_row.id,
                support_score=result["support_score"],
                validation_status=ValidationStatus(status),
                reason=result["reason"],
            ))

            if status == "UNSUPPORTED":
                continue
            validated.append(ValidatedClaim(
                claim_text=candidate.claim_text,
                evidence_snippet=candidate.evidence_snippet,
                confidence_score=candidate.confidence_score,
                support_score=result["support_score"],
                validation_status=status,
                reason=result["reason"],
                page_id=page.id,
                chunk_index=chunk_index,
                chunk_hash=chunk_hash,
            ))

        if self.claim_repo is not None and claim_rows:
            await self.claim_repo.create_many(claim_rows)
            if self.validation_repo is not None:
                await self.validation_repo.create_many(validation_rows)

        await self._flush_llm_metrics(self.claim_validator, session_id, TelemetryStage.VALIDATION, round_idx)
        validation_elapsed = (time.perf_counter() - validation_start) * 1000
        if self.telemetry:
            if t_validate:
                await self.telemetry.track_end(
                    session_id, TelemetryStage.VALIDATION, t_validate,
                    message=f"Round {round_idx}: {len(validated)} claims supported",
                    research_round=round_idx,
                )
            await self.telemetry.track_metric(
                session_id, TelemetryStage.SESSION,
                message=(
                    f"Round {round_idx}: claims extracted={len(extracted)}, supported={counts['SUPPORTED']}, "
                    f"weak_support={counts['WEAK_SUPPORT']}, rejected={counts['UNSUPPORTED']}"
                ),
                research_round=round_idx,
                metadata={
                    "claims_extracted": len(extracted),
                    "claims_supported": counts["SUPPORTED"],
                    "claims_weak_support": counts["WEAK_SUPPORT"],
                    "claims_rejected": counts["UNSUPPORTED"],
                    "validation_duration_ms": round(validation_elapsed, 2)
                }
            )

        await self.event_bus.publish(
            EventType.CLAIM_EXTRACTION_COMPLETED,
            session_id=session_id,
            payload={
                "claims_extracted": len(extracted),
                "claims_supported": counts["SUPPORTED"],
                "claims_weak_support": counts["WEAK_SUPPORT"],
                "claims_rejected": counts["UNSUPPORTED"],
            }
        )
        return validated

    async def _analyze_pages(
        self,
        session_id: UUID,
        pages: List[FetchedPage],
        llm_slots: asyncio.Semaphore,
        round_idx: int,
    ) -> List[PageKnowledge]:
        """Summarize each page concurrently. A page that fails analysis is skipped."""
        t_analysis = None
        if self.telemetry:
            t_analysis = await self.telemetry.track_start(
                session_id, TelemetryStage.PAGE_ANALYSIS,
                message=f"Round {round_idx}: analyzing {len(pages)} pages",
                research_round=round_idx,
            )

        async def _analyze(page: FetchedPage):
            async with llm_slots:
                if self.telemetry:
                    await self.telemetry.track_url_event(
                        session_id, TelemetryEventType.URL_ANALYSIS_STARTED, page.url,
                        message=f"Analyzing: {page.url}",
                        research_round=round_idx,
                        page_id=str(page.id),
                    )
                started = time.perf_counter()
                result = await self.page_understanding_service.analyze_page(
                    page.content, focus=self._focus_text(self.question)
                )
                elapsed = (time.perf_counter() - started) * 1000
                if self.telemetry:
                    await self.telemetry.track_url_event(
                        session_id, TelemetryEventType.URL_ANALYSIS_COMPLETED, page.url,
                        message=f"Analyzed: {page.url} ({round(elapsed, 0)}ms)",
                        duration_ms=round(elapsed, 2),
                        research_round=round_idx,
                        page_id=str(page.id),
                        metadata={
                            "total_characters": len(page.content) if page.content else 0,
                            "importance_score": result.get("importance_score", 0),
                        }
                    )
                return result

        results = await asyncio.gather(*(_analyze(p) for p in pages), return_exceptions=True)
        await self._flush_llm_metrics(
            self.page_understanding_service, session_id, TelemetryStage.PAGE_ANALYSIS, round_idx
        )

        knowledges = []
        failures = 0
        for page, res in zip(pages, results):
            if isinstance(res, Exception):
                failures += 1
                logger.warning(f"Page analysis failed for {page.url}: {res}")
                continue
            knowledges.append(PageKnowledge(
                page_id=page.id,
                session_id=session_id,
                summary=res["summary"],
                key_points=json.dumps(res["key_points"]),
                main_topics=json.dumps(res["main_topics"]),
                entities=json.dumps(res["entities"]),
                importance_score=res["importance_score"],
            ))

        if self.telemetry and t_analysis:
            await self.telemetry.track_end(
                session_id, TelemetryStage.PAGE_ANALYSIS, t_analysis,
                message=f"Round {round_idx}: analyzed {len(knowledges)} pages ({failures} failed)",
                research_round=round_idx,
            )
        return knowledges

    async def _update_knowledge_graph(self, session_id: UUID, round_idx: int):
        """Rebuild the session graph; on failure keep the previous graph."""
        t_kb = None
        if self.telemetry:
            t_kb = await self.telemetry.track_start(
                session_id, TelemetryStage.KNOWLEDGE_BUILDING,
                message=f"Round {round_idx}: building knowledge graph",
                research_round=round_idx,
            )

        all_page_knowledges = await self.page_knowledge_repo.get_by_session(session_id)
        try:
            nodes_list, edges_list = await self.knowledge_builder_service.build_knowledge_graph(
                session_id, all_page_knowledges, self.accumulated_validated_claims,
                max_claims=settings.PROMPT_CLAIM_BUDGET,
            )
        except Exception as e:
            logger.warning(f"Knowledge graph update failed in round {round_idx}; keeping previous graph: {e}")
            if self.telemetry and t_kb:
                await self.telemetry.track_failed(session_id, TelemetryStage.KNOWLEDGE_BUILDING, t_kb,
                    # The full error, which can hold the model's whole reply, is in the server log
                    str(e).split(" Raw: ")[0][:300], research_round=round_idx)
            nodes = await self.knowledge_repo.get_nodes_by_session(session_id)
            edges = await self.knowledge_repo.get_edges_by_session(session_id)
            return nodes, edges

        await self._flush_llm_metrics(
            self.knowledge_builder_service, session_id, TelemetryStage.KNOWLEDGE_BUILDING, round_idx
        )

        await self.knowledge_repo.clear_session_graph(session_id)
        persisted_nodes = await self.knowledge_repo.create_nodes(nodes_list)
        persisted_edges = await self.knowledge_repo.create_edges(edges_list)

        if self.telemetry and t_kb:
            await self.telemetry.track_end(
                session_id, TelemetryStage.KNOWLEDGE_BUILDING, t_kb,
                message=f"Round {round_idx}: {len(persisted_nodes)} nodes, {len(persisted_edges)} edges",
                research_round=round_idx,
            )
        return persisted_nodes, persisted_edges

    async def _discover_gaps(self, session_id: UUID, question: str, nodes, edges, round_idx: int):
        """Grade sub-question coverage and list gaps. Returns None if the analysis failed."""
        t_gap = None
        if self.telemetry:
            t_gap = await self.telemetry.track_start(
                session_id, TelemetryStage.GAP_DISCOVERY,
                message=f"Round {round_idx}: discovering gaps",
                research_round=round_idx,
            )
        try:
            result = await self.gap_discovery_service.find_research_gaps(
                session_id=session_id,
                question=question,
                nodes=nodes,
                edges=edges,
                validated_claims=self.accumulated_validated_claims,
                sub_questions=self.sub_questions,
                max_claims=settings.PROMPT_CLAIM_BUDGET,
            )
        except Exception as e:
            logger.warning(f"Gap discovery failed in round {round_idx}: {e}")
            if self.telemetry and t_gap:
                await self.telemetry.track_failed(session_id, TelemetryStage.GAP_DISCOVERY, t_gap, str(e), research_round=round_idx)
            return None

        await self._flush_llm_metrics(
            self.gap_discovery_service, session_id, TelemetryStage.GAP_DISCOVERY, round_idx
        )
        if self.telemetry and t_gap:
            coverage = result.get("coverage", result["confidence"])
            await self.telemetry.track_end(
                session_id, TelemetryStage.GAP_DISCOVERY, t_gap,
                message=f"Round {round_idx}: {len(result['gaps'])} gaps, coverage={round(coverage, 2)}",
                research_round=round_idx,
            )
        return result

    async def _plan_followups(
        self, session_id: UUID, question: str, nodes, edges, gaps, adapted_instructions, round_idx: int
    ) -> List[str]:
        """Plan the next round's queries. Returns an empty list (ending the loop) on failure."""
        t_plan = None
        if self.telemetry:
            t_plan = await self.telemetry.track_start(
                session_id, TelemetryStage.PLANNING,
                message=f"Round {round_idx}: planning followup queries",
                research_round=round_idx,
            )
        kwargs = {}
        if adapted_instructions:
            kwargs["adapted_instructions"] = adapted_instructions
        try:
            followup_queries = await self.research_planner_service.generate_followup_queries(
                session_id=session_id,
                question=question,
                nodes=nodes,
                edges=edges,
                gaps=gaps,
                **kwargs,
            )
        except Exception as e:
            logger.warning(f"Follow-up planning failed in round {round_idx}: {e}")
            if self.telemetry and t_plan:
                await self.telemetry.track_failed(session_id, TelemetryStage.PLANNING, t_plan, str(e), research_round=round_idx)
            return []

        await self._flush_llm_metrics(
            self.research_planner_service, session_id, TelemetryStage.PLANNING, round_idx
        )
        await self.followup_repo.create_many(followup_queries)

        if self.telemetry and t_plan:
            await self.telemetry.track_end(
                session_id, TelemetryStage.PLANNING, t_plan,
                message=f"Round {round_idx}: {len(followup_queries)} followup queries planned",
                research_round=round_idx,
            )
        return [fq.query for fq in followup_queries]

    async def _synthesize_answer(
        self,
        session_id: UUID,
        question: str,
        pages: List[FetchedPage],
        sub_question_status: List[Dict[str, str]],
        coverage: float,
    ) -> Optional[ResearchAnswer]:
        """
        Write and persist the final cited answer. A failure here is recorded in telemetry
        but does not fail the session, since every intermediate result is already saved.
        """
        t_answer = None
        if self.telemetry:
            t_answer = await self.telemetry.track_start(
                session_id, TelemetryStage.REPORT_GENERATION,
                message=f"Writing answer from {len(pages)} sources",
            )
        try:
            result = await self.answer_synthesizer.synthesize(
                question=question,
                sub_questions=self.sub_questions,
                pages=pages,
                validated_claims=self.accumulated_validated_claims,
                sub_question_status=sub_question_status,
            )
        except Exception as e:
            logger.error(f"Answer synthesis failed for session {session_id}: {e}", exc_info=True)
            if self.telemetry and t_answer:
                await self.telemetry.track_failed(
                    session_id, TelemetryStage.REPORT_GENERATION, t_answer,
                    message=f"Answer synthesis failed: {e}",
                )
            return None
        finally:
            # The report may be written by a model of its own
            writer = getattr(self.answer_synthesizer, "llm_service", None) or self.llm_service
            await self._flush_llm_metrics(writer, session_id, TelemetryStage.REPORT_GENERATION)

        # The synthesizer re-grades the sub-questions against the written answer when it can
        sub_question_status = result.get("sub_question_status") or sub_question_status
        coverage = result.get("coverage", coverage)
        if not sub_question_status and self.sub_questions:
            sub_question_status = [{"sub_question": q, "status": "unanswered"} for q in self.sub_questions]

        record = ResearchAnswer(
            session_id=session_id,
            question=question,
            answer_markdown=result["answer_markdown"],
            citations_json=json.dumps(result["citations"]),
            sub_questions_json=json.dumps(sub_question_status),
            coverage=coverage,
            sources_considered=result["sources_considered"],
            model_name=getattr(self.llm_service, "model_name", "") or "",
        )
        if self.answer_repo is not None:
            try:
                record = await self.answer_repo.create(record)
            except Exception as e:
                # Keep the answer in the run result even if it cannot be stored
                logger.error(f"Failed to save answer for session {session_id}: {e}", exc_info=True)
                try:
                    await self.answer_repo.session.rollback()
                except Exception:
                    pass
                if self.telemetry:
                    await self.telemetry.track_progress(
                        session_id, TelemetryStage.REPORT_GENERATION,
                        message=f"Answer written but could not be saved: {e}",
                    )

        if self.telemetry and t_answer:
            await self.telemetry.track_end(
                session_id, TelemetryStage.REPORT_GENERATION, t_answer,
                message=f"Answer written with {len(result['citations'])} cited sources",
            )
        return record
