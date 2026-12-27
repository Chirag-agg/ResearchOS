import asyncio
import datetime
import logging
import math
import re
import threading
import time
import urllib.parse
import uuid
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Set

from pydantic import BaseModel

from app.core.config import settings
from app.models.search import SearchCandidate, CandidatePool, RetrievalDecision
from app.services.connectors.base import BaseConnector
from app.services.scraper import ScraperService
from app.services.credibility import CredibilityService
from app.models.fetched_page import FetchedPage
from app.models.telemetry import TelemetryEventType
from app.utils.recency import is_recency_sensitive
from app.utils.deduplication import canonicalize_url, get_simhash, is_near_duplicate

logger = logging.getLogger(__name__)

# Sites whose pages carry no extractable article text (video, social feeds, login walls)
NON_TEXT_DOMAINS = {
    "youtube.com", "youtu.be", "vimeo.com", "tiktok.com", "instagram.com",
    "facebook.com", "x.com", "twitter.com", "pinterest.com", "linkedin.com",
    "spotify.com", "soundcloud.com",
}

# Loaded cross-encoders, shared across runs (loading takes several seconds)
_ENCODER_CACHE: dict = {}
_ENCODER_LOCK = threading.Lock()

# Domains that repeatedly refused automated visits (domain -> (refusals, cooldown_until_ts))
_DOMAIN_COOLDOWN: Dict[str, tuple[int, float]] = {}
_COOLDOWN_FAILURE_THRESHOLD = 2


# How a refusal shows up in a failed fetch. Timeouts and lost connections are not refusals: they say
# more about this computer's connection than about the site.
_REFUSED_RE = re.compile(r"refused the visit|\b(?:401|403|429)\b")


def _refused(page: Any) -> bool:
    return bool(page is not None and page.fetch_status == "failed" and _REFUSED_RE.search(page.error_message or ""))


def _is_domain_cooling_down(url: str) -> bool:
    entry = _DOMAIN_COOLDOWN.get(_domain(url))
    if not entry:
        return False
    _, until = entry
    return time.time() < until


def _record_domain_outcome(url: str, success: bool) -> None:
    domain = _domain(url)
    if success:
        _DOMAIN_COOLDOWN.pop(domain, None)
        return
    count, _ = _DOMAIN_COOLDOWN.get(domain, (0, 0.0))
    count += 1
    if count >= _COOLDOWN_FAILURE_THRESHOLD:
        cooldown_seconds = max(0.0, float(settings.DOMAIN_COOLDOWN_HOURS) * 3600.0)
        _DOMAIN_COOLDOWN[domain] = (count, time.time() + cooldown_seconds)
    else:
        _DOMAIN_COOLDOWN[domain] = (count, 0.0)

# Pages shorter than this are treated as failed extractions
MIN_CONTENT_CHARS = 400

# Abstracts at least this long are used when the full page cannot be fetched
MIN_ABSTRACT_CHARS = 300


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in", "is", "it", "its",
    "of", "on", "or", "that", "the", "this", "to", "was", "what", "when", "which", "who", "why",
    "with", "does", "do", "can", "between", "about", "vs", "versus",
}


def _terms(text: str) -> Set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if t not in _STOPWORDS and len(t) > 1}


def _overlap(query_terms: Set[str], text_terms: Set[str]) -> float:
    return len(query_terms & text_terms) / len(query_terms) if query_terms else 0.0


def _domain(url: str) -> str:
    try:
        netloc = urllib.parse.urlparse(url).netloc.lower()
    except Exception:
        return "unknown"
    return netloc[4:] if netloc.startswith("www.") else netloc


def _fulltext_url(url: str) -> str:
    """
    URL to fetch for a candidate. arXiv abstract pages are mostly navigation around the
    abstract, so fetch the paper PDF for the full text instead.
    """
    parsed = urllib.parse.urlparse(url)
    if _domain(url) == "arxiv.org" and parsed.path.startswith("/abs/"):
        return f"https://arxiv.org/pdf/{parsed.path[len('/abs/'):]}"
    return url


def _title_key(title: str) -> Optional[str]:
    """
    Normalised title used to spot the same work under different URLs. None for titles too
    short or generic to identify a work.
    """
    title = re.sub(r"^\[[^\]]*\]\s*", "", title or "")  # arXiv's "[2402.04563v1] " prefix
    # Site suffixes such as "Attention Is All You Need - NIPS" or "... | Wikipedia"
    title = re.split(r"\s+[-|–—]\s+", title)[0]
    words = re.findall(r"[a-z0-9]+", title.lower())
    if len(words) < 4:
        return None
    return " ".join(words[:12])


def _named_in(title: str, question: str) -> bool:
    """
    Whether the question names this result's work by its title (e.g. a question about
    "Attention Is All You Need" and the paper with that title): the title matches a phrase
    the question puts in quotes, or a title of 4+ words appears in the question verbatim.
    Shorter unquoted titles are too generic ("The transformer architecture") to count.
    """
    key = _title_key_min(title, min_words=2)
    if key is None:
        return False
    quoted = re.findall(r"[\"'\u2018\u2019\u201c\u201d]([^\"'\u2018\u2019\u201c\u201d]{3,200})[\"'\u2018\u2019\u201c\u201d]", question or "")
    if any(" ".join(re.findall(r"[a-z0-9]+", q.lower())) == key for q in quoted):
        return True
    if len(key.split()) < 4:
        return False
    return f" {key} " in f" {' '.join(re.findall(r'[a-z0-9]+', (question or '').lower()))} "


def _title_key_min(title: str, min_words: int) -> Optional[str]:
    title = re.sub(r"^\[[^\]]*\]\s*", "", title or "")
    title = re.split(r"\s+[-|–—]\s+", title)[0]
    words = re.findall(r"[a-z0-9]+", title.lower())
    return " ".join(words) if len(words) >= min_words else None


def _fulltext_preference(url: str) -> int:
    """Which URL to keep for a work found at several: higher means better full-text access."""
    domain = _domain(url)
    path = urllib.parse.urlparse(url).path.lower()
    if domain == "arxiv.org":
        return 3
    if path.endswith(".pdf"):
        return 2
    if domain.endswith("semanticscholar.org") or domain.endswith("researchgate.net"):
        return 0
    return 1


_YEAR_RE = re.compile(r"\b(19\d{2}|20[0-3]\d)\b")


def _infer_year(candidate: SearchCandidate, current_year: int) -> Optional[int]:
    """Extract a publication year from metadata, arXiv IDs, URLs, titles, or snippets."""
    raw = candidate.source_metadata.get("year") or str(candidate.source_metadata.get("published", ""))[:4]
    if raw:
        try:
            y = int(raw)
            if 1990 <= y <= current_year + 1:
                return y
        except (TypeError, ValueError):
            pass
    # arXiv IDs encode YYMM (e.g. arxiv.org/abs/2507.18446 -> 2025)
    arxiv_match = re.search(r"arxiv\.org/(?:abs|pdf|html)/(\d{2})\d{2}\.\d+", candidate.url, re.I)
    if arxiv_match:
        y = 2000 + int(arxiv_match.group(1))
        if 2007 <= y <= current_year + 1:
            return y
    # Fall back to the newest plausible year mentioned in URL/title/snippet
    years = [int(y) for y in _YEAR_RE.findall(f"{candidate.url} {candidate.title} {candidate.snippet}")]
    valid = [y for y in years if 1995 <= y <= current_year + 1]
    return max(valid) if valid else None


def _is_non_text(url: str) -> bool:
    domain = _domain(url)
    return any(domain == d or domain.endswith("." + d) for d in NON_TEXT_DOMAINS)


class RetrievalPipelineResult(BaseModel):
    # Candidates selected for fetching, in rank order
    candidates: List[SearchCandidate]
    # Successfully fetched pages; FetchedPage.url matches the candidate's url
    fetched_pages: List[FetchedPage]
    pool: CandidatePool


class RetrievalPipeline:
    """
    Coordinates the retrieval process.
    Queries -> Parallel Connectors -> Candidate Pool -> Filtering & Deduplication -> Ranking
    -> Cross Encoder -> Top K Pages -> Fetcher (with backfill when fetches fail)
    """
    def __init__(
        self,
        connectors: List[BaseConnector],
        scraper: ScraperService,
        credibility_service: CredibilityService = None,
        reranker_model: Optional[str] = None,
    ):
        self.connectors = connectors
        self.scraper = scraper
        self.credibility_service = credibility_service or CredibilityService()
        self.reranker_model = settings.RERANKER_MODEL if reranker_model is None else reranker_model
        self.decisions: List[RetrievalDecision] = []
        self._cross_encoder = None
        self._cross_encoder_failed = False

    def _get_cross_encoder(self):
        # Loading takes half a minute, so parallel searches must wait for one load, not each start their own
        with _ENCODER_LOCK:
            return self._load_cross_encoder()

    def _load_cross_encoder(self):
        if self._cross_encoder is None and not self._cross_encoder_failed and self.reranker_model:
            try:
                self._cross_encoder = _ENCODER_CACHE.get(self.reranker_model)
                if self._cross_encoder is None:
                    from sentence_transformers import CrossEncoder
                    logger.info(f"Loading CrossEncoder ({self.reranker_model})...")
                    self._cross_encoder = CrossEncoder(self.reranker_model, device=settings.RERANKER_DEVICE or None)
                    _ENCODER_CACHE[self.reranker_model] = self._cross_encoder
            except Exception as e:
                # Reranking is an optimisation; fall back to heuristic ranking
                logger.warning(f"CrossEncoder unavailable, using heuristic ranking only: {e}")
                self._cross_encoder_failed = True
        return self._cross_encoder

    def score_pairs(self, pairs: List[List[str]]) -> Optional[List[float]]:
        """
        Score [query, text] pairs with the cross-encoder. Returns None when it is unavailable.
        Blocking; call from a worker thread.
        """
        encoder = self._get_cross_encoder()
        if encoder is None or not pairs:
            return None
        return [float(s) for s in encoder.predict(pairs)]

    async def retrieve_and_fetch(
        self,
        queries: List[str],
        rank_k: Optional[int] = None,
        fetch_k: Optional[int] = None,
        session_id: str = None,
        telemetry=None,
        question: Optional[str] = None,
        exclude_urls: Optional[Iterable[str]] = None,
    ) -> RetrievalPipelineResult:
        """
        Executes the entire retrieval phase.
        1. Query -> Connectors
        2. Filtering (non-text sites, already-fetched URLs) and deduplication
        3. Heuristic ranking to top rank_k
        4. Cross encoder reranking against the research question
        5. Fetch the top fetch_k, backfilling from the ranked list when fetches fail
        """
        rank_k = rank_k or settings.RANK_POOL_SIZE
        fetch_k = fetch_k or settings.PAGES_PER_ROUND
        excluded: Set[str] = {canonicalize_url(u) for u in (exclude_urls or [])}

        # 1. Parallel Connectors -> Candidate Pool
        candidates, metrics = await self._gather_candidates(queries)
        pool = CandidatePool(candidates=candidates, connector_metrics=metrics)
        if telemetry and session_id:
            await telemetry.track_url_event(
                session_id, "PIPELINE_GATHER", "candidates",
                message=f"Gathered {len(candidates)} candidates",
                metadata={"connector_metrics": metrics}
            )

        # 2. Filtering & Deduplication
        filtered = [
            c for c in candidates
            if not _is_non_text(c.url) and canonicalize_url(c.url) not in excluded
        ]
        deduplicated, dup_domains = self._deduplicate(filtered)
        pool.duplicates_removed = len(filtered) - len(deduplicated)
        pool.duplicate_domains = dup_domains
        if telemetry and session_id:
            await telemetry.track_url_event(
                session_id, "PIPELINE_DEDUP", "candidates",
                message=(
                    f"Deduped to {len(deduplicated)} candidates. Removed {pool.duplicates_removed} duplicates "
                    f"and {len(candidates) - len(filtered)} non-text or already-fetched URLs."
                ),
                metadata={"duplicate_domains": dup_domains}
            )

        # 3. First-stage ranking (cheap signals; drops results unrelated to the question)
        self.decisions = []  # Reset decisions for this run
        ranked = self._rank_candidates(deduplicated, top_k=rank_k, question=question)

        # 4. Cross Encoder Reranking (only worthwhile when it changes which pages get fetched)
        if len(ranked) > fetch_k:
            ranked = await asyncio.to_thread(self._cross_encode, ranked, queries, question)
        ranked = self._diversify(ranked)

        # 5. Fetch with backfill
        selected, fetched_pages = await self._fetch_with_backfill(
            ranked, fetch_k, telemetry=telemetry, session_id=session_id
        )

        selected_urls = {c.url for c in selected}
        for d in self.decisions:
            if d.url not in selected_urls and d.accepted:
                d.accepted = False
                d.rejection_reason = "Outranked by CrossEncoder"

        if telemetry and session_id:
            accepted_count = sum(1 for d in self.decisions if d.accepted)
            rejected_count = sum(1 for d in self.decisions if not d.accepted)
            await telemetry.track_url_event(
                session_id, "PIPELINE_RANK", "candidates",
                message=(
                    f"Ranked {len(self.decisions)} candidates. Fetched {accepted_count} "
                    f"({len(fetched_pages)} succeeded), Rejected {rejected_count}."
                ),
                metadata={
                    "decisions": [d.model_dump() for d in self.decisions]
                }
            )

        # Populate final averages for pool telemetry
        if selected:
            pool.average_rank = sum(i + 1 for i in range(len(selected))) / len(selected)
            pool.average_credibility = sum(c.scores.get("credibility", 0.0) for c in selected) / len(selected)
            pool.average_freshness = sum(c.scores.get("freshness", 0.0) for c in selected) / len(selected)

        return RetrievalPipelineResult(
            candidates=selected,
            fetched_pages=fetched_pages,
            pool=pool
        )

    async def warm_up(self) -> None:
        """Load the reranker now, so the first search does not wait for it."""
        await asyncio.to_thread(self._get_cross_encoder)

    async def search(self, query: str, question: str, top_k: int = 10) -> List[SearchCandidate]:
        """One search, ranked by relevance to the question. Opens nothing."""
        self.decisions = []
        candidates, _ = await self._gather_candidates([query])
        unique, _ = self._deduplicate([c for c in candidates if not _is_non_text(c.url)])
        ranked = self._rank_candidates(unique, top_k=30, question=question)
        ranked = await asyncio.to_thread(self._cross_encode, ranked, [query], question)
        return self._diversify(ranked)[:top_k]

    async def fetch(self, candidates: List[SearchCandidate], telemetry=None, session_id=None) -> List[FetchedPage]:
        """Open the given results. Pages that cannot be read are left out."""
        return await self._fetch_pages(candidates, telemetry, session_id)

    async def _gather_candidates(self, queries: List[str]) -> tuple[List[SearchCandidate], dict]:
        """Queries all connectors in parallel for all queries."""
        tasks = []
        task_info = []
        for query in queries:
            for connector in self.connectors:
                tasks.append(connector.search(query, limit=settings.RESULTS_PER_QUERY))
                task_info.append(connector.name)

        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_candidates = []
        metrics = defaultdict(int)

        for idx, res in enumerate(results):
            c_name = task_info[idx]
            if isinstance(res, Exception):
                logger.error(f"Connector {c_name} failed: {res}")
            elif isinstance(res, list):
                # Some engines return links without a site, which can never be opened
                res = [c for c in res if _domain(c.url)]
                # Connectors return results best-first. Rank position is comparable across
                # connectors, unlike their raw scores (arXiv / Semantic Scholar return none).
                for position, candidate in enumerate(res):
                    candidate.scores.setdefault("rank_position", position)
                    candidate.scores["rank_relevance"] = 1.0 / (1.0 + 0.15 * candidate.scores["rank_position"])
                all_candidates.extend(res)
                metrics[c_name] += len(res)

        return all_candidates, dict(metrics)

    def _deduplicate(self, candidates: List[SearchCandidate]) -> tuple[List[SearchCandidate], dict]:
        """
        Deduplication layer
        1. Canonical URLs: a URL returned by several queries or engines is kept once, with
           its best rank, the number of queries that found it and every engine that returned it.
        2. Same work under different URLs (arXiv abstract, PDF, publisher page, Semantic Scholar):
           candidates with the same title are merged, keeping the URL we can best get full text from.
           The number of distinct sites is recorded as agreement between sources.
        3. SimHash of title + snippet drops remaining near-duplicates (mirrors).
        Returns unique candidates and a dictionary counting duplicate domains dropped.
        """
        dup_domains = defaultdict(int)

        def _merge(keep: SearchCandidate, other: SearchCandidate) -> None:
            keep.scores["query_hits"] = keep.scores.get("query_hits", 1) + other.scores.get("query_hits", 1)
            keep.scores["rank_relevance"] = max(
                keep.scores.get("rank_relevance", 0.0), other.scores.get("rank_relevance", 0.0)
            )
            engines = set(keep.source_metadata.get("engines") or []) | set(other.source_metadata.get("engines") or [])
            keep.source_metadata["engines"] = sorted(engines)
            for key in ("year", "citationCount", "doi"):
                if key not in keep.source_metadata and key in other.source_metadata:
                    keep.source_metadata[key] = other.source_metadata[key]
            # Keep the richer snippet (academic sources return full abstracts)
            if len(other.snippet or "") > len(keep.snippet or ""):
                keep.snippet = other.snippet

        # 1. URL Canonicalization
        by_url: Dict[str, SearchCandidate] = {}
        for c in candidates:
            c.scores.setdefault("query_hits", 1)
            canonical = canonicalize_url(c.url)
            existing = by_url.get(canonical)
            if existing is None:
                by_url[canonical] = c
            else:
                dup_domains[_domain(c.url)] += 1
                _merge(existing, c)

        # 2. Same work, different URLs
        by_title: Dict[str, SearchCandidate] = {}
        untitled: List[SearchCandidate] = []
        for c in by_url.values():
            key = _title_key(c.title)
            if key is None:
                untitled.append(c)
                continue
            c.scores.setdefault("work_sources", 1)
            existing = by_title.get(key)
            if existing is None:
                by_title[key] = c
                continue
            dup_domains[_domain(c.url)] += 1
            keep, drop = (c, existing) if _fulltext_preference(c.url) > _fulltext_preference(existing.url) else (existing, c)
            _merge(keep, drop)
            if _domain(keep.url) != _domain(drop.url):
                keep.scores["work_sources"] = keep.scores.get("work_sources", 1) + drop.scores.get("work_sources", 1)
            by_title[key] = keep

        # 3. Content Near-Duplicate detection (SimHash)
        unique_candidates = []
        seen_hashes = []
        for c in list(by_title.values()) + untitled:
            c_hash = get_simhash(f"{c.title} {c.snippet}")
            if any(is_near_duplicate(c_hash, h, tolerance=3) for h in seen_hashes):
                dup_domains[_domain(c.url)] += 1
                continue
            seen_hashes.append(c_hash)
            unique_candidates.append(c)

        return unique_candidates, dict(dup_domains)

    def _rank_candidates(
        self, candidates: List[SearchCandidate], top_k: int = 20, question: Optional[str] = None
    ) -> List[SearchCandidate]:
        """
        First-stage ranking. Cheap signals only; the cross-encoder makes the real relevance call
        afterwards, so this stage mainly drops results that share no terms with the question
        or their query and caps the pool at top_k.

        Signals: term overlap, connector rank, consensus (engines and queries that returned the
        result, sites carrying the same work), credibility, freshness and citations.
        """
        question_terms = _terms(question or "")
        max_citations = 1
        for c in candidates:
            try:
                max_citations = max(max_citations, int(c.source_metadata.get("citationCount", 0) or 0))
            except (TypeError, ValueError):
                pass

        domain_counts = defaultdict(int)
        for c in candidates:
            domain_counts[_domain(c.url)] += 1

        current_year = datetime.datetime.now().year
        recency_sensitive = is_recency_sensitive(question)
        ranked_pool = []
        for c in candidates:
            text_terms = _terms(f"{c.title} {c.snippet}")
            lexical = max(_overlap(question_terms, text_terms), _overlap(_terms(c.generated_query), text_terms))
            rank_relevance = c.scores.get("rank_relevance", 0.5)
            retrieval_score = 0.6 * lexical + 0.4 * rank_relevance

            engines = len(c.source_metadata.get("engines") or []) or 1
            consensus = min(
                1.0,
                (engines - 1) / 3 + (c.scores.get("work_sources", 1) - 1) / 3 + (c.scores.get("query_hits", 1) - 1) / 4,
            )

            credibility_score = self.credibility_service.get_credibility_score(c.url)

            freshness_score = 0.5
            year = _infer_year(c, current_year)
            if year is not None:
                # Steeper decay when the user asks about current/latest performance
                decay = 0.14 if recency_sensitive else 0.05
                freshness_score = max(0.0, 1.0 - (max(0, current_year - year) * decay))

            citation_score = 0.0
            if "citationCount" in c.source_metadata:
                try:
                    cites = int(c.source_metadata.get("citationCount", 0) or 0)
                    citation_score = math.log1p(cites) / math.log1p(max_citations)
                except (TypeError, ValueError):
                    pass

            domain = _domain(c.url)
            diversity_score = 1.0 / domain_counts[domain] if domain_counts[domain] > 1 else 1.0

            if recency_sensitive:
                final_score = (
                    0.40 * retrieval_score
                    + 0.15 * consensus
                    + 0.18 * credibility_score
                    + 0.20 * freshness_score
                    + 0.02 * citation_score
                    + 0.05 * diversity_score
                )
            else:
                final_score = (
                    0.45 * retrieval_score
                    + 0.20 * consensus
                    + 0.20 * credibility_score
                    + 0.05 * freshness_score
                    + 0.05 * citation_score
                    + 0.05 * diversity_score
                )

            c.scores.update({
                "lexical": lexical,
                "retrieval": retrieval_score,
                "consensus": consensus,
                "credibility": credibility_score,
                "freshness": freshness_score,
                "diversity": diversity_score,
                "citation": citation_score,
                "final": final_score,
            })
            c.final_score = final_score
            ranked_pool.append(c)

        ranked_pool.sort(key=lambda x: x.final_score, reverse=True)

        accepted = []
        for c in ranked_pool:
            decision = RetrievalDecision(
                url=c.url,
                connector=c.connector,
                retrieval_score=c.scores["retrieval"],
                credibility_score=c.scores["credibility"],
                freshness_score=c.scores["freshness"],
                diversity_score=c.scores["diversity"],
                citation_score=c.scores["citation"],
                final_score=c.final_score
            )
            has_terms = bool(question_terms or _terms(c.generated_query))
            if has_terms and c.scores["lexical"] == 0.0:
                decision.accepted = False
                decision.rejection_reason = "No term overlap with the question or query"
            elif len(accepted) >= top_k:
                decision.accepted = False
                decision.rejection_reason = "Not in Top K"
            else:
                decision.accepted = True
                accepted.append(c)
            self.decisions.append(decision)

        return accepted

    def _cross_encode(
        self, candidates: List[SearchCandidate], queries: List[str], question: Optional[str] = None
    ) -> List[SearchCandidate]:
        """
        Cross Encoder Reranking (runs in a worker thread; model inference is CPU-bound).
        Every candidate is scored against the research question and against the query that
        found it. The question carries more weight: generic planner queries otherwise let
        off-topic pages that happen to match the query's words outrank on-topic ones.
        The title is also scored on its own, because search snippets are sometimes junk (the
        arXiv PDF of "Attention Is All You Need" opens with a copyright notice) and would bury
        an exactly matching result.
        The semantic score then dominates, with consensus and credibility as tie-breakers.
        """
        encoder = self._get_cross_encoder()
        if encoder is None or not candidates:
            return candidates

        main_query = question or (queries[0] if queries else "")
        pairs = []
        for c in candidates:
            text = f"{c.title}. {c.snippet}"[:600]
            pairs.append([main_query, text])
            pairs.append([c.generated_query or main_query, text])
            pairs.append([main_query, c.title])

        logger.info(f"Reranking {len(candidates)} candidates...")
        try:
            scores = encoder.predict(pairs, batch_size=64)
        except Exception as e:
            logger.warning(f"CrossEncoder scoring failed, keeping heuristic order: {e}")
            return candidates

        recency_sensitive = is_recency_sensitive(question)
        decisions_by_url = {d.url: d for d in self.decisions}
        for idx, c in enumerate(candidates):
            question_score, query_score, title_score = (float(x) for x in scores[3 * idx:3 * idx + 3])
            raw_score = 0.65 * max(question_score, title_score) + 0.35 * query_score
            c.scores["cross_encoder"] = raw_score
            # Rerankers output logits; squash to 0..1
            semantic = 1.0 / (1.0 + math.exp(-raw_score))
            # The work the question names is the primary source, however its snippet reads
            if question and _named_in(c.title, question):
                c.scores["named_in_question"] = 1.0
                semantic = max(semantic, 0.99)
            if recency_sensitive:
                c.final_score = (
                    0.50 * semantic
                    + 0.12 * c.scores.get("consensus", 0.0)
                    + 0.13 * c.scores.get("credibility", 0.5)
                    + 0.05 * c.scores.get("lexical", 0.0)
                    + 0.18 * c.scores.get("freshness", 0.5)
                    + 0.02 * c.scores.get("citation", 0.0)
                )
            else:
                c.final_score = (
                    0.55 * semantic
                    + 0.15 * c.scores.get("consensus", 0.0)
                    + 0.15 * c.scores.get("credibility", 0.5)
                    + 0.05 * c.scores.get("lexical", 0.0)
                    + 0.05 * c.scores.get("freshness", 0.5)
                    + 0.05 * c.scores.get("citation", 0.0)
                )
            decision = decisions_by_url.get(c.url)
            if decision:
                decision.final_score = c.final_score
                decision.cross_encoder_score = raw_score

        return sorted(candidates, key=lambda x: x.final_score, reverse=True)

    @staticmethod
    def _diversify(ranked: List[SearchCandidate], max_per_domain: int = 2) -> List[SearchCandidate]:
        """
        Keep rank order but move results beyond max_per_domain for one site to the end,
        so a single site cannot take most of the fetch budget.
        """
        counts: Dict[str, int] = defaultdict(int)
        head, tail = [], []
        for c in ranked:
            domain = _domain(c.url)
            counts[domain] += 1
            (head if counts[domain] <= max_per_domain else tail).append(c)
        return RetrievalPipeline._balance_web_and_scholarly(head) + tail

    @staticmethod
    def _balance_web_and_scholarly(ranked: List[SearchCandidate], web_share: float = 0.5) -> List[SearchCandidate]:
        """
        Keep at least `web_share` of the top of the list for web results while they last.
        Scholarly indexes return about three times as many results per query as web engines,
        and papers on a topic tend to cover new variants rather than the established basics a
        good answer starts from, so without a quota they crowd web explanations out entirely.
        Order within each group is preserved.
        """
        is_scholarly = [c.source_metadata.get("category") == "science" or c.source != "searxng" for c in ranked]
        web = [c for c, s in zip(ranked, is_scholarly) if not s]
        scholarly = [c for c, s in zip(ranked, is_scholarly) if s]
        if not web or not scholarly:
            return ranked
        merged: List[SearchCandidate] = []
        wi = si = 0
        while wi < len(web) or si < len(scholarly):
            need_web = wi < web_share * (len(merged) + 1)  # wi = web results taken so far
            take_web = wi < len(web) and (
                need_web or si >= len(scholarly) or web[wi].final_score >= scholarly[si].final_score
            )
            if take_web:
                merged.append(web[wi])
                wi += 1
            else:
                merged.append(scholarly[si])
                si += 1
        return merged

    async def _fetch_with_backfill(
        self, ranked: List[SearchCandidate], fetch_k: int, max_passes: int = 3, telemetry=None, session_id=None
    ) -> tuple[List[SearchCandidate], List[FetchedPage]]:
        """
        Fetch the top fetch_k candidates. When some fail, fetch the next-best candidates
        until fetch_k pages succeed or the passes run out.
        """
        selected: List[SearchCandidate] = []
        fetched: List[FetchedPage] = []
        cursor = 0
        for _ in range(max_passes):
            needed = fetch_k - len(fetched)
            if needed <= 0 or cursor >= len(ranked):
                break
            batch: List[SearchCandidate] = []
            while cursor < len(ranked) and len(batch) < needed:
                candidate = ranked[cursor]
                cursor += 1
                # Skip domains currently in refusal cooldown so open sources get the budget
                if _is_domain_cooling_down(candidate.url) and len((candidate.snippet or "").strip()) < MIN_ABSTRACT_CHARS:
                    logger.info(f"Skipping {candidate.url}: domain in refusal cooldown")
                    continue
                batch.append(candidate)
            if not batch:
                break
            selected.extend(batch)
            fetched.extend(await self._fetch_pages(batch, telemetry, session_id))
        return selected, fetched

    async def _fetch_pages(
        self, candidates: List[SearchCandidate], telemetry=None, session_id=None
    ) -> List[FetchedPage]:
        """Fetches the actual HTML content for the chosen candidates, a few tabs at a time."""
        semaphore = asyncio.Semaphore(max(1, settings.MAX_CONCURRENT_FETCHES))
        report = telemetry is not None and session_id is not None

        async def _bounded_fetch(candidate: SearchCandidate):
            async with semaphore:
                started = time.perf_counter()
                try:
                    result = await self.scraper.fetch_and_extract(_fulltext_url(candidate.url))
                except Exception as e:
                    result = e
                if report:
                    # The same test decides below whether the page is kept
                    usable = (
                        len(getattr(result, "content", None) or "") >= MIN_CONTENT_CHARS
                        or len((candidate.snippet or "").strip()) >= MIN_ABSTRACT_CHARS
                    )
                    await telemetry.track_url_event(
                        session_id, TelemetryEventType.URL_FETCH_COMPLETED, candidate.url,
                        message=f"{'Fetched' if usable else 'Could not read'}: {candidate.url}",
                        duration_ms=round((time.perf_counter() - started) * 1000, 2),
                        metadata={"fetch_status": "success" if usable else "failed"},
                    )
                return result

        if report:
            for c in candidates:
                await telemetry.track_url_event(
                    session_id, TelemetryEventType.URL_QUEUED, c.url, message=f"Queued: {c.url}"
                )

        results = await asyncio.gather(*(_bounded_fetch(c) for c in candidates))

        fetched = []
        for candidate, res in zip(candidates, results):
            if isinstance(res, Exception):
                logger.warning(f"Failed to fetch {candidate.url}: {res}")
                res = None

            if _refused(res):
                _record_domain_outcome(candidate.url, success=False)
            content = (res.content or "") if res is not None else ""
            abstract = (candidate.snippet or "").strip()
            if len(content) >= MIN_CONTENT_CHARS:
                _record_domain_outcome(candidate.url, success=True)
                page = FetchedPage(
                    search_result_id=uuid.uuid4(),  # placeholder, linked in coordinator
                    url=candidate.url,
                    canonical_url=res.canonical_url,
                    title=res.title or candidate.title,
                    content=content,
                    content_hash=res.content_hash,
                    content_length=res.content_length,
                    raw_html_path=res.raw_html_path,
                    extraction_quality_score=res.extraction_quality_score,
                    fetch_status=res.fetch_status,
                    error_message=res.error_message,
                    metadata_=res.metadata_,
                )
            elif len(abstract) >= MIN_ABSTRACT_CHARS:
                # Paper landing pages often block headless browsers or render client-side;
                # the abstract from arXiv / Semantic Scholar is still solid evidence.
                text = f"{candidate.title}\n\n{abstract}"
                page = FetchedPage(
                    search_result_id=uuid.uuid4(),
                    url=candidate.url,
                    canonical_url=canonicalize_url(candidate.url),
                    title=candidate.title,
                    content=text,
                    content_hash=ScraperService._compute_hash(text),
                    content_length=len(text),
                    extraction_quality_score=0.5,
                    fetch_status="success",
                    error_message=(res.error_message if res is not None else None),
                    metadata_='{"content_source": "abstract"}',
                )
            else:
                reason = res.error_message if res is not None and res.error_message else "too little text extracted"
                logger.info(f"Skipping {candidate.url}: {reason}")
                continue
            fetched.append(page)

        return fetched
