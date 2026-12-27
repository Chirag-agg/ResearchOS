import asyncio
import itertools
import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse
from uuid import UUID

from app.core.config import settings
from app.utils.embeddings import keep_distinct
from app.utils.text_ranking import BM25, split_sentences, tokens

logger = logging.getLogger(__name__)

# Scores [question, passage] pairs; returns None when no reranker is available
PairScorer = Callable[[List[List[str]]], Optional[List[float]]]

_CITATION_RE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_REFERENCE_HEADING_RE = re.compile(r"^\s*#*\s*\**\s*(references|sources|bibliography)\s*\**\s*:?\s*$", re.IGNORECASE)
_SINGLE_PAPER_DRIFT_RE = re.compile(
    r"\b(the proposed|this paper|this study|the authors'?|our (?:method|model|framework|approach|system|proposed))\b",
    re.I,
)


def _is_single_paper_drift(sub_question: str, main_question: str) -> bool:
    """True when a generated sub-question drifts into referring to one unnamed paper's method."""
    if _SINGLE_PAPER_DRIFT_RE.search(main_question):
        return False
    return bool(_SINGLE_PAPER_DRIFT_RE.search(sub_question))

_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|")
_TABLE_DIVIDER_RE = re.compile(r"^\s*\|[\s:|-]*-[\s:|-]*\|?\s*$")

# Passages shorter than this are mostly headings or navigation fragments
_MIN_PASSAGE_CHARS = 120


class AnswerSynthesisError(Exception):
    """Raised when the final answer cannot be generated."""
    pass


@dataclass
class Passage:
    page_id: Optional[UUID]
    url: str
    title: str
    text: str
    score: float = 0.0


def split_passages(text: str, max_chars: int) -> List[str]:
    """
    Split page text into passages of up to max_chars, keeping paragraphs together where possible.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text or "") if p.strip()]
    passages: List[str] = []
    current = ""
    for para in paragraphs:
        # Break oversized paragraphs at sentence boundaries
        pieces = [para]
        if len(para) > max_chars:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            pieces, buf = [], ""
            for sentence in sentences:
                if buf and len(buf) + len(sentence) + 1 > max_chars:
                    pieces.append(buf)
                    buf = ""
                buf = f"{buf} {sentence}".strip()
                while len(buf) > max_chars:
                    pieces.append(buf[:max_chars])
                    buf = buf[max_chars:]
            if buf:
                pieces.append(buf)
        for piece in pieces:
            if current and len(current) + len(piece) + 2 > max_chars:
                passages.append(current)
                current = ""
            current = f"{current}\n\n{piece}".strip()
    if current:
        passages.append(current)
    return [p for p in passages if len(p) >= _MIN_PASSAGE_CHARS]


def _normalize_scores(scores: Sequence[float]) -> List[float]:
    """
    Min-max normalise reranker logits within one shortlist. A sigmoid saturates near 1.0 for
    every on-topic passage, which would leave relevance unable to separate excellent passages
    from merely related ones.
    """
    values = [float(s) for s in scores]
    if not values:
        return []
    low, high = min(values), max(values)
    if high - low < 1e-6:
        return [1.0 for _ in values]
    return [(v - low) / (high - low) for v in values]


def _site(url: str) -> str:
    """Registrable-ish site name, so pages from one site do not count as independent sources."""
    netloc = urlparse(url).netloc.lower()
    netloc = netloc[4:] if netloc.startswith("www.") else netloc
    parts = netloc.split(".")
    return ".".join(parts[-2:]) if len(parts) > 2 and len(parts[-2]) > 3 else netloc


def _jaccard(a: Set[str], b: Set[str]) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


# Places in the key findings kept for points that several sites agree on
AGREED_FINDINGS = 5


class AnswerSynthesizer:
    """
    Writes the final cited answer.

    With sub-questions (the normal case) the answer is written section by section, like a
    research report: for each sub-question, the passages most relevant to it are retrieved from
    every page read (BM25 shortlist, cross-encoder rerank, MMR for diversity so a dozen passages
    repeating the same introduction cannot crowd out the substance), and a focused section is
    written from them. A short overview is then written from the sections, and the gaps come
    from the sub-question grades.

    Without sub-questions, one answer is written from the passages most relevant to the question.
    Citations are validated and renumbered afterwards so every [n] points to a real passage.
    """

    def __init__(
        self,
        llm_service,
        pair_scorer: Optional[PairScorer] = None,
        max_passages: Optional[int] = None,
        passage_chars: Optional[int] = None,
        max_passages_per_page: int = 3,
        max_claims: int = 25,
        passages_per_section: Optional[int] = None,
        claims_per_section: int = 8,
    ):
        self.llm_service = llm_service
        self.pair_scorer = pair_scorer
        self.max_passages = max_passages or settings.ANSWER_MAX_PASSAGES
        self.passage_chars = passage_chars or settings.ANSWER_PASSAGE_CHARS
        self.max_passages_per_page = max_passages_per_page
        self.max_claims = max_claims
        self.passages_per_section = passages_per_section or settings.ANSWER_PASSAGES_PER_SECTION
        self.claims_per_section = claims_per_section

    # ------------------------------------------------------------------
    # Passage selection
    # ------------------------------------------------------------------

    def _candidates(self, pages: Sequence[Any]) -> List[Passage]:
        candidates: List[Passage] = []
        for page in pages:
            content = getattr(page, "content", "") or ""
            for text in split_passages(content, self.passage_chars):
                candidates.append(Passage(
                    page_id=getattr(page, "id", None),
                    url=page.url,
                    title=getattr(page, "title", None) or page.url,
                    text=text,
                ))
        return candidates

    def _relevance(
        self, query: str, candidates: List[Passage], bm25: BM25, shortlist_size: int
    ) -> List[Tuple[int, float]]:
        """
        (index, relevance in 0..1) for the shortlist of passages most relevant to the query,
        best first: BM25 shortlist, refined by the cross-encoder when available.
        """
        bm25_scores = bm25.scores(query)
        shortlist = sorted(range(len(candidates)), key=lambda i: bm25_scores[i], reverse=True)[:shortlist_size]
        shortlist = [i for i in shortlist if bm25_scores[i] > 0] or shortlist[:1]

        ce_scores = None
        if self.pair_scorer is not None and shortlist:
            try:
                ce_scores = self.pair_scorer([[query, candidates[i].text] for i in shortlist])
            except Exception as e:
                logger.warning(f"Passage reranking failed, using BM25 order: {e}")
        if ce_scores is not None:
            scored = list(zip(shortlist, _normalize_scores(ce_scores)))
        else:
            top = max((bm25_scores[i] for i in shortlist), default=1.0) or 1.0
            scored = [(i, bm25_scores[i] / top) for i in shortlist]
        return sorted(scored, key=lambda x: x[1], reverse=True)

    def _mmr(
        self,
        scored: List[Tuple[int, float]],
        candidates: List[Passage],
        k: int,
        already: Sequence[int] = (),
        per_page: Optional[Dict[str, int]] = None,
        diversity: float = 0.35,
    ) -> List[int]:
        """
        Maximal marginal relevance: repeatedly take the passage with the best trade-off between
        relevance and dissimilarity to what is already selected.
        """
        per_page = per_page if per_page is not None else defaultdict(int)
        term_sets = {i: set(tokens(candidates[i].text)) for i, _ in scored}
        for i in already:
            term_sets.setdefault(i, set(tokens(candidates[i].text)))
        selected: List[int] = []
        pool = dict(scored)
        while pool and len(selected) < k:
            best_i, best_value = None, -1e9
            for i, relevance in pool.items():
                if per_page[candidates[i].url] >= self.max_passages_per_page:
                    continue
                chosen = list(already) + selected
                redundancy = max((_jaccard(term_sets[i], term_sets[j]) for j in chosen), default=0.0)
                value = (1 - diversity) * relevance - diversity * redundancy
                if value > best_value:
                    best_i, best_value = i, value
            if best_i is None:
                break
            selected.append(best_i)
            per_page[candidates[best_i].url] += 1
            candidates[best_i].score = pool.pop(best_i)
        return selected

    def select_passages(self, question: str, sub_questions: List[str], pages: Sequence[Any]) -> List[Passage]:
        """
        Passages for a single-call answer: the best passage for each sub-question first, then
        the most relevant and least redundant passages for the question.
        """
        candidates = self._candidates(pages)
        if not candidates:
            return []
        bm25 = BM25([f"{p.title}\n{p.text}" for p in candidates])
        per_page: Dict[str, int] = defaultdict(int)
        chosen: List[int] = []
        for sub_question in sub_questions:
            scored = [(i, s) for i, s in self._relevance(sub_question, candidates, bm25, 20) if i not in chosen]
            chosen += self._mmr(scored[:5], candidates, 1, already=chosen, per_page=per_page)
        remaining = self.max_passages - len(chosen)
        if remaining > 0:
            full_query = " ".join([question] + list(sub_questions))
            scored = [(i, s) for i, s in self._relevance(full_query, candidates, bm25, max(40, self.max_passages * 3)) if i not in chosen]
            chosen += self._mmr(scored, candidates, remaining, already=chosen, per_page=per_page)
        return [candidates[i] for i in chosen[: self.max_passages]]

    def select_section_passages(
        self, question: str, sub_questions: List[str], pages: Sequence[Any]
    ) -> Dict[str, List[Passage]]:
        """For each sub-question, the most relevant, mutually diverse passages from all pages."""
        candidates = self._candidates(pages)
        if not candidates:
            return {q: [] for q in sub_questions}
        bm25 = BM25([f"{p.title}\n{p.text}" for p in candidates])
        sections: Dict[str, List[Passage]] = {}
        for sub_question in sub_questions:
            # The sub-question alone can lack the subject ("What are its limitations?"), so the
            # lexical shortlist also sees the main question; the reranker judges the sub-question
            shortlist = self._relevance(f"{sub_question} {question}", candidates, bm25, 30)
            if self.pair_scorer is not None:
                rescored = None
                try:
                    rescored = self.pair_scorer([[sub_question, candidates[i].text] for i, _ in shortlist])
                except Exception as e:
                    logger.warning(f"Section reranking failed, using shortlist order: {e}")
                if rescored is not None:
                    shortlist = sorted(
                        zip([i for i, _ in shortlist], _normalize_scores(rescored)),
                        key=lambda x: x[1], reverse=True,
                    )
            picked = self._mmr(shortlist, candidates, self.passages_per_section)
            sections[sub_question] = [candidates[i] for i in picked]
        return sections

    # ------------------------------------------------------------------
    # Prompts
    # ------------------------------------------------------------------

    def build_prompt(
        self,
        question: str,
        sub_questions: List[str],
        sources: List[Passage],
        claim_lines: List[str],
    ) -> str:
        """Prompt for a single-call answer (used when there are no sub-questions)."""
        source_blocks = "\n\n".join(
            f"[{n}] {s.title} ({s.url})\n{s.text}" for n, s in enumerate(sources, start=1)
        )
        sub_question_text = "\n".join(f"- {q}" for q in sub_questions) if sub_questions else "- (none)"
        claims_text = "\n".join(claim_lines) if claim_lines else "- (none)"
        return (
            "You are a careful research analyst. Answer the research question using ONLY the numbered sources below.\n\n"
            f"Research question: {question}\n\n"
            f"Sub-questions to cover:\n{sub_question_text}\n\n"
            f"Sources:\n\n{source_blocks}\n\n"
            f"Verified claims extracted from these sources:\n{claims_text}\n\n"
            "Write the answer in Markdown:\n"
            "1. Start with a direct answer to the question in 2 to 4 sentences.\n"
            "2. Then add one '### ' section per sub-question with the specific details: names, numbers, dates, "
            "methods, comparisons. When comparing 3 or more models, tools, APIs, or methods, include a concise "
            "Markdown table with a 'Protocol / Notes' column (use '—' for any metric not reported in the sources).\n"
            "3. End with a '### Gaps and uncertainties' section covering what the sources do not answer or disagree on.\n\n"
            "Rules:\n"
            "- Cite the supporting source after every factual statement using its number in square brackets, "
            "for example [2] or [1][4].\n"
            "- Do not repeat the same thesis or opening sentence across multiple sections.\n"
            "- Use only information from the sources. If they do not answer something, say so plainly instead of guessing.\n"
            "- Only cite numbers that appear in the source list. Do not add a references list at the end.\n\n"
            "Answer:\n"
        )

    @staticmethod
    def build_section_prompt(
        question: str,
        sub_question: str,
        numbered: List[Tuple[int, Passage]],
        claim_lines: List[str],
        covered: str = "",
    ) -> str:
        source_blocks = "\n\n".join(f"[{n}] {p.title} ({p.url})\n{p.text}" for n, p in numbered)
        claims_text = "\n".join(claim_lines) if claim_lines else "- (none)"
        covered_text = (
            "Earlier sections of the report already say the following. Do not repeat it; add details "
            f"specific to this section instead:\n{covered}\n\n"
            if covered else ""
        )
        return (
            "You are writing one section of a research report. Use ONLY the numbered sources below.\n\n"
            f"Research question: {question}\n"
            f"This section answers: {sub_question}\n\n"
            f"Sources:\n\n{source_blocks}\n\n"
            f"Verified claims extracted from these sources:\n{claims_text}\n\n"
            f"{covered_text}"
            "Write the section body (no heading) in 120 to 260 words, as short paragraphs, a bullet list, "
            "or a Markdown comparison table when comparing 3 or more models, tools, or methods.\n"
            "- Jump straight into facts specific to this section. Do NOT open with a generic summary sentence "
            "about the overall topic or restate earlier sections.\n"
            "- Include every specific detail the sources give: names, numbers, mechanisms, dates and comparisons. "
            "If you include a table, add a 'Protocol / Notes' column and write '—' for missing values rather than guessing.\n"
            "- Cite the supporting source after every factual statement with its number in square brackets, "
            "for example [3] or [2][5]. Only cite numbers from the source list.\n"
            "- If the sources disagree, say so and cite both sides.\n"
            "- If the sources do not answer part of the question, say so in one sentence instead of guessing.\n"
            "- Do not add a heading, an introduction about the report, or a references list.\n\n"
            "Section:\n"
        )

    @staticmethod
    def build_overview_prompt(question: str, sections: List[Tuple[str, str]]) -> str:
        body = "\n\n".join(f"### {heading}\n{text}" for heading, text in sections)
        return (
            f"Below are the sections of a research report answering: {question}\n\n"
            f"{body}\n\n"
            "Write a direct answer to the research question in 3 to 5 sentences that summarizes the key "
            "findings across the sections. Keep each citation number exactly as it appears in the sections, "
            "placed after the statement it supports. Do not add facts that are not in the sections. "
            "Write only the summary paragraph, with no heading.\n\n"
            "Summary:\n"
        )

    # ------------------------------------------------------------------
    # Synthesis
    # ------------------------------------------------------------------

    def _rank_claims(self, validated_claims: Optional[Sequence[Any]]) -> List[Any]:
        return sorted(
            validated_claims or [],
            key=lambda c: (getattr(c, "sites", 1), getattr(c, "support_score", 0.0) or 0.0, getattr(c, "confidence_score", 0.0) or 0.0),
            reverse=True,
        )[: self.max_claims]

    async def synthesize(
        self,
        question: str,
        sub_questions: Optional[List[str]],
        pages: Sequence[Any],
        validated_claims: Optional[Sequence[Any]] = None,
        sub_question_status: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """
        Returns {"answer_markdown", "citations", "sources_considered"}.
        """
        sub_questions = [q for q in (sub_questions or []) if q and q.strip()]
        pages = [p for p in pages if (getattr(p, "content", "") or "").strip()]
        if not pages:
            return {
                "answer_markdown": (
                    "No sources could be fetched for this question, so no answer was generated. "
                    "Check that SearXNG is reachable and try rephrasing the question."
                ),
                "citations": [],
                "sources_considered": 0,
            }
        if sub_questions:
            return await self._synthesize_sections(question, sub_questions, pages, validated_claims, sub_question_status)
        return await self._synthesize_single(question, pages, validated_claims)

    async def _synthesize_single(
        self, question: str, pages: Sequence[Any], validated_claims: Optional[Sequence[Any]]
    ) -> Dict[str, Any]:
        # Passage scoring is CPU-bound (BM25 + cross-encoder); keep it off the event loop
        sources = await asyncio.to_thread(self.select_passages, question, [], pages)

        claim_lines: List[str] = []
        page_lookup = {getattr(p, "id", None): p for p in pages}
        for claim in self._rank_claims(validated_claims):
            number = self._claim_source_number(claim, sources, page_lookup)
            if number is not None:
                claim_lines.append(f"- {claim.claim_text} [{number}]")

        prompt = self.build_prompt(question, [], sources, claim_lines)
        try:
            raw_answer = await self.llm_service.generate_response(prompt, stage="answer_synthesis", max_tokens=1500)
        except Exception as e:
            raise AnswerSynthesisError(f"Answer generation failed: {e}")
        if not raw_answer or not raw_answer.strip():
            raise AnswerSynthesisError("The model returned an empty answer.")

        answer_markdown, citations = self._finalize_citations(raw_answer, sources)
        return {"answer_markdown": answer_markdown, "citations": citations, "sources_considered": len(pages)}

    async def _synthesize_sections(
        self,
        question: str,
        sub_questions: List[str],
        pages: Sequence[Any],
        validated_claims: Optional[Sequence[Any]],
        sub_question_status: Optional[List[Dict[str, str]]],
    ) -> Dict[str, Any]:
        # The plan was made before any research; let what was found reshape the outline
        sub_questions = await self._revise_outline(question, sub_questions, validated_claims)
        section_passages = await asyncio.to_thread(self.select_section_passages, question, sub_questions, pages)

        # One numbered source per page, shared by all sections; a page's passages all cite
        # the same number, and its citation shows every passage that was used
        sources: List[Passage] = []
        number_of: Dict[str, int] = {}
        texts_used: Dict[str, List[str]] = defaultdict(list)

        def number(passage: Passage) -> int:
            if passage.url not in number_of:
                sources.append(Passage(page_id=passage.page_id, url=passage.url, title=passage.title, text=""))
                number_of[passage.url] = len(sources)
            n = number_of[passage.url]
            if passage.text not in texts_used[passage.url]:
                texts_used[passage.url].append(passage.text)
                sources[n - 1].text = "\n\n[...]\n\n".join(texts_used[passage.url])
            return n

        claims = self._rank_claims(validated_claims)
        claim_terms = [set(tokens(c.claim_text)) for c in claims]
        page_lookup = {getattr(p, "id", None): p for p in pages}

        sections: List[Tuple[str, str]] = []
        used_claims: Set[int] = set()
        for sub_question in sub_questions:
            numbered = [(number(p), p) for p in section_passages.get(sub_question, [])]

            # Verified claims relevant to this section, pointed at a source it can cite
            sq_terms = set(tokens(f"{sub_question} {question}"))
            relevant = sorted(
                range(len(claims)),
                key=lambda i: len(claim_terms[i] & sq_terms) / (len(claim_terms[i]) or 1),
                reverse=True,
            )[: self.claims_per_section]
            claim_lines = []
            for i in relevant:
                if i in used_claims or not claim_terms[i] & sq_terms:
                    continue
                used_claims.add(i)
                claim = claims[i]
                source_passage = next((p for _, p in numbered if p.page_id is not None and p.page_id == claim.page_id), None)
                if source_passage is None:
                    page = page_lookup.get(claim.page_id)
                    if page is None:
                        continue
                    source_passage = Passage(page_id=claim.page_id, url=page.url,
                                             title=getattr(page, "title", None) or page.url, text=claim.evidence_snippet)
                    numbered.append((number(source_passage), source_passage))
                claim_lines.append(f"- {claim.claim_text} [{number(source_passage)}]")

            if not numbered:
                sections.append((sub_question, "The sources read do not address this question."))
                continue

            prompt = self.build_section_prompt(
                question, sub_question, numbered, claim_lines, covered=self._covered_points(sections)
            )
            try:
                text = await self.llm_service.generate_response(prompt, stage="answer_section", max_tokens=600)
            except Exception as e:
                logger.warning(f"Section '{sub_question[:60]}' failed: {e}")
                continue
            text = self._attribute_citations(self._strip_heading(text), numbered)
            if text:
                sections.append((sub_question, text))

        if not any(text for _, text in sections):
            raise AnswerSynthesisError("Every answer section failed to generate.")

        overview = ""
        try:
            overview = (await self.llm_service.generate_response(
                self.build_overview_prompt(question, sections), stage="answer_overview", max_tokens=350
            )).strip()
        except Exception as e:
            # The sections stand on their own; the summary is a convenience
            logger.warning(f"Answer overview failed: {e}")

        # Small models repeat the same sentence in several sections despite being told not to
        sections = self._drop_repeated_sentences(sections)

        # Grade the written answer itself, so the gaps listed match what the report says
        final_status = await self._grade_answer(question, sub_questions, sections) or list(sub_question_status or [])

        # Verified claims the sections did not use: the model picks the important ones from a
        # heuristic shortlist (it can only choose, not write), falling back to the heuristic order.
        # Points that several sites agree on come first: they were already judged to belong in the answer
        agreed = await asyncio.to_thread(
            self._key_findings, question, [c for c in validated_claims or [] if getattr(c, "sites", 1) > 1],
            sections, page_lookup, number, AGREED_FINDINGS
        )
        shortlist = await asyncio.to_thread(
            self._key_findings, question, validated_claims, [*sections, ("", "\n".join(agreed))], page_lookup, number, 20
        )
        key_findings = agreed + await self._choose_key_findings(question, shortlist, limit=8 - len(agreed))
        key_findings = await asyncio.to_thread(self._drop_paraphrased_findings, key_findings, sections)

        if overview:
            overview = self._attribute_citations(overview, list(enumerate(sources, start=1)))
        parts = [overview] if overview else []
        if key_findings:
            parts.append("### Key findings\n" + "\n".join(f"- {line}" for line in key_findings))
        parts += [f"### {heading}\n{text}" for heading, text in sections]
        gap_lines = [
            f"- {'Only partly answered' if item.get('status') == 'partial' else 'Not answered'} "
            f"by the sources read: {item['sub_question']}"
            for item in final_status
            if item.get("status") in ("partial", "unanswered")
        ]
        if gap_lines:
            parts.append("### Gaps and uncertainties\n" + "\n".join(dict.fromkeys(gap_lines)))

        answer_markdown, citations = self._finalize_citations("\n\n".join(parts), sources)
        result = {"answer_markdown": answer_markdown, "citations": citations, "sources_considered": len(pages)}
        if final_status:
            points = {"answered": 1.0, "partial": 0.5, "unanswered": 0.0}
            result["sub_question_status"] = final_status
            result["coverage"] = sum(points.get(i.get("status"), 0.0) for i in final_status) / len(final_status)
        return result

    def _sample_findings(self, question: str, validated_claims: Optional[Sequence[Any]], k: int = 30) -> List[str]:
        """A diverse sample of the verified claims most relevant to the question."""
        claims = [c for c in (validated_claims or []) if getattr(c, "validation_status", "SUPPORTED") != "UNSUPPORTED"]
        if not claims:
            return []
        terms = [set(tokens(c.claim_text)) for c in claims]
        scores = None
        if self.pair_scorer is not None:
            try:
                scores = self.pair_scorer([[question, c.claim_text] for c in claims])
            except Exception as e:
                logger.warning(f"Finding sampling fell back to lexical scores: {e}")
        if scores is None:
            q_terms = set(tokens(question))
            scores = [len(t & q_terms) for t in terms]
        order = sorted(range(len(claims)), key=lambda i: float(scores[i]), reverse=True)
        chosen: List[int] = []
        for i in order:
            if any(_jaccard(terms[i], terms[j]) >= 0.5 for j in chosen):
                continue
            chosen.append(i)
            if len(chosen) >= k:
                break
        return [claims[i].claim_text.strip() for i in chosen]

    async def _revise_outline(
        self, question: str, sub_questions: List[str], validated_claims: Optional[Sequence[Any]]
    ) -> List[str]:
        """
        Extend the planned sub-questions with up to two important aspects of the question that the
        verified findings cover but the plan missed (the plan was made before any research).
        Planned sub-questions are always kept, so revising can only add coverage.
        Falls back to the planned sub-questions on any failure.
        """
        findings = await asyncio.to_thread(self._sample_findings, question, validated_claims)
        if len(findings) < 5:
            return sub_questions
        planned = "\n".join(f"- {q}" for q in sub_questions)
        listing = "\n".join(f"- {f}" for f in findings)
        prompt = (
            "You are outlining a research report.\n\n"
            f"Research question: {question}\n\n"
            f"Sub-questions already planned:\n{planned}\n\n"
            f"Verified findings from the research:\n{listing}\n\n"
            "Is there an important part of answering the research question (for example a key mechanism, "
            "step, cause or component) that the findings cover but none of the planned sub-questions asks "
            "about? List at most 2 such additional sub-questions. Each must be specific, self-contained, must not "
            "overlap a planned sub-question, and must be part of answering the research question as asked: no "
            "applications, history, limitations or future unless the research question asks for them. "
            "NEVER phrase a sub-question about a single unnamed paper (avoid phrases like 'the proposed framework', "
            "'this paper', 'this study', or 'the authors'). "
            "Return an empty list if the plan already covers everything important.\n\n"
            'Respond ONLY with JSON: {"additional_sub_questions": ["..."]}\n'
        )
        schema = {
            "type": "object",
            "properties": {
                "additional_sub_questions": {"type": "array", "maxItems": 2, "items": {"type": "string"}},
            },
            "required": ["additional_sub_questions"],
        }
        try:
            raw = await self.llm_service.generate_response(prompt, schema=schema, stage="answer_outline", max_tokens=200)
            additions = [
                q.strip() for q in json.loads(raw).get("additional_sub_questions", [])
                if isinstance(q, str) and len(q.strip()) > 10
            ]
        except Exception as e:
            logger.warning(f"Outline revision failed, keeping the planned sub-questions: {e}")
            return sub_questions
        outline = list(sub_questions)
        for q in additions:
            if _is_single_paper_drift(q, question):
                logger.info(f"Dropping single-paper drifted sub-question: {q}")
                continue
            terms = set(tokens(q))
            if not any(_jaccard(terms, set(tokens(existing))) >= 0.5 for existing in outline):
                outline.append(q)
        return outline[:max(6, len(sub_questions) + 1)]

    def _key_findings(
        self,
        question: str,
        validated_claims: Optional[Sequence[Any]],
        sections: List[Tuple[str, str]],
        page_lookup: Dict[Any, Any],
        number: Callable[[Passage], int],
        limit: int = 8,
    ) -> List[str]:
        """
        Up to `limit` verified claims most relevant to the question that the sections do not
        already state, each cited to its page. Claims were extracted with verbatim evidence and
        checked against it, so listing them adds coverage without new model-written text.
        """
        claims = [
            c for c in (validated_claims or [])
            if getattr(c, "validation_status", "SUPPORTED") == "SUPPORTED" and c.page_id in page_lookup
        ]
        if not claims:
            return []

        written = [
            set(tokens(_CITATION_RE.sub("", sentence)))
            for _, text in sections
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", text)
        ]
        written = [w for w in written if len(w) >= 3]

        def already_written(terms: Set[str]) -> bool:
            # Containment rather than Jaccard: a short claim inside a longer sentence is covered
            return any(len(terms & w) / len(terms) >= 0.7 for w in written if terms)

        candidates = []
        for c in claims:
            terms = set(tokens(c.claim_text))
            if len(terms) >= 3 and not already_written(terms):
                candidates.append((c, terms))
        if not candidates:
            return []

        scores = None
        if self.pair_scorer is not None:
            try:
                scores = self.pair_scorer([[question, c.claim_text] for c, _ in candidates])
            except Exception as e:
                logger.warning(f"Key finding scoring failed, using support scores: {e}")
        if scores is not None:
            # Absolute floor: a positive reranker logit means the claim bears on the question
            relevant = [float(x) > 0.0 for x in scores]
            relevance = _normalize_scores(scores)
        else:
            q_terms = set(tokens(question))
            relevance = [len(t & q_terms) / (len(q_terms) or 1) for _, t in candidates]
            relevant = [r >= 0.3 for r in relevance]
        # What several sites state was already judged to belong in the answer
        agreed = [getattr(c, "sites", 1) > 1 for c, _ in candidates]
        relevant = [r or a for r, a in zip(relevant, agreed)]

        specificity = self._specificity([t for _, t in candidates], set(tokens(question)))
        ranked = sorted(
            range(len(candidates)),
            key=lambda i: (
                0.6 * relevance[i]
                + 0.4 * specificity[i]
                + 0.1 * (getattr(candidates[i][0], "support_score", 0.0) or 0.0)
            ),
            reverse=True,
        )
        chosen: List[int] = []
        for i in ranked:
            if not relevant[i]:
                continue
            if any(_jaccard(candidates[i][1], candidates[j][1]) >= 0.5 for j in chosen):
                continue
            chosen.append(i)
            if len(chosen) >= limit:
                break

        # Every verified claim, to find other sites that state the same fact
        all_supported = [(c, set(tokens(c.claim_text))) for c in claims]

        def cite(claim) -> int:
            page = page_lookup[claim.page_id]
            return number(Passage(page_id=claim.page_id, url=page.url,
                                  title=getattr(page, "title", None) or page.url, text=claim.evidence_snippet))

        lines = []
        for i in chosen:
            claim, terms = candidates[i]
            numbers = [cite(claim)]
            # Corroboration: the same fact verified on other sites is cited too (up to 3 sources)
            domains = {_site(page_lookup[claim.page_id].url)}
            for other, other_terms in all_supported:
                site = _site(page_lookup[other.page_id].url)
                if len(numbers) >= 3 or site in domains:
                    continue
                if _jaccard(terms, other_terms) >= 0.45:
                    domains.add(site)
                    numbers.append(cite(other))
            text = claim.claim_text.strip().rstrip(".")
            lines.append(f"{text} " + "".join(f"[{n}]" for n in dict.fromkeys(numbers)) + ".")
        return lines

    async def _choose_key_findings(self, question: str, shortlist: List[str], limit: int = 8) -> List[str]:
        """Let the model pick the findings that matter most for the question, by index only."""
        if len(shortlist) <= limit:
            return shortlist
        listing = "\n".join(f"[{i}] {_CITATION_RE.sub('', line).strip()}" for i, line in enumerate(shortlist))
        prompt = (
            f"Research question: {question}\n\n"
            f"Verified findings:\n{listing}\n\n"
            f"Choose up to {limit} findings that matter most for answering the research question: specific "
            "facts about how or why (mechanisms, steps, causes, components, numbers). Skip findings that "
            "are generic, only say where something was used, or merely restate the question. Never choose "
            "two findings that state the same fact in different words; each chosen finding must add "
            "something new.\n\n"
            'Respond ONLY with JSON: {"chosen": [indices in order of importance]}\n'
        )
        schema = {
            "type": "object",
            "properties": {"chosen": {"type": "array", "maxItems": limit, "items": {"type": "integer"}}},
            "required": ["chosen"],
        }
        try:
            raw = await self.llm_service.generate_response(prompt, schema=schema, stage="answer_key_findings", max_tokens=120)
            picked = []
            for i in json.loads(raw).get("chosen", []):
                if isinstance(i, int) and 0 <= i < len(shortlist) and i not in picked:
                    picked.append(i)
        except Exception as e:
            logger.warning(f"Choosing key findings failed, using the heuristic order: {e}")
            return shortlist[:limit]
        return [shortlist[i] for i in picked] or shortlist[:limit]

    @staticmethod
    def _attribute_citations(text: str, numbered: List[Tuple[int, Passage]], min_support: float = 0.6) -> str:
        """
        Enforce "every factual statement is cited" mechanically. A sentence without a citation gets
        one when a source passage contains most of its content words; otherwise it is removed,
        unless it is a short connective phrase. Bracketed notes that are not citations, such as
        "[not cited, ...]", are stripped.
        """
        valid = {n for n, _ in numbered}
        passage_terms = [(n, set(tokens(p.text))) for n, p in numbered]
        out_lines: List[str] = []
        lines = (text or "").splitlines()
        for index, line in enumerate(lines):
            line = re.sub(r"\s*\[(?!\d)[^\]]*\]", "", line)
            if _TABLE_ROW_RE.match(line):
                row = AnswerSynthesizer._attribute_table_row(line, lines[index + 1:index + 2], valid, passage_terms, min_support)
                if row:
                    out_lines.append(row)
                continue
            marker_match = re.match(r"^\s*(?:[-*]|\d+[.)])\s+", line)
            marker = marker_match.group(0) if marker_match else ""
            kept = []
            for sentence in split_sentences(line[len(marker):]):
                cited = [int(x) for x in re.findall(r"\[(\d+)\]", sentence)]
                if any(c in valid for c in cited):
                    kept.append(sentence)
                    continue
                terms = set(tokens(sentence))
                if len(terms) < 4:
                    kept.append(sentence)  # connective phrase, nothing to verify
                    continue
                best_n, best_overlap = None, 0.0
                for n, p_terms in passage_terms:
                    overlap = len(terms & p_terms) / len(terms)
                    if overlap > best_overlap:
                        best_n, best_overlap = n, overlap
                if best_n is not None and best_overlap >= min_support:
                    body = sentence.rstrip()
                    end = body[-1] if body and body[-1] in ".!?" else ""
                    kept.append(f"{body[:-1] if end else body} [{best_n}]{end}")
                else:
                    logger.info(f"Dropping unsupported sentence: {sentence[:100]!r}")
            if kept:
                out_lines.append(marker + " ".join(kept))
            elif not line.strip():
                out_lines.append("")
        return re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip()

    @staticmethod
    def _attribute_table_row(
        line: str, following: List[str], valid: Set[int], passage_terms: List[Tuple[int, Set[str]]], min_support: float,
    ) -> Optional[str]:
        """
        A table row with its source cited in the last cell, or None when no source supports it. The header
        and the line under it state no facts, so they stay as they are.
        """
        line = line.strip()
        if _TABLE_DIVIDER_RE.match(line) or (following and _TABLE_DIVIDER_RE.match(following[0])):
            return line
        if any(int(n) in valid for n in re.findall(r"\[(\d+)\]", line)):
            return line
        terms = set(tokens(line))
        support = [(len(terms & p_terms) / len(terms), n) for n, p_terms in passage_terms] if terms else []
        overlap, best = max(support, key=lambda pair: pair[0], default=(0.0, None))
        if best is None or overlap < min_support:
            logger.info(f"Dropping unsupported table row: {line[:100]!r}")
            return None
        return f"{line.rstrip('|').rstrip()} [{best}] |"

    @staticmethod
    def _drop_paraphrased_findings(findings: List[str], sections: List[Tuple[str, str]]) -> List[str]:
        """
        Remove key findings that paraphrase an earlier finding or a sentence the sections already
        contain. Word-overlap checks miss paraphrases; this uses sentence embeddings, and does
        nothing when no embedding model is available.
        """
        if not findings:
            return findings
        plain = [_CITATION_RE.sub("", f).strip() for f in findings]
        written = [
            _CITATION_RE.sub("", sentence).strip()
            for _, text in sections
            for sentence in split_sentences(text)
            if len(sentence.split()) >= 5
        ]
        keep = keep_distinct(plain, already_stated=written)
        if keep is None:
            return findings
        return [findings[i] for i in keep]

    @staticmethod
    def _specificity(term_sets: List[Set[str]], question_terms: Set[str]) -> List[float]:
        """
        How much specific information each claim adds beyond the question's own words, scored
        by the rarity of its other terms across all candidate claims (and a bonus for numbers).
        "Cas9 cuts 3 bp upstream of the NGG PAM" scores high; "CRISPR-Cas9 can edit genes in
        mice" mostly restates the question and scores low. Normalised to 0..1.
        """
        import math as _math

        n = len(term_sets)
        df: Dict[str, int] = defaultdict(int)
        for terms in term_sets:
            for t in terms:
                df[t] += 1
        raw = []
        for terms in term_sets:
            novel = [t for t in terms if t not in question_terms]
            if not novel:
                raw.append(0.0)
                continue
            idf = sum(_math.log(1 + n / df[t]) for t in novel)
            numbers = sum(1 for t in novel if any(ch.isdigit() for ch in t))
            raw.append(idf / (len(terms) ** 0.5) + 0.5 * numbers)
        return _normalize_scores(raw)

    @staticmethod
    def _drop_repeated_sentences(
        sections: List[Tuple[str, str]], threshold: float = 0.7
    ) -> List[Tuple[str, str]]:
        """
        Remove sentences that nearly repeat a sentence from an earlier section (or earlier in the
        same section). Similarity is word overlap, ignoring citation markers. A section's opening
        sentence is its direct answer, so it stays while the section still adds something else.
        A section left with nothing new is dropped.
        """
        seen: List[Set[str]] = []
        seen_openings: List[Set[str]] = []
        seen_rows: List[Set[str]] = []
        cleaned: List[Tuple[str, str]] = []
        for heading, text in sections:
            text = AnswerSynthesizer._drop_repeated_tables(text, seen_rows)
            kept_lines: List[str] = []
            opening = True
            adds_something = False
            for line in text.splitlines():
                if _TABLE_ROW_RE.match(line):
                    # Rows of one table are alike by design
                    kept_lines.append(line)
                    adds_something = True
                    continue
                prefix = re.match(r"^\s*(?:[-*]|\d+[.)])\s+", line)
                marker = prefix.group(0) if prefix else ""
                body = line[len(marker):]
                kept_sentences = []
                for sentence in split_sentences(body):
                    terms = set(tokens(_CITATION_RE.sub("", sentence)))
                    if len(terms) >= 4:
                        repeated = any(_jaccard(terms, prior) >= threshold for prior in seen)
                        repeated_opening = opening and any(_jaccard(terms, prior) >= threshold for prior in seen_openings)
                        if repeated_opening or (repeated and not opening):
                            opening = False
                            continue
                        if opening:
                            seen_openings.append(terms)
                        opening = False
                        adds_something = adds_something or not repeated
                    elif terms:
                        adds_something = True
                    if terms:
                        seen.append(terms)
                    kept_sentences.append(sentence)
                rebuilt = " ".join(x for x in kept_sentences if x.strip())
                if rebuilt.strip():
                    kept_lines.append(marker + rebuilt)
                elif not line.strip():
                    kept_lines.append("")
            new_text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip()
            if new_text and adds_something:
                cleaned.append((heading, new_text))
        return cleaned

    @staticmethod
    def _drop_repeated_tables(text: str, seen_rows: List[Set[str]]) -> str:
        """Remove a table whose rows mostly appear in earlier sections. Adds the rows it keeps to `seen_rows`."""
        kept: List[str] = []
        new_rows: List[Set[str]] = []
        for is_table, block in itertools.groupby(text.splitlines(), key=lambda line: bool(_TABLE_ROW_RE.match(line))):
            lines = list(block)
            if is_table:
                start = next((i + 1 for i, line in enumerate(lines) if _TABLE_DIVIDER_RE.match(line)), 0)
                rows = [set(tokens(_CITATION_RE.sub("", line))) for line in lines[start:]]
                repeated = sum(any(_jaccard(row, old) >= 0.6 for old in seen_rows) for row in rows if row)
                if rows and repeated > len(rows) / 2:
                    continue
                new_rows += [row for row in rows if row]
            kept += lines
        seen_rows += new_rows
        return "\n".join(kept)

    @staticmethod
    def _covered_points(sections: List[Tuple[str, str]], max_chars: int = 900) -> str:
        """Sentences already written in earlier sections, without citations, to avoid repeating them."""
        sentences: List[str] = []
        for _, text in sections:
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
                sentence = _CITATION_RE.sub("", sentence).strip(" -*")
                if len(sentence) > 25:
                    sentences.append(f"- {sentence}")
        covered = "\n".join(sentences)
        return covered[:max_chars]

    async def _grade_answer(
        self, question: str, sub_questions: List[str], sections: List[Tuple[str, str]]
    ) -> Optional[List[Dict[str, str]]]:
        """Ask the model which sub-questions the written report actually answers."""
        report = "\n\n".join(f"### {heading}\n{_CITATION_RE.sub('', text)}" for heading, text in sections)
        listing = "\n".join(f"[{i}] {q}" for i, q in enumerate(sub_questions))
        prompt = (
            "Below is a research report and a numbered list of sub-questions.\n"
            "For each sub-question, judge whether the report answers it with specific information: "
            "\"answered\" (specific answer given), \"partial\" (touched on, but key details missing) or "
            "\"unanswered\".\n\n"
            f"Research question: {question}\n\nSub-questions:\n{listing}\n\nReport:\n{report}\n\n"
            "Respond ONLY with JSON: {\"grades\": [{\"index\": 0, \"status\": \"answered\"}, ...]}\n"
        )
        schema = {
            "type": "object",
            "properties": {
                "grades": {
                    "type": "array",
                    "maxItems": len(sub_questions),
                    "items": {
                        "type": "object",
                        "properties": {
                            "index": {"type": "integer"},
                            "status": {"type": "string", "enum": ["answered", "partial", "unanswered"]},
                        },
                        "required": ["index", "status"],
                    },
                }
            },
            "required": ["grades"],
        }
        try:
            raw = await self.llm_service.generate_response(prompt, schema=schema, stage="answer_grading", max_tokens=300)
            grades = {int(g["index"]): g["status"] for g in json.loads(raw).get("grades", [])}
        except Exception as e:
            logger.warning(f"Grading the written answer failed: {e}")
            return None
        if not grades:
            return None
        return [{"sub_question": q, "status": grades.get(i, "unanswered")} for i, q in enumerate(sub_questions)]

    @staticmethod
    def _claim_source_number(claim, sources: List[Passage], page_lookup: Dict[Any, Any]) -> Optional[int]:
        """Number of a source passage from the claim's page, adding its evidence as a source if needed."""
        number = next(
            (n for n, s in enumerate(sources, start=1) if s.page_id is not None and s.page_id == claim.page_id),
            None,
        )
        if number is not None:
            return number
        page = page_lookup.get(claim.page_id)
        if page is None:
            return None
        sources.append(Passage(
            page_id=claim.page_id,
            url=page.url,
            title=getattr(page, "title", None) or page.url,
            text=claim.evidence_snippet,
        ))
        return len(sources)

    @staticmethod
    def _strip_heading(text: str) -> str:
        lines = (text or "").strip().splitlines()
        while lines and (lines[0].lstrip().startswith("#") or lines[0].strip().lower().rstrip(":") == "section"):
            lines = lines[1:]
        return "\n".join(lines).strip()

    @staticmethod
    def _clean_markdown_tables(text: str) -> str:
        """
        Repair common small-model Markdown table glitches:
        - Move trailing citation markers (e.g. '| col | [12]') inside the last table cell.
        - Strip citation markers from table separator lines ('| --- | [12]').
        - Drop orphan separator lines that have no header row above them.
        - Drop a header whose rows were all removed.
        """
        divider_re = _TABLE_DIVIDER_RE
        trailing_cite_re = re.compile(r"^(.*?\|)\s*((?:\[\d+\]\s*)+)$")
        lines = text.splitlines()
        cleaned: List[str] = []
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("|"):
                cite_match = trailing_cite_re.match(stripped)
                if cite_match:
                    row_body, cites = cite_match.group(1), cite_match.group(2).strip()
                    next_line = lines[idx + 1].strip() if idx + 1 < len(lines) else ""
                    is_header = bool(divider_re.match(next_line))
                    if divider_re.match(row_body) or is_header:
                        stripped = row_body
                    else:
                        stripped = f"{row_body[:-1].rstrip()} {cites} |"
                if divider_re.match(stripped):
                    prev = cleaned[-1].strip() if cleaned else ""
                    if not prev.startswith("|") or divider_re.match(prev):
                        # Orphan divider with no valid header row above it
                        continue
                cleaned.append(stripped)
            else:
                cleaned.append(line)
        kept: List[str] = []
        for idx, line in enumerate(cleaned):
            if divider_re.match(line) and not (idx + 1 < len(cleaned) and cleaned[idx + 1].startswith("|")):
                kept.pop()
                continue
            kept.append(line)
        return "\n".join(kept)

    @staticmethod
    def _finalize_citations(raw_answer: str, sources: List[Passage]) -> tuple[str, List[Dict[str, Any]]]:
        """
        Drop any references section the model appended, remove citations to sources that
        do not exist, and renumber the remaining ones in order of first use.
        """
        lines = raw_answer.strip().splitlines()
        kept: List[str] = []
        skipping = False
        for line in lines:
            if _REFERENCE_HEADING_RE.match(line):
                skipping = True
                continue
            # A references block ends at the next section heading
            if skipping and line.lstrip().startswith("#"):
                skipping = False
            if not skipping:
                kept.append(line)
        text = "\n".join(kept).strip()
        text = AnswerSynthesizer._clean_markdown_tables(text)

        renumber: Dict[int, int] = {}

        def _replace(match: re.Match) -> str:
            numbers = [int(n) for n in re.split(r"\s*[,;]\s*", match.group(1))]
            out = []
            for n in numbers:
                if 1 <= n <= len(sources):
                    if n not in renumber:
                        renumber[n] = len(renumber) + 1
                    out.append(f"[{renumber[n]}]")
            return "".join(out)

        text = _CITATION_RE.sub(_replace, text)
        # Tidy spaces left behind by removed citations
        text = re.sub(r"[ \t]+([.,;:])", r"\1", text)
        text = AnswerSynthesizer._clean_markdown_tables(text)

        citations = []
        for original, num in sorted(renumber.items(), key=lambda item: item[1]):
            source = sources[original - 1]
            citations.append({
                "number": num,
                "url": source.url,
                "title": source.title,
                "page_id": str(source.page_id) if source.page_id else None,
                "passage": source.text,
            })
        return text, citations
