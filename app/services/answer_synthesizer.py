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
from app.services.report_checks import (
    HEADING_RE, MAX_PAGE_CHARS, Doubt, Unit, about_subject, is_table_divider, doubtful_numbers, facts_about, frequent_names, units_of,
)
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
    Split page text into passages of up to max_chars, keeping paragraphs and tables together where
    possible. A passage that starts in the middle of a section begins with that section's heading, because
    a table or a list often says what it is about only there.
    """
    # Headings and tables stand apart, also on pages that leave no empty line around them
    lines: List[str] = []
    previous = ""
    for line in (text or "")[:MAX_PAGE_CHARS].splitlines():
        kind = "heading" if HEADING_RE.match(line) else "table" if line.lstrip().startswith("|") else "text"
        if lines and (kind != previous or kind == "heading"):
            lines.append("")
        lines.append(line)
        previous = kind
    text = "\n".join(lines)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    passages: List[str] = []
    current = ""
    heading = ""
    for para in paragraphs:
        # Break oversized paragraphs at sentence boundaries, and tables between rows
        pieces = [para]
        if len(para) > max_chars and _TABLE_ROW_RE.match(para):
            pieces = _split_table(para, max_chars)
        elif len(para) > max_chars:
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
            is_heading = bool(HEADING_RE.match(piece)) and "\n" not in piece
            # A heading belongs with what follows it
            room = max_chars * 0.8 if is_heading else max_chars
            if current and len(current) + len(piece) + 2 > room:
                passages.append(current)
                current = "" if is_heading else heading
            current = f"{current}\n\n{piece}".strip()
            if is_heading:
                heading = piece[:MAX_HEADING_CHARS]
    if current and current != heading:
        passages.append(current)
    return [p for p in passages if len(p) >= _MIN_PASSAGE_CHARS]


def _split_table(table: str, max_chars: int) -> List[str]:
    """Parts of a table, each starting with its column names."""
    rows = table.splitlines()
    top = rows[:2] if len(rows) > 1 and is_table_divider(rows[1]) else []
    rows = rows[len(top):]
    # Column names that fill a passage by themselves are not worth repeating
    top_size = sum(map(len, top)) + len(top)
    if top_size > max_chars // 3:
        top, top_size = [], 0
    parts, part, size = [], list(top), top_size
    for row in rows:
        row = row[:max_chars - top_size]
        if len(part) > len(top) and size + len(row) > max_chars:
            parts.append("\n".join(part))
            part, size = list(top), top_size
        part.append(row)
        size += len(row) + 1
    return [*parts, "\n".join(part)]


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


MAX_HEADING_CHARS = 200
_REFERS_BACK_RE = re.compile(r"^(?:It|Its|They|Their|This|These|Both|The (?:model|system|tool|series|family|latter|former))\b")
# Most things a report compares one by one, and most doubtful statements it asks the model about
MAX_OPTIONS = 12
MAX_DOUBTS = 40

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
        subject, options = await self._subject(question)
        # Similar names get mixed up when things are compared. Elsewhere, background pages are worth keeping
        on_subject = await asyncio.to_thread(about_subject, pages, subject) if options else pages
        if len(on_subject) < len(pages):
            logger.info(f"Leaving out {len(pages) - len(on_subject)} pages that never mention {subject}")
            kept = {getattr(p, "id", None) for p in on_subject}
            validated_claims = [c for c in validated_claims or [] if c.page_id in kept]
        considered, pages = len(pages), on_subject
        if sub_questions:
            result = await self._synthesize_sections(
                question, sub_questions, pages, validated_claims, sub_question_status, options, subject)
            return {**result, "sources_considered": considered}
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
        options: str = "",
        subject: Sequence[str] = (),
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

        units = await asyncio.to_thread(lambda: {p.url: units_of(p.content) for p in pages})
        facts = await self._main_options(options, pages, units, question, subject) if options else {}
        names = list(facts)
        if names:
            profiles = await self._write_profiles(question, options, facts, number)
            if profiles:
                sections.insert(0, ("The main options", profiles))
        checked = _SourceCheck(self, pages, facts, units, sources, number)
        sections = [(heading, await checked.keep_supported(text)) for heading, text in sections]
        sections = await checked.drop_false_claims([(h, t) for h, t in sections if t])
        sections = await checked.drop_contradictions(sections)
        if not sections:
            raise AnswerSynthesisError("No statement in the answer was supported by its sources.")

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
        written_for = [q for q in sub_questions if q in dict(sections)]
        final_status = await self._grade_answer(question, sub_questions, sections) or list(sub_question_status or [])
        for item in final_status:
            if item["sub_question"] not in written_for and item.get("status") == "answered":
                item["status"] = "partial"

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
            overview = await checked.keep_supported(
                self._attribute_citations(overview, list(enumerate(sources, start=1))))
        key_findings = [line for line in [await checked.keep_supported(line) for line in key_findings] if line]
        summary = dict(await checked.drop_false_claims([("overview", overview), ("findings", "\n".join(key_findings))]))
        overview, key_findings = summary.get("overview", ""), summary.get("findings", "").splitlines()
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
        report_words = f" {' '.join(re.findall(r'[a-z0-9.]+', ' '.join(parts).lower()))} "
        left_out = [n for n in names if f" {' '.join(re.findall(r'[a-z0-9.]+', n.lower()))} " not in report_words]
        if left_out:
            gap_lines.append(f"- Discussed by several sources but not covered here: {', '.join(left_out)}")
        if gap_lines:
            parts.append("### Gaps and uncertainties\n" + "\n".join(dict.fromkeys(gap_lines)))

        answer_markdown, citations = self._finalize_citations("\n\n".join(parts), sources)
        result = {"answer_markdown": answer_markdown, "citations": citations, "sources_considered": len(pages)}
        if final_status:
            points = {"answered": 1.0, "partial": 0.5, "unanswered": 0.0}
            result["sub_question_status"] = final_status
            coverage = sum(points.get(i.get("status"), 0.0) for i in final_status) / len(final_status)
            # A comparison that leaves out half of the main options is not complete, however good the rest is
            result["coverage"] = min(coverage, 1 - len(left_out) / len(names)) if names else coverage
        return result

    async def _subject(self, question: str) -> Tuple[List[str], str]:
        """Names for what the question is about, and the kind of things it asks to compare, if it does."""
        try:
            raw = await self.llm_service.generate_response(
                f"Question: {question}\n\n"
                '"subject": 2 to 6 short names for what the question is about, with its abbreviation and other common '
                "names, such that any page about it uses at least one of them. No qualities (speed, price), no years, "
                "no words as general as \"model\" or \"method\". If the question names specific things, list those.\n"
                '"options": if the question asks to compare, rank, list or choose between things, the kind of things in '
                'a few words, such as "note-taking apps"; otherwise "".\n\nReply as JSON.',
                schema={"type": "object", "properties": {
                    "subject": {"type": "array", "minItems": 1, "maxItems": 6, "items": {"type": "string"}},
                    "options": {"type": "string"}}, "required": ["subject", "options"]},
                stage="answer_subject", max_tokens=150,
            )
            reply = json.loads(raw)
            subject = [s.strip() for s in reply.get("subject") or [] if isinstance(s, str) and len(s.strip()) > 1]
            options = reply.get("options")
            return subject, options.strip()[:80] if isinstance(options, str) else ""
        except Exception as e:
            logger.warning(f"Naming the subject failed, using every page: {e}")
            return [], ""

    async def _main_options(
        self, options: str, pages: Sequence[Any], units: Dict[str, List[Unit]], question: str, subject: Sequence[str],
    ) -> Dict[str, List[Tuple[Any, str]]]:
        """
        The things to compare that the most sites talk about, each with what the sources say about it. The
        model only picks from names the pages use, and each pick is confirmed by the lines about it.
        """
        general = {s.lower() for s in subject}
        found = [f for f in await asyncio.to_thread(frequent_names, pages, 180) if f[0].lower() not in general]
        picked: List[str] = []
        for start in range(0, len(found), 60):
            part = [name for name, _ in found[start:start + 60]]
            listed = "\n".join(f"{i}. {name}" for i, name in enumerate(part, 1))
            try:
                raw = await self.llm_service.generate_response(
                    f"Names found on web pages about {options}:\n{listed}\n\n"
                    f"Which of them are names of individual {options}? Leave out companies, licenses, tools, "
                    f"benchmarks, general words, and things that are not {options}.\n\n"
                    'Reply as JSON: {"chosen": [numbers]}',
                    schema={"type": "object", "properties": {
                        "chosen": {"type": "array", "maxItems": 25, "items": {"type": "integer"}}}, "required": ["chosen"]},
                    stage="answer_names", max_tokens=160,
                )
                chosen = {n for n in json.loads(raw).get("chosen") or [] if isinstance(n, int)}
                picked += [name for i, name in enumerate(part, 1) if i in chosen]
            except Exception as e:
                logger.warning(f"Finding the main names failed: {e}")
        def full_name(name: str) -> str:
            """"Qwen3" names chat models too, and "Qwen3-TTS-12Hz" is one version: both stand for "Qwen3-TTS"."""
            related = [f for f, _ in found if any(g in f.lower() for g in general) and (
                re.match(rf"{re.escape(f)}\b", name, re.I) or re.match(rf"{re.escape(name)}\b", f, re.I))]
            return min(related, key=len, default=name)

        picked = list(dict.fromkeys(full_name(name) for name in picked))
        wanted = set(tokens(question))
        confirmed: Dict[str, List[Tuple[Any, str]]] = {}
        for name in picked:
            # "Kokoro" already stands for "Kokoro-82M"
            if len(confirmed) == MAX_OPTIONS or any(re.match(rf"{re.escape(n)}\b", name, re.I) for n in confirmed):
                continue
            facts = await asyncio.to_thread(facts_about, name, pages, units, wanted, 6)
            if len(facts) > 1 and await self._is_one_of(name, options, facts):
                confirmed[name] = facts
        return confirmed if len(confirmed) > 1 else {}

    async def _is_one_of(self, name: str, options: str, facts: List[Tuple[Any, str]]) -> bool:
        lines = "\n".join(f"- {text[:300]}" for _, text in facts[:4])
        try:
            raw = await self.llm_service.generate_response(
                f"Lines about {name}:\n{lines}\n\nQuestion: is {name} one of the {options}? It is not if it is a "
                f"company, a tool, a feature, or lacks something that \"{options}\" requires.\n\nReply as JSON.",
                schema={"type": "object", "properties": {"what_it_is": {"type": "string"}, "is_one": {"type": "boolean"}},
                        "required": ["what_it_is", "is_one"]},
                stage="answer_name_check", max_tokens=80,
            )
            return json.loads(raw).get("is_one") is True
        except Exception:
            return False

    async def _write_profiles(
        self, question: str, options: str, facts: Dict[str, List[Tuple[Any, str]]], number: Callable[[Passage], int],
    ) -> str:
        """One entry per main option, from the sentences and table rows that say most about each."""
        written: List[str] = []
        names = list(facts)
        for start in range(0, len(names), 4):
            blocks, numbered = [], []
            for name in names[start:start + 4]:
                lines = []
                for page, text in facts[name]:
                    passage = Passage(page_id=getattr(page, "id", None), url=page.url,
                                      title=getattr(page, "title", None) or page.url, text=text)
                    numbered.append((number(passage), passage))
                    lines.append(f"[{numbered[-1][0]}] {text}")
                blocks.append(f"{name}:\n" + "\n".join(lines))
            try:
                text = await self.llm_service.generate_response(
                    f"Question: {question}\n\nWhat sources say about some {options}:\n\n" + "\n\n".join(blocks) + "\n\n"
                    f"Write exactly {len(blocks)} bullets, one for each name above and no others: \"- **Name**: ...\", "
                    "with two to four short sentences on what the question asks about, one fact in each. Keep exact numbers together with their "
                    "conditions, such as the hardware or who measured them. Cite the source of every fact as [n]. Use "
                    "only the lines above, and leave out a point they do not cover.",
                    stage="answer_profiles", max_tokens=600,
                )
            except Exception as e:
                logger.warning(f"Describing {names[start:start + 4]} failed: {e}")
                continue
            for line in self._attribute_citations(self._strip_heading(text), numbered).splitlines():
                label = re.match(r"^\s*[-*]\s+\*\*(.+?)\*\*", line)
                name = next((n for n in names[start:start + 4] if label and n.lower() in label.group(1).lower()), None)
                if name and not any(w.startswith(f"- **{name}**") for w in written):
                    written.append(f"- **{name}**" + line[label.end():])
        return "\n".join(written)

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
        if is_table_divider(line) or (following and is_table_divider(following[0])):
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
                start = next((i + 1 for i, line in enumerate(lines) if is_table_divider(line)), 0)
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
                    is_header = bool(is_table_divider(next_line))
                    if is_table_divider(row_body) or is_header:
                        stripped = row_body
                    else:
                        stripped = f"{row_body[:-1].rstrip()} {cites} |"
                if is_table_divider(stripped):
                    prev = cleaned[-1].strip() if cleaned else ""
                    if not prev.startswith("|") or is_table_divider(prev):
                        # Orphan divider with no valid header row above it
                        continue
                cleaned.append(stripped)
            else:
                cleaned.append(line)
        kept: List[str] = []
        for idx, line in enumerate(cleaned):
            if is_table_divider(line) and not (idx + 1 < len(cleaned) and cleaned[idx + 1].startswith("|")):
                if kept and kept[-1].startswith("|"):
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
                # The heading marks are for the model; people see the quote as plain text
                "passage": re.sub(r"(?m)^#{1,6}\s+", "", source.text),
            })
        return text, citations


class _SourceCheck:
    """
    Removes statements whose numbers belong to something else in the source, and statements that contradict
    the rest of the report and turn out to be the wrong ones.
    """

    def __init__(self, writer: AnswerSynthesizer, pages: Sequence[Any], facts: Dict[str, List[Tuple[Any, str]]],
                 units: Dict[str, List[Unit]], sources: List[Passage], number: Callable[[Passage], int]):
        self.writer, self.facts, self.units, self.sources, self.number = writer, facts, units, sources, number
        self.names = list(facts)
        self.pages = {p.url: p for p in pages}
        self._asked = 0

    def _cited(self, statement: str) -> List[Any]:
        numbers = {int(n) for group in _CITATION_RE.findall(statement) for n in re.findall(r"\d+", group)}
        urls = [self.sources[n - 1].url for n in sorted(numbers) if 1 <= n <= len(self.sources)]
        return [self.pages[u] for u in urls if u in self.pages]

    async def keep_supported(self, text: str) -> str:
        lines = text.splitlines()
        kept: List[str] = []
        for i, line in enumerate(lines):
            if _TABLE_ROW_RE.match(line):
                is_header = is_table_divider(line) or (i + 1 < len(lines) and is_table_divider(lines[i + 1]))
                fixed = line if is_header else await self._checked(line)
                if fixed:
                    kept.append(fixed)
                continue
            marker, label, sentences = self._parts(line)
            rebuilt = self._joined(marker, label, [(x, await self._checked(x, label)) for x in sentences])
            if rebuilt or not line.strip():
                kept.append(rebuilt)
        return AnswerSynthesizer._clean_markdown_tables(re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip())

    @staticmethod
    def _parts(line: str) -> Tuple[str, str, List[str]]:
        """
        A line as its bullet and bold name, the name alone, and its sentences: every sentence of
        "- **Kokoro**: It is small. It runs on a CPU." is about Kokoro.
        """
        marker, label = re.match(r"^(\s*(?:(?:[-*]|\d+[.)])\s+)?(?:\*\*([^*]+?)(?::\*\*|\*\*:)\s+)?)", line).groups()
        return marker, label or "", split_sentences(line[len(marker):])

    @staticmethod
    def _joined(marker: str, label: str, sentences: List[Tuple[str, str]]) -> str:
        """The line without its removed sentences, or "" when nothing is left. Pairs of (before, after)."""
        kept, orphaned = [], False
        for _, after in sentences:
            # "It needs 6 GB" must not be read as being about whatever now stands before it
            if after and not (orphaned and not label and _REFERS_BACK_RE.match(after)):
                kept.append(after)
                orphaned = False
            else:
                orphaned = True
        return marker + " ".join(kept) if " ".join(kept).strip(" *:") else ""

    @staticmethod
    def _said(label: str, sentence: str) -> str:
        return f"{label}: {sentence}" if label else sentence

    def _doubt(self, statement: str, pages: Sequence[Any], label: str) -> Optional[Doubt]:
        if label and not any(n.lower() in statement.lower() for n in self.names):
            statement = f"{label}: {statement}"
        return doubtful_numbers(statement, pages, self.names, self.units)

    async def _checked(self, statement: str, label: str = "") -> str:
        """The statement, with a better citation if another page supports it, or "" when none does."""
        cited = self._cited(statement)
        if not cited:
            return statement
        doubt = self._doubt(statement, cited, label)
        if doubt is None:
            return statement
        for page in self.pages.values():
            if page not in cited and self._doubt(statement, [page], label) is None:
                unit = next((u for u in self.units[page.url] if set(doubt.numbers) & u.numbers), None)
                n = self.number(Passage(page_id=getattr(page, "id", None), url=page.url,
                                        title=getattr(page, "title", None) or page.url, text=unit.text if unit else ""))
                bare = _CITATION_RE.sub("", statement).rstrip()
                end = re.search(r"\s*[|.!?]*$", bare).group(0)
                return f"{bare[:len(bare) - len(end)].rstrip()} [{n}]{' |' if '|' in end else end.strip()}"
        if doubt.excerpts and self._asked < MAX_DOUBTS and await self._agrees(statement, doubt):
            return statement
        logger.info(f"Dropping a statement whose numbers {doubt.numbers} are not given for {doubt.about}: {statement[:140]!r}")
        return ""

    async def _agrees(self, statement: str, doubt: Doubt) -> bool:
        self._asked += 1
        excerpts = "\n".join(f"- {e}" for e in doubt.excerpts)
        try:
            raw = await self.writer.llm_service.generate_response(
                f"Excerpts from a source:\n{excerpts}\n\nStatement: {_CITATION_RE.sub('', statement).strip(' |')}\n\n"
                f"In the excerpts, what do the numbers {', '.join(doubt.numbers)} belong to? Then decide whether the "
                f"excerpts give them for {' and '.join(doubt.about)}, as the statement says. If they belong to something "
                "else, or the excerpts do not say, the answer is false.\n\nReply as JSON.",
                schema={"type": "object", "properties": {"belongs_to": {"type": "string"}, "supported": {"type": "boolean"}},
                        "required": ["belongs_to", "supported"]},
                stage="answer_number_check", max_tokens=120,
            )
            return json.loads(raw).get("supported") is True
        except Exception as e:
            logger.warning(f"Checking a number failed, keeping the statement: {e}")
            return True

    @staticmethod
    def _statements(sections: List[Tuple[str, str]]) -> List[str]:
        """Every cited sentence and table row of the report."""
        return [
            s for _, text in sections for line in text.splitlines() for marker, label, sentences in [_SourceCheck._parts(line)]
            for s in ([line] if _TABLE_ROW_RE.match(line) else [_SourceCheck._said(label, x) for x in sentences])
            if _CITATION_RE.search(s)
        ]

    async def drop_false_claims(self, sections: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        """Compares what the report says about each main option with what the sources say about it."""
        statements = list(dict.fromkeys(self._statements(sections)))
        wrong: Set[str] = set()
        for name, facts in self.facts.items():
            about = [s for s in statements if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", s, re.I) and s not in wrong]
            sheet = "\n".join(f"- {text[:350]}" for _, text in facts)
            # In a long list a small model overlooks some
            for start in range(0, min(len(about), 24), 6):
                part = about[start:start + 6]
                listed = "\n".join(f"{i}. {_CITATION_RE.sub('', s).strip(' -*|')}" for i, s in enumerate(part, 1))
                reply = await self._judge(
                    f"What sources say about {name}:\n{sheet}\n\nStatements from a report:\n{listed}\n\n"
                    f"Which statements say something about {name} that these lines show to be false, such as a wrong "
                    "license, a wrong owner or a wrong number? A statement that only adds something the lines do not "
                    'mention is not false. Usually there are none.\n\nReply as JSON: {"false": [numbers]}',
                    {"type": "object", "properties": {"false": {"type": "array", "maxItems": 6, "items": {"type": "integer"}}},
                     "required": ["false"]}, "answer_fact_sheet", 60)
                for n in reply.get("false") or []:
                    if isinstance(n, int) and 1 <= n <= len(part) and await self._is_false(part[n - 1], name, sheet):
                        wrong.add(part[n - 1])
        return self._remove(sections, wrong, "the sources say otherwise")

    async def _is_false(self, statement: str, name: str, sheet: str) -> bool:
        """A second look at one statement; a list is easy to misjudge."""
        reply = await self._judge(
            f"What sources say about {name}:\n{sheet}\n\nStatement: {_CITATION_RE.sub('', statement).strip(' -*|')}\n\n"
            f"Compare what the statement says about {name} with the lines.\n"
            '"verdict": "contradicted" if a line says the opposite or gives another value for the same thing under the same '
            'conditions (another machine, version or size is not the same), "agrees" if '
            'the lines say it, "not mentioned" if they do not cover it.\n"line": the line that decides it, or "".\n\n'
            "Reply as JSON.",
            {"type": "object", "properties": {
                "line": {"type": "string"}, "verdict": {"type": "string", "enum": ["contradicted", "agrees", "not mentioned"]}},
             "required": ["line", "verdict"]}, "answer_fact_check", 200)
        return reply.get("verdict") == "contradicted"

    async def _judge(self, prompt: str, schema: Dict[str, Any], stage: str, max_tokens: int) -> Dict[str, Any]:
        """One JSON reply, or nothing when the model gives none: a failed check never removes text."""
        try:
            reply = json.loads(await self.writer.llm_service.generate_response(
                prompt, schema=schema, stage=stage, max_tokens=max_tokens))
            return reply if isinstance(reply, dict) else {}
        except Exception as e:
            logger.warning(f"{stage} failed: {e}")
            return {}

    def _remove(self, sections: List[Tuple[str, str]], wrong: Set[str], why: str) -> List[Tuple[str, str]]:
        if wrong:
            logger.info(f"Dropping statements because {why}: {wrong}")
            sections = [(h, self._without(t, wrong)) for h, t in sections]
        return [(h, t) for h, t in sections if t.strip()]

    async def drop_contradictions(self, sections: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        """Finds statements that cannot both be true, and drops the one its own source does not support."""
        statements = self._statements(sections)[:90]
        if len(statements) < 4:
            return sections
        listed = "\n".join(f"{i}. {_CITATION_RE.sub('', s).strip(' -*|')}" for i, s in enumerate(statements, 1))
        try:
            raw = await self.writer.llm_service.generate_response(
                f"Statements from one report:\n{listed}\n\n"
                "Find pairs that contradict each other: both are about the same thing under the same conditions, and "
                "they cannot both be true. Different wording, different detail, or different conditions (such as other "
                "hardware or another version) is not a contradiction. Most reports have none.\n\n"
                'Reply as JSON: {"pairs": [[number, number], ...]}',
                schema={"type": "object", "properties": {"pairs": {"type": "array", "maxItems": 6, "items": {
                    "type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "integer"}}}}, "required": ["pairs"]},
                stage="answer_contradictions", max_tokens=150,
            )
            pairs = [p for p in json.loads(raw).get("pairs") or []
                     if len(p) == 2 and p[0] != p[1] and all(isinstance(n, int) and 1 <= n <= len(statements) for n in p)]
        except Exception as e:
            logger.warning(f"Looking for contradictions failed: {e}")
            return sections
        wrong: Set[str] = set()
        for a, b in pairs:
            one, other = statements[a - 1], statements[b - 1]
            if not await self._cannot_both_be_true(one, other):
                continue
            holds = [await self._stated(s) for s in (one, other)]
            if holds == [True, False] or holds == [False, True]:
                wrong.add(other if holds[0] else one)
        return self._remove(sections, wrong, "they contradict better supported ones")

    async def _cannot_both_be_true(self, one: str, other: str) -> bool:
        """A second look at one pair: in a long list, two different facts are easily taken for a conflict."""
        first, second = (_CITATION_RE.sub("", s).strip(" -*|") for s in (one, other))
        reply = await self._judge(
            f"A: {first}\nB: {second}\n\nName the thing and the property that A and B both give a value for, if there is one. "
            "Then decide: do they give different values for the same property of the same thing, so that one of them must be "
            "wrong? If they are about different things, properties, versions or conditions, the answer is false.\n\nReply as JSON.",
            {"type": "object", "properties": {"shared_property": {"type": "string"}, "one_must_be_wrong": {"type": "boolean"}},
             "required": ["shared_property", "one_must_be_wrong"]}, "answer_contradiction_check", 100)
        return reply.get("one_must_be_wrong") is True

    @staticmethod
    def _without(text: str, wrong: Set[str]) -> str:
        kept = []
        for line in text.splitlines():
            # A table row that is gone must not leave an empty line, which would end the table
            if _TABLE_ROW_RE.match(line):
                kept += [line] if line not in wrong else []
                continue
            marker, label, sentences = _SourceCheck._parts(line)
            pairs = [(x, "" if _SourceCheck._said(label, x) in wrong else x) for x in sentences]
            rest = line if all(after for _, after in pairs) else _SourceCheck._joined(marker, label, pairs)
            if rest or not line.strip():
                kept.append(rest)
        return AnswerSynthesizer._clean_markdown_tables("\n".join(kept)).strip()

    async def _stated(self, statement: str) -> bool:
        """Whether the cited page says this, going by the parts of it that share the most words."""
        terms = set(tokens(_CITATION_RE.sub("", statement)))
        near = sorted(
            ((len(terms & set(tokens(f"{u.context} {u.text}"))), p.url, u.index) for p in self._cited(statement) for u in self.units[p.url]),
            reverse=True)[:4]
        excerpts = [f"{self.units[url][i].context}: {self.units[url][i].text}"[:400] for _, url, i in near]
        if not excerpts:
            return False
        listed = "\n".join(f"- {e}" for e in excerpts)
        try:
            raw = await self.writer.llm_service.generate_response(
                f"Excerpts from a source:\n{listed}\n\nStatement: {_CITATION_RE.sub('', statement).strip(' -*|')}\n\n"
                "Do the excerpts say this, including every number, name and condition in it? Reply as JSON.",
                schema={"type": "object", "properties": {"stated": {"type": "boolean"}}, "required": ["stated"]},
                stage="answer_statement_check", max_tokens=20,
            )
            return json.loads(raw).get("stated") is True
        except Exception:
            return True
