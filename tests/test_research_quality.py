"""
Unit tests for the components that determine answer quality: retrieval filtering and
ranking, passage selection, citation handling, sub-question grading and planning.
"""
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.query import ResearchIntentPlan
from app.models.search import SearchCandidate
from app.models.session import SessionStatus
from app.repositories.session import SessionRepository
from app.services.answer_synthesizer import AnswerSynthesizer, Passage, split_passages
from app.services.gap_discovery import GapDiscoveryService
from app.services.retrieval_pipeline import RetrievalPipeline
from app.services.scraper import PageContent

pytestmark = pytest.mark.asyncio


def candidate(url, title="Title", snippet="snippet", query="q", source="searxng", **metadata):
    return SearchCandidate(
        url=url, title=title, snippet=snippet, source=source,
        connector=f"{source}-connector", generated_query=query, source_metadata=metadata,
    )


class FakeConnector:
    name = "FakeConnector"
    source = "fake"

    def __init__(self, results):
        self.results = results

    async def search(self, query, limit=100, filters=None, timeout=10.0):
        return [c.model_copy(deep=True) for c in self.results]


def make_pipeline(results, fetch_results=None):
    scraper = SimpleNamespace(fetch_and_extract=AsyncMock(side_effect=fetch_results or (lambda url: PageContent(
        url=url, canonical_url=url, title="T", content="word " * 200, content_hash="h",
        content_length=1000, extraction_quality_score=1.0, fetch_status="success",
    ))))
    return RetrievalPipeline(connectors=[FakeConnector(results)], scraper=scraper, reranker_model="")


# --- Retrieval ---

async def test_retrieval_skips_video_sites_and_excluded_urls():
    pipeline = make_pipeline([
        candidate("https://www.youtube.com/watch?v=abc"),
        candidate("https://seen.example.com/a"),
        candidate("https://new.example.com/b", title="Fresh result about dense retrieval"),
    ])
    result = await pipeline.retrieve_and_fetch(["q"], fetch_k=5, exclude_urls={"https://seen.example.com/a"})

    assert [c.url for c in result.candidates] == ["https://new.example.com/b"]
    assert [p.url for p in result.fetched_pages] == ["https://new.example.com/b"]


async def test_retrieval_backfills_when_fetches_fail():
    urls = [f"https://site{i}.example.com/page" for i in range(4)]

    def fetch(url):
        ok = url != urls[0]
        return PageContent(
            url=url, canonical_url=url, title="T", content=("word " * 200) if ok else "",
            content_hash="h", content_length=1000 if ok else 0, fetch_status="success" if ok else "failed",
            error_message=None if ok else "blocked",
        )

    pipeline = make_pipeline(
        [candidate(u, title=f"Distinct title number {i} about topic {i * 7}") for i, u in enumerate(urls)],
        fetch_results=fetch,
    )
    result = await pipeline.retrieve_and_fetch(["q"], fetch_k=2)

    # The failed first page is replaced by the next-best candidate
    assert len(result.fetched_pages) == 2
    assert urls[0] not in {p.url for p in result.fetched_pages}
    assert len(result.candidates) == 3


async def test_retrieval_uses_abstract_when_page_cannot_be_fetched():
    abstract = "We introduce a retrieval model. " * 20

    def fetch(url):
        return PageContent(url=url, fetch_status="failed", error_message="403", content_hash="h")

    pipeline = make_pipeline([candidate("https://www.semanticscholar.org/paper/1", snippet=abstract, source="semantic_scholar")],
                             fetch_results=fetch)
    result = await pipeline.retrieve_and_fetch(["q"], fetch_k=1)

    assert len(result.fetched_pages) == 1
    page = result.fetched_pages[0]
    assert page.fetch_status == "success"
    assert abstract.strip() in page.content
    assert "abstract" in page.metadata_


async def test_ranking_prefers_results_found_by_several_queries():
    pipeline = make_pipeline([])
    single = candidate("https://a.example.com/x", title="Dense retrieval overview", query="dense retrieval")
    single.scores = {"rank_relevance": 0.6}
    repeated = [
        candidate("https://b.example.com/y", title="Dense retrieval guide", query=q)
        for q in ("dense retrieval", "dense retrieval methods", "dense retrieval guide")
    ]
    for c in repeated:
        c.scores = {"rank_relevance": 0.6}

    deduped, _ = pipeline._deduplicate([single] + repeated)
    ranked = pipeline._rank_candidates(deduped, top_k=10, question="dense retrieval")

    assert ranked[0].url == "https://b.example.com/y"
    assert ranked[0].scores["query_hits"] == 3


async def test_ranking_reads_citation_counts_from_source_metadata():
    pipeline = make_pipeline([])
    cited = candidate("https://a.example.com/x", title="Alpha", citationCount=500)
    uncited = candidate("https://b.example.com/y", title="Beta", citationCount=0)
    for c in (cited, uncited):
        c.scores = {"rank_relevance": 0.5}

    ranked = pipeline._rank_candidates([cited, uncited], top_k=10)
    scores = {c.url: c.scores["citation"] for c in ranked}
    assert scores["https://a.example.com/x"] == 1.0
    assert scores["https://b.example.com/y"] == 0.0


# --- Answer synthesis ---

def page(url, content, title=None):
    return SimpleNamespace(id=uuid4(), url=url, title=title or url, content=content)


def test_split_passages_respects_size_and_drops_fragments():
    text = "\n\n".join(["Short."] + [f"Paragraph {i}. " + "detail " * 60 for i in range(5)])
    passages = split_passages(text, max_chars=800)

    assert passages
    assert all(len(p) <= 800 for p in passages)
    assert not any(p == "Short." for p in passages)


def test_passage_selection_covers_each_sub_question():
    pages = [
        page("https://a.example.com", ("Transformers use multi-head self-attention to relate tokens. " * 8)),
        page("https://b.example.com", ("Positional encodings add sine and cosine signals to embeddings. " * 8)),
        page("https://c.example.com", ("Unrelated cooking recipe with flour and sugar and butter. " * 8)),
    ]
    synthesizer = AnswerSynthesizer(llm_service=None, max_passages=2, passage_chars=600)
    selected = synthesizer.select_passages(
        "What are the components of the transformer?",
        ["How does self-attention work?", "How are positional encodings computed?"],
        pages,
    )

    assert {p.url for p in selected} == {"https://a.example.com", "https://b.example.com"}


def test_finalize_citations_drops_invalid_numbers_and_renumbers():
    sources = [
        Passage(page_id=None, url=f"https://s{i}.example.com", title=f"S{i}", text=f"text {i}")
        for i in range(1, 4)
    ]
    raw = "First fact [3]. Second fact [1, 9]. Third [3][2].\n\n### References\n[1] something"

    text, citations = AnswerSynthesizer._finalize_citations(raw, sources)

    assert text == "First fact [1]. Second fact [2]. Third [1][3]."
    assert [(c["number"], c["url"]) for c in citations] == [
        (1, "https://s3.example.com"), (2, "https://s1.example.com"), (3, "https://s2.example.com"),
    ]


async def test_synthesize_without_pages_skips_the_model():
    llm = SimpleNamespace(generate_response=AsyncMock())
    result = await AnswerSynthesizer(llm).synthesize("Q?", [], pages=[])

    llm.generate_response.assert_not_called()
    assert result["citations"] == []
    assert "No sources" in result["answer_markdown"]


async def test_synthesize_makes_claims_from_unselected_pages_citable():
    selected_page = page("https://a.example.com", "Self-attention relates every token to every other token. " * 6)
    claim_page = page("https://b.example.com", "x")  # too short to yield a passage
    claim = SimpleNamespace(
        claim_text="The base model has 65M parameters", evidence_snippet="The base model has 65M parameters.",
        support_score=0.9, confidence_score=0.9, page_id=claim_page.id,
    )
    llm = SimpleNamespace(generate_response=AsyncMock(return_value="Uses self-attention [1]. It has 65M parameters [2]."))

    result = await AnswerSynthesizer(llm).synthesize("Q?", [], [selected_page, claim_page], [claim])

    prompt = llm.generate_response.call_args.args[0]
    assert "- The base model has 65M parameters [2]" in prompt
    assert [c["url"] for c in result["citations"]] == ["https://a.example.com", "https://b.example.com"]


# --- Coverage grading and planning ---

def test_sub_question_status_matches_paraphrases_by_position_and_defaults_to_unanswered():
    status = GapDiscoveryService._normalize_sub_question_status(
        ["What is X?", "How fast is X?", "Who built X?"],
        [{"sub_question": "what is x?", "status": "answered"}, {"sub_question": "speed of X", "status": "partial"}],
    )
    assert [s["status"] for s in status] == ["answered", "partial", "unanswered"]


def test_research_plan_drops_unknown_intents_instead_of_failing():
    plan = ResearchIntentPlan(intents=["Benchmark", "made_up"], queries=["q"], confidence=3)
    assert [i.value for i in plan.intents] == ["benchmark"]
    assert plan.confidence == 1.0
    assert plan.sub_questions == []


async def test_running_sessions_are_failed_on_startup(db_session: AsyncSession):
    repo = SessionRepository(db_session)
    running = await repo.create_session("interrupted question")
    await repo.update_status(running.id, SessionStatus.RUNNING)
    pending = await repo.create_session("queued question")

    assert await repo.fail_interrupted_sessions() >= 1

    assert (await repo.get_session(running.id)).status == SessionStatus.FAILED
    assert (await repo.get_session(pending.id)).status == SessionStatus.PENDING


# --- Connector query building and full-text fetching ---

def test_arxiv_query_requires_every_key_term():
    from app.services.connectors.arxiv import build_search_query

    assert build_search_query("transformer self-attention architecture") == (
        'all:transformer AND all:"self-attention" AND all:architecture'
    )
    assert build_search_query("What is the role of attention?") == "all:role AND all:attention"


def test_arxiv_abstract_pages_are_fetched_as_pdf_full_text():
    from app.services.retrieval_pipeline import _fulltext_url

    assert _fulltext_url("http://arxiv.org/abs/1706.03762v7") == "https://arxiv.org/pdf/1706.03762v7"
    assert _fulltext_url("https://example.com/abs/123") == "https://example.com/abs/123"



def test_same_work_at_several_urls_is_merged_keeping_full_text_source():
    pipeline = make_pipeline([])
    copies = [
        candidate("https://www.semanticscholar.org/paper/abc", title="Attention Is All You Need", snippet="short"),
        candidate("https://arxiv.org/abs/1706.03762", title="[1706.03762] Attention Is All You Need", snippet="abstract " * 20),
        candidate("https://papers.neurips.cc/paper/7181.pdf", title="Attention is All you Need - NIPS"),
    ]
    deduped, _ = pipeline._deduplicate(copies)

    assert len(deduped) == 1
    assert deduped[0].url == "https://arxiv.org/abs/1706.03762"
    assert deduped[0].scores["work_sources"] == 3


def test_ranking_drops_results_with_no_overlap_and_caps_one_domain():
    pipeline = make_pipeline([])
    results = [candidate(f"https://same.example.com/{i}", title=f"Dense retrieval part {i}", query="dense retrieval") for i in range(4)]
    # The search engine returned something unrelated to both the question and the query
    results.append(candidate("https://other.example.com/x", title="Cooking pasta at home", query="dense retrieval"))
    results.append(candidate("https://third.example.com/y", title="Dense retrieval survey", query="dense retrieval"))

    ranked = pipeline._rank_candidates(results, top_k=10, question="dense retrieval")
    assert "https://other.example.com/x" not in {c.url for c in ranked}

    diversified = pipeline._diversify(ranked, max_per_domain=2)
    top_domains = [c.url.split("/")[2] for c in diversified[:3]]
    assert top_domains.count("same.example.com") == 2
    assert "third.example.com" in top_domains


# --- Evidence grounding ---

PAPER_TEXT = (
    "Results are summarized below. In Table 3 rows (B), we observe that reducing the attention key "
    "size dk hurts model quality. Cats are unrelated to this paper."
)


def test_grounding_accepts_real_quotes_and_rejects_invented_ones():
    from app.utils.text_ranking import is_grounded

    assert is_grounded("reducing the attention key size dk hurts model quality", PAPER_TEXT)
    assert not is_grounded("BERT is pretrained with masked language modeling on large corpora", PAPER_TEXT)


def test_paraphrased_quote_is_replaced_by_the_real_sentence():
    from app.utils.text_ranking import best_matching_passage

    passage, overlap = best_matching_passage(
        "We observe in rows (C) and (D) that reducing the attention key size dk hurts model quality.", PAPER_TEXT
    )
    assert "rows (B)" in passage and overlap >= 0.6


async def test_extractor_regrounds_paraphrases_and_drops_fabrications():
    from app.models.claim import ClaimCandidate
    from app.services.claim_extractor import ClaimExtractor

    extractor = ClaimExtractor(api_url="http://ollama.invalid", model_name="m")
    claims = [
        ClaimCandidate(claim_text="Smaller key size hurts quality", confidence_score=0.9,
                       evidence_snippet="We observe in rows (C) and (D) that reducing the attention key size dk hurts model quality."),
        ClaimCandidate(claim_text="BERT uses masked language modeling", confidence_score=0.9,
                       evidence_snippet="BERT is pretrained with masked language modeling on large corpora."),
    ]
    with patch.object(ClaimExtractor, "_extract_chunk_claims", AsyncMock(return_value=claims)):
        results = await extractor.extract_claims(PAPER_TEXT, "https://example.com", research_question="key size")

    assert [c.claim_text for c, _, _ in results] == ["Smaller key size hurts quality"]
    assert "rows (B)" in results[0][0].evidence_snippet
    assert extractor.evidence_regrounded == 1 and extractor.ungrounded_dropped == 1


async def test_sections_cite_each_page_once_and_gaps_follow_the_written_answer():
    import json as _json

    page_a = page("https://a.example.com", "\n\n".join(
        ["Self-attention relates every token to every other token in the sequence. " * 4,
         "Multi-head attention runs several attention functions in parallel over projections. " * 4]
    ))
    page_b = page("https://b.example.com", "Positional encodings add sine and cosine signals to embeddings. " * 6)

    def respond(prompt, schema=None, **kw):
        if schema is not None:  # grading the written answer
            return _json.dumps({"grades": [{"index": 0, "status": "answered"}, {"index": 1, "status": "unanswered"}]})
        if "This section answers:" in prompt:
            numbers = sorted(set(re.findall(r"^\[(\d+)\]", prompt, flags=re.M)))
            return "Details from the sources " + "".join(f"[{n}]" for n in numbers) + "."
        return "Overview [1]."

    llm = SimpleNamespace(generate_response=AsyncMock(side_effect=respond))
    result = await AnswerSynthesizer(llm).synthesize(
        "How does the transformer work?",
        ["How does attention work?", "How are positions encoded?"],
        [page_a, page_b],
        sub_question_status=[{"sub_question": "How does attention work?", "status": "partial"},
                             {"sub_question": "How are positions encoded?", "status": "partial"}],
    )

    urls = [c["url"] for c in result["citations"]]
    assert len(urls) == len(set(urls)), "a page was cited under more than one number"
    # Gaps come from grading the written answer, not the earlier research-round grades
    assert "Not answered by the sources read: How are positions encoded?" in result["answer_markdown"]
    assert "How does attention work?" not in result["answer_markdown"].split("### Gaps and uncertainties")[1]
    assert result["coverage"] == 0.5


def test_later_sections_are_told_what_earlier_sections_said():
    covered = AnswerSynthesizer._covered_points([("Q1", "Transformers use self-attention to relate tokens [1]. Short.")])
    assert "Transformers use self-attention to relate tokens" in covered
    assert "[1]" not in covered


def test_sentences_repeated_across_sections_are_removed():
    sections = [
        ("Q1", "Cas9 introduces a double-strand break into the genome at the target site [1]."),
        ("Q2", "The guide RNA binds the complementary DNA sequence [2]. "
               "Cas9 introduces a double-strand break into the genome at the target site [3]."),
        ("Q3", "- Cas9 introduces a double-strand break into the genome at the target site [1]."),
    ]
    cleaned = AnswerSynthesizer._drop_repeated_sentences(sections)

    assert [h for h, _ in cleaned] == ["Q1", "Q2"]
    assert cleaned[1][1] == "The guide RNA binds the complementary DNA sequence [2]."


# --- Outline revision and key findings ---

def _claim(text, page_id, status="SUPPORTED", support=0.9):
    return SimpleNamespace(claim_text=text, evidence_snippet=text, confidence_score=0.9,
                           support_score=support, validation_status=status, page_id=page_id)


async def test_outline_keeps_the_plan_and_adds_missing_aspects():
    import json as _json

    findings = [_claim(text, uuid4()) for text in (
        "Cas9 cuts three base pairs upstream of the PAM",
        "NHEJ repairs breaks with small insertions or deletions",
        "Homology-directed repair copies a supplied donor template",
        "The guide RNA has a twenty nucleotide spacer",
        "SpCas9 recognises an NGG motif",
        "R-loop formation precedes cleavage by HNH and RuvC",
    )]
    planned = ["How does Cas9 cut DNA?"]
    additions = ["How is the double-strand break repaired?", "How does Cas9 cut the DNA?"]  # second overlaps the plan
    llm = SimpleNamespace(generate_response=AsyncMock(return_value=_json.dumps({"additional_sub_questions": additions})))
    synth = AnswerSynthesizer(llm)

    outline = await synth._revise_outline("How does CRISPR-Cas9 edit a gene?", planned, findings)
    assert outline == ["How does Cas9 cut DNA?", "How is the double-strand break repaired?"]

    llm.generate_response = AsyncMock(side_effect=RuntimeError("down"))
    assert await synth._revise_outline("Q?", planned, findings) == planned
    # Too few findings to learn from: keep the plan without calling the model
    llm.generate_response = AsyncMock()
    assert await synth._revise_outline("Q?", planned, findings[:2]) == planned
    llm.generate_response.assert_not_called()


async def test_model_chooses_key_findings_by_index_only():
    import json as _json

    shortlist = [f"Finding {i} [1]." for i in range(12)]
    llm = SimpleNamespace(generate_response=AsyncMock(return_value=_json.dumps({"chosen": [5, 2, 99, 5]})))
    chosen = await AnswerSynthesizer(llm)._choose_key_findings("Q?", shortlist, limit=8)
    # Out-of-range and repeated indices are ignored; text comes from the shortlist, never the model
    assert chosen == ["Finding 5 [1].", "Finding 2 [1]."]

    llm.generate_response = AsyncMock(side_effect=RuntimeError("down"))
    assert await AnswerSynthesizer(llm)._choose_key_findings("Q?", shortlist, limit=3) == shortlist[:3]


def test_key_findings_prefer_specific_uncovered_claims():
    page_a = page("https://a.example.com", "x")
    claims = [
        _claim("NHEJ repairs the double-strand break and leaves small insertions or deletions", page_a.id),
        _claim("CRISPR-Cas9 can edit genes", page_a.id),
        _claim("Cas9 cuts three base pairs upstream of the NGG PAM sequence", page_a.id),
        _claim("Unrelated weakly supported claim about something else entirely", page_a.id, status="WEAK_SUPPORT"),
    ]
    sections = [("Q1", "Cas9 cuts three base pairs upstream of the NGG PAM sequence [1].")]
    # Reranker logits, as the cross-encoder would give them
    logits = {"NHEJ": 3.0, "CRISPR-Cas9 can": 2.0, "Cas9 cuts": 4.0, "Unrelated": 1.0}
    scorer = lambda pairs: [next(v for k, v in logits.items() if text.startswith(k)) for _, text in pairs]
    synth = AnswerSynthesizer(llm_service=None, pair_scorer=scorer)
    numbers = []

    lines = synth._key_findings(
        "How does CRISPR-Cas9 edit a gene?", claims, sections, {page_a.id: page_a},
        lambda passage: numbers.append(passage.url) or 1,
    )

    assert lines[0].startswith("NHEJ repairs the double-strand break")
    assert not any("NGG PAM" in line for line in lines), "claim already written in a section"
    assert not any("weakly supported" in line for line in lines), "only fully supported claims are listed"
    assert all(line.endswith("[1].") for line in lines)


def test_sentence_splitting_keeps_abbreviations_and_trailing_citations():
    from app.utils.text_ranking import split_sentences

    assert split_sentences("Losses hit U.S. households [3]. Banks failed, e.g. Lehman. Smith et al. found 2.5% losses.") == [
        "Losses hit U.S. households [3].", "Banks failed, e.g. Lehman.", "Smith et al. found 2.5% losses."
    ]
    assert split_sentences("Attention replaced recurrence. [1] Positional encodings add order. [2][3]") == [
        "Attention replaced recurrence. [1]", "Positional encodings add order. [2][3]"
    ]


def test_citation_after_et_al_does_not_end_the_sentence():
    from app.utils.text_ranking import split_sentences

    text = "He et al. [1] [5] initialised the weights randomly. Zhang et al. [7] used a lower rate."
    assert split_sentences(text) == [
        "He et al. [1] [5] initialised the weights randomly.", "Zhang et al. [7] used a lower rate."
    ]
    assert AnswerSynthesizer._drop_repeated_sentences([("Q", text)]) == [("Q", text)]


def test_section_keeps_its_direct_answer_even_when_an_earlier_section_said_it():
    answer = "ResNet was introduced by Kaiming He and colleagues in 2015 [1]."
    extra = "The paper appeared at the CVPR conference the following year [2]."
    cleaned = AnswerSynthesizer._drop_repeated_sentences([
        ("What is ResNet?", f"It is a deep network with shortcut connections [1]. {answer}"),
        ("Who introduced ResNet?", f"{answer} {extra}"),
    ])
    assert cleaned[1] == ("Who introduced ResNet?", f"{answer} {extra}")


def test_uncited_sentences_get_a_supporting_source_or_are_removed():
    sources = [
        (1, Passage(None, "u", "t", "Low interest rates and loose lending practices fueled the housing bubble.")),
        (2, Passage(None, "v", "t", "Lehman Brothers filed for bankruptcy on September 15, 2008.")),
    ]
    text = ("Loose lending practices and low interest rates fueled the housing bubble. "
            "The crisis widened inequality for the middle class worldwide. Lehman failed. [2] "
            "In short, it was bad. [not cited, general statement]")
    assert AnswerSynthesizer._attribute_citations(text, sources) == (
        "Loose lending practices and low interest rates fueled the housing bubble [1]. "
        "Lehman failed. [2] In short, it was bad."
    )


def test_key_findings_cite_independent_sites_that_corroborate():
    a, b, c = page("https://a.example.com/x", "x"), page("https://blog.other.org/y", "y"), page("https://a.example.com/z", "z")
    claims = [
        _claim("Cas9 cuts three base pairs upstream of the PAM sequence", a.id),
        _claim("Cas9 cuts DNA three base pairs upstream of the PAM", b.id),       # other site: corroborates
        _claim("Cas9 cuts three base pairs upstream of the PAM motif", c.id),     # same site as a: not independent
    ]
    numbers = {a.url: 1, b.url: 2, c.url: 3}
    synth = AnswerSynthesizer(llm_service=None, pair_scorer=lambda pairs: [3.0] * len(pairs))

    lines = synth._key_findings("How does Cas9 cut?", claims, [], {p.id: p for p in (a, b, c)},
                                lambda passage: numbers[passage.url], limit=1)

    assert lines == ["Cas9 cuts three base pairs upstream of the PAM sequence [1][2]."]


def test_web_results_keep_at_least_half_of_the_top_slots():
    pipeline = make_pipeline([])
    scholarly = [candidate(f"https://papers{i}.org/p", title=f"Paper {i}") for i in range(6)]
    for c in scholarly:
        c.source_metadata["category"] = "science"
    web = [candidate(f"https://site{i}.com/a", title=f"Web {i}") for i in range(3)]
    for i, c in enumerate(scholarly):
        c.final_score = 0.9 - i * 0.01   # every paper outranks every web page
    for i, c in enumerate(web):
        c.final_score = 0.5 - i * 0.01

    ordered = pipeline._balance_web_and_scholarly(scholarly + web)
    top4 = ordered[:4]
    assert sum(1 for c in top4 if c in web) == 2
    assert [c.url for c in ordered if c in web] == [c.url for c in web], "order within a group is kept"
    assert len(ordered) == 9

    # Only scholarly results: nothing to balance
    assert pipeline._balance_web_and_scholarly(scholarly) == scholarly


def test_paraphrases_are_dropped_but_different_numbers_are_kept(monkeypatch):
    import numpy as np
    from app.utils import embeddings

    # Fake encoder: vectors chosen so paraphrase pairs are similar and the BLEU pair is too
    vectors = {
        "SSDs read and write faster than HDDs": [1.0, 0.0, 0.0],
        "SSD performance is generally faster than HDD": [0.95, 0.31, 0.0],
        "The model scores 28.4 BLEU on English-German": [0.0, 1.0, 0.0],
        "The model scores 41.0 BLEU on English-French": [0.0, 0.97, 0.24],
        "HDDs magnetize regions of spinning platters": [0.0, 0.0, 1.0],
        "Hard drives store data magnetically on spinning disks.": [0.0, 0.1, 0.99],
    }

    class FakeModel:
        def encode(self, texts, normalize_embeddings=True):
            rows = np.array([vectors[t] for t in texts], dtype=float)
            return rows / np.linalg.norm(rows, axis=1, keepdims=True)

    monkeypatch.setattr(embeddings, "_model", lambda: FakeModel())
    texts = list(vectors)[:5]
    keep = embeddings.keep_distinct(texts, already_stated=["Hard drives store data magnetically on spinning disks."])
    assert [texts[i] for i in keep] == [
        "SSDs read and write faster than HDDs",
        "The model scores 28.4 BLEU on English-German",
        "The model scores 41.0 BLEU on English-French",
    ]

    monkeypatch.setattr(embeddings, "_model", lambda: None)
    assert embeddings.keep_distinct(texts) is None  # callers fall back to lexical checks
