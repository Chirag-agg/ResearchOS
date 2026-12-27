"""Tables, numbers, dates and refusals: small rules that decide what reaches a report."""
from types import SimpleNamespace

import pytest

from app.core.config import settings
from app.models.search import SearchCandidate
from app.services import retrieval_pipeline as retrieval
from app.services.answer_synthesizer import AnswerSynthesizer, Passage, _is_single_paper_drift
from app.services.research_planner import _anchor_followup_query
from app.services.retrieval_pipeline import RetrievalPipeline, _infer_year
from app.services.validator import _apply_numeric_check, _ungrounded_numbers
from app.utils.recency import is_recency_sensitive

SOURCE = [(1, Passage(page_id=1, url="https://a.com", title="a", text="Alpha large scored 5.2 on the clean test set. Beta large scored 4.1 on the clean test set."))]
TABLE = """| Model | Error rate | Protocol / Notes |
| --- | --- | --- |
| Alpha large | 5.2 | clean test set [1] |
| Beta large | 4.1 | clean test set |
| Gamma huge | 1.0 | invented benchmark run |"""


def test_a_table_keeps_its_header_and_only_supported_rows():
    cited = AnswerSynthesizer._attribute_citations(TABLE, SOURCE)
    assert cited.splitlines() == [
        "| Model | Error rate | Protocol / Notes |", "| --- | --- | --- |",
        "| Alpha large | 5.2 | clean test set [1] |", "| Beta large | 4.1 | clean test set [1] |"]
    [(_, kept)] = AnswerSynthesizer._drop_repeated_sentences([("Scores", cited)])
    markdown, _ = AnswerSynthesizer._finalize_citations(kept, [SOURCE[0][1]])
    assert markdown == cited


def test_a_table_without_supported_rows_is_removed():
    text = "Intro line here.\n\n" + "\n".join([*TABLE.splitlines()[:2], TABLE.splitlines()[-1]])
    markdown, _ = AnswerSynthesizer._finalize_citations(AnswerSynthesizer._attribute_citations(text, SOURCE), [SOURCE[0][1]])
    assert markdown == "Intro line here."


def test_a_table_repeated_in_a_later_section_is_dropped():
    header = "| Model | Speed | Notes |\n| --- | --- | --- |\n"
    first = header + "| Alpha large | 350x | clean set [1] |\n| Beta large | 749x | clean set [1] |"
    again = "Speed differs a lot between models here [1].\n\n" + header + "| Alpha large | 350x | clean set, batch [2] |\n| Beta large | 749x | clean set [1] |"
    other = header + "| Alpha large | MIT | attribution not needed [1] |\n| Beta large | CC-BY | attribution needed [1] |"
    kept = dict(AnswerSynthesizer._drop_repeated_sentences([("Accuracy", first), ("Speed", again), ("License", other)]))
    assert kept == {"Accuracy": first, "Speed": "Speed differs a lot between models here [1].", "License": other}


@pytest.mark.parametrize("claim, evidence, missing", [
    ("It needs 10 GB.", "Released in 2010.", ["10"]),
    ("It has 1,000,000 users.", "It has 1000000 users.", []),
    ("It has 1,000,000 users.", "It has 1,000 users.", ["1,000,000"]),
    ("It scored 4.50%.", "It scored 4.5 percent.", []),
    ("It takes 2 steps.", "It takes two steps.", []),
])
def test_numbers_in_a_claim_must_be_in_its_evidence(claim, evidence, missing):
    assert _ungrounded_numbers(claim, evidence) == missing
    checked = _apply_numeric_check(claim, evidence, {"validation_status": "SUPPORTED", "support_score": 0.9, "reason": "r"})
    assert checked["validation_status"] == ("WEAK_SUPPORT" if missing else "SUPPORTED")


def test_which_questions_are_about_now():
    assert is_recency_sensitive("What is the best TTS model?") and is_recency_sensitive("state-of-the-art OCR")
    assert not is_recency_sensitive("How do we know the universe is expanding?") and not is_recency_sensitive(None)


def _candidate(url, snippet="", title="t"):
    return SearchCandidate(url=url, title=title, snippet=snippet, source="s", connector="c", generated_query="q")


def test_year_of_a_result():
    assert _infer_year(_candidate("https://arxiv.org/abs/2507.18446"), 2026) == 2025
    assert _infer_year(_candidate("https://a.com/x", "First in 2019, updated 2024"), 2026) == 2024
    assert _infer_year(_candidate("https://a.com/x", "By 2050 it will"), 2026) is None


@pytest.mark.parametrize("error, skipped", [
    ("ScraperError: The site refused the visit: Access Denied", True),
    ("HTTPStatusError: Client error '403 Forbidden' for url", True),
    ("Error: net::ERR_INTERNET_DISCONNECTED", False),
    ("Error: net::ERR_NAME_NOT_RESOLVED", False),
])
async def test_only_refusals_make_a_site_wait(monkeypatch, error, skipped):
    monkeypatch.setattr(retrieval, "_DOMAIN_COOLDOWN", {})

    class Scraper:
        async def fetch_and_extract(self, url):
            return SimpleNamespace(content="", error_message=error, fetch_status="failed", title="", canonical_url=url)

    pipeline = RetrievalPipeline.__new__(RetrievalPipeline)
    pipeline.scraper = Scraper()
    await pipeline._fetch_pages([_candidate("https://a.com/1"), _candidate("https://a.com/2")])
    assert retrieval._is_domain_cooling_down("https://a.com/3") is skipped
    monkeypatch.setattr(settings, "DOMAIN_COOLDOWN_HOURS", 0)
    retrieval._record_domain_outcome("https://b.com/", success=False)
    retrieval._record_domain_outcome("https://b.com/", success=False)
    assert not retrieval._is_domain_cooling_down("https://b.com/")


def test_vague_followup_searches_name_the_subject():
    question = "What are the best TTS models for a consumer GPU?"
    assert _anchor_followup_query("VRAM quantization", question) == "TTS VRAM quantization"
    assert _anchor_followup_query("Kokoro voice cloning", question) == "Kokoro voice cloning"


def test_sections_about_one_unnamed_paper_are_dropped():
    assert _is_single_paper_drift("How does the proposed framework improve recall?", "How does RAG work?")
    assert not _is_single_paper_drift("How does retrieval improve recall?", "How does RAG work?")
