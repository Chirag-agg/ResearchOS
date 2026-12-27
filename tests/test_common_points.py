"""What several sites say should reach the report, even when no task asked about it."""
from types import SimpleNamespace

import numpy as np
import pytest

from app.models.fetched_page import FetchedPage
from app.models.search import SearchCandidate
from app.services import common_points
from app.services.answer_synthesizer import AnswerSynthesizer
from app.services.common_points import find_common_points
from app.services.research_agent import ResearchAgent
from tests.test_research_agent import CLAIM, FOUND, PAGE, FakeLLM, FakePipeline, FakeValidator, _fact_llm

NUCLEUS = "The messenger RNA never enters the nucleus of the cell where the genetic material is kept."


def page(url, *sentences):
    return SimpleNamespace(url=url, content="\n\n".join(sentences))


@pytest.fixture
def same_words(monkeypatch):
    """Stands in for the embedding model: texts are alike when they share words."""
    def embed(texts):
        words = sorted({w for t in texts for w in t.lower().split()})
        vectors = np.array([[float(w in t.lower().split()) for w in words] for t in texts])
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    monkeypatch.setattr(common_points, "embed", embed)


def test_a_point_counts_once_per_site_and_needs_three(same_words):
    other = "Shares of the company rose sharply on the news that trials had gone well for once."
    points = find_common_points([
        page("https://a.com/1", NUCLEUS, other), page("https://a.com/2", NUCLEUS, other), page("https://www.a.com/3", other),
        page("https://b.com/", NUCLEUS, other), page("https://c.com/", NUCLEUS),
    ])
    assert [(p.sentence, p.sites) for p in points] == [(NUCLEUS, 3)]


def test_menus_references_and_repeats_are_not_points(same_words):
    junk = ["Click here to subscribe to our newsletter and read every article that we publish this year.",
            "Smith J, Jones K, et al. A study of vaccines and their effects in the wider population of cells."]
    pages = [page(f"https://{n}.com/", NUCLEUS, NUCLEUS + " ", *junk) for n in "abcd"]
    assert [p.sentence for p in find_common_points(pages)] == [NUCLEUS]


def test_no_model_or_too_few_sites_gives_nothing(monkeypatch):
    monkeypatch.setattr(common_points, "embed", lambda texts: None)
    assert find_common_points([page(f"https://{n}.com/", NUCLEUS) for n in "abc"]) == []
    assert find_common_points([page("https://a.com/", NUCLEUS)]) == [] == find_common_points([])


async def test_agreed_points_are_checked_and_reach_the_writer(same_words):
    class Writer:
        async def synthesize(self, validated_claims, **_):
            self.claims = [(c.claim_text, c.sites) for c in validated_claims]
            return {"answer_markdown": "", "citations": []}

    llm = _fact_llm(agent_plan={"kind": "report", "tasks": ["Who introduced ResNet?"]},
                    agent_review={"status": ["answered"], "new_tasks": []},
                    agent_agreed={"points": [{"number": 1, "claim": "Agreed."}, {"number": 99, "claim": "No such sentence."},
                                             {"number": 1, "claim": "Unsupported."}]})
    pipeline = FakePipeline({f"https://{n}.com/": f"{PAGE}\n\n{NUCLEUS}" for n in "abcd"})
    writer = Writer()
    await ResearchAgent(llm, pipeline, FakeValidator(reject=["Unsupported."]), writer).run("Explain ResNet")
    assert writer.claims[0] == ("Agreed.", 4)
    assert not {"No such sentence.", "Unsupported."} & {text for text, _ in writer.claims}


async def test_reports_survey_the_whole_question_and_facts_do_not():
    pages = {f"https://{n}.com/": PAGE for n in "abcdefgh"}
    report = FakePipeline(pages)
    llm = _fact_llm(agent_plan={"kind": "report", "tasks": ["Who introduced ResNet?"]},
                    agent_review={"status": ["answered"], "new_tasks": []}, answer_section="It won ILSVRC [1].")
    result = await ResearchAgent(llm, report, FakeValidator()).run("Explain ResNet")
    assert "Explain ResNet" in report.searches and len(result.pages) == 8
    assert len(report.fetched) == len(set(report.fetched)), "each page is fetched once"

    fact = FakePipeline(pages)
    await ResearchAgent(_fact_llm(), fact, FakeValidator()).run("Who introduced ResNet?")
    assert "Who introduced ResNet?" not in fact.searches and len(fact.fetched) < 8


async def test_agreed_points_the_sections_missed_are_key_findings():
    from app.services.iterative_coordinator import ValidatedClaim

    pages = [FetchedPage(search_result_id="00000000-0000-0000-0000-000000000001", url=f"https://{n}.com/", title=n, content=PAGE,
                         content_hash="h", fetch_status="success") for n in "ab"]

    def claim(text, sites):
        return ValidatedClaim(claim_text=text, evidence_snippet=PAGE, confidence_score=.9, support_score=.9,
                              validation_status="SUPPORTED", reason="", page_id=pages[1].id, chunk_index=0, chunk_hash="", sites=sites)

    llm = FakeLLM(answer_section="Kaiming He and three colleagues introduced ResNet in December 2015 [1].", answer_overview="",
                  answer_key_findings={"chosen": []})
    written = await AnswerSynthesizer(llm).synthesize(
        "Explain ResNet", ["Who introduced ResNet?"], pages,
        [claim(NUCLEUS, 5), claim("Kaiming He and three colleagues introduced ResNet in December 2015.", 4)])
    findings = written["answer_markdown"].split("### Key findings")[1].split("###")[0]
    assert "never enters the nucleus" in findings and "three colleagues" not in findings
