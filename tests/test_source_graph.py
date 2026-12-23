"""The graph of how sources connect must only show what the pages really say."""
import asyncio
import json
import time
import uuid

import pytest

from app.api.v1.endpoints import source_graph as endpoint
from app.models.answer import ResearchAnswer
from app.models.claim import ExtractedClaim
from app.models.fetched_page import FetchedPage
from app.models.query import GeneratedQuery
from app.models.search import SearchResult
from app.models.session import ResearchSession
from app.models.validation import ClaimValidation, ValidationStatus
from app.services import source_graph
from app.services.scraper import is_refusal
from app.services.source_graph import Fact, Source, build_source_graph, find_agreements

QUESTION = "Will solid-state batteries replace lithium-ion?"


def source(id, text, facts=(), names=(), url=None, html_path=None):
    return Source(id, url or f"https://{id}.com/p", id, text, [Fact(f, f) for f in facts], html_path, names)


def names_of(graph):
    return {t.id: t.name for t in graph.topics}


def test_topics_join_the_pages_that_mention_them_with_a_sentence_from_each():
    graph = build_source_graph([
        source("a", "Dendrites grow through the electrolyte during fast charging. Other text.", names=["Dendrites"]),
        source("b", "Each dendrite can cause a short circuit in the cell after many cycles.", names=["Toyota"]),
        source("c", "Toyota plans to sell cars with these cells before the decade ends."),
        source("d", "Production by Toyota is expected to be slow and costly at first."),
    ], QUESTION)
    lines = {(names_of(graph)[l.topic], l.source): l.sentence for l in graph.topic_lines}
    assert set(lines) == {("Dendrites", "a"), ("Dendrites", "b"), ("Toyota", "c"), ("Toyota", "d")}
    assert lines["Dendrites", "b"] == "Each dendrite can cause a short circuit in the cell after many cycles."


def test_a_list_of_references_is_the_last_choice_of_evidence():
    text = "Famprikis, T., Canepa, P., Dawson, J.A.: Sulfides as conductors of ions in batteries.\n\nMost sulfides react with moisture in the air during production."
    graph = build_source_graph([source("a", text, names=["Sulfides"]), source("b", "Sulfides conduct well.")], QUESTION)
    assert {l.source: l.sentence for l in graph.topic_lines}["a"] == "Most sulfides react with moisture in the air during production."


def test_a_name_the_model_suggested_but_no_page_contains_is_left_out():
    pages = [source(i, "Dendrites grow during charging of the cell.") for i in "abc"]
    graph = build_source_graph(pages, QUESTION, {"Quantum tunnelling": "Invented", "Dendrites": "Metal spikes"})
    assert [(t.name, t.description) for t in graph.topics] == [("Dendrites", "Metal spikes")]


def test_a_term_on_nearly_every_page_does_not_join_everything():
    pages = [source(f"s{i}", f"Anodes matter here. {'Sulfides conduct well.' if i < 4 else 'Polymers bend well.'}",
                    names=["Anodes", "Sulfides", "Polymers"]) for i in range(8)]
    assert set(names_of(build_source_graph(pages, QUESTION)).values()) == {"Sulfides", "Polymers"}


def test_a_short_page_is_still_joined_when_it_shares_anything():
    pages = [source(f"s{i}", "Sulfides conduct well. Solid-state batteries are near.", names=["Sulfides", "Solid-state batteries"])
             for i in range(6)]
    pages.append(source("short", "Solid state batteries compared."))
    joined = {l.source for l in build_source_graph(pages, QUESTION).topic_lines}
    assert "short" in joined


def test_links_between_sites_are_found_and_menus_ignored(tmp_path):
    saved = tmp_path / "a.html"
    saved.write_text('<a class="x" href="https://b.com/p/?utm_source=z">B</a><a href="/other">Menu</a>', encoding="utf-8")
    pages = [source("a", "Text.", html_path=str(saved)), source("b", "Text."), source("c", "Text.", url="https://a.com/other")]
    assert build_source_graph(pages, QUESTION).links == [("a", "b")]


@pytest.mark.parametrize("html", ["<a " * 200_000, '<a href="' * 60_000, "<div>" * 60_000, "", "\x00", "<!-- "],
                         ids=["open tags", "open links", "deep", "empty", "null", "comment"])
def test_hostile_pages_do_not_hold_up_the_graph(tmp_path, html):
    saved = tmp_path / "a.html"
    saved.write_text(html, encoding="utf-8")
    started = time.perf_counter()
    assert build_source_graph([source("a", "Text.", html_path=str(saved)), source("b", "Text.")], QUESTION).links == []
    assert time.perf_counter() - started < 5


def test_only_different_sites_that_mean_the_same_agree(monkeypatch):
    # The embedding model finds every pair alike here, so only the other rules decide
    monkeypatch.setattr(source_graph, "matching_statements",
                        lambda texts: [(i, j) for i in range(len(texts)) for j in range(i + 1, len(texts))])
    pages = [source("a", "", ["Cells are safe."]), source("b", "", ["These cells are safe."]),
             source("c", "", ["Cells are not safe."]), source("a2", "", ["Cells are safe!"], url="https://www.a.com/q")]
    pairs = {(a.source, a.target) for a in find_agreements(pages)}
    assert pairs == {("a", "b"), ("b", "a2")}


def test_no_sources_gives_an_empty_graph():
    graph = build_source_graph([], QUESTION)
    assert not graph.topics and not graph.links and find_agreements([]) == []


@pytest.mark.parametrize("text, refused", [
    ("Access Denied You don't have permission to access this on this server.", True),
    ("There was a problem providing the content you requested", True),
    ("medium.com Performing security verification", True),
    ("The CRISPR-Cas9 system, naturally a defense mechanism in prokaryotes.", False),
    ("How to fix 403 Forbidden errors. " + "A long guide to servers. " * 60, False),
])
def test_error_screens_are_not_pages(text, refused):
    assert is_refusal(text) is refused


async def test_graph_endpoint(client, db_session, monkeypatch):
    monkeypatch.setattr(source_graph, "matching_statements", lambda texts: [(0, 1)])
    endpoint._graphs.clear()
    session = ResearchSession(question=QUESTION)
    query = GeneratedQuery(session_id=session.id, query_text="q")
    db_session.add_all([session, query])
    await db_session.flush()
    texts = {"a": "Dendrites grow in the cell while it is charging. " * 6, "b": "Dendrites cause short circuits in cells. " * 6,
             "blocked": "Access Denied. " + "You don't have permission to see this. " * 6}
    for name, text in texts.items():
        url = f"https://www.{name}.com/x"
        result = SearchResult(query_id=query.id, title=name, url=url, snippet="", engine="e", score=1.0)
        db_session.add(result)
        await db_session.flush()
        page = FetchedPage(search_result_id=result.id, url=url, title=name, content=text, content_hash=name,
                           content_length=len(text), extraction_quality_score=0.9, fetch_status="success")
        db_session.add(page)
        await db_session.flush()
        for fact, state in ((f"The Dendrites matter {name}", ValidationStatus.SUPPORTED), ("Wrong", ValidationStatus.UNSUPPORTED)):
            claim = ExtractedClaim(page_id=page.id, session_id=session.id, query_id=query.id, claim_text=fact, claim_hash=str(uuid.uuid4()),
                                   evidence_snippet=text[:40], confidence_score=0.9, source_url=url, source_domain=f"{name}.com",
                                   source_chunk_index=0, source_chunk_hash="h")
            db_session.add(claim)
            await db_session.flush()
            db_session.add(ClaimValidation(claim_id=claim.id, support_score=0.9, validation_status=state, reason=""))
    db_session.add(ResearchAnswer(session_id=session.id, question=QUESTION, answer_markdown="x [1]", sub_questions_json="[]",
                                  citations_json=json.dumps([{"number": 1, "url": "https://www.b.com/x"}]), model_name="m"))
    await db_session.commit()

    path = f"/api/v1/research/{session.id}/graph"
    first = (await client.get(path)).json()
    assert {(s["site"], s["citation"], tuple(s["facts"])) for s in first["sources"]} == {
        ("a.com", None, ("The Dendrites matter a",)), ("b.com", 1, ("The Dendrites matter b",))}
    assert len(first["topic_lines"]) >= 2

    for _ in range(100):
        body = (await client.get(path)).json()
        if body["agreements"] is not None:
            break
        await asyncio.sleep(0.02)
    assert [p["source_fact"][:20] for a in body["agreements"] for p in a["facts"]] == ["The Dendrites matter"]
    assert (await client.get(f"/api/v1/research/{uuid.uuid4()}/graph")).status_code == 404
