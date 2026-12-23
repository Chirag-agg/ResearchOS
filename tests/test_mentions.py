import asyncio
import json

import httpx
import pytest

from app.api.v1.endpoints import mentions as endpoint
from app.models.mention import Mention, MentionSearch
from app.repositories.mention import MentionRepository
from app.services import mention_finder, mention_sources
from app.services.mention_meaning import MeaningChecker, MeaningError, SitePassage, check_meanings
from app.services.mention_finder import (
    FoundPage, MentionFinder, PageChecker, TermMatcher, _read_html, _refuse_private_hosts, build_queries, site_of,
    url_key,
)


@pytest.mark.parametrize("name,text,expected", [
    ("ResNet", "ResNet, resnets, ResNet-50 and ResNet50", 4),
    ("ResNet", "PResNet and ResNetwork", 0),
    ("GPT-4", "GPT-4, gpt 4 and GPT4", 3),
    ("GPT-4", "GPT-40 and GPT-4o", 0),
    ("machine learning", "Machine\nlearning and machine-learning", 2),
    ("C++", "I write C++ daily", 1),
    ("深度学习", "这是深度学习课程", 1),
])
def test_term_matching(name, text, expected):
    assert TermMatcher([name]).count(text) == expected


def test_excerpt_shows_the_term_without_cutting_words():
    text = "alpha " * 100 + "here is ResNet in context " + "omega " * 100
    excerpt = TermMatcher(["ResNet"]).excerpt(text)
    assert "ResNet" in excerpt and len(excerpt) <= 300
    assert set(excerpt.strip("…").split()) <= set(text.split())


def test_excerpt_prefers_sentences_over_menus():
    text = "ResNet Guide Home Docs Pricing Login " * 9 + "we then trained a small ResNet on the images we had collected. " * 3
    assert "trained a small ResNet" in TermMatcher(["ResNet"]).excerpt(text)


async def test_only_a_few_pages_per_site_are_opened():
    opened = []

    def serve(request):
        opened.append(str(request.url))
        return httpx.Response(200, html="<p>ResNet</p>")

    checker = PageChecker(TermMatcher(["ResNet"]), transport=httpx.MockTransport(serve))
    pages = [await checker.check(FoundPage(f"https://a.com/{i}", "a.com", "ResNet", "", "q")) for i in range(8)]
    await checker.close()
    assert len(opened) == mention_finder.PAGES_OPENED_PER_SITE
    assert [p.status for p in pages] == ["confirmed"] * 3 + ["preview"] * 5


def test_same_page_has_one_key_and_www_is_not_a_separate_site():
    assert url_key("http://www.a.com/x/?utm_source=t") == url_key("https://a.com/x")
    assert url_key("https://a.com/x?id=1") != url_key("https://a.com/x?id=2")
    assert site_of("https://www.a.com/x") == "a.com"
    assert site_of("https://blog.a.com") == "blog.a.com"


def test_scripts_and_comments_are_not_page_text():
    html = b"<html><body><!-- ResNet --><script>var ResNet</script><p>Hello <b>world</b></p></body></html>"
    assert _read_html(html, "utf-8", "https://a.com/")[0] == "Hello world"


def test_links_are_read_as_full_addresses():
    html = b'<a href="/x">Local</a><a href="mailto:a@b.c">Mail</a><a href="https://b.com/r"><b>ResNet</b> page</a>'
    assert _read_html(html, "utf-8", "https://a.com/p")[1] == [("https://a.com/x", "Local"), ("https://b.com/r", "ResNet page")]


def test_query_plan_has_no_duplicates_and_covers_aliases():
    queries = build_queries(["ResNet", "residual network"])
    assert len(queries) == len(set(queries))
    assert any(q.text == '"residual network"' for q in queries)


@pytest.mark.parametrize("url", ["http://127.0.0.1:8000/", "http://192.168.1.1/", "http://[::1]/", "http://169.254.169.254/"])
async def test_private_addresses_are_refused(url):
    with pytest.raises(httpx.ConnectError):
        await _refuse_private_hosts(httpx.Request("GET", url))


async def test_page_check_outcomes():
    def serve(request):
        body = {"has.com": "<p>About ResNet and ResNet-50</p>", "js.com": "<div id=root></div><p>Loading</p>",
                "none.com": "<p>Nothing here</p>"}.get(request.url.host)
        return httpx.Response(200, html=body) if body else httpx.Response(403)

    checker = PageChecker(TermMatcher(["ResNet"]), transport=httpx.MockTransport(serve))

    async def check(host, title="", snippet=""):
        return await checker.check(FoundPage(f"https://{host}/", host, title, snippet, "q"))

    confirmed = await check("has.com")
    assert (confirmed.status, confirmed.mention_count) == ("confirmed", 2)
    assert (await check("js.com", title="ResNet demo")).status == "preview"
    assert (await check("none.com")).status == "absent"
    assert (await check("blocked.com")).status == "unreachable"
    assert (await check("blocked.com", snippet="uses ResNet")).status == "preview"
    await checker.close()


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch):
    monkeypatch.setattr(mention_sources, "RETRY_SECONDS", 0.0)


def _finder(search, depth="quick", pages=None, sources=None):
    saved, progress = [], []

    async def save_pages(batch):
        saved.extend(batch)

    async def save_progress(**values):
        progress.append(values)

    finder = MentionFinder(
        "ResNet", [], depth, "http://searx", save_progress, save_pages,
        search_transport=httpx.MockTransport(search),
        page_transport=httpx.MockTransport(pages or (lambda r: httpx.Response(200, html="<p>ResNet</p>"))),
        source_transport=httpx.MockTransport(sources or (lambda r: httpx.Response(503))),
        search_interval=0,
    )
    return finder, saved, progress


def _results(*hosts):
    return {"results": [{"url": f"https://{h}/", "title": "ResNet", "content": "about ResNet"} for h in hosts]}


async def test_result_pages_are_followed_until_they_repeat():
    pages_asked = []

    def search(request):
        if request.url.params["q"] != '"ResNet"' or request.url.params["language"] != "all" \
                or request.url.params["categories"] != "general":
            return httpx.Response(200, json={"results": []})
        page = int(request.url.params["pageno"])
        pages_asked.append(page)
        return httpx.Response(200, json=_results(f"s{min(page, 2)}.com"))

    finder, saved, _ = _finder(search)
    assert await finder.run() == "saturated"
    assert pages_asked == [1, 2, 3]
    assert sorted(p.site for p in saved) == ["s1.com", "s2.com"]


async def test_search_limit_is_respected():
    calls = []

    def search(request):
        calls.append(1)
        return httpx.Response(200, json=_results(*(f"n{len(calls)}-{i}.com" for i in range(3))))

    finder, saved, progress = _finder(search)
    assert await finder.run() == "search_limit"
    assert len(calls) == finder.searches_run == mention_finder.DEPTHS["quick"].searches
    assert len(saved) == progress[-1]["urls_found"] == progress[-1]["urls_checked"] == 3 * len(calls)


async def test_blocked_engines_end_the_search():
    finder, saved, _ = _finder(
        lambda r: httpx.Response(200, json={"results": [], "unresponsive_engines": [["google", "CAPTCHA"]]}))
    assert await finder.run() == "engines_blocked"
    assert finder.engine_problems["google"] == "CAPTCHA" and not saved


async def test_stop_keeps_what_was_found():
    def search(request):
        finder.stop()
        return httpx.Response(200, json=_results("a.com"))

    finder, saved, _ = _finder(search)
    assert await finder.run() == "stopped"
    assert [p.status for p in saved] == ["preview"]


async def test_a_failed_save_ends_the_search_with_an_error():
    finder, _, _ = _finder(lambda r: httpx.Response(200, json=_results(f"{r.url.params['q']}.com".replace('"', ""))))

    async def broken(batch):
        raise RuntimeError("disk full")

    finder.save_pages = broken
    with pytest.raises(RuntimeError, match="disk full"):
        await asyncio.wait_for(finder.run(), 10)


async def test_related_words_become_queries():
    seen = []

    def search(request):
        seen.append(request.url.params["q"])
        n = len(seen)
        return httpx.Response(200, json={"results": [
            {"url": f"https://w{n}.com/", "title": "ResNet keras", "content": ""}]})

    finder, _, _ = _finder(search)
    await finder.run()
    assert '"ResNet" keras' in seen


async def test_api_lists_sites_and_exports_safe_csv(client, db_session):
    repo = MentionRepository(db_session)
    search = await repo.create_search(MentionSearch(term="ResNet"))
    row = dict(search_id=search.id, found_by="q")
    await repo.add_mentions([
        Mention(site="a.com", url="https://a.com/1", title="=HYPERLINK(1)", status="confirmed", mention_count=3, **row),
        Mention(site="a.com", url="https://a.com/2", title="x", status="preview", **row),
        Mention(site="b.com", url="https://b.com/", title="é", status="preview", **row),
        Mention(site="c.com", url="https://c.com/", title="n", status="absent", **row),
    ])
    body = (await client.get(f"/api/v1/mentions/{search.id}")).json()
    assert [(s["site"], s["status"], len(s["pages"])) for s in body["sites"]] == \
        [("a.com", "confirmed", 2), ("b.com", "preview", 1)]
    counts = body["search"]
    assert (counts["sites_confirmed"], counts["sites_preview"], counts["sites_different"]) == (1, 1, 0)

    await repo.set_meanings(search.id, {"a.com": "same", "b.com": "different"})
    body = (await client.get(f"/api/v1/mentions/{search.id}")).json()
    counts = body["search"]
    assert (counts["sites_confirmed"], counts["sites_preview"], counts["sites_different"]) == (1, 0, 1)
    assert counts["sites_meaning_checked"] == 2 and len(body["sites"]) == 2

    export = await client.get(f"/api/v1/mentions/{search.id}/export.csv")
    text = export.content.decode("utf-8-sig")
    assert "'=HYPERLINK(1)" in text and "é" in text and "c.com" not in text

    assert await repo.fail_interrupted_searches() >= 1
    assert (await client.get("/api/v1/mentions/00000000-0000-0000-0000-000000000000")).status_code == 404


async def test_api_runs_one_search_at_a_time(client, monkeypatch):
    release = asyncio.Event()

    async def fake_run(search):
        await release.wait()

    monkeypatch.setattr(endpoint, "_run_search", fake_run)
    first = await client.post("/api/v1/mentions", json={"term": '  "ResNet" '})
    assert first.status_code == 202 and first.json()["term"] == "ResNet"
    assert (await client.post("/api/v1/mentions", json={"term": "BERT"})).status_code == 409
    release.set()
    await asyncio.gather(*endpoint._tasks)
    assert (await client.post("/api/v1/mentions", json={"term": '""'})).status_code == 422


def _one_result(request):
    first = request.url.params["q"] == '"ResNet"' and request.url.params["pageno"] == "1"
    return httpx.Response(200, json=_results("start.com") if first else {"results": []})


async def test_links_on_confirmed_pages_are_followed():
    html = {
        "start.com": '<p>ResNet</p><a href="https://named.com/">ResNet guide</a><a href="https://plain.com/">More</a>'
                     '<a href="https://facebook.com/share?text=ResNet">Share</a><a href="/own">ResNet here</a>',
        "named.com": '<p>ResNet</p><a href="https://second.com/">next</a>',
        "plain.com": '<p>Cooking</p><a href="https://never.com/">next</a>',
        "second.com": "<p>ResNet</p>",
    }
    opened = []

    def serve(request):
        opened.append(request.url.host)
        return httpx.Response(200, html=html[request.url.host])

    finder, saved, progress = _finder(_one_result, pages=serve)
    await finder.run()
    # Pages without the term lead nowhere, and social links are not opened
    assert sorted(opened) == ["named.com", "plain.com", "second.com", "start.com"]
    assert {p.site: p.found_by for p in saved} == {
        "start.com": '"ResNet"', "named.com": "link from start.com", "second.com": "link from named.com"}
    assert progress[-1]["links_followed"] == 3


async def test_followed_links_stay_within_the_limit(monkeypatch):
    monkeypatch.setitem(mention_finder.DEPTHS, "quick",
                        mention_finder.Depth(searches=40, pages_per_query=3, related_queries=0, follow=5, source_pages=1))

    def serve(request):
        n = request.url.host.split(".")[0]
        return httpx.Response(200, html="<p>ResNet</p>" + "".join(
            f'<a href="https://{n}{i}.com/">ResNet</a>' for i in range(4)))

    finder, saved, _ = _finder(_one_result, pages=serve)
    await finder.run()
    assert finder.links_followed == 5 and len(saved) == 6


async def test_unproductive_links_are_given_up(monkeypatch):
    monkeypatch.setattr(mention_finder, "FOLLOW_WINDOW", 10)
    links = "".join(f'<a href="https://x{i}.com/">more</a>' for i in range(50))

    def serve(request):
        return httpx.Response(200, html=f"<p>ResNet</p>{links}" if request.url.host == "start.com" else "<p>no</p>")

    finder, saved, _ = _finder(_one_result, pages=serve)
    finder._follow_results = mention_finder.deque(maxlen=10)
    await finder.run()
    assert 10 <= finder.links_followed < 10 + mention_finder.PAGE_WORKERS + 1
    assert [p.site for p in saved] == ["start.com"]


async def test_redirecting_links_count_for_the_real_site_once():
    def serve(request):
        if request.url.host == "doi.org":
            return httpx.Response(302, headers={"location": "https://publisher.com/paper"})
        if request.url.host == "publisher.com":
            return httpx.Response(200, html="<p>ResNet</p>")
        return httpx.Response(200, html='<p>ResNet</p><a href="https://doi.org/1">ResNet</a><a href="https://doi.org/2">ResNet</a>')

    finder, saved, _ = _finder(_one_result, pages=serve)
    await finder.run()
    assert sorted(p.site for p in saved) == ["publisher.com", "start.com"]


async def test_open_sources_add_pages_when_engines_are_blocked():
    def sources(request):
        host = request.url.host
        if host == "hn.algolia.com":
            story = request.url.params["tags"] == "story"
            return httpx.Response(200, json={"nbPages": 1, "hits": [
                {"objectID": "1", "title": "ResNet explained", "url": "https://story.com/"} if story else
                {"objectID": "2", "story_title": "AI", "comment_text": 'ResNet: <a href="https:&#x2F;&#x2F;linked.com&#x2F;">l</a>'
                                                                       ' <a href="https://linked.com/">l</a>'}]})
        if host == "api.openalex.org":
            return httpx.Response(200, json={"results": [
                {"title": "ResNet paper", "locations": [{"landing_page_url": "https://paper.org/1"}, {"landing_page_url": None}]}]})
        return httpx.Response(429)

    finder, saved, _ = _finder(
        lambda r: httpx.Response(200, json={"results": [], "unresponsive_engines": [["google", "CAPTCHA"]]}),
        sources=sources)
    assert await finder.run() == "engines_blocked"
    assert {"story.com", "paper.org", "linked.com", "news.ycombinator.com"} <= {p.site for p in saved}
    assert finder.engine_problems["GitHub"] == "HTTP 429"


def _model(reply):
    return MeaningChecker("http://ollama", "m", "ResNet", transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"response": reply if isinstance(reply, str) else json.dumps(reply)})))


async def test_meaning_verdicts_default_to_unsure():
    passages = [SitePassage(s, "t", "x") for s in ("a.com", "b.com", "c.com")]
    reply = {"verdicts": [{"n": 1, "verdict": "different"}, {"n": 9, "verdict": "same"}, {"n": 2, "verdict": "maybe"}]}
    assert await _model(reply).judge("a network", passages) == {"a.com": "different", "b.com": "unsure", "c.com": "unsure"}


async def test_meaning_check_gives_up_when_the_model_is_broken():
    saved = []

    async def save(verdicts):
        saved.append(verdicts)

    passages = [SitePassage(f"{i}.com", "t", "x") for i in range(40)]
    with pytest.raises(MeaningError):
        await check_meanings(_model("not json"), "a network", passages, save, lambda: False)
    assert not saved
    await check_meanings(_model({"verdicts": []}), "a network", passages, save, lambda: len(saved) == 2)
    assert len(saved) == 2


async def test_new_sites_are_opened_before_more_pages_of_one_site():
    finder, _, _ = _finder(_one_result)
    for i in range(4):
        finder._queue(FoundPage(f"https://big.com/{i}", "big.com", "ResNet", "", "q"), 0)
    finder._queue(FoundPage("https://small.com/", "small.com", "ResNet", "", "q"), 0)
    assert [finder._links.get_nowait()[-1].site for _ in range(5)] == ["big.com", "small.com"] + ["big.com"] * 3
