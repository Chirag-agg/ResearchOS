import asyncio

import httpx
import pytest

from app.api.v1.endpoints import mentions as endpoint
from app.models.mention import Mention, MentionSearch
from app.repositories.mention import MentionRepository
from app.services import mention_finder
from app.services.mention_finder import (
    FoundPage, MentionFinder, PageChecker, TermMatcher, _html_text, _refuse_private_hosts, build_queries, site_of,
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
    assert [p.status for p in pages] == ["confirmed"] * 5 + ["preview"] * 3


def test_same_page_has_one_key_and_www_is_not_a_separate_site():
    assert url_key("http://www.a.com/x/?utm_source=t") == url_key("https://a.com/x")
    assert url_key("https://a.com/x?id=1") != url_key("https://a.com/x?id=2")
    assert site_of("https://www.a.com/x") == "a.com"
    assert site_of("https://blog.a.com") == "blog.a.com"


def test_scripts_and_comments_are_not_page_text():
    html = b"<html><body><!-- ResNet --><script>var ResNet</script><p>Hello <b>world</b></p></body></html>"
    assert _html_text(html, "utf-8") == "Hello world"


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


def _finder(search, depth="quick", pages=None):
    saved, progress = [], []

    async def save_pages(batch):
        saved.extend(batch)

    async def save_progress(**values):
        progress.append(values)

    finder = MentionFinder(
        "ResNet", [], depth, "http://searx", save_progress, save_pages,
        search_transport=httpx.MockTransport(search),
        page_transport=httpx.MockTransport(pages or (lambda r: httpx.Response(200, html="<p>ResNet</p>"))),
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
    assert len(saved) == progress[-1]["urls_found"] == 3 * len(calls)


async def test_blocked_engines_end_the_search():
    finder, saved, _ = _finder(
        lambda r: httpx.Response(200, json={"results": [], "unresponsive_engines": [["google", "CAPTCHA"]]}))
    assert await finder.run() == "engines_blocked"
    assert finder.engine_problems == {"google": "CAPTCHA"} and not saved


async def test_stop_keeps_what_was_found():
    def search(request):
        finder.stop()
        return httpx.Response(200, json=_results("a.com"))

    finder, saved, _ = _finder(search)
    assert await finder.run() == "stopped"
    assert [p.status for p in saved] == ["confirmed"]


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
    assert (counts["urls_checked"], counts["sites_confirmed"], counts["sites_preview"]) == (4, 1, 1)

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
