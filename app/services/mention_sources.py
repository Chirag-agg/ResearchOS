"""
Open data sources with public search APIs. Unlike scraped search engines they are meant for programs,
so they keep working when the engines block us. Each yields batches shaped like SearXNG results
({"url", "title", "content"}); an item may also carry "links", addresses worth following that do not
name the term themselves.
"""
import asyncio
import html
import re
from typing import AsyncIterator, Callable, Dict, List

import httpx

Batch = List[dict]

RETRY_SECONDS = 10.0
MAX_WAIT_SECONDS = 60.0

STACK_EXCHANGE_SITES = {
    "stackoverflow": "stackoverflow.com", "superuser": "superuser.com", "serverfault": "serverfault.com",
    "askubuntu": "askubuntu.com", "stats": "stats.stackexchange.com",
    "datascience": "datascience.stackexchange.com", "ai": "ai.stackexchange.com",
    "math": "math.stackexchange.com", "electronics": "electronics.stackexchange.com",
    "softwareengineering": "softwareengineering.stackexchange.com", "physics": "physics.stackexchange.com",
    "security": "security.stackexchange.com",
}


def _plain(text: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text or "")).split())


async def _get(client: httpx.AsyncClient, url: str, **params) -> dict:
    response = await client.get(url, params=params)
    if response.status_code in (403, 429):
        # Too many requests: wait as long as asked, once
        try:
            wait = float(response.headers.get("retry-after", RETRY_SECONDS))
        except ValueError:
            wait = RETRY_SECONDS
        if wait <= MAX_WAIT_SECONDS:
            await asyncio.sleep(wait)
            response = await client.get(url, params=params)
    response.raise_for_status()
    return response.json()


async def hacker_news(client: httpx.AsyncClient, name: str, pages: int) -> AsyncIterator[Batch]:
    for tag in ("story", "comment"):
        for page in range(pages):
            data = await _get(
                client, "https://hn.algolia.com/api/v1/search", query=f'"{name}"', tags=tag, page=page,
                hitsPerPage=200, advancedSyntax="true", typoTolerance="false",
            )
            batch = []
            for hit in data.get("hits", []):
                text = hit.get("comment_text") or hit.get("story_text") or ""
                discussion = f"https://news.ycombinator.com/item?id={hit['objectID']}"
                links = re.findall(r'href="(https?:[^"]+)"', text)
                batch.append({"url": discussion, "title": hit.get("title") or hit.get("story_title") or "",
                              "content": _plain(text), "links": [html.unescape(link) for link in links]})
                if hit.get("url"):
                    batch.append({"url": hit["url"], "title": hit.get("title") or "", "content": ""})
            yield batch
            if page + 1 >= data.get("nbPages", 0):
                break


async def stack_exchange(client: httpx.AsyncClient, name: str, pages: int) -> AsyncIterator[Batch]:
    for key, host in STACK_EXCHANGE_SITES.items():
        data = await _get(client, "https://api.stackexchange.com/2.3/search/excerpts",
                          q=f'"{name}"', site=key, pagesize=20)
        yield [{"url": f"https://{host}/questions/{item['question_id']}", "title": _plain(item.get("title")),
                "content": _plain(item.get("excerpt"))} for item in data.get("items", [])]
        if data.get("quota_remaining", 1) <= 0:
            return
        # The API asks clients to pause by sending "backoff"
        await asyncio.sleep(data.get("backoff", 0) + 0.2)


async def github(client: httpx.AsyncClient, name: str, pages: int) -> AsyncIterator[Batch]:
    for page in range(1, min(pages, 5) + 1):
        data = await _get(client, "https://api.github.com/search/repositories", q=f'"{name}"', per_page=100, page=page)
        items = data.get("items", [])
        batch: Batch = []
        for repo in items:
            homepage = (repo.get("homepage") or "").strip()
            batch.append({"url": repo["html_url"], "title": repo["full_name"], "content": repo.get("description") or "",
                          "links": [homepage] if homepage else []})
        yield batch
        if len(items) < 100:
            return
        await asyncio.sleep(7)  # 10 searches a minute without an account


async def openalex(client: httpx.AsyncClient, name: str, pages: int) -> AsyncIterator[Batch]:
    for page in range(1, pages + 1):
        data = await _get(client, "https://api.openalex.org/works", search=f'"{name}"', page=page,
                          **{"per-page": 100, "select": "title,locations"})
        works = data.get("results", [])
        yield [{"url": place["landing_page_url"], "title": _plain(work.get("title")), "content": ""}
               for work in works for place in work.get("locations") or [] if place.get("landing_page_url")]
        if len(works) < 100:
            return
        await asyncio.sleep(1)


async def news(client: httpx.AsyncClient, name: str, pages: int) -> AsyncIterator[Batch]:
    """GDELT indexes news sites in many countries and languages, for about the last year."""
    data = await _get(client, "https://api.gdeltproject.org/api/v2/doc/doc", query=f'"{name}"', mode="artlist",
                      format="json", maxrecords=250, timespan="12m")
    yield [{"url": a.get("url"), "title": a.get("title") or "", "content": ""} for a in data.get("articles", [])]
    await asyncio.sleep(6)  # one request every 5 seconds


SOURCES: Dict[str, Callable[[httpx.AsyncClient, str, int], AsyncIterator[Batch]]] = {
    "Hacker News": hacker_news,
    "Stack Exchange": stack_exchange,
    "GitHub": github,
    "OpenAlex": openalex,
    "GDELT news": news,
}
