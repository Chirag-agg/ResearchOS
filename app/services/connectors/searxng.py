import asyncio
import logging
import httpx
from typing import List, Optional, Sequence

from app.services.connectors.base import BaseConnector
from app.models.search import SearchCandidate

logger = logging.getLogger(__name__)


class SearXNGConnector(BaseConnector):
    """
    Searches a self-hosted SearXNG instance. Each configured category (e.g. "general" for web
    engines, "science" for OpenAlex / Crossref / PubMed / arXiv) is queried separately so each
    result keeps its rank within its own list.
    """

    def __init__(self, api_url: str, categories: Optional[Sequence[str]] = None, max_concurrent_searches: int = 4):
        self.api_url = api_url.rstrip("/")
        self.categories = [c.strip() for c in (categories or ["general"]) if c and c.strip()]
        # Each SearXNG search fans out to ~10 engines; too many at once makes them all time out
        self.max_concurrent_searches = max_concurrent_searches
        self._slots: Optional[asyncio.Semaphore] = None

    @property
    def name(self) -> str:
        return "SearXNGConnector"

    @property
    def source(self) -> str:
        return "searxng"

    async def search(self, query: str, limit: int = 100, filters: dict = None, timeout: float = 20.0) -> List[SearchCandidate]:
        if not query.strip():
            return []
        per_category = await asyncio.gather(
            *(self._search_category(query, category, limit, timeout) for category in self.categories)
        )
        return [candidate for results in per_category for candidate in results]

    async def _search_category(self, query: str, category: str, limit: int, timeout: float) -> List[SearchCandidate]:
        url = f"{self.api_url}/search"
        params = {"q": query, "format": "json", "categories": category}

        max_retries = 3
        backoff_delay = 0.5
        http_timeout = httpx.Timeout(timeout)

        for attempt in range(max_retries):
            if self._slots is None:
                self._slots = asyncio.Semaphore(self.max_concurrent_searches)
            try:
                async with self._slots, httpx.AsyncClient() as client:
                    response = await client.get(url, params=params, timeout=http_timeout)
                    response.raise_for_status()
                    data = response.json()

                candidates = []
                for item in data.get("results", []):
                    title = (item.get("title") or "").strip()
                    item_url = (item.get("url") or "").strip()
                    snippet = (item.get("content") or item.get("snippet") or "").strip()
                    if not title or not item_url:
                        continue

                    try:
                        score = float(item.get("score", 1.0))
                    except (TypeError, ValueError):
                        score = 1.0

                    metadata = {
                        "engine": item.get("engine", "searxng"),
                        "engines": item.get("engines", []),
                        "category": category,
                    }
                    published = item.get("publishedDate") or item.get("pubdate")
                    if isinstance(published, str) and published[:4].isdigit():
                        metadata["year"] = published[:4]
                    if item.get("doi"):
                        metadata["doi"] = item["doi"]

                    candidates.append(SearchCandidate(
                        title=title,
                        url=item_url,
                        snippet=snippet,
                        source=self.source,
                        connector=self.name,
                        generated_query=query,
                        # Rank within this category's list; the pipeline turns it into relevance
                        scores={"retrieval": score, "rank_position": len(candidates)},
                        final_score=score,
                        source_metadata=metadata,
                    ))
                    if len(candidates) >= limit:
                        break
                return candidates

            except Exception as e:
                logger.warning(f"SearXNG ({category}) failed on '{query}' (attempt {attempt + 1}): {type(e).__name__} {e}")
                if attempt == max_retries - 1:
                    return []
                await asyncio.sleep(backoff_delay)
                backoff_delay *= 2

        return []
