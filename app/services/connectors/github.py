import logging
import time
from typing import List, Optional

import httpx

from app.models.search import SearchCandidate
from app.services.connectors.base import ThrottledConnector
from app.services.connectors.keywords import keywords

logger = logging.getLogger(__name__)


class GitHubConnector(ThrottledConnector):
    """
    Searches public GitHub repositories via the official REST API.
    Returns open-source implementations, benchmarks, and toolkits without scraping HTML.
    """

    min_interval: float = 2.0
    # GitHub needs every word to match, so a longer search is tried again with fewer
    WORDS = (4, 2)

    def __init__(self, token: str = "", api_url: str = "https://api.github.com", transport=None):
        self._transport = transport
        self._limited_until = 0.0
        self.token = token.strip()
        self.api_url = api_url.rstrip("/")

    @property
    def name(self) -> str:
        return "GitHubConnector"

    @property
    def source(self) -> str:
        return "github"

    async def search(
        self, query: str, limit: int = 10, filters: Optional[dict] = None, timeout: float = 15.0
    ) -> List[SearchCandidate]:
        searches = list(dict.fromkeys(" ".join(keywords(query or "", n)) for n in self.WORDS))
        items: list = []
        for words in searches:
            if words and not items:
                items = await self._repositories(words, limit, timeout)
        return self._candidates(items, query)

    async def _repositories(self, words: str, limit: int, timeout: float) -> list:
        # Without a token GitHub allows 10 searches a minute; waiting for more would hold up the research
        if time.time() < self._limited_until:
            return []
        await self._throttle()
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "ResearchOS/1.0",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        params = {
            "q": words,
            "per_page": min(max(1, limit), 20),
        }
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(timeout), transport=self._transport) as client:
                response = await client.get(f"{self.api_url}/search/repositories", params=params, headers=headers)
                if response.status_code in (403, 429):
                    reset = response.headers.get("x-ratelimit-reset", "")
                    self._limited_until = min(float(reset), time.time() + 3600) if reset.isdigit() else time.time() + 60
                    logger.info("GitHub search limit reached; skipping it for now")
                    return []
                response.raise_for_status()
                data = response.json()
        except Exception as e:
            logger.warning(f"GitHub search failed for '{words}': {e}")
            return []

        items = data.get("items") if isinstance(data, dict) else []
        return items if isinstance(items, list) else []

    def _candidates(self, items: list, query: str) -> List[SearchCandidate]:
        candidates: List[SearchCandidate] = []
        for idx, repo in enumerate(items, start=1):
            if not isinstance(repo, dict):
                continue
            url = (repo.get("html_url") or "").strip()
            full_name = (repo.get("full_name") or "").strip()
            if not url or not full_name:
                continue
            description = (repo.get("description") or "").strip()
            stars = repo.get("stargazers_count", 0) or 0
            license_info = repo.get("license") or {}
            license_name = license_info.get("spdx_id") if isinstance(license_info, dict) else ""
            snippet_parts = [description] if description else []
            meta_note = f"GitHub repo · {stars:,} stars"
            if license_name and license_name != "NOASSERTION":
                meta_note += f" · {license_name}"
            snippet_parts.append(meta_note)

            metadata = {
                "engine": "github",
                "engines": ["github"],
                "category": "general",
                "stars": stars,
            }
            updated = repo.get("pushed_at") or repo.get("updated_at")
            if isinstance(updated, str) and updated[:4].isdigit():
                metadata["year"] = updated[:4]

            candidates.append(
                SearchCandidate(
                    url=url,
                    title=full_name,
                    snippet=" — ".join(snippet_parts),
                    source=self.source,
                    connector=self.name,
                    generated_query=query,
                    rank=idx,
                    source_metadata=metadata,
                )
            )
        return candidates
