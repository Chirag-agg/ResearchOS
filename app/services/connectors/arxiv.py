import logging
import re
import httpx
from typing import List
import xml.etree.ElementTree as ET

from app.services.connectors.base import ThrottledConnector
from app.models.search import SearchCandidate

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in", "is", "it", "of",
    "on", "or", "the", "to", "what", "when", "which", "why", "with", "does", "do", "vs", "versus",
}


def build_search_query(query: str, max_terms: int = 5) -> str:
    """
    arXiv treats "all:a b c" loosely, so require every key term instead:
    all:a AND all:b AND all:c. Hyphenated terms are quoted as phrases.
    """
    terms = []
    for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", query):
        if token.lower() in _STOPWORDS or token.lower() in terms:
            continue
        terms.append(token.lower())
    if not terms:
        return f"all:{query}"
    return " AND ".join(f'all:"{t}"' if "-" in t else f"all:{t}" for t in terms[:max_terms])

class ArxivConnector(ThrottledConnector):
    """
    Searches the ArXiv API for scientific papers.
    Uses the export.arxiv.org/api/query endpoint.
    """

    # arXiv API terms ask for one request every three seconds
    min_interval = 3.0
    
    @property
    def name(self) -> str:
        return "ArxivConnector"
        
    @property
    def source(self) -> str:
        return "arxiv"
        
    async def search(self, query: str, limit: int = 100, filters: dict = None, timeout: float = 10.0) -> List[SearchCandidate]:
        if not query.strip():
            return []

        url = "https://export.arxiv.org/api/query"
        # We can enforce a maximum limit for arXiv since it's XML and slow
        max_limit = min(limit, 50)
        
        strict_query = build_search_query(query)
        loose_query = f"all:{query}"
        params = {
            "search_query": strict_query,
            "start": 0,
            "max_results": max_limit,
            "sortBy": "relevance",
            "sortOrder": "descending"
        }
        
        http_timeout = httpx.Timeout(timeout)
        max_retries = 3

        for attempt in range(max_retries):
            try:
                async with httpx.AsyncClient() as client:
                    await self._throttle()
                    response = await client.get(url, params=params, timeout=http_timeout)
                    response.raise_for_status()
                    
                    root = ET.fromstring(response.text)
                    ns = {"atom": "http://www.w3.org/2005/Atom"}
                    
                    candidates = []
                    for entry in root.findall("atom:entry", ns):
                        title = entry.find("atom:title", ns).text.strip()
                        title = title.replace("\n", " ")
                        
                        summary = entry.find("atom:summary", ns).text.strip()
                        summary = summary.replace("\n", " ")
                        
                        id_url = entry.find("atom:id", ns).text.strip()
                        
                        # Authors
                        authors = []
                        for author in entry.findall("atom:author", ns):
                            name = author.find("atom:name", ns).text
                            if name:
                                authors.append(name)
                                
                        # Date
                        published = entry.find("atom:published", ns).text
                        
                        metadata = {
                            "authors": authors,
                            "published": published,
                            "year": (published or "")[:4] or None
                        }
                        
                        candidate = SearchCandidate(
                            title=title,
                            url=id_url,
                            snippet=summary,
                            source=self.source,
                            connector=self.name,
                            generated_query=query,
                            scores={"retrieval": 1.0}, # arXiv doesn't provide a score we can easily parse
                            final_score=1.0,
                            source_metadata=metadata
                        )
                        candidates.append(candidate)

                    # Requiring every term can be too strict for long queries; fall back to a loose match
                    if not candidates and params["search_query"] != loose_query:
                        params["search_query"] = loose_query
                        continue
                    return candidates

            except httpx.RequestError as e:
                logger.warning(f"ArXiv attempt {attempt + 1} failed: {e}")
            except Exception as e:
                logger.warning(f"ArXiv parsing failed: {e}")
                
        return []
