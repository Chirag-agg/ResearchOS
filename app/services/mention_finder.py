"""
Finds as many websites as possible that mention a term.

The research loop reads a few good pages to answer a question. This does the opposite: it runs many
variations of a search, follows each one several result pages deep, and opens every page found to
check that the term is really there. It needs no language model.

No tool can list every website: search engines cap their results and many pages are not indexed.
The search ends when new queries stop turning up new sites, or when its budget runs out.
"""
import asyncio
import io
import ipaddress
import json
import logging
import re
import socket
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Awaitable, Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlsplit

import httpx

from app.models.mention import MentionStatus
from app.services.scraper import ScraperService

logger = logging.getLogger(__name__)
# pypdf logs every odd font in every PDF
logging.getLogger("pypdf").setLevel(logging.ERROR)

MAX_HTML_BYTES = 3_000_000
MAX_PDF_BYTES = 15_000_000
MAX_PDF_PAGES = 20
FETCH_TIMEOUT_SECONDS = 20.0
EXCERPT_CHARS = 280
# The goal is to list sites, so a few opened pages per site are enough. Without this, sites with
# thousands of matching pages (arXiv for a paper) take up nearly all the checking time.
PAGES_OPENED_PER_SITE = 5
PAGE_WORKERS = 16
# Minimum gap between searches: engines block clients that ask too fast
SEARCH_INTERVAL_SECONDS = 1.0
SAVE_EVERY_PAGES = 20
SAVE_EVERY_SECONDS = 2.0


@dataclass(frozen=True)
class Depth:
    searches: int         # result pages requested from SearXNG in total
    pages_per_query: int
    related_queries: int  # queries built from words that appear next to the term


DEPTHS: Dict[str, Depth] = {
    "quick": Depth(searches=40, pages_per_query=3, related_queries=6),
    "deep": Depth(searches=250, pages_per_query=5, related_queries=30),
    "max": Depth(searches=1000, pages_per_query=8, related_queries=120),
}

# Stop when this many queries in a row brought in fewer new sites than there were queries
SATURATION_WINDOW = 12
# Stop when this many queries in a row returned nothing while engines reported problems
BLOCKED_WINDOW = 6

# Each word steers the engines to a different part of the web. The most productive come first.
FACETS = [
    "", "blog", "tutorial", "news", "forum", "github", "review", "pdf", "research paper", "reddit",
    "example", "comparison", "guide", "documentation", "university", "company", "wiki", "video",
    "course", "applications", "history", "interview", "conference", "download", "question",
    "alternatives", "case study", "slides", "podcast", "book", "problems", "jobs",
]
LANGUAGES = ["de", "fr", "es", "pt", "it", "ja", "zh", "ko", "ru", "nl", "pl", "tr", "id", "vi", "ar", "hi"]
SITE_FILTERS = [
    "site:edu", "site:org", "site:gov", "site:io", "site:net", "site:ai", "site:dev", "site:co.uk",
    "site:de", "site:fr", "site:in", "site:ca", "site:com.au", "site:eu", "site:jp", "site:cn",
]
_STOPWORDS = set(
    "the and for with from that this what how why who are was were is its it's you your our their can will not but "
    "all any has have had into over more most about using use used via per out new top best vs one two get part "
    "com www http https html pdf org net page home".split()
)


@dataclass(frozen=True)
class Query:
    text: str
    category: str = "general"
    language: str = "all"


@dataclass
class FoundPage:
    url: str
    site: str
    title: str
    snippet: str
    found_by: str
    status: str = MentionStatus.UNREACHABLE.value
    excerpt: str = ""
    mention_count: int = 0


class TermMatcher:
    """
    Recognises a term in text regardless of case, hyphens or line breaks between its words.
    "ResNet" matches "ResNets" and "ResNet-50" but not "PResNet"; "GPT-4" does not match "GPT-40".
    """

    def __init__(self, names: Sequence[str]):
        self._pattern = re.compile("|".join(f"(?:{self._one(n)})" for n in names), re.IGNORECASE)

    @staticmethod
    def _one(name: str) -> str:
        parts = [re.escape(p) for p in re.split(r"[\s\-_\u2010-\u2015]+", name) if p]
        body = r"[\s\-_\u2010-\u2015]*".join(parts) if parts else re.escape(name)
        # Word edges only make sense for ASCII; scripts such as Chinese do not separate words
        start = r"(?<![A-Za-z0-9])" if re.match(r"[A-Za-z0-9]", name) else ""
        if re.search(r"[0-9]$", name):
            end = r"(?![A-Za-z0-9])"
        elif re.search(r"[A-Za-z]$", name):
            end = r"(?:['\u2019]?s)?(?![A-Za-z])"
        else:
            end = ""
        return start + body + end

    def count(self, text: str) -> int:
        return sum(1 for _ in self._pattern.finditer(text or ""))

    def excerpt(self, text: str) -> str:
        """The passage around a mention, preferring running text over titles and menus."""
        best, best_score = "", -1.0
        for match, _ in zip(self._pattern.finditer(text or ""), range(20)):
            passage = self._around(text, match)
            words = re.findall(r"[^\W\d_]+", passage)
            # Sentences are mostly lower-case words; menus and titles are mostly capitalised
            score = round(sum(w.islower() for w in words) / len(words), 1) if words else 0.0
            if score > best_score:
                best, best_score = passage, score
        return best

    @staticmethod
    def _around(text: str, match: re.Match) -> str:
        margin = max(0, (EXCERPT_CHARS - (match.end() - match.start())) // 2)
        start, end = max(0, match.start() - margin), min(len(text), match.end() + margin)
        # Do not cut words in half
        if start > 0:
            space = text.find(" ", start, match.start())
            start = space + 1 if space != -1 else start
        if end < len(text):
            space = text.rfind(" ", match.end(), end)
            end = space if space != -1 else end
        excerpt = " ".join(text[start:end].split())
        return f"{'…' if start > 0 else ''}{excerpt}{'…' if end < len(text) else ''}"


def site_of(url: str) -> str:
    """Host name without "www."; subdomains count as separate sites."""
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    return host[4:] if host.startswith("www.") else host


def url_key(url: str) -> str:
    """Same page over http/https, with or without www or tracking parameters, gives the same key."""
    parts = urlsplit(ScraperService._compute_canonical_url(url))
    return f"{site_of(url)}{parts.path}?{parts.query}"


def build_queries(names: Sequence[str]) -> List[Query]:
    """The fixed search plan. Quotes ask engines for the exact term."""
    queries: List[Query] = []
    main = f'"{names[0]}"'
    for name in names:
        queries += [Query(f'"{name}"'), Query(name), Query(f'"{name}"', category="science"),
                    Query(f'"{name}"', category="news")]
    queries += [Query(f"{main} {facet}") for facet in FACETS if facet]
    queries += [Query(main, language=code) for code in LANGUAGES]
    queries += [Query(f"{main} {site}") for site in SITE_FILTERS]
    for name in names[1:]:
        queries += [Query(f'"{name}" {facet}') for facet in FACETS[1:12]]
    return list(dict.fromkeys(queries))


async def _refuse_private_hosts(request: httpx.Request) -> None:
    """
    Search results decide which addresses are opened, so never let one (or a redirect) point at this
    computer or the local network.
    """
    host = request.url.host
    if request.url.scheme not in ("http", "https"):
        raise httpx.UnsupportedProtocol(f"Refusing {request.url.scheme} link")
    infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    for info in infos:
        if not ipaddress.ip_address(info[4][0].split("%")[0]).is_global:
            raise httpx.ConnectError(f"Refusing non-public address for {host}")


def _html_text(data: bytes, encoding: Optional[str]) -> str:
    from lxml import html as lxml_html

    parser = lxml_html.HTMLParser(encoding=encoding) if encoding else lxml_html.HTMLParser()
    root = lxml_html.document_fromstring(data, parser=parser)
    for element in root.xpath("//script|//style|//noscript|//template|//svg"):
        element.drop_tree()
    # text() skips HTML comments, which itertext() would include
    return " ".join(" ".join(root.xpath("//text()")).split())


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    texts = []
    for page in PdfReader(io.BytesIO(data)).pages[:MAX_PDF_PAGES]:
        try:
            texts.append(page.extract_text() or "")
        except Exception:
            continue
    return re.sub(r"(\w)-\n(\w)", r"\1\2", "\n".join(texts))


class PageChecker:
    """
    Opens pages with plain HTTP requests, which is far faster than a browser. Pages that need
    JavaScript come back without the term and then rely on the search engine's preview.
    """

    def __init__(self, matcher: TermMatcher, per_site: int = 2, transport=None):
        self.matcher = matcher
        self._site_slots: Dict[str, asyncio.Semaphore] = defaultdict(lambda: asyncio.Semaphore(per_site))
        self._opened: Counter = Counter()
        self._client = httpx.AsyncClient(
            follow_redirects=True,
            max_redirects=5,
            timeout=httpx.Timeout(12.0, connect=6.0),
            headers={"User-Agent": "Mozilla/5.0 (compatible; ResearchOS/1.0)", "Accept-Language": "*"},
            # A test transport never touches the network, so there is nothing to protect
            event_hooks={"request": [] if transport else [_refuse_private_hosts]},
            transport=transport,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def check(self, page: FoundPage) -> FoundPage:
        text = None
        if self._opened[page.site] < PAGES_OPENED_PER_SITE:
            self._opened[page.site] += 1
            async with self._site_slots[page.site]:
                try:
                    text = await asyncio.wait_for(self._read(page.url), FETCH_TIMEOUT_SECONDS)
                except Exception as e:
                    logger.debug("Could not read %s: %s", page.url, e)
        found = self.matcher.count(text) if text else 0
        preview = f"{page.title}. {page.snippet}"
        if found:
            page.status, page.mention_count = MentionStatus.CONFIRMED.value, found
            page.excerpt = self.matcher.excerpt(text)
        elif self.matcher.count(preview) or self.matcher.count(page.url):
            page.status = MentionStatus.PREVIEW.value
            page.excerpt = self.matcher.excerpt(preview) or page.snippet[:EXCERPT_CHARS]
        elif text:
            page.status = MentionStatus.ABSENT.value
        return page

    async def _read(self, url: str) -> Optional[str]:
        async with self._client.stream("GET", url) as response:
            response.raise_for_status()
            kind = response.headers.get("content-type", "").lower()
            is_pdf = "application/pdf" in kind
            if not is_pdf and kind and not re.search(r"text/|html|xml|json", kind):
                return None
            limit = MAX_PDF_BYTES if is_pdf else MAX_HTML_BYTES
            data = bytearray()
            async for chunk in response.aiter_bytes():
                data += chunk
                if len(data) >= limit:
                    if is_pdf:
                        return None  # a PDF cut short cannot be parsed
                    break
            encoding = response.charset_encoding
        raw = bytes(data)
        if is_pdf or raw.startswith(b"%PDF"):
            return await asyncio.to_thread(_pdf_text, raw)
        if "html" in kind or not kind:
            return await asyncio.to_thread(_html_text, raw, encoding)
        return " ".join(raw.decode(encoding or "utf-8", errors="replace").split())


SaveProgress = Callable[..., Awaitable[None]]
SavePages = Callable[[List[FoundPage]], Awaitable[None]]


class MentionFinder:
    """
    Runs one mention search. Searching and page checking happen side by side: the searcher queues
    each new link, and a group of workers opens them.
    """

    def __init__(
        self,
        term: str,
        aliases: Sequence[str],
        depth: str,
        searxng_url: str,
        save_progress: SaveProgress,
        save_pages: SavePages,
        search_transport=None,
        page_transport=None,
        extra_engines: str = "",
        parallel_queries: int = 3,
        search_interval: float = SEARCH_INTERVAL_SECONDS,
    ):
        self.names = list({n.lower(): n for n in reversed([term, *aliases])}.values())[::-1]
        self.matcher = TermMatcher(self.names)
        self.depth = DEPTHS[depth]
        self.searxng_url = searxng_url.rstrip("/")
        self.save_progress, self.save_pages = save_progress, save_pages
        self.parallel_queries = parallel_queries
        self.extra_engines = extra_engines
        self._search_interval, self._next_search_at = search_interval, 0.0
        self._search_client = httpx.AsyncClient(timeout=25.0, transport=search_transport)
        self._checker = PageChecker(self.matcher, transport=page_transport)
        self._stop_requested = False
        self._links: asyncio.Queue = asyncio.Queue()
        self._unsaved: List[FoundPage] = []
        self._saved_at = time.monotonic()

        self.queries_run = 0
        self.searches_run = 0
        self.engine_problems: Dict[str, str] = {}
        self._seen_urls: Set[str] = set()
        self._mention_sites: Set[str] = set()
        self._word_sites: Dict[str, Set[str]] = defaultdict(set)

    @property
    def urls_found(self) -> int:
        return len(self._seen_urls)

    def stop(self) -> None:
        """Finish checking the links already found, then end."""
        self._stop_requested = True

    async def run(self) -> str:
        """Runs to the end and returns the stop reason."""
        workers = [asyncio.create_task(self._check_links()) for _ in range(PAGE_WORKERS)]
        searcher = asyncio.create_task(self._search_all())
        try:
            # A worker only ends early if saving failed; then do not keep searching for nothing
            await asyncio.wait({searcher, *workers}, return_when=asyncio.FIRST_COMPLETED)
            for worker in workers:
                if worker.done():
                    worker.result()
            reason = await searcher
            for _ in workers:
                self._links.put_nowait(None)
            await asyncio.gather(*workers)
            await self._save_checked()
            await self._report()
            return reason
        finally:
            for task in (searcher, *workers):
                task.cancel()
            await asyncio.gather(searcher, *workers, return_exceptions=True)
            await self._search_client.aclose()
            await self._checker.close()

    async def _check_links(self) -> None:
        while (page := await self._links.get()) is not None:
            checked = await self._checker.check(page)
            # Looked up after the await: a save in the meantime replaces the list
            self._unsaved.append(checked)
            if len(self._unsaved) >= SAVE_EVERY_PAGES or time.monotonic() - self._saved_at >= SAVE_EVERY_SECONDS:
                await self._save_checked()

    async def _save_checked(self) -> None:
        # Taken before the first await, so no two workers save the same page
        pages, self._unsaved, self._saved_at = self._unsaved, [], time.monotonic()
        if pages:
            await self.save_pages(pages)

    async def _report(self) -> None:
        await self.save_progress(
            queries_run=self.queries_run, searches_run=self.searches_run, urls_found=self.urls_found,
            engine_problems_json=json.dumps(self.engine_problems),
        )

    async def _search_all(self) -> str:
        pending: Deque[Query] = deque(build_queries(self.names))
        used = set(pending)
        related_left = self.depth.related_queries
        new_sites: Deque[int] = deque(maxlen=SATURATION_WINDOW)
        blocked = 0

        while pending:
            if self._stop_requested:
                return "stopped"
            if self.searches_run >= self.depth.searches:
                return "search_limit"
            batch = [pending.popleft() for _ in range(min(self.parallel_queries, len(pending)))]
            outcomes = await asyncio.gather(*(self._run_query(q) for q in batch))
            for sites_added, was_blocked in outcomes:
                self.queries_run += 1
                new_sites.append(sites_added)
                blocked = blocked + 1 if was_blocked else 0
            if blocked >= BLOCKED_WINDOW:
                return "engines_blocked"
            if len(new_sites) == SATURATION_WINDOW and sum(new_sites) < SATURATION_WINDOW:
                return "saturated"
            # Words often seen next to the term lead to corners the fixed plan misses
            if related_left > 0 and self.queries_run % (self.parallel_queries * 2) == 0:
                related = [q for q in self._related_queries() if q not in used][:min(3, related_left)]
                related_left -= len(related)
                used.update(related)
                pending.extendleft(reversed(related))
        return "queries_exhausted"

    async def _run_query(self, query: Query) -> Tuple[int, bool]:
        """Follow one query down its result pages. Returns (new sites, looked blocked)."""
        sites_added = 0
        blocked = False
        for number in range(1, self.depth.pages_per_query + 1):
            if self._stop_requested or self.searches_run >= self.depth.searches:
                break
            self.searches_run += 1
            results, problems = await self._search(query, number)
            if number == 1:
                blocked = problems and not results
            fresh = 0
            for item in results:
                page = self._accept(item, query)
                if page is None:
                    continue
                fresh += 1
                self._links.put_nowait(page)
                if self._note_site(page):
                    sites_added += 1
            await self._report()
            # Engines repeat the last page once they run out
            if not fresh:
                break
        logger.info("Mentions %r (%s, %s): %d new sites", query.text, query.category, query.language, sites_added)
        return sites_added, blocked

    async def _search(self, query: Query, page_number: int) -> Tuple[List[dict], bool]:
        params = {"q": query.text, "format": "json", "categories": query.category,
                  "language": query.language, "pageno": page_number}
        if self.extra_engines and query.category == "general":
            params["engines"] = self.extra_engines
        now = time.monotonic()
        self._next_search_at = max(now, self._next_search_at) + self._search_interval
        await asyncio.sleep(self._next_search_at - self._search_interval - now)
        for attempt in range(2):
            try:
                response = await self._search_client.get(f"{self.searxng_url}/search", params=params)
                response.raise_for_status()
                data = response.json()
                problems = data.get("unresponsive_engines") or []
                for problem in problems:
                    self.engine_problems[str(problem[0])] = str(problem[1])
                return data.get("results") or [], bool(problems)
            except Exception as e:
                logger.warning("SearXNG failed on %r page %d: %s %s", query.text, page_number, type(e).__name__, e)
                self.engine_problems["SearXNG"] = f"{type(e).__name__} {e}".strip()[:200]
                if attempt == 0:
                    await asyncio.sleep(1.0)
        return [], True

    def _accept(self, item: dict, query: Query) -> Optional[FoundPage]:
        url = (item.get("url") or "").strip()
        if not url.lower().startswith(("http://", "https://")):
            return None
        try:
            site, key = site_of(url), url_key(url)
        except ValueError:
            return None
        if not site or key in self._seen_urls:
            return None
        self._seen_urls.add(key)
        return FoundPage(
            url=url, site=site, found_by=query.text,
            title=" ".join((item.get("title") or "").split())[:500],
            snippet=" ".join((item.get("content") or "").split())[:1000],
        )

    def _note_site(self, page: FoundPage) -> bool:
        """Record a site whose preview shows the term; True the first time."""
        text = f"{page.title} {page.snippet}"
        if not (self.matcher.count(text) or self.matcher.count(page.url)):
            return False
        for word in set(re.findall(r"[^\W\d_]{4,}", text.lower())) - _STOPWORDS:
            self._word_sites[word].add(page.site)
        if page.site in self._mention_sites:
            return False
        self._mention_sites.add(page.site)
        return True

    def _related_queries(self) -> List[Query]:
        own = {w for n in self.names for w in re.findall(r"\w+", n.lower())}
        own |= {w for facet in FACETS for w in facet.split()}
        ranked = Counter({w: len(sites) for w, sites in self._word_sites.items()
                          if len(sites) >= 3 and w not in own and not self.matcher.count(w)})
        # Ties are broken alphabetically, so the same results always give the same searches
        words = sorted(ranked, key=lambda w: (-ranked[w], w))
        return [Query(f'"{self.names[0]}" {word}') for word in words]
