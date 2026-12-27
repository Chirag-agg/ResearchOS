"""
Connects the pages a research run read, using only what is written in them.

No language model is involved, so every line can be traced to a sentence:
  topic      terms that several sources share, each backed by a sentence from the page
  agreement  checked facts that pages on different sites both state
  link       one source linking straight to another
"""
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import urljoin, urlparse

from app.utils.deduplication import canonicalize_url
from app.utils.embeddings import matching_statements
from app.utils.text_ranking import STOPWORDS, split_sentences

MAX_TOPICS = 24
TOPICS_PER_SOURCE = 5
# A topic in nearly every source is what the question is about, and would join everything to everything
MAX_SHARE = 0.7
MAX_AGREEMENTS_PER_PAIR = 5
MAX_PAGE_CHARS = 120_000
# Saved pages can be any size, and only their links are wanted
MAX_HTML_CHARS = 3_000_000
MAX_LINKS_PER_PAGE = 5_000

Key = Tuple[str, ...]

_WORD_RE = re.compile(r"[^\W_]+(?:[-'’.][^\W_]+)*")
# Words that fill sentences without naming anything
_FILLER = STOPWORDS | {
    "also", "however", "such", "more", "most", "less", "other", "some", "many", "several", "these", "those", "they",
    "been", "being", "both", "each", "while", "where", "there", "then", "over", "under", "through", "during", "after",
    "before", "because", "due", "may", "might", "could", "would", "should", "must", "not", "no", "but", "if", "so",
    "we", "our", "you", "your", "he", "she", "his", "her", "them", "us", "use", "used", "uses", "using", "based",
    "including", "include", "includes", "like", "well", "even", "only", "very", "much", "new", "first", "second",
    "one", "two", "three", "allow", "allows", "provide", "provides", "offer", "offers", "make", "makes", "made",
    "show", "shows", "shown", "help", "helps", "increase", "increases", "reduce", "reduces", "improve", "improves",
    "require", "requires", "enable", "enables", "cause", "causes", "lead", "leads", "compared", "according", "within",
    "without", "across", "per", "up", "out", "all", "any", "same", "different", "various", "significant", "important",
    "higher", "lower", "high", "low", "better", "potential", "main", "key", "current", "currently", "expected",
    "long", "term", "conventional", "traditional", "recent", "large", "small", "good", "great", "overall", "number",
    "figure", "table", "et", "al", "article", "page", "website", "study", "research", "researchers", "paper",
}
# An entry in a list of references: "Cai Y, Zhang J" or "Canepa, P., Dawson, J.A."
_REFERENCE_RE = re.compile(r"(?:\b[A-Z][a-z]+ [A-Z]{1,2}, ){2}|(?:\b[A-Z][a-z]+, (?:[A-Z]\.[ -]?)+,? ){2}|\bdoi\b|https?://")
_NEGATION_RE = re.compile(r"\b(?:not|no|never|cannot|without|neither|nor)\b|n['’]t\b", re.I)


@dataclass
class Fact:
    text: str
    quote: str


@dataclass
class Source:
    id: str
    url: str
    title: str
    text: str
    facts: List[Fact] = field(default_factory=list)
    html_path: Optional[str] = None
    # Names a model noticed on the page. They only suggest topics; the text decides which pages have them
    names: Sequence[str] = ()


@dataclass
class Topic:
    id: str
    name: str
    description: str = ""


@dataclass
class TopicLine:
    source: str
    topic: str
    count: int
    sentence: str


@dataclass
class Agreement:
    source: str
    target: str
    pairs: List[Tuple[str, str]]


@dataclass
class SourceGraph:
    topics: List[Topic]
    topic_lines: List[TopicLine]
    links: List[Tuple[str, str]]


def _stem(word: str) -> str:
    """Joins singular and plural, and ignores case and hyphens."""
    word = word.lower().replace("’", "'").removesuffix("'s").replace("-", "").replace("'", "")
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _words(text: str) -> List[str]:
    # "solid-state" and "solid state" are the same two words
    return [part for word in _WORD_RE.findall(text) for part in word.split("-") if part]


def _key(text: str) -> Key:
    return tuple(_stem(w) for w in _words(text))


def _site(url: str) -> str:
    return (urlparse(url).hostname or "").removeprefix("www.")


def _names_from_facts(facts: Iterable[Fact]) -> Counter:
    """Names and two- or three-word terms in the facts, as written."""
    found: Counter = Counter()
    for fact in facts:
        words = _words(fact.text)
        for i, word in enumerate(words):
            # Acronyms, and capitalised words that do not just start a sentence
            if len(word) > 1 and (sum(c.isupper() for c in word) > 1 or (i and word[0].isupper() and len(word) > 3)):
                found[word] += 1
        for n in (2, 3):
            for i in range(len(words) - n + 1):
                term = words[i:i + n]
                if any(w.lower() in _FILLER or len(w) < 3 or w[0].isdigit() for w in term):
                    continue
                if term[-1].lower().endswith(("ing", "ed", "ly")) or term[0].lower().endswith("ly"):
                    continue
                found[" ".join(term)] += 1
    return found


def _candidates(sources: Sequence[Source], concepts: Dict[str, str], question: str) -> Dict[Key, Tuple[str, float]]:
    """Possible topics with the best way to write them, and how much each is trusted to be a real term."""
    spellings: Dict[Key, Counter] = defaultdict(Counter)
    trust: Dict[Key, float] = defaultdict(float)
    fact_pages: Counter = Counter()

    def add(name: str, weight: float, times: int = 1) -> Optional[Key]:
        name = re.sub(r"\s*\([^)]*\)", "", name).strip(" .,:;\"'")
        key = _key(name)
        if not 1 <= len(key) <= 4 or len("".join(key)) < 3 or all(k in _FILLER or k.isdigit() for k in key):
            return None
        spellings[key][name] += times
        trust[key] = max(trust[key], weight)
        return key

    for concept in concepts:
        add(concept, 1.5)
    for source in sources:
        for name in source.names:
            add(name, 1.4)
        fact_pages.update({key for name, times in _names_from_facts(source.facts).items() if (key := add(name, 0.8, times))})

    asked = set(_key(question)) | {"technology", "system"}
    candidates = {}
    for key, forms in spellings.items():
        # A phrase only the extraction found has to turn up in the facts of two pages to count as a term
        if trust[key] < 1 and fact_pages[key] < 2:
            continue
        # Words of the question describe every source, so they say little about how sources differ
        weight = trust[key] * (0.35 if set(key) <= asked else 1.0) * (1.0 if len(key) > 1 else 0.8)
        name = max(forms, key=lambda f: (forms[f], f[0].isupper(), f))
        candidates[key] = (name if any(c.isupper() for c in name) else name[0].upper() + name[1:], weight)
    return candidates


def _count_mentions(text: str, wanted: Set[Key]) -> Counter:
    words = [_stem(w) for w in _words(text[:MAX_PAGE_CHARS])]
    found: Counter = Counter()
    for n in {len(k) for k in wanted}:
        for i in range(len(words) - n + 1):
            key = tuple(words[i:i + n])
            if key in wanted:
                found[key] += 1
    return found


def _contains(key: Key, words: Sequence[str]) -> bool:
    return any(tuple(words[i:i + len(key)]) == key for i in range(len(words) - len(key) + 1))


def _sentence_with(key: Key, source: Source) -> str:
    """The sentence that shows the topic is on the page, from a checked fact when there is one."""
    best, best_score = "", -1.0
    quotes = [(fact.quote, 1.0) for fact in source.facts]
    for sentence, bonus in quotes + [(s, 0.0) for s in split_sentences(re.sub(r"(?m)^#{1,6}\s+", "", source.text[:MAX_PAGE_CHARS]))]:
        # Text from PDFs has joined letters such as "ﬁ"
        sentence = " ".join(unicodedata.normalize("NFKC", sentence).split())
        # Neither a heading nor a run-on list
        score = bonus + (1.0 if 50 <= len(sentence) <= 320 else 0.0) + (0.5 if sentence.endswith((".", "!", "?")) else 0.0)
        score -= 1.0 if _REFERENCE_RE.search(sentence) else 0.0
        if score > best_score and _contains(key, [_stem(w) for w in _words(sentence)]):
            best, best_score = sentence, score
            if score >= 2.5:
                break
    if len(best) <= 400:
        return best
    # Keep the part around the term
    position = best.lower().find(key[0][:5])
    start = max(0, position - 180)
    return ("…" if start else "") + best[start:start + 380].strip() + "…"


def _choose_topics(
    mentions: Dict[str, Counter], candidates: Dict[Key, Tuple[str, float]], limit: int,
) -> Dict[Key, Set[str]]:
    """
    Pick the topics that join the sources best: each new one counts most for sources that have few so
    far, and topics that say the same as a chosen one are passed over.
    """
    total = len(mentions)
    pages: Dict[Key, Set[str]] = defaultdict(set)
    for source, found in mentions.items():
        for key in found:
            pages[key].add(source)
    most = max(2, math.floor(total * MAX_SHARE)) if total > 3 else total
    pool = {key: on for key, on in pages.items() if 2 <= len(on) <= most}
    chosen: Dict[Key, Set[str]] = {}
    covered: Counter = Counter()

    def gain(key: Key) -> float:
        rarity = math.log(1 + total / len(pool[key]))
        reach = sum(
            (1 + math.log(mentions[s][key])) / (1 + covered[s]) ** 1.5 for s in pool[key]
        )
        return candidates[key][1] * rarity * reach

    def repeats(key: Key) -> bool:
        for other, on in chosen.items():
            same_pages = len(on & pool[key]) / len(on | pool[key])
            if (set(key) <= set(other) or set(other) <= set(key)) and same_pages > 0.4:
                return True
        return False

    while pool and len(chosen) < limit:
        key = max(pool, key=lambda k: (gain(k), k))
        if not repeats(key):
            chosen[key] = pool[key]
            covered.update(pool[key])
        del pool[key]
    return chosen


def _hrefs(html_path: Optional[str]) -> List[str]:
    """Link addresses in a saved page. A parser takes time in step with the page's size, whatever is in it."""
    from lxml import etree, html

    if not html_path:
        return []
    try:
        with open(html_path.replace("\\", "/"), encoding="utf-8", errors="ignore") as file:
            root = html.document_fromstring(file.read(MAX_HTML_CHARS).encode("utf-8"), parser=html.HTMLParser(encoding="utf-8"))
    except (OSError, ValueError, etree.LxmlError):
        return []
    return [str(href) for href in root.xpath("//a/@href")[:MAX_LINKS_PER_PAGE]]


def _links_between(sources: Sequence[Source]) -> List[Tuple[str, str]]:
    by_url = {canonicalize_url(s.url): s.id for s in sources}
    site_of = {s.id: _site(s.url) for s in sources}
    links: Set[Tuple[str, str]] = set()
    for source in sources:
        for href in _hrefs(source.html_path):
            try:
                target = by_url.get(canonicalize_url(urljoin(source.url, href.strip())))
            except ValueError:
                continue
            # Links inside one site are mostly menus
            if target and target != source.id and site_of[target] != site_of[source.id]:
                links.add((source.id, target))
    return sorted(links)


def find_agreements(sources: Sequence[Source]) -> List[Agreement]:
    """
    Facts that pages on different sites both state. Separate from the rest because the first call loads
    the embedding model, which takes a while. Blocking; call from a worker thread.
    """
    facts = [(source, fact) for source in sources for fact in source.facts]
    found: Dict[Tuple[str, str], List[Tuple[str, str]]] = defaultdict(list)
    for i, j in matching_statements([fact.text for _, fact in facts]):
        (one, first), (two, second) = facts[i], facts[j]
        if _site(one.url) == _site(two.url):
            continue
        # "is safe" and "is not safe" look alike to an embedding model
        if bool(_NEGATION_RE.search(first.text)) != bool(_NEGATION_RE.search(second.text)):
            continue
        found[one.id, two.id].append((first.text, second.text))
    return [Agreement(a, b, pairs[:MAX_AGREEMENTS_PER_PAIR]) for (a, b), pairs in found.items()]


def build_source_graph(sources: Sequence[Source], question: str, concepts: Optional[Dict[str, str]] = None) -> SourceGraph:
    """Topics and links between the sources. Blocking (reads saved pages); call from a worker thread."""
    concepts = concepts or {}
    candidates = _candidates(sources, concepts, question)
    mentions = {s.id: _count_mentions(s.text, set(candidates)) for s in sources}
    limit = min(MAX_TOPICS, max(6, round(len(sources) * 0.6)))
    chosen = _choose_topics(mentions, candidates, limit)

    by_id = {s.id: s for s in sources}
    descriptions = {_key(name): text for name, text in concepts.items()}
    picked: Dict[Key, List[str]] = defaultdict(list)
    for source_id, found in mentions.items():
        on_page = [k for k in chosen if k in found]
        on_page.sort(key=lambda k: (1 + math.log(found[k])) * math.log(1 + len(sources) / len(chosen[k])), reverse=True)
        for key in on_page[:TOPICS_PER_SOURCE]:
            picked[key].append(source_id)

    # Short pages may share only a term that was passed over. Every source that can be joined should be
    for source in sources:
        if not any(source.id in on for on in picked.values()):
            shared = {
                key: [s for s in mentions if key in mentions[s]] for key in mentions[source.id]
            }
            shared = {key: on for key, on in shared.items() if len(on) > 1}
            if shared:
                key = max(shared, key=lambda k: (k in picked, candidates[k][1] * len(k), -len(shared[k]), k))
                others = sorted((s for s in shared[key] if s != source.id), key=lambda s: -mentions[s][key])
                picked[key] = list(dict.fromkeys([*picked[key], source.id, *others[:2]]))
                chosen.setdefault(key, set(shared[key]))

    topics, lines = [], []
    for key, source_ids in picked.items():
        # A topic left with one source joins nothing
        if len(source_ids) < 2:
            source_ids = sorted(chosen[key], key=lambda s: -mentions[s][key])[:max(2, len(source_ids))]
        topic = Topic("topic:" + " ".join(key), candidates[key][0], descriptions.get(key, ""))
        topics.append(topic)
        for source_id in source_ids:
            lines.append(TopicLine(source_id, topic.id, mentions[source_id][key], _sentence_with(key, by_id[source_id])))
    return SourceGraph(topics, lines, _links_between(sources))
