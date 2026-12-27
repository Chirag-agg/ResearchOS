"""
Checks a report against its sources in ways that small models get wrong: a page about something else
with a similar name, a number tied to the wrong model or machine, and major names left out.

The rules here only decide what looks doubtful. Whether a doubtful statement is wrong is for the model to
judge, with the exact place in the source in front of it.
"""
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse

from app.utils.text_ranking import split_sentences

# Pages come from the open web: nothing here may take much longer than the text is long
HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(\S.*)$")
MAX_PAGE_CHARS = 500_000
MAX_LINE_CHARS = 8_000
MAX_LABEL_CHARS = 200
MAX_CONTEXT_CHARS = 600
MAX_CELLS = 50
MAX_UNITS = 20_000
# A number, unless it is part of a name ("Qwen3", "4090" in "RTX 4090" is removed before) or a size like "7B"
_NUMBER_RE = re.compile(r"(?<![\w.])(?<![A-Za-z][-–])\$?(?<!\d,)(\d[\d,]{0,24}+(?:\.\d{1,12}+)?+)(?![.,]?\d)(?!\s?(?:[BMK]\b|bit|-bit))")
_HARDWARE_RE = re.compile(
    r"\b(?:(?:RTX|GTX|Jetson|Ryzen|Core|Xeon|EPYC|Pi|Raspberry Pi)\s?[A-Z]?\d*\s?\d+(?:\s?(?:Ti|Super|XT)\b)?|[AHLMTVP]\d{1,3}\b(?!\.)|CPUs?\b|GPUs?\b)", re.I)
_WORD_RE = re.compile(r"[a-z0-9]+(?:\.\d+)?")
# Counts that do not depend on the machine they stand next to
_NOT_MEASURED = r"\+?[\s-]*(?:minutes?|hours?|languages?|dialects?|speakers?|voices?|parameters?|downloads?|stars?|countries)\b"
MIN_ABOUT = 2


@dataclass
class Unit:
    """One sentence or table cell of a page, with the headings and labels it stands under."""
    text: str
    context: str
    numbers: Set[str]
    index: int


def is_table_divider(line: str) -> bool:
    """The line under a table's column names: "| --- | :---: |"."""
    line = line.strip()
    return line.startswith("|") and "-" in line and not line.strip("|:- \t")


def _site(url: str) -> str:
    return (urlparse(url).hostname or url).removeprefix("www.")


def _norm(text: str) -> str:
    return " " + " ".join(_WORD_RE.findall((text or "").lower())) + " "


def _value(raw: str) -> str:
    token = raw.replace(",", "")
    return token.rstrip("0").rstrip(".") if token.count(".") == 1 else token


def _numbers(text: str) -> Set[str]:
    return {_value(n) for n in _NUMBER_RE.findall(text)}


def about_subject(pages: Sequence[Any], terms: Sequence[str]) -> List[Any]:
    """
    The pages that talk about the subject, going by the names it has. All pages when the names fit so few
    that they are probably the wrong names.
    """
    # "vaccines" counts for "vaccine" and the other way round
    wanted = {re.sub(r"(?<=[a-z]{3})s $", " ", _norm(t)) for t in terms if _norm(t).strip()}
    if not wanted:
        return list(pages)

    def mentions(text: str) -> int:
        text = _norm(text)
        return sum(text.count(t) + text.count(t.rstrip() + "s ") for t in wanted)

    kept = [
        p for p in pages
        if mentions(f"{getattr(p, 'title', '') or ''} {p.url}") or mentions(p.content or "") >= MIN_ABOUT
    ]
    return kept if len(kept) >= max(4, len(pages) * 0.25) else list(pages)


def units_of(text: str) -> List[Unit]:
    """A page as sentences and table cells, each with its headings; a cell also has its row and column labels."""
    units: List[Unit] = []
    headings: Dict[int, str] = {}
    header: List[str] = []
    previous_row: List[str] = []

    def add(body: str, context: str) -> None:
        if body and len(units) < MAX_UNITS:
            units.append(Unit(body, context[-MAX_CONTEXT_CHARS:], _numbers(_without_names(body)), len(units)))

    for line in (text or "")[:MAX_PAGE_CHARS].splitlines():
        line = line[:MAX_LINE_CHARS].strip()
        if not line:
            header, previous_row = [], []
            continue
        heading = HEADING_RE.match(line)
        if heading:
            level = len(heading.group(1))
            headings = {k: v for k, v in headings.items() if k < level}
            headings[level] = heading.group(2)[:MAX_LABEL_CHARS]
            header, previous_row = [], []
            continue
        context = " / ".join(headings[k] for k in sorted(headings))
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")][:MAX_CELLS]
            if is_table_divider(line):
                header = previous_row
                continue
            previous_row = cells
            for i, cell in enumerate(cells):
                column = header[i][:MAX_LABEL_CHARS] if i < len(header) else ""
                add(cell, " / ".join(x for x in (context, cells[0][:MAX_LABEL_CHARS] if i else "", column) if x))
            continue
        header, previous_row = [], []
        for sentence in split_sentences(line):
            add(sentence, context)
    return units


def _without_names(text: str) -> str:
    return _HARDWARE_RE.sub(" ", text)


def _hardware(text: str) -> Set[str]:
    found = {_norm(m).strip() for m in _HARDWARE_RE.findall(text)}
    return {re.sub(r"^(cpu|gpu)s$", r"\1", f) for f in found}


def _contains(text: str, name: str) -> bool:
    return f" {name} " in text


@dataclass
class Doubt:
    numbers: List[str]
    about: List[str]      # what the statement ties them to
    excerpts: List[str]


def doubtful_numbers(
    statement: str, pages: Sequence[Any], names: Sequence[str], units: Dict[str, List[Unit]],
) -> Optional[Doubt]:
    """
    Numbers in the statement that no cited page gives for the things the statement names. `names` are the
    main things the report compares; machines are recognised by themselves.
    """
    plain = re.sub(r"\[\d+\]", " ", statement)
    normal = _norm(plain)
    named = [n for n in names if _contains(normal, _norm(n).strip())]
    machines = _hardware(plain)
    body = _without_names(plain)
    for name in sorted(named, key=len, reverse=True):
        body = re.sub(re.escape(name), " ", body, flags=re.I)
    numbers = {n for n in _numbers(body) if (len(n) > 1) and not re.fullmatch(r"(?:19|20)\d\d", n)}
    if not numbers or not (named or machines):
        return None

    doubted, excerpts = [], []
    for number in sorted(numbers):
        hits = [(p, u) for p in pages for u in units[p.url] if number in u.numbers]
        fits = False
        measured = machines and not any(
            _value(m.group(1)) == number and re.match(_NOT_MEASURED, plain[m.end():], re.I) for m in _NUMBER_RE.finditer(plain))
        for page, unit in hits:
            around = _norm(f"{unit.context} {unit.text}")
            titled = _norm(f"{getattr(page, 'title', '') or ''} {page.url.replace('-', ' ')} {unit.context} {unit.text}")
            if named and not any(_contains(titled, _norm(n).strip()) for n in named):
                continue
            nearest = _nearest_name(unit.text, number, names)
            # In "A scored 5 and B scored 4", swapping the scores must not pass
            owner = _nearest_name(plain, number, names) if len(named) > 1 else None
            if named and nearest and (nearest != owner if owner else nearest not in named):
                continue
            if measured and not any(m in _hardware(f"{unit.context} {unit.text}") or _contains(around, m) for m in machines):
                continue
            fits = True
            break
        if not fits:
            doubted.append(number)
            excerpts += [_excerpt(units[p.url], u) for p, u in hits[:3]]
    if not doubted:
        return None
    return Doubt(doubted, [*named, *sorted(machines)], list(dict.fromkeys(excerpts))[:4])


def _nearest_name(text: str, number: str, names: Sequence[str]) -> Optional[str]:
    """In a sentence about several things, the one a number belongs to: the last one named before it, or the next."""
    # "Phonon" is short for "Phonon 31M", unless another name starts the same way
    first = Counter(n.split(" ")[0].lower() for n in names)
    short = {n: n.split(" ")[0] for n in names if first[n.split(" ")[0].lower()] == 1 and len(n.split(" ")[0]) > 3}
    places = sorted(
        (m.start(), -len(n), n) for n in names for m in re.finditer(rf"\b{re.escape(short.get(n, n))}", text, re.I))
    at = next((m.start() for m in _NUMBER_RE.finditer(text) if _value(m.group(1)) == number), None)
    if at is None or not places:
        return None
    before = [name for start, _, name in places if start < at]
    return before[-1] if before else places[0][2]


def _excerpt(units: List[Unit], unit: Unit) -> str:
    near = [u.text for u in units[max(0, unit.index - 2):unit.index + 3] if u.context.split(" / ")[:1] == unit.context.split(" / ")[:1]]
    text = " ".join(near)[:500]
    return f"(under: {unit.context}) {text}" if unit.context else text


# Names -------------------------------------------------------------------------------------------------

_NAME_RE = re.compile(r"\b[A-Z][\w.]*(?:[- ](?:[A-Z][\w.]*|\d+(?:\.\d+)*[A-Za-z]*))*")
_PLAIN = set(
    "the a an this that these those it its they we you i he she in on at of for from to by with and or but if as is are was were "
    "best top most new more what why how when where which who can does do use using some many each every all no not our your my "
    "open source model models free key january february march april may june july august september october november december "
    "monday tuesday wednesday thursday friday saturday sunday results table figure note step part section see also read "
    "english chinese french german spanish japanese korean yes no gpu cpu vram ram api apis ai ml llm llms faq pdf url html".split()
)


def frequent_names(pages: Sequence[Any], limit: int = 60, min_sites: int = 3) -> List[Tuple[str, int]]:
    """Names on the most sites, with how many. A longer form ("Kokoro-82M") counts for the shorter one."""
    sites: Dict[str, Set[str]] = defaultdict(set)
    spellings: Dict[str, Counter] = defaultdict(Counter)
    for page in pages:
        for sentence in re.split(r"[\n|.!?:;,()]\s*", (page.content or "")[:60_000]):
            for match in _NAME_RE.finditer(sentence):
                words = match.group(0).strip(" .-").split(" ")
                while words and words[0].lower() in _PLAIN:
                    words = words[1:]
                name = " ".join(words[:4])
                # A single plain word that starts a sentence is rarely a name
                if len(name) < 3 or (match.start() == 0 and len(words) == 1 and name.isalpha() and name[1:].islower()):
                    continue
                parts = _norm(name).split()
                for size in range(1, len(parts) + 1):
                    key = " ".join(parts[:size])
                    if key not in _PLAIN and not key.isdigit() and len(key) > 2:
                        sites[key].add(_site(page.url))
                        if size == len(parts):
                            spellings[key][name] += 1
    ranked = sorted((k for k in sites if len(sites[k]) >= min_sites and spellings[k]), key=lambda k: (-len(sites[k]), k))
    return [(spellings[k].most_common(1)[0][0], len(sites[k])) for k in ranked[:limit]]


def facts_about(name: str, pages: Sequence[Any], units: Dict[str, List[Unit]], wanted: Iterable[str], limit: int = 4) -> List[Tuple[Any, str]]:
    """The sentences and table rows that say most about a name, from different sites where possible."""
    key, wanted = _norm(name).strip(), set(wanted)
    scored = []
    for page in pages:
        for unit in units[page.url]:
            if not 25 <= len(unit.text) <= 400 or not _contains(_norm(unit.text), key):
                continue
            words = set(_norm(unit.text).split())
            scored.append((2 * min(len(unit.numbers), 3) + len(words & wanted), page, unit.text))
        for row, header in _table_rows(page.content):
            if len(row) < 500 and _contains(_norm(row.strip("|").split("|")[0]), key):
                scored.append((3 + 2 * min(len(_numbers(row)), 3) + len(set(_norm(row).split()) & wanted), page, _labelled(row, header)))
    scored.sort(key=lambda s: -s[0])
    chosen, per_site = [], Counter()
    for _, page, text in scored:
        if per_site[_site(page.url)] < 1 + (len(chosen) >= 3):
            per_site[_site(page.url)] += 1
            chosen.append((page, text))
        if len(chosen) == limit:
            break
    return chosen


def _table_rows(content: str) -> Iterator[Tuple[str, List[str]]]:
    """Every table row of a page with the column names above it."""
    previous, header = "", []
    for line in (content or "")[:MAX_PAGE_CHARS].splitlines():
        line = line[:MAX_LINE_CHARS].strip()
        if not line.startswith("|"):
            previous, header = "", []
        elif is_table_divider(line):
            header = [c.strip()[:MAX_LABEL_CHARS] for c in previous.strip("|").split("|")]
        else:
            yield line, header
            previous = line


def _labelled(row: str, header: List[str]) -> str:
    """A table row with its column names: "Model: Kokoro; License: Apache 2.0"."""
    cells = [c.strip() for c in row.strip("|").split("|")]
    if len(header) != len(cells):
        return "; ".join(c for c in cells if c)
    return "; ".join(f"{h}: {c}" if h else c for h, c in zip(header, cells) if c)
