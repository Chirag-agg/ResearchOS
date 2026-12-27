"""
Points that several of the sources make.

A researcher reads each page for one task, so something the pages keep mentioning goes unnoticed when no
task asked about it. What independent sites repeat is usually what a complete answer should include.
This compares the sentences of every page read, whichever task it was opened for.
"""
import re
from dataclasses import dataclass
from typing import Any, List, Sequence, Set
from urllib.parse import urlparse

from app.utils.embeddings import embed
from app.utils.text_ranking import split_sentences

MIN_SITES = 3
SENTENCES_PER_PAGE = 70
MAX_SENTENCES = 2500
# How alike two sentences must be to make the same point, and to be too alike to list both
SAME_POINT = 0.66
SAME_TOPIC = 0.6

_WORD_RE = re.compile(r"[^\W\d_]{2,}")
_NOT_PROSE_RE = re.compile(
    r"https?://|\bdoi\b|et al|\bcookies?\b|\bsubscribe|\bsign (?:in|up)\b|\bprivacy\b|copyright|all rights reserved"
    r"|\bclick\b|\bdownload\b|\barticle\b|\bnewsletter\b|\[\d+\]\s*$|\|", re.I)


@dataclass
class CommonPoint:
    sentence: str
    page: Any
    sites: int


def _site(url: str) -> str:
    return (urlparse(url).hostname or url).removeprefix("www.")


def _sentences(text: str) -> List[str]:
    kept: List[str] = []
    seen: Set[str] = set()
    for sentence in split_sentences(text):
        # A heading and its paragraph are often joined; the last line is the sentence
        sentence = " ".join(sentence.strip().split("\n")[-1].split())
        if not 50 <= len(sentence) <= 320 or not sentence.endswith((".", "!")) or sentence in seen:
            continue
        if len(_WORD_RE.findall(sentence)) < 8 or _NOT_PROSE_RE.search(sentence):
            continue
        seen.add(sentence)
        kept.append(sentence)
    return kept


def find_common_points(pages: Sequence[Any], limit: int = 40) -> List[CommonPoint]:
    """
    The points made by the most sites, best first. Whether one belongs in the answer is for the caller to
    judge. Empty when there is no embedding model. Blocking; call from a worker thread.
    """
    import numpy as np

    entries = []
    per_page = min(SENTENCES_PER_PAGE, MAX_SENTENCES // max(1, len(pages)))
    for page in pages:
        entries += [(sentence, page) for sentence in _sentences(page.content or "")[:per_page]]
    names = [_site(page.url) for _, page in entries]
    if len(set(names)) < MIN_SITES:
        return []
    vectors = embed([sentence for sentence, _ in entries])
    if vectors is None:
        return []

    ids = {name: i for i, name in enumerate(dict.fromkeys(names))}
    site = np.array([ids[n] for n in names])
    similar = vectors @ vectors.T
    # For each sentence, its closest sentence on every site
    closest = np.stack([similar[:, site == i].max(axis=1) for i in range(len(ids))], axis=1)
    sites = (closest >= SAME_POINT).sum(axis=1)
    # Among equals, the sentence nearest to how the others put it says it best
    strength = sites + np.where(closest >= SAME_POINT, closest, 0).sum(axis=1) / np.maximum(sites, 1)

    chosen: List[int] = []
    for i in np.argsort(-strength):
        if sites[i] < MIN_SITES or len(chosen) >= limit:
            break
        if all(similar[i, j] < SAME_TOPIC for j in chosen):
            chosen.append(int(i))
    return [CommonPoint(entries[i][0], entries[i][1], int(sites[i])) for i in chosen]
