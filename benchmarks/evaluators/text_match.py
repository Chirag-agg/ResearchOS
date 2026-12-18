"""
Deterministic text matching for benchmark evaluators.

A finding counts as covered when enough of its content words appear in the text. It is a
lexical proxy (no LLM judge), so scores are reproducible across runs and model changes.
"""
import re
from typing import Iterable, List, Set

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is", "it",
    "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "with", "which", "into",
    "their", "they", "them", "can", "also", "such", "using", "use", "used", "uses", "based",
}


def _stem(token: str) -> str:
    # Light suffix stripping so "encodings"/"encoding" and "layers"/"layer" match
    for suffix in ("ing", "es", "s", "ed"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def content_terms(text: str) -> Set[str]:
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {_stem(t) for t in tokens if t not in _STOPWORDS and len(t) > 1}


def term_recall(expected: str, text_terms: Set[str]) -> float:
    terms = content_terms(expected)
    if not terms:
        return 0.0
    return len(terms & text_terms) / len(terms)


def is_covered(expected: str, text: str, threshold: float = 0.6) -> bool:
    return term_recall(expected, content_terms(text)) >= threshold


def covered_items(expected: Iterable[str], texts: List[str], threshold: float = 0.6) -> List[bool]:
    """For each expected statement, whether any single text covers it."""
    text_terms = [content_terms(t) for t in texts]
    return [
        any(term_recall(item, terms) >= threshold for terms in text_terms)
        for item in expected
    ]
