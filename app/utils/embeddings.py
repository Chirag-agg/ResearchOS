"""
Semantic near-duplicate detection with a small sentence-embedding model.

Word overlap misses paraphrases ("SSDs have faster reads and writes than HDDs" vs "SSD
performance is generally faster than HDD"). Embedding similarity catches them, but on its own it
also merges distinct results that share wording ("28.4 BLEU on English-German" vs "41.0 BLEU on
English-French" score higher than many true paraphrases), so two statements only count as
duplicates when they are similar *and* mention the same numbers.
"""
import logging
import re
from typing import List, Optional, Sequence, Tuple

from app.core.config import settings

logger = logging.getLogger(__name__)

_MODELS: dict = {}
_FAILED: set = set()
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")


def _model():
    name = settings.EMBEDDING_MODEL
    if not name or name in _FAILED:
        return None
    if name not in _MODELS:
        try:
            from sentence_transformers import SentenceTransformer

            _MODELS[name] = SentenceTransformer(name, device=settings.RERANKER_DEVICE or None)
        except Exception as e:
            logger.warning(f"Embedding model {name} unavailable, skipping semantic deduplication: {e}")
            _FAILED.add(name)
            return None
    return _MODELS[name]


def _numbers(text: str) -> set:
    return {n.replace(",", ".") for n in _NUMBER_RE.findall(text)}


def keep_distinct(
    texts: Sequence[str],
    already_stated: Sequence[str] = (),
    threshold: float = 0.8,
    stated_threshold: float = 0.85,
) -> Optional[List[int]]:
    """
    Indices of `texts` to keep, in order: a text is dropped when it nearly repeats an earlier kept
    text, or something in `already_stated`. Returns None when no embedding model is available,
    so callers can fall back to lexical checks. Blocking; call from a worker thread.
    """
    model = _model()
    if model is None or not texts:
        return None if model is None else []
    vectors = model.encode(list(texts) + list(already_stated), normalize_embeddings=True)
    items, stated = vectors[: len(texts)], vectors[len(texts):]
    numbers = [_numbers(t) for t in texts]
    stated_numbers = [_numbers(t) for t in already_stated]

    kept: List[int] = []
    for i, vector in enumerate(items):
        repeats_stated = any(
            float(vector @ s) >= stated_threshold and numbers[i] <= stated_numbers[j]
            for j, s in enumerate(stated)
        )
        repeats_kept = any(
            float(vector @ items[k]) >= threshold and numbers[i] == numbers[k]
            for k in kept
        )
        if not (repeats_stated or repeats_kept):
            kept.append(i)
    return kept


def embed(texts: Sequence[str]):
    """One unit vector per text, or None when no embedding model is available. Blocking."""
    model = _model() if texts else None
    return None if model is None else model.encode(list(texts), normalize_embeddings=True, batch_size=64)


def matching_statements(texts: Sequence[str], threshold: float = 0.82) -> List[Tuple[int, int]]:
    """
    Pairs of statements that say the same thing: similar in meaning and with the same numbers. Empty
    when no embedding model is available. Blocking; call from a worker thread.
    """
    model = _model() if len(texts) > 1 else None
    if model is None:
        return []
    vectors = model.encode(list(texts), normalize_embeddings=True)
    similar = vectors @ vectors.T
    numbers = [_numbers(t) for t in texts]
    return [
        (i, j) for i in range(len(texts)) for j in range(i + 1, len(texts))
        if similar[i, j] >= threshold and numbers[i] == numbers[j]
    ]
