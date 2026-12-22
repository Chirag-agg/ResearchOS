"""
Lightweight lexical ranking (Okapi BM25) and evidence grounding checks.

Used to point the expensive LLM stages at the parts of long pages that matter for the
question, and to verify that quoted evidence really appears in the source text.
"""
import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "how", "in", "is",
    "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "what", "when", "which",
    "who", "why", "will", "with", "does", "do", "can", "between", "about", "into", "than", "their",
}


def tokens(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if t not in STOPWORDS and len(t) > 1]


class BM25:
    """Minimal Okapi BM25 over an in-memory list of documents."""

    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_tokens = [Counter(tokens(d)) for d in docs]
        self.doc_lens = [sum(c.values()) for c in self.doc_tokens]
        self.avg_len = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 0.0
        df: Dict[str, int] = defaultdict(int)
        for counts in self.doc_tokens:
            for term in counts:
                df[term] += 1
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> List[float]:
        terms = set(tokens(query))
        results = []
        for counts, length in zip(self.doc_tokens, self.doc_lens):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * (length / self.avg_len if self.avg_len else 0))
            for term in terms:
                tf = counts.get(term)
                if tf:
                    score += self.idf.get(term, 0.0) * tf * (self.k1 + 1) / (tf + norm)
            results.append(score)
        return results


def top_chunks(chunks: Sequence[Tuple[int, str]], query: str, k: int) -> List[Tuple[int, str]]:
    """
    The k chunks most relevant to the query, returned in document order.
    The first chunk (title, abstract or intro) is always kept because it frames the rest.
    """
    if len(chunks) <= k or not query.strip():
        return list(chunks[:k])
    scores = BM25([text for _, text in chunks]).scores(query)
    ranked = sorted(range(1, len(chunks)), key=lambda i: scores[i], reverse=True)
    keep = sorted([0] + ranked[: k - 1])
    return [chunks[i] for i in keep]


def _normalize(text: str) -> str:
    return " ".join(_TOKEN_RE.findall((text or "").lower()))


def is_grounded(evidence: str, source: str, min_token_overlap: float = 0.85) -> bool:
    """
    Whether quoted evidence actually appears in the source text. Exact matches after
    normalising case, punctuation and whitespace pass; otherwise nearly all of the
    evidence's words must occur within one same-sized window of the source, which
    tolerates small paraphrases and extraction artifacts but rejects invented quotes.
    """
    ev = _normalize(evidence)
    if not ev:
        return False
    src = _normalize(source)
    if ev in src:
        return True
    ev_tokens = ev.split()
    src_tokens = src.split()
    n = len(ev_tokens)
    if n < 4:
        return False
    # Allow a few inserted words (e.g. "and instead") inside the matching span
    w = min(len(src_tokens), n + max(3, n // 4))
    needed = Counter(ev_tokens)
    window = Counter(src_tokens[:w])
    best = sum((window & needed).values())
    for i in range(w, len(src_tokens)):
        if best >= n * min_token_overlap:
            return True
        window[src_tokens[i]] += 1
        window[src_tokens[i - w]] -= 1
        if window[src_tokens[i - w]] <= 0:
            del window[src_tokens[i - w]]
        best = max(best, sum((window & needed).values()))
    return best >= n * min_token_overlap


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def best_matching_passage(evidence: str, source: str, max_sentences: int = 2) -> Tuple[str, float]:
    """
    The source sentence (or run of up to max_sentences adjacent sentences) that best matches
    a quoted snippet, and the fraction of the snippet's words it contains. Used to replace a
    paraphrased "quote" with what the source actually says.
    """
    ev_tokens = Counter(_normalize(evidence).split())
    total = sum(ev_tokens.values())
    if not total:
        return "", 0.0
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(source or "") if s and s.strip()]
    best_text, best_score = "", 0.0
    for i in range(len(sentences)):
        for span in range(1, max_sentences + 1):
            if i + span > len(sentences):
                break
            text = " ".join(sentences[i:i + span])
            overlap = sum((Counter(_normalize(text).split()) & ev_tokens).values()) / total
            # Prefer the shorter span when a longer one adds nothing
            if overlap > best_score + 1e-9:
                best_text, best_score = text, overlap
    return " ".join(best_text.split()), best_score


_ABBREVIATION_END = re.compile(
    r"(?:\b(?:[A-Z]\.){1,3}|\b(?:e\.g|i\.e|etc|vs|al|approx|Dr|Mr|Ms|Mrs|Prof|Fig|Figs|No|Eq|Sec|Inc|Ltd|Co|Corp|St|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.)$"
)


def split_sentences(text: str) -> List[str]:
    """
    Split prose into sentences without breaking at abbreviations ("U.S.", "e.g.", "et al.")
    or decimal numbers.
    """
    parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    sentences: List[str] = []
    for part in parts:
        # "He et al. [1] used ..." is one sentence, so check this before looking at citations
        if sentences and _ABBREVIATION_END.search(sentences[-1]):
            sentences[-1] = f"{sentences[-1]} {part}"
            continue
        # Citations written after the full stop ("... model quality. [3]") belong to that sentence
        leading = _LEADING_CITATIONS.match(part)
        if leading and sentences:
            sentences[-1] = f"{sentences[-1]} {leading.group(1).strip()}"
            part = part[leading.end():].strip()
            if not part:
                continue
        sentences.append(part)
    return [s for s in sentences if s.strip()]


_LEADING_CITATIONS = re.compile(r"^((?:\[\d+(?:\s*[,;]\s*\d+)*\]\s*)+)")
