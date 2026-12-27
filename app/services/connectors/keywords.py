"""Turns a question into the few words that a name-matching search API can use."""
import re
from typing import List

from app.utils.text_ranking import STOPWORDS

# Words that ask for something without naming it. APIs that need every word to match find nothing with them
_ASKING = STOPWORDS | {
    "best", "top", "current", "currently", "latest", "recent", "newest", "modern", "good", "better", "most", "compare",
    "comparison", "compared", "versus", "vs", "difference", "differences", "explain", "overview", "guide", "list",
    "find", "use", "used", "using", "work", "works", "make", "makes", "should", "would", "could", "there", "these",
    "those", "they", "them", "we", "you", "your", "my", "our", "open", "source", "opensource", "free", "available",
    "consumer", "running", "run", "local", "locally", "not", "but", "if", "any", "some", "also", "and",
}


def keywords(query: str, limit: int) -> List[str]:
    """The first words that name something, in order. Years are left out: names rarely contain them."""
    kept: List[str] = []
    for word in re.findall(r"[^\W_]+(?:[-.+#][^\W_]*)*", query):
        word = word.rstrip(".-")
        low = word.lower()
        if len(low) < 2 or low in _ASKING or re.fullmatch(r"(?:19|20)\d\d", low) or low in (k.lower() for k in kept):
            continue
        kept.append(word)
    return kept[:limit]
