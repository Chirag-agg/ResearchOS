"""Whether a question is about how things are now, where newer sources matter more."""
import re
from typing import Optional

_RECENCY_RE = re.compile(
    r"\b(current|currently|latest|recent|recently|today|now|modern|newest|state[- ]of[- ]the[- ]art|sota|best|top|202[4-9])\b",
    re.I,
)


def is_recency_sensitive(question: Optional[str]) -> bool:
    return bool(question and _RECENCY_RE.search(question))
