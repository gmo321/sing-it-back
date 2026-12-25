"""Text metrics: repetition, filler words, distinct-n and keyword coverage."""
from __future__ import annotations

import re
from collections.abc import Sequence

from singback.constants import FILLERS

_WORD_RE = re.compile(r"[a-z']+")


def word_tokens(text: str) -> list[str]:
    """Split text into lowercase word tokens (backtick and ’ become ')."""
    text = text.replace("`", "'").replace("’", "'").lower()
    return _WORD_RE.findall(text)


def repetition(tokens: Sequence[str]) -> float:
    """1 - distinct/total; 0.0 for no tokens."""
    if not tokens:
        return 0.0
    return 1.0 - len(set(tokens)) / len(tokens)


def filler_share(tokens: Sequence[str]) -> float:
    """Share of tokens in constants.FILLERS; 0.0 for no tokens."""
    if not tokens:
        return 0.0
    return sum(t in FILLERS for t in tokens) / len(tokens)


def is_degenerate(rep: float, filler: float) -> bool:
    """True if repetition > 0.5 or filler share >= 0.5."""
    return rep > 0.5 or filler >= 0.5


def distinct_n(token_lists: Sequence[Sequence[str]], n: int) -> float:
    """Distinct n-grams / total n-grams, n-grams taken within each list only."""
    grams = [
        tuple(toks[i:i + n])
        for toks in token_lists
        for i in range(len(toks) - n + 1)
    ]
    if not grams:
        return 0.0
    return len(set(grams)) / len(grams)


def keyword_coverage(keywords: Sequence[str], tokens: Sequence[str]) -> float:
    """Share of keywords occurring as exact tokens; 0.0 for no keywords."""
    if not keywords:
        return 0.0
    vocab = set(tokens)
    return sum(k in vocab for k in keywords) / len(keywords)
