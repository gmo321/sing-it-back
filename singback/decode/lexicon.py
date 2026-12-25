"""Decoder lexicon: allowed words and prefix lookahead table."""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from singback.text.cmu import CmuDict, WordInfo

_ALLOWED_WORD = re.compile(r"[a-z']+")   # used with fullmatch: letters and the apostrophe only (drops "a.m.", "x-ray", ...)


class Lexicon:
    """Words the constrained decoder may produce."""

    def __init__(self, cmu: CmuDict) -> None:
        """Build the lexicon from CMUdict.

        Allowed words: every CMUdict word that fully matches [a-z']+ (re.fullmatch,
        so a trailing newline is not accepted the way "$" would accept it) and has at
        least one syllable under its first pronunciation (`cmu.analyze(w)`, the same
        analysis the metrics use). For every prefix of every allowed word (including ""
        and the word itself) the smallest syllable count of an allowed word starting
        with that prefix is stored, so the decoder can look it up in O(1).
        """
        self._info: dict[str, WordInfo] = {}
        self._min_syl: dict[str, int] = {}
        for word in cmu.words():
            if not _ALLOWED_WORD.fullmatch(word):
                continue
            info = cmu.analyze(word)
            if info.n_syllables < 1:
                continue
            self._info[word] = info
            n = info.n_syllables
            for end in range(len(word) + 1):          # prefixes "", w[:1], ..., w
                prefix = word[:end]
                best = self._min_syl.get(prefix)
                if best is None or n < best:
                    self._min_syl[prefix] = n

    def info(self, word: str) -> WordInfo | None:
        """WordInfo of an allowed word; None if the word is not allowed."""
        return self._info.get(word)

    def min_syllables(self, prefix: str) -> int | None:
        """Smallest syllable count of any allowed word starting with prefix; None if no such word."""
        return self._min_syl.get(prefix)
