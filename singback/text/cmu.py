"""CMUdict loading, word normalization and word analysis."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from singback.constants import STOPWORDS

_NOT_A_LETTER = re.compile(r"[^a-z']")      # everything except a-z and the apostrophe
_VARIANT_SUFFIX = re.compile(r"\(\d+\)$")   # "a(2)" -> "a"
_VOWEL_GROUP = re.compile(r"[aeiouy]+")       # runs of vowel letters, for the heuristic count


@dataclass(frozen=True)
class WordInfo:
    word: str                       # normalized
    in_cmu: bool
    n_syllables: int                # CMU count, or heuristic count if not in_cmu
    stress: tuple[int, ...] | None  # one 0/1 per syllable; None if not in_cmu


def normalize_word(raw: str) -> str:
    """Normalize a raw word string.

    Lowercase; turn the backtick and the curly apostrophes into '; then delete every
    character that is not a-z or '.
    """
    text = raw.lower()
    text = text.replace("`", "'").replace("\u2019", "'").replace("\u2018", "'")
    return _NOT_A_LETTER.sub("", text)


def heuristic_syllables(word: str) -> int:
    """Estimate the syllable count of a word that is not in CMUdict.

    Count the groups of consecutive vowel letters (aeiouy). A silent final "e" is not
    counted: if the word ends in "e", has more than one group, the letter before that "e"
    is not a vowel letter and the word does not end in "le", subtract 1. At least 1; the
    empty string gives 0.
    """
    if not word:
        return 0
    n = len(_VOWEL_GROUP.findall(word))
    if (n > 1 and word.endswith("e") and len(word) >= 2
            and word[-2] not in "aeiouy" and not word.endswith("le")):
        n -= 1
    return max(n, 1)


class CmuDict:
    """CMUdict pronunciations keyed by normalized word."""

    def __init__(self, path: str | Path) -> None:
        """Load a CMUdict file.

        Each pronunciation is stored as its tuple of stress digits (one vowel = one
        syllable). Pronunciations with no vowel are dropped, and so are words left with none.
        """
        self._prons: dict[str, list[tuple[int, ...]]] = {}
        self._analysis_cache: dict[tuple[str, int | None], WordInfo] = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                fields = line.split("#", 1)[0].split()      # cut the comment, split on whitespace
                if not fields:
                    continue
                word = _VARIANT_SUFFIX.sub("", fields[0])
                stress = tuple(int(p[-1]) for p in fields[1:] if p[-1].isdigit())
                if not stress:
                    continue                                # e.g. "hmm HH M" has no vowel
                self._prons.setdefault(word, []).append(stress)

    def __contains__(self, word: str) -> bool:
        """True if the (normalized) word is in the dictionary."""
        return word in self._prons

    def __len__(self) -> int:
        """Number of distinct words."""
        return len(self._prons)

    def words(self) -> list[str]:
        """All words, sorted."""
        return sorted(self._prons)

    def pronunciations(self, word: str) -> list[tuple[int, ...]]:
        """Raw stress digits (0/1/2) per syllable, one tuple per pronunciation, file order; [] if absent."""
        return list(self._prons.get(word, ()))              # a copy, so callers cannot change the dictionary

    def syllable_counts(self, word: str) -> frozenset[int]:
        """Set of syllable counts over the word's pronunciations."""
        return frozenset(len(p) for p in self._prons.get(word, ()))

    def analyze(self, word: str, n_syllables: int | None = None) -> WordInfo:
        """Syllable count and stress of a word, optionally for a requested syllable count.

        `word` must be normalized. Never raises for unknown words: they get a heuristic
        syllable count and stress None. Results are cached (this is called millions of times).
        """
        key = (word, n_syllables)
        cached = self._analysis_cache.get(key)
        if cached is not None:
            return cached

        prons = self._prons.get(word)
        if not prons:
            info = WordInfo(word, False, heuristic_syllables(word), None)
        else:
            chosen = prons[0]                                   # default: first pronunciation
            if n_syllables is not None:
                for p in prons:
                    if len(p) == n_syllables:                   # first one with the requested length
                        chosen = p
                        break
            if len(chosen) == 1 and word in STOPWORDS:
                stress = (0,)                                   # one-syllable function words are unstressed
            else:
                stress = tuple(1 if digit in (1, 2) else 0 for digit in chosen)
            info = WordInfo(word, True, len(chosen), stress)

        self._analysis_cache[key] = info
        return info
