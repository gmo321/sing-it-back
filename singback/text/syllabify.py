"""Line analysis: words to syllables, stress and word starts."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from singback.text.cmu import CmuDict, WordInfo


_WORD_RE = re.compile(r"[a-z']+")


@dataclass(frozen=True)
class LineAnalysis:
    words: tuple[WordInfo, ...]
    n_syllables: int
    stress: tuple[int | None, ...]      # per syllable; None for syllables of out-of-dictionary words
    word_start: tuple[bool, ...]        # per syllable: True iff it is the first syllable of its word


def _build(infos: list[WordInfo]) -> LineAnalysis:
    """Lay the syllables of the words out left to right."""
    stress: list[int | None] = []
    word_start: list[bool] = []
    for info in infos:
        n = info.n_syllables
        stress.extend(info.stress if info.stress is not None else [None] * n)
        word_start.extend([True] + [False] * (n - 1))
    return LineAnalysis(tuple(infos), len(stress), tuple(stress), tuple(word_start))


def analyze_line(text: str, cmu: CmuDict) -> LineAnalysis:
    """Analyze a generated line of text (first CMUdict pronunciation per word)."""
    text = text.replace("`", "'").replace("’", "'").lower()
    return _build([cmu.analyze(w) for w in _WORD_RE.findall(text)])


def analyze_gold_line(line: dict, cmu: CmuDict) -> LineAnalysis:
    """Analyze a gold line, using syllables_per_word for the pronunciation choice."""
    return _build([
        cmu.analyze(w, n) for w, n in zip(line["words"], line["syllables_per_word"], strict=True)
    ])
