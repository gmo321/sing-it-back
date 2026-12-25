"""Constraint metrics: syllable count, stress on long notes, pauses."""
from __future__ import annotations

import statistics

from collections.abc import Sequence
from typing import TYPE_CHECKING

from singback.constants import PAUSE_MIN_REST

if TYPE_CHECKING:
    from singback.text.syllabify import LineAnalysis


def count_metrics(n_syllables: int, target: int) -> dict:
    """Return {"count_ok": bool, "abs_err": int}.
    
    Compare syllable count with target note count.
    """
    return {"count_ok": n_syllables == target, "abs_err": abs(n_syllables - target)}


def stress_counts(an: LineAnalysis, notes: Sequence[Sequence[float]]) -> dict:
    """Return long_total, long_stressed, short_total, short_stressed."""
    out = {"long_total": 0, "long_stressed": 0, "short_total": 0, "short_stressed": 0}
    if not notes:
        return out
    durations = [note[1] for note in notes]
    med = statistics.median(durations)
    for j in range(min(an.n_syllables, len(notes))):     # 0-based here; position j + 1
        stress = an.stress[j]
        if stress is None:                              # out-of-dictionary syllable: skipped
            continue
        d = durations[j]
        if d > med:
            out["long_total"] += 1
            out["long_stressed"] += stress == 1
        elif d < med:
            out["short_total"] += 1
            out["short_stressed"] += stress == 1
    return out


def pause_counts(an: LineAnalysis, notes: Sequence[Sequence[float]]) -> dict:
    """Return pause_total, pause_hits, nonfirst_total, nonfirst_on_pause.

    A pause is an internal note position >= 1 with rest_before >= PAUSE_MIN_REST.
    Only positions < min(syllable count, note count) are looked at.
    """
    out = {"pause_total": 0, "pause_hits": 0, "nonfirst_total": 0, "nonfirst_on_pause": 0}
    m = min(an.n_syllables, len(notes))
    for j in range(m):                                  # 0-based here; position j + 1
        is_pause = j >= 1 and notes[j][2] >= PAUSE_MIN_REST
        starts_word = an.word_start[j]
        if is_pause:
            out["pause_total"] += 1
            out["pause_hits"] += bool(starts_word)
        if not starts_word:
            out["nonfirst_total"] += 1
            out["nonfirst_on_pause"] += is_pause
    return out
