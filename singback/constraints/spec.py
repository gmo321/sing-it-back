"""Constraint spec: melody notes (or target lyrics) to LineSpec / CoupletSpec."""
from __future__ import annotations

import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from singback.constants import PAUSE_MIN_REST, SEED

if TYPE_CHECKING:
    from singback.text.cmu import CmuDict


@dataclass(frozen=True)
class LineSpec:
    n_syllables: int
    long_positions: tuple[int, ...]         # 1-based, sorted ascending
    word_start_positions: tuple[int, ...]   # 1-based, sorted ascending, never contains 1


@dataclass(frozen=True)
class CoupletSpec:
    lines: tuple[LineSpec, LineSpec]


def compile_line_spec(notes: Sequence[Sequence[float]]) -> LineSpec:
    """Compile one line's notes ([pitch, duration, rest_before]) into a LineSpec.

    Positions are 1-based. A note is long iff its duration is strictly above the median
    duration of the line (a note equal to the median is not long). Position j >= 2 is a
    word start (a pause) iff rest_before_j >= PAUSE_MIN_REST; position 1 is never listed.
    Raises ValueError on an empty list.
    """
    if len(notes) == 0:
        raise ValueError("cannot compile a spec from an empty list of notes")
    durations = [note[1] for note in notes]
    median = statistics.median(durations)
    long_positions = tuple(j for j, d in enumerate(durations, start=1) if d > median)
    word_start_positions = tuple(
        j for j, note in enumerate(notes, start=1) if j >= 2 and note[2] >= PAUSE_MIN_REST
    )
    return LineSpec(len(notes), long_positions, word_start_positions)


def compile_couplet_spec(couplet: dict) -> CoupletSpec:
    """Compile a couplet record's notes (couplet["lines"][k]["notes"]) into a CoupletSpec."""
    first, second = couplet["lines"][0], couplet["lines"][1]
    return CoupletSpec((compile_line_spec(first["notes"]), compile_line_spec(second["notes"])))


def spec_from_words(
    words: Sequence[str], cmu: CmuDict, syllables_per_word: Sequence[int] | None = None
) -> LineSpec:
    """Build a full, unmasked 1-based constraint spec from target words."""
    n_syllables = 0
    long_positions: list[int] = []
    word_start_positions: list[int] = []

    for i, word in enumerate(words):
        requested_count = syllables_per_word[i] if syllables_per_word is not None else None
        info = cmu.analyze(word, requested_count)
        if i > 0:
            word_start_positions.append(n_syllables + 1)
        if info.stress is not None:
            long_positions.extend(
                n_syllables + j for j, stress in enumerate(info.stress, start=1) if stress == 1
            )
        n_syllables += info.n_syllables

    return LineSpec(n_syllables, tuple(long_positions), tuple(word_start_positions))


def mask_line_spec(
    spec: LineSpec, rng: random.Random, p_stress: float = 0.5, p_word_start: float = 0.3
) -> LineSpec:
    """Keep constraints independently using a reproducible, ordered RNG draw sequence."""
    long_positions = tuple(
        position for position in sorted(spec.long_positions) if rng.random() < p_stress
    )
    word_start_positions = tuple(
        position for position in sorted(spec.word_start_positions) if rng.random() < p_word_start
    )
    return LineSpec(spec.n_syllables, long_positions, word_start_positions)


def training_spec(couplet: dict, cmu: CmuDict, seed: int = SEED) -> CoupletSpec:
    """Masked lyric-derived spec, deterministically seeded per couplet."""
    rng = random.Random(f"{seed}:mask:{couplet['couplet_id']}")
    lines = couplet["lines"]
    masked = []
    for line in (lines[0], lines[1]):
        full = spec_from_words(line["words"], cmu, line["syllables_per_word"])
        masked.append(mask_line_spec(full, rng))
    return CoupletSpec((masked[0], masked[1]))
