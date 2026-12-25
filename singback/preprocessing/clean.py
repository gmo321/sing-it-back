"""Clean-line extraction, the CMU-consistency filter and the couplet builder."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from singback.text.cmu import normalize_word

if TYPE_CHECKING:
    from singback.preprocessing.raw import Note, SentLine, WordLine
    from singback.text.cmu import CmuDict


@dataclass(frozen=True)
class CleanLine:
    song_id: str
    line_idx: int                          # 0-based index in Sentence_Parsing
    words: tuple[str, ...]                 # normalized
    syllables_per_word: tuple[int, ...]
    notes: tuple[Note, ...]


def extract_clean_lines(song_id: str, sent_lines: list[SentLine], word_lines: list[WordLine]) -> list[CleanLine]:
    """Extract the clean lines of one song, in ascending line_idx.

    A Sentence_Parsing line is clean if it has at least one syllable and some
    Sentence_and_Word_Parsing line has exactly the same syllables and the same notes
    once its words are flattened. The words come from that word-parsing line (the one
    with the smallest index if several match, e.g. a repeated chorus line).
    """
    # (flattened syllables, flattened notes) -> index of the first word-parsing line with that key
    index: dict[tuple, int] = {}
    for wi, w in enumerate(word_lines):
        syllables = tuple(syl for word in w.word_syllables for syl in word)
        notes = tuple(note for word in w.word_notes for note in word)
        index.setdefault((syllables, notes), wi)

    clean: list[CleanLine] = []
    for line_idx, s in enumerate(sent_lines):
        if len(s.syllables) == 0:
            continue
        wi = index.get((s.syllables, s.notes))
        if wi is None:
            continue
        w = word_lines[wi]
        clean.append(CleanLine(
            song_id=song_id,
            line_idx=line_idx,
            words=tuple(normalize_word(word) for word in w.words),
            syllables_per_word=tuple(len(syls) for syls in w.word_syllables),
            notes=s.notes,
        ))
    return clean


def is_cmu_consistent(line: CleanLine, cmu: CmuDict) -> bool:
    """True if the line's syllable counts agree with CMUdict.

    Every word must be non-empty, be in the dictionary, and have a syllable count that
    one of its pronunciations has.
    """
    for word, n_syllables in zip(line.words, line.syllables_per_word):
        if not word or word not in cmu or n_syllables not in cmu.syllable_counts(word):
            return False
    return True


def _line_record(line: CleanLine) -> dict:
    """One line as plain JSON types: tuples become lists, each note is [int, float, float]."""
    return {
        "words": list(line.words),
        "syllables_per_word": list(line.syllables_per_word),
        "notes": [[int(pitch), float(duration), float(rest)] for pitch, duration, rest in line.notes],
    }


def build_couplets(lines: list[CleanLine]) -> list[dict]:
    """Build couplet records (without title_group/split/subset/keywords) from consecutive clean lines.

    `lines` are the CMU-consistent clean lines of ONE song, in any order. A couplet is two
    lines whose line_idx values are consecutive (i and i + 1); couplets may overlap, so lines
    3, 4, 5 give the couplets 3-4 and 4-5. Returns the couplets sorted by line_idx.
    Raises ValueError if the lines belong to more than one song.
    """
    if not lines:
        return []
    song_ids = {line.song_id for line in lines}
    if len(song_ids) > 1:
        raise ValueError(f"build_couplets expects the lines of one song, got {sorted(song_ids)}")

    by_idx = {line.line_idx: line for line in lines}
    couplets = []
    for idx in sorted(by_idx):
        following = by_idx.get(idx + 1)
        if following is None:
            continue
        first = by_idx[idx]
        couplets.append({
            "couplet_id": f"{first.song_id}:{idx}",
            "song_id": first.song_id,
            "line_idx": idx,
            "lines": [_line_record(first), _line_record(following)],
        })
    return couplets
