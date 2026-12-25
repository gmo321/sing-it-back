"""Typed readers for the two raw parsings and the song-path list."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from singback.preprocessing.safe_npy import load_npy_safe

Note = tuple[int, float, float]            # (pitch, duration_beats, rest_before_beats)

SENTENCE_DIR = "Sentence_Parsing"
WORD_DIR = "Sentence_and_Word_Parsing"


@dataclass(frozen=True)
class SentLine:
    syllables: tuple[str, ...]
    notes: tuple[Note, ...]                 # same length as syllables


@dataclass(frozen=True)
class WordLine:
    words: tuple[str, ...]                  # raw word strings (not normalized)
    word_syllables: tuple[tuple[str, ...], ...]
    word_notes: tuple[tuple[Note, ...], ...]


def _note(raw) -> Note:
    """Turn one raw [pitch, duration, rest_before] list into a typed tuple."""
    return (int(raw[0]), float(raw[1]), float(raw[2]))


def read_sentence_parsing(path: str | Path) -> list[SentLine]:
    """Read a Sentence_Parsing/<song_id>.npy file.

    The index of a line in the returned list is its line_idx: nothing is dropped or reordered.
    """
    row = load_npy_safe(path)[0]            # [continuous, discrete, syllables]; continuous is ignored
    discrete, syllables = row[1], row[2]
    if len(discrete) != len(syllables):
        raise ValueError(
            f"{path}: {len(discrete)} lines of notes but {len(syllables)} lines of syllables"
        )
    lines = []
    for li, (notes, syls) in enumerate(zip(discrete, syllables)):
        if len(notes) != len(syls):
            raise ValueError(
                f"{path}: line {li} has {len(syls)} syllables but {len(notes)} notes"
            )
        lines.append(SentLine(
            syllables=tuple(syls),
            notes=tuple(_note(n) for n in notes),
        ))
    return lines


def read_sentence_word_parsing(path: str | Path) -> list[WordLine]:
    """Read a Sentence_and_Word_Parsing/<song_id>.npy file."""
    row = load_npy_safe(path)[0]            # [continuous, discrete, words, syllables]
    discrete, words, syllables = row[1], row[2], row[3]
    if not (len(discrete) == len(words) == len(syllables)):
        raise ValueError(
            f"{path}: {len(discrete)} / {len(words)} / {len(syllables)} lines "
            "of notes / words / syllables"
        )
    lines = []
    for li in range(len(discrete)):
        n_words = len(discrete[li])
        if not (n_words == len(words[li]) == len(syllables[li])):
            raise ValueError(
                f"{path}: line {li} has {n_words} / {len(words[li])} / {len(syllables[li])} "
                "words of notes / words / syllables"
            )
        lines.append(WordLine(
            # each word is stored once per syllable; take the first copy ("" if the list is empty)
            words=tuple(w[0] if len(w) > 0 else "" for w in words[li]),
            word_syllables=tuple(tuple(s) for s in syllables[li]),
            word_notes=tuple(tuple(_note(n) for n in word) for word in discrete[li]),
        ))
    return lines


def load_song_paths(list_path: str | Path) -> dict[str, str]:
    """Map song_id to MIDI path from listSongID.txt."""
    paths: dict[str, str] = {}
    with open(list_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.split(None, 1)     # the path may contain spaces
            if len(parts) < 2:
                continue                    # empty line, or an id with no path
            paths[parts[0]] = parts[1].strip()
    return paths


def list_song_ids(yu_dir: str | Path) -> list[str]:
    """Sorted song ids that have a file in BOTH parsings."""
    yu_dir = Path(yu_dir)
    in_sentence = {p.stem for p in (yu_dir / SENTENCE_DIR).glob("*.npy")}
    in_word = {p.stem for p in (yu_dir / WORD_DIR).glob("*.npy")}
    return sorted(in_sentence & in_word)
