"""Tests for singback.preprocessing.clean."""
from __future__ import annotations

import pytest

from singback.preprocessing.clean import CleanLine, extract_clean_lines, is_cmu_consistent
from singback.preprocessing.raw import SentLine, WordLine
from singback.text.cmu import CmuDict


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _notes(first_pitch: int, n: int, duration: float = 1.0):
    return tuple((first_pitch + i, duration, 0.0) for i in range(n))


def _split(notes, sizes):
    """Cut a tuple of notes into consecutive groups of the given sizes."""
    out, start = [], 0
    for size in sizes:
        out.append(notes[start:start + size])
        start += size
    assert start == len(notes)
    return tuple(out)


N0 = _notes(60, 7)
N1 = _notes(70, 3)
N2 = _notes(80, 7)

SYL0 = ("a", "noth", "er", "night", "is", "o", "ver")
SYL2 = ("a", "noth", "er", "day", "is", "dawn", "ing")


def _word_line_0():
    return WordLine(
        words=("another", "night", "is", "over"),
        word_syllables=(("a", "noth", "er"), ("night",), ("is",), ("o", "ver")),
        word_notes=_split(N0, (3, 1, 1, 2)),
    )


def _word_line_2():
    return WordLine(
        words=("another", "day", "is", "dawning"),
        word_syllables=(("a", "noth", "er"), ("day",), ("is",), ("dawn", "ing")),
        word_notes=_split(N2, (3, 1, 1, 2)),
    )


def _word_line_1_with_dropped_word():
    # "dont" was dropped by the word parsing, so the flattened syllables differ from line 1
    return WordLine(
        words=("I", "know"),
        word_syllables=(("I",), ("know",)),
        word_notes=(N1[:1], N1[2:]),
    )


def _song():
    sent = [SentLine(SYL0, N0), SentLine(("I", "dont", "know"), N1), SentLine(SYL2, N2)]
    words = [_word_line_0(), _word_line_1_with_dropped_word(), _word_line_2()]
    return sent, words


def _cmu(tmp_path, text):
    path = tmp_path / "d.dict"
    path.write_text(text, encoding="utf-8")
    return CmuDict(path)


def _one_line_song(words, word_syllables, syllables=None):
    """A one-line song whose word parsing agrees with its sentence parsing."""
    flat = syllables or tuple(s for group in word_syllables for s in group)
    notes = _notes(60, len(flat))
    sent = [SentLine(tuple(flat), notes)]
    sizes = tuple(len(g) for g in word_syllables)
    word = [WordLine(tuple(words), tuple(tuple(g) for g in word_syllables), _split(notes, sizes))]
    return sent, word


# --------------------------------------------------------------------------- #
# The card's worked example
# --------------------------------------------------------------------------- #
def test_worked_example_extracts_lines_0_and_2():
    sent, words = _song()
    assert extract_clean_lines("s", sent, words) == [
        CleanLine("s", 0, ("another", "night", "is", "over"), (3, 1, 1, 2), N0),
        CleanLine("s", 2, ("another", "day", "is", "dawning"), (3, 1, 1, 2), N2),
    ]


def test_worked_example_line_1_is_not_clean():
    sent, words = _song()
    assert 1 not in [c.line_idx for c in extract_clean_lines("s", sent, words)]


def test_worked_example_lines_are_cmu_consistent_with_the_fixture(tiny_cmu_path):
    cmu = CmuDict(tiny_cmu_path)
    sent, words = _song()
    lines = extract_clean_lines("s", sent, words)
    assert len(lines) == 2
    assert all(is_cmu_consistent(line, cmu) for line in lines)


# --------------------------------------------------------------------------- #
# The card's four extra cases
# --------------------------------------------------------------------------- #
def test_a_different_note_duration_makes_the_line_not_clean():
    sent, words = _song()
    changed = list(N0)
    changed[3] = (changed[3][0], 2.0, changed[3][2])          # one duration differs
    words[0] = WordLine(
        words=("another", "night", "is", "over"),
        word_syllables=(("a", "noth", "er"), ("night",), ("is",), ("o", "ver")),
        word_notes=_split(tuple(changed), (3, 1, 1, 2)),
    )
    assert [c.line_idx for c in extract_clean_lines("s", sent, words)] == [2]


def test_unknown_word_is_clean_but_not_cmu_consistent(tmp_path):
    cmu = _cmu(tmp_path, "night N AY1 T\n")
    sent, words = _one_line_song(("zzyzx", "night"), (("zz", "yzx"), ("night",)))
    (line,) = extract_clean_lines("s", sent, words)             # it is clean ...
    assert line.words == ("zzyzx", "night")
    assert is_cmu_consistent(line, cmu) is False                # ... but not consistent


def test_syllable_count_must_be_one_the_dictionary_has(tmp_path):
    cmu = _cmu(tmp_path, "fire F AY1 ER0\nfire(2) F AY1 R\nnight N AY1 T\n")
    sent, words = _one_line_song(("fire",), (("fi",),))
    assert is_cmu_consistent(extract_clean_lines("s", sent, words)[0], cmu) is True      # 1-syllable variant exists
    sent, words = _one_line_song(("fire",), (("fi", "re"),))
    assert is_cmu_consistent(extract_clean_lines("s", sent, words)[0], cmu) is True      # 2-syllable variant exists
    sent, words = _one_line_song(("night",), (("ni", "ght"),))
    assert is_cmu_consistent(extract_clean_lines("s", sent, words)[0], cmu) is False     # night has only 1


def test_raw_word_with_backtick_is_normalized_and_consistent(tmp_path):
    cmu = _cmu(tmp_path, "i'm AY1 M\n")
    sent, words = _one_line_song(("I`m",), (("Im",),))
    (line,) = extract_clean_lines("s", sent, words)
    assert line.words == ("i'm",)
    assert is_cmu_consistent(line, cmu) is True


# --------------------------------------------------------------------------- #
# More behaviour
# --------------------------------------------------------------------------- #
def test_empty_sentence_lines_are_skipped_and_line_idx_is_kept():
    sent = [SentLine((), ()), SentLine(SYL0, N0), SentLine((), ())]
    assert [c.line_idx for c in extract_clean_lines("s", sent, [_word_line_0()])] == [1]


def test_empty_word_parsing_gives_no_clean_lines():
    sent, _ = _song()
    assert extract_clean_lines("s", sent, []) == []


def test_no_sentence_lines_gives_no_clean_lines():
    assert extract_clean_lines("s", [], [_word_line_0()]) == []


def test_repeated_matching_word_line_uses_the_first_one():
    first = _word_line_0()
    second = WordLine(                                             # same syllables and notes, different words
        words=("a", "nother", "night", "is", "over"),
        word_syllables=(("a",), ("noth", "er"), ("night",), ("is",), ("o", "ver")),
        word_notes=_split(N0, (1, 2, 1, 1, 2)),
    )
    sent = [SentLine(SYL0, N0)]
    (line,) = extract_clean_lines("s", sent, [first, second])
    assert line.words == ("another", "night", "is", "over")
    (line,) = extract_clean_lines("s", sent, [second, first])      # smallest index wins
    assert line.words == ("a", "nother", "night", "is", "over")


def test_a_repeated_sentence_line_is_extracted_each_time():
    sent = [SentLine(SYL0, N0), SentLine(SYL2, N2), SentLine(SYL0, N0)]    # chorus line comes back
    words = [_word_line_0(), _word_line_2()]
    assert [c.line_idx for c in extract_clean_lines("s", sent, words)] == [0, 1, 2]


def test_line_idx_is_ascending_even_if_word_parsing_is_ordered_differently():
    sent = [SentLine(SYL0, N0), SentLine(SYL2, N2)]
    out = extract_clean_lines("s", sent, [_word_line_2(), _word_line_0()])
    assert [c.line_idx for c in out] == [0, 1]
    assert out[0].words[1] == "night" and out[1].words[1] == "day"


def test_notes_come_from_the_sentence_line_and_song_id_is_kept():
    sent, words = _song()
    out = extract_clean_lines("song-42", sent, words)
    assert all(c.song_id == "song-42" for c in out)
    assert out[0].notes == N0 and out[1].notes == N2


# --------------------------------------------------------------------------- #
# is_cmu_consistent details
# --------------------------------------------------------------------------- #
def test_empty_normalized_word_makes_the_line_inconsistent(tmp_path):
    cmu = _cmu(tmp_path, "night N AY1 T\n")
    sent, words = _one_line_song(("...", "night"), (("hm",), ("night",)))
    (line,) = extract_clean_lines("s", sent, words)
    assert line.words == ("", "night")
    assert is_cmu_consistent(line, cmu) is False


def test_one_bad_word_makes_the_whole_line_inconsistent(tmp_path):
    cmu = _cmu(tmp_path, "another AH0 N AH1 DH ER0\nnight N AY1 T\n")
    good = CleanLine("s", 0, ("another", "night"), (3, 1), _notes(60, 4))
    bad_count = CleanLine("s", 0, ("another", "night"), (2, 1), _notes(60, 3))
    unknown = CleanLine("s", 0, ("another", "zzyzx"), (3, 1), _notes(60, 4))
    assert is_cmu_consistent(good, cmu) is True
    assert is_cmu_consistent(bad_count, cmu) is False
    assert is_cmu_consistent(unknown, cmu) is False


def test_word_with_zero_syllables_is_inconsistent(tmp_path):
    cmu = _cmu(tmp_path, "night N AY1 T\n")
    line = CleanLine("s", 0, ("night",), (0,), ())
    assert is_cmu_consistent(line, cmu) is False
