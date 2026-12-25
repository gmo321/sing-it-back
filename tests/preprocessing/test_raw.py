"""Tests for singback.preprocessing.raw."""
from __future__ import annotations

import numpy as np
import pytest

from singback.preprocessing.raw import (
    SentLine,
    WordLine,
    list_song_ids,
    load_song_paths,
    read_sentence_parsing,
    read_sentence_word_parsing,
)
from tests.helpers import write_object_npy

SONG = "c7171b456ad3d650543d2038c865f5e8"


# --------------------------------------------------------------------------- #
# Helpers that build synthetic files shaped like the real ones
# --------------------------------------------------------------------------- #
def _word_array() -> np.ndarray:
    """The card's worked example: one line holding the words 'another' and 'night'."""
    a = np.empty((1, 4), dtype=object)
    a[0, 0] = [[[[0.0, 1.0, 277.0, 95.0]] * 3, [[0.0, 1.0, 277.0, 95.0]]]]            # continuous, ignored
    a[0, 1] = [[[[61.0, 4.0, 0.0], [65.0, 0.5, 0.0], [63.0, 0.5, 0.0]], [[61.0, 0.5, 0.0]]]]
    a[0, 2] = [[["another", "another", "another"], ["night"]]]
    a[0, 3] = [[["a", "noth", "er"], ["night"]]]
    return a


def _sentence_array(discrete, syllables) -> np.ndarray:
    a = np.empty((1, 3), dtype=object)
    a[0, 0] = [[0.0, 1.0]]                                                             # continuous, ignored
    a[0, 1] = discrete
    a[0, 2] = syllables
    return a


# --------------------------------------------------------------------------- #
# Sentence_and_Word_Parsing
# --------------------------------------------------------------------------- #
def test_word_parsing_worked_example(tmp_path):
    path = tmp_path / "w.npy"
    write_object_npy(path, _word_array())
    assert read_sentence_word_parsing(path) == [
        WordLine(
            words=("another", "night"),
            word_syllables=(("a", "noth", "er"), ("night",)),
            word_notes=(((61, 4.0, 0.0), (65, 0.5, 0.0), (63, 0.5, 0.0)), ((61, 0.5, 0.0),)),
        )
    ]


def test_word_parsing_empty_word_list_gives_empty_string(tmp_path):
    a = _word_array()
    a[0, 2] = [[["another", "another", "another"], []]]   # the second word has no word string
    path = tmp_path / "w.npy"
    write_object_npy(path, a)
    assert read_sentence_word_parsing(path)[0].words == ("another", "")


def test_word_parsing_keeps_empty_lines(tmp_path):
    a = np.empty((1, 4), dtype=object)
    a[0, 0] = [[], []]
    a[0, 1] = [[], [[[60.0, 1.0, 0.0]]]]
    a[0, 2] = [[], [["la"]]]
    a[0, 3] = [[], [["la"]]]
    path = tmp_path / "w.npy"
    write_object_npy(path, a)
    lines = read_sentence_word_parsing(path)
    assert lines[0] == WordLine(words=(), word_syllables=(), word_notes=())
    assert lines[1].words == ("la",)


def test_word_parsing_disagreeing_word_counts_raise(tmp_path):
    a = _word_array()
    a[0, 2] = [[["another", "another", "another"]]]       # 1 word string, but 2 words of notes
    path = tmp_path / "w.npy"
    write_object_npy(path, a)
    with pytest.raises(ValueError):
        read_sentence_word_parsing(path)


# --------------------------------------------------------------------------- #
# Sentence_Parsing
# --------------------------------------------------------------------------- #
def test_sentence_parsing_two_lines(tmp_path):
    a = _sentence_array(
        discrete=[[[60.0, 1.0, 0.0], [62.0, 2.0, 0.5]], [[64.0, 1.0, 0.0]]],
        syllables=[["la", "la"], ["na"]],
    )
    path = tmp_path / "s.npy"
    write_object_npy(path, a)
    lines = read_sentence_parsing(path)
    assert lines == [
        SentLine(syllables=("la", "la"), notes=((60, 1.0, 0.0), (62, 2.0, 0.5))),
        SentLine(syllables=("na",), notes=((64, 1.0, 0.0),)),
    ]
    assert isinstance(lines[0].notes, tuple) and isinstance(lines[0].notes[0], tuple)
    assert isinstance(lines[0].notes[0][0], int)
    assert isinstance(lines[0].notes[0][1], float)


def test_sentence_parsing_keeps_empty_lines_in_place(tmp_path):
    a = _sentence_array(
        discrete=[[], [[60.0, 1.0, 0.0]], []],
        syllables=[[], ["la"], []],
    )
    path = tmp_path / "s.npy"
    write_object_npy(path, a)
    lines = read_sentence_parsing(path)
    assert len(lines) == 3                      # nothing dropped or reordered
    assert lines[0] == SentLine(syllables=(), notes=())
    assert lines[1].syllables == ("la",)
    assert lines[2] == SentLine(syllables=(), notes=())


def test_sentence_parsing_mismatched_syllables_and_notes_raise(tmp_path):
    a = _sentence_array(
        discrete=[[[60.0, 1.0, 0.0], [62.0, 2.0, 0.5]]],
        syllables=[["la"]],                      # 1 syllable, 2 notes
    )
    path = tmp_path / "s.npy"
    write_object_npy(path, a)
    with pytest.raises(ValueError):
        read_sentence_parsing(path)


def test_sentence_parsing_mismatched_line_counts_raise(tmp_path):
    a = _sentence_array(
        discrete=[[[60.0, 1.0, 0.0]], [[62.0, 1.0, 0.0]]],
        syllables=[["la"]],                      # 2 lines of notes, 1 line of syllables
    )
    path = tmp_path / "s.npy"
    write_object_npy(path, a)
    with pytest.raises(ValueError):
        read_sentence_parsing(path)


# --------------------------------------------------------------------------- #
# listSongID.txt and the song-id list
# --------------------------------------------------------------------------- #
def test_load_song_paths_example_line(tmp_path):
    path = tmp_path / "listSongID.txt"
    path.write_text(f"{SONG}    M/Memory L.mid\n", encoding="utf-8")
    assert load_song_paths(path) == {SONG: "M/Memory L.mid"}


def test_load_song_paths_skips_blank_and_incomplete_lines(tmp_path):
    path = tmp_path / "listSongID.txt"
    path.write_text(f"\n{SONG}    M/Memory L.mid\nonlyanid\n   \nabc\tA/B.mid  \n", encoding="utf-8")
    assert load_song_paths(path) == {SONG: "M/Memory L.mid", "abc": "A/B.mid"}


def test_load_song_paths_tolerates_bad_bytes(tmp_path):
    path = tmp_path / "listSongID.txt"
    path.write_bytes(b"abc    caf\xe9.mid\n")      # not valid UTF-8
    assert "abc" in load_song_paths(path)


def test_list_song_ids_is_the_sorted_intersection(tmp_path):
    (tmp_path / "Sentence_Parsing").mkdir()
    (tmp_path / "Sentence_and_Word_Parsing").mkdir()
    for stem in ("a", "b"):
        (tmp_path / "Sentence_Parsing" / f"{stem}.npy").write_bytes(b"")
    for stem in ("b", "c"):
        (tmp_path / "Sentence_and_Word_Parsing" / f"{stem}.npy").write_bytes(b"")
    assert list_song_ids(tmp_path) == ["b"]


def test_list_song_ids_is_sorted(tmp_path):
    (tmp_path / "Sentence_Parsing").mkdir()
    (tmp_path / "Sentence_and_Word_Parsing").mkdir()
    for stem in ("z", "m", "a"):
        (tmp_path / "Sentence_Parsing" / f"{stem}.npy").write_bytes(b"")
        (tmp_path / "Sentence_and_Word_Parsing" / f"{stem}.npy").write_bytes(b"")
    assert list_song_ids(tmp_path) == ["a", "m", "z"]


# --------------------------------------------------------------------------- #
# Real data (skipped when the dataset has not been downloaded)
# --------------------------------------------------------------------------- #
@pytest.mark.realdata
def test_real_song_c7171b():
    from singback.config import load_config, yu_dir

    yu = yu_dir(load_config())
    sentence = yu / "Sentence_Parsing" / f"{SONG}.npy"
    word = yu / "Sentence_and_Word_Parsing" / f"{SONG}.npy"
    if not (sentence.is_file() and word.is_file()):
        pytest.skip("data/raw/yu2021 not downloaded (run python -m singback.preprocessing.setup_data)")

    lines = read_sentence_parsing(sentence)
    assert len(lines) == 36
    assert lines[28].syllables == ("a", "noth", "er", "night", "is", "o", "ver")
    assert [n[1] for n in lines[28].notes] == [4.0, 0.5, 0.5, 0.5, 3.0, 3.0, 1.0]

    word_lines = read_sentence_word_parsing(word)
    assert len(word_lines) > 0
    assert all(isinstance(w, str) for wl in word_lines for w in wl.words)
