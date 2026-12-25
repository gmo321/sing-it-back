"""Tests for CmuDict.analyze and heuristic_syllables."""
from __future__ import annotations

import pytest

from singback.constants import STOPWORDS
from singback.text.cmu import CmuDict, WordInfo, heuristic_syllables


@pytest.fixture
def cmu(tiny_cmu_path):
    return CmuDict(tiny_cmu_path)


def _write(tmp_path, text):
    path = tmp_path / "d.dict"
    path.write_text(text, encoding="utf-8")
    return CmuDict(path)


# --------------------------------------------------------------------------- #
# The card's worked example (tiny fixture dictionary)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("args,expected", [
    (("another",), WordInfo("another", True, 3, (0, 1, 0))),
    (("night",), WordInfo("night", True, 1, (1,))),
    (("is",), WordInfo("is", True, 1, (0,))),                # CMU says IH1, but a one-syllable stop word
    (("into",), WordInfo("into", True, 2, (1, 0))),          # stop word, but two syllables
    (("shadow",), WordInfo("shadow", True, 2, (1, 1))),      # digit 2 counts as stressed
    (("fire",), WordInfo("fire", True, 2, (1, 0))),          # first pronunciation
    (("fire", 1), WordInfo("fire", True, 1, (1,))),          # first pronunciation with 1 syllable
    (("fire", 5), WordInfo("fire", True, 2, (1, 0))),        # no match: first pronunciation
    (("our", 1), WordInfo("our", True, 1, (0,))),            # one syllable and a stop word
    (("zzyzx",), WordInfo("zzyzx", False, 1, None)),         # not in the dictionary
])
def test_analyze_worked_example(cmu, args, expected):
    assert cmu.analyze(*args) == expected


@pytest.mark.parametrize("word,expected", [
    ("love", 1),
    ("table", 2),
    ("beautiful", 3),
    ("a", 1),
    ("rhythm", 1),
    ("the", 1),
    ("", 0),
    ("tonite", 2),
])
def test_heuristic_syllables_examples(word, expected):
    assert heuristic_syllables(word) == expected


# --------------------------------------------------------------------------- #
# More heuristic cases
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("word,expected", [
    ("little", 2),        # ends in "le": the final e is kept
    ("make", 1),          # silent e dropped
    ("be", 1),            # only one group: never goes below 1
    ("see", 1),           # "ee" is one group
    ("queue", 1),         # "ueue" is one group
    ("hmm", 1),           # no vowel letters: at least 1
    ("i'm", 1),           # the apostrophe splits nothing useful here
    ("yesterday", 3),     # y counts as a vowel letter
    ("cafe", 1),          # letter before the final e is f, not a vowel: 2 groups - 1
    ("movie", 2),         # letter before the final e is a vowel: no subtraction
])
def test_heuristic_syllables_more(word, expected):
    assert heuristic_syllables(word) == expected


def test_heuristic_is_never_negative_or_zero_for_nonempty_words():
    for w in ("e", "ee", "eee", "bcd", "'", "x"):
        assert heuristic_syllables(w) >= 1


# --------------------------------------------------------------------------- #
# Stress rule and pronunciation choice, on small dictionaries
# --------------------------------------------------------------------------- #
def test_stress_digits_map_to_zero_or_one(tmp_path):
    cmu = _write(tmp_path, "overall OW2 V ER0 AO1 L\n")
    assert cmu.analyze("overall").stress == (1, 0, 1)        # 2 -> 1, 0 -> 0, 1 -> 1


def test_one_syllable_stop_word_is_unstressed(tmp_path):
    cmu = _write(tmp_path, "i'm AY1 M\nthe DH AH0\nhe HH IY1\n")
    assert cmu.analyze("i'm").stress == (0,)
    assert cmu.analyze("the").stress == (0,)
    assert cmu.analyze("he").stress == (0,)


def test_one_syllable_word_that_is_not_a_stop_word_keeps_its_digit(tmp_path):
    cmu = _write(tmp_path, "night N AY1 T\nbit B IH0 T\n")
    assert cmu.analyze("night").stress == (1,)
    assert cmu.analyze("bit").stress == (0,)


def test_polysyllabic_stop_word_keeps_dictionary_stress(tmp_path):
    cmu = _write(tmp_path, "into IH1 N T UW0\nabout AH0 B AW1 T\n")
    assert cmu.analyze("into").stress == (1, 0)
    assert cmu.analyze("about").stress == (0, 1)


def test_stop_word_rule_uses_the_chosen_pronunciation(tmp_path):
    # "our" has a 2-syllable and a 1-syllable pronunciation; only the 1-syllable one is forced to 0
    cmu = _write(tmp_path, "our AW1 ER0\nour(2) AW1 R\n")
    assert cmu.analyze("our").stress == (1, 0)               # default: first pronunciation
    assert cmu.analyze("our", 1).stress == (0,)
    assert cmu.analyze("our", 2).stress == (1, 0)


def test_requested_count_picks_the_first_matching_pronunciation(tmp_path):
    cmu = _write(tmp_path, "tomato T AH0 M EY1 T OW2\ntomato(2) T AH0 M AA1 T OW0\n")
    assert cmu.analyze("tomato", 3).stress == (0, 1, 1)      # first of the two 3-syllable entries


def test_words_are_looked_up_as_given(tmp_path):
    cmu = _write(tmp_path, "cat K AE1 T\n")
    assert cmu.analyze("cat").in_cmu is True
    assert cmu.analyze("Cat").in_cmu is False                # analyze expects normalized words


# --------------------------------------------------------------------------- #
# Unknown words, never raising, caching
# --------------------------------------------------------------------------- #
def test_unknown_word_gets_heuristic_count_and_no_stress(cmu):
    info = cmu.analyze("tonite")
    assert info == WordInfo("tonite", False, 2, None)
    assert info.stress is None


def test_unknown_word_ignores_requested_count(cmu):
    assert cmu.analyze("tonite", 7) == WordInfo("tonite", False, 2, None)


@pytest.mark.parametrize("word", ["", "'", "qqq", "x" * 200, "zzyzx"])
def test_analyze_never_raises(cmu, word):
    info = cmu.analyze(word)
    assert isinstance(info, WordInfo) and info.in_cmu is False


def test_results_are_cached(cmu):
    first = cmu.analyze("another")
    assert cmu.analyze("another") is first                   # same object: served from the cache
    assert cmu.analyze("zzyzx") is cmu.analyze("zzyzx")


def test_cache_distinguishes_requested_counts(cmu):
    assert cmu.analyze("fire").n_syllables == 2
    assert cmu.analyze("fire", 1).n_syllables == 1           # not served from the entry for None
    assert cmu.analyze("fire").n_syllables == 2


def test_analyze_uses_the_project_stopword_list(tmp_path):
    word = "i'm"
    assert word in STOPWORDS
    cmu = _write(tmp_path, "i'm AY1 M\n")
    assert cmu.analyze(word) == WordInfo("i'm", True, 1, (0,))
