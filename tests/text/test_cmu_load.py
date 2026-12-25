"""Tests for CMUdict loading and word normalization."""
from __future__ import annotations

import pytest

from singback.text.cmu import CmuDict, normalize_word


# --------------------------------------------------------------------------- #
# normalize_word
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw,expected", [
    ("I`m", "i'm"),           # backtick -> apostrophe
    ("Don\u2019t", "don't"),  # curly apostrophe
    ("\u2018Cause", "'cause"),
    ("washed]", "washed"),    # stray punctuation deleted
    ("97th", "th"),           # digits deleted
    ("...", ""),
    ("HELLO", "hello"),
    ("", ""),
    ("rock-n-roll", "rocknroll"),
    ("caf\u00e9", "caf"),     # anything outside a-z is deleted
])
def test_normalize_word(raw, expected):
    assert normalize_word(raw) == expected


def test_normalize_word_is_idempotent():
    for raw in ("I`m", "Don\u2019t", "97th", "washed]", "..."):
        once = normalize_word(raw)
        assert normalize_word(once) == once


# --------------------------------------------------------------------------- #
# tiny fixture dictionary
# --------------------------------------------------------------------------- #
@pytest.fixture
def cmu(tiny_cmu_path):
    return CmuDict(tiny_cmu_path)


def test_word_in_dictionary(cmu):
    assert "another" in cmu
    assert "night" in cmu


def test_single_pronunciation(cmu):
    assert cmu.pronunciations("another") == [(0, 1, 0)]


def test_variants_keep_file_order(cmu):
    assert cmu.pronunciations("a") == [(0,), (1,)]
    assert cmu.pronunciations("into") == [(1, 0), (0, 1), (0, 0)]


def test_syllable_counts_over_variants(cmu):
    assert cmu.syllable_counts("fire") == frozenset({2, 1})
    assert cmu.syllable_counts("another") == frozenset({3})


def test_comment_is_ignored(cmu):
    assert cmu.pronunciations("aalborg") == [(1, 0)]


def test_word_without_a_vowel_is_not_in_the_dictionary(cmu):
    assert "hmm" not in cmu
    assert cmu.pronunciations("hmm") == []


def test_missing_word(cmu):
    assert "zzz" not in cmu
    assert cmu.pronunciations("zzz") == []
    assert cmu.syllable_counts("zzz") == frozenset()


def test_len_and_words_agree(cmu):
    words = cmu.words()
    assert len(cmu) == len(words) == len(set(words))
    assert words == sorted(words)
    assert "another" in words and "hmm" not in words


# --------------------------------------------------------------------------- #
# Loading rules, on small dictionaries written for each test
# --------------------------------------------------------------------------- #
def _write(tmp_path, text):
    path = tmp_path / "d.dict"
    path.write_text(text, encoding="utf-8")
    return CmuDict(path)


def test_blank_lines_and_comment_only_lines_are_skipped(tmp_path):
    cmu = _write(tmp_path, "\n# a whole-line comment\n   \ncat K AE1 T\n")
    assert cmu.words() == ["cat"]


def test_variants_are_merged_under_the_plain_word(tmp_path):
    cmu = _write(tmp_path, "tomato T AH0 M EY1 T OW2\ntomato(2) T AH0 M AA1 T OW2\ntomato(10) T AH0 M AA1 T OW0\n")
    assert cmu.words() == ["tomato"]
    assert cmu.pronunciations("tomato") == [(0, 1, 2), (0, 1, 2), (0, 1, 0)]


def test_a_dropped_variant_keeps_the_word_if_another_variant_has_vowels(tmp_path):
    cmu = _write(tmp_path, "mm M AH1 M\nmm(2) M M\n")
    assert cmu.pronunciations("mm") == [(1,)]


def test_all_stress_digits_are_read(tmp_path):
    cmu = _write(tmp_path, "overall OW2 V ER0 AO1 L\n")
    assert cmu.pronunciations("overall") == [(2, 0, 1)]


def test_keys_are_not_normalized(tmp_path):
    cmu = _write(tmp_path, "a.m. EY1 EH1 M\n'cause K AH0 Z\n")
    assert "a.m." in cmu
    assert normalize_word("a.m.") == "am"
    assert normalize_word("a.m.") not in cmu          # the raw key "a.m." never matches a normalized word
    assert "'cause" in cmu and normalize_word("\u2018Cause") in cmu


def test_pronunciations_returns_a_copy(tmp_path):
    cmu = _write(tmp_path, "cat K AE1 T\n")
    cmu.pronunciations("cat").append((9,))
    assert cmu.pronunciations("cat") == [(1,)]


def test_non_ascii_text_is_read_as_utf8(tmp_path):
    cmu = _write(tmp_path, "cat K AE1 T # caf\u00e9 \u2013 comment\n")
    assert cmu.pronunciations("cat") == [(1,)]


# --------------------------------------------------------------------------- #
# Real data (skipped when the dictionary has not been downloaded)
# --------------------------------------------------------------------------- #
@pytest.mark.realdata
def test_real_cmudict():
    from singback.config import cmudict_path, load_config

    path = cmudict_path(load_config())
    if not path.is_file():
        pytest.skip("data/raw/cmudict/cmudict.dict not downloaded (run python -m singback.preprocessing.setup_data)")
    cmu = CmuDict(path)
    assert len(cmu) > 120000
    assert "night" in cmu
