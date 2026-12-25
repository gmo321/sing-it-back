"""Tests for the decoder lexicon."""
from __future__ import annotations

import time

import pytest

from singback.decode.lexicon import Lexicon
from singback.text.cmu import CmuDict, WordInfo


@pytest.fixture(scope="module")
def lex(tiny_cmu_path):
    return Lexicon(CmuDict(tiny_cmu_path))


# --------------------------------------------------------------------------- #
# info: allowed words and their analysis
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("word,expected", [
    ("night", WordInfo("night", True, 1, (1,))),
    ("is", WordInfo("is", True, 1, (0,))),                  # one-syllable stop word: unstressed
    ("another", WordInfo("another", True, 3, (0, 1, 0))),
])
def test_info_worked_examples(lex, word, expected):
    assert lex.info(word) == expected


def test_info_uses_first_pronunciation(lex):
    # fire = F AY1 ER0 (2 syllables) first, F AY1 R (1 syllable) second
    assert lex.info("fire").n_syllables == 2


@pytest.mark.parametrize("word", [
    "zzz",       # not in CMUdict
    "hmm",       # in the file but no vowel: dropped by CmuDict
    "",          # empty string
    "Night",     # lookup expects normalized (lowercase) words
    "nigh",      # a prefix of an allowed word is not itself a word
])
def test_info_not_allowed(lex, word):
    assert lex.info(word) is None


def test_info_returns_same_cached_object_as_cmu(tiny_cmu_path):
    cmu = CmuDict(tiny_cmu_path)
    lex = Lexicon(cmu)
    assert lex.info("night") is cmu.analyze("night")


def test_words_with_other_characters_are_not_allowed(tmp_path):
    path = tmp_path / "cmu.dict"
    path.write_text("a.m. EY2 EH1 M\nx-ray EH1 K S R EY2\ncat K AE1 T\n", encoding="utf-8")
    lex = Lexicon(CmuDict(path))
    assert lex.info("a.m.") is None
    assert lex.info("x-ray") is None
    assert lex.info("cat") == WordInfo("cat", True, 1, (1,))
    assert lex.min_syllables("a") is None        # "a.m." does not contribute its prefixes
    assert lex.min_syllables("x") is None


# --------------------------------------------------------------------------- #
# min_syllables: prefix lookahead
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("prefix,expected", [
    ("n", 1),         # night, new, now
    ("ne", 1),        # new
    ("nev", 2),       # never
    ("beau", 3),      # beautiful
    ("a", 1),         # a, all
    ("an", 1),        # and
    ("ano", 3),       # another
    ("'", 1),         # 'cause
    ("nightx", None),
    ("day", 1),
])
def test_min_syllables_worked_examples(lex, prefix, expected):
    assert lex.min_syllables(prefix) == expected


def test_min_syllables_empty_prefix_is_global_minimum(lex):
    assert lex.min_syllables("") == 1


def test_min_syllables_full_word_counts_itself(lex):
    assert lex.min_syllables("beautiful") == 3
    assert lex.min_syllables("forever") == 3


def test_min_syllables_no_vowel_word_contributes_nothing(lex):
    # "hmm" is dropped, and no other fixture word starts with "hm"
    assert lex.min_syllables("hm") is None


# --------------------------------------------------------------------------- #
# Real data (skipped when the dictionary has not been downloaded)
# --------------------------------------------------------------------------- #
@pytest.mark.realdata
def test_real_lexicon():
    from singback.config import cmudict_path, load_config

    path = cmudict_path(load_config())
    if not path.is_file():
        pytest.skip("data/raw/cmudict/cmudict.dict not downloaded (run python -m singback.preprocessing.setup_data)")
    start = time.perf_counter()
    lex = Lexicon(CmuDict(path))
    elapsed = time.perf_counter() - start
    assert elapsed < 20, f"building the lexicon took {elapsed:.1f} s"
    assert lex.min_syllables("beautif") == 3
    assert lex.info("the").stress == (0,)
