"""Tests for the feasibility lookahead: max_word_syllables and check_partial."""
from __future__ import annotations

import pytest

from singback.constraints.spec import LineSpec
from singback.decode.lexicon import Lexicon
from singback.decode.state import check_partial, max_word_syllables
from singback.text.cmu import CmuDict

# 6 syllables, long notes at 3 and 6, a word must start at position 4.
SPEC = LineSpec(6, (3, 6), (4,))


@pytest.fixture(scope="module")
def lex(tiny_cmu_path):
    return Lexicon(CmuDict(tiny_cmu_path))


# --------------------------------------------------------------------------- #
# max_word_syllables
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("syl,expected", [
    (0, 3),   # positions 1-3, then the pause
    (1, 2),   # positions 2-3
    (2, 1),   # position 3 only
    (3, 3),   # the word starts at 4 (allowed) and may run to 6
    (5, 1),
    (6, 0),   # line full
])
def test_max_word_syllables_with_pause(syl, expected):
    assert max_word_syllables(SPEC, syl) == expected


@pytest.mark.parametrize("syl,expected", [(0, 7), (5, 2)])
def test_max_word_syllables_without_pauses(syl, expected):
    assert max_word_syllables(LineSpec(7, (1, 5, 6), ()), syl) == expected


@pytest.mark.parametrize("syl,expected", [(0, 2), (2, 2), (3, 1), (4, 2)])
def test_max_word_syllables_two_pauses(syl, expected):
    assert max_word_syllables(LineSpec(6, (), (3, 5)), syl) == expected


def test_max_word_syllables_past_end_is_zero():
    assert max_word_syllables(SPEC, 7) == 0


# --------------------------------------------------------------------------- #
# check_partial
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("partial,syl,expected", [
    ("beau", 0, ""),       # beautiful (3) fits positions 1-3
    ("beau", 1, "R2"),     # needs 3, only 2 before the pause (5 remain in the line)
    ("beau", 4, "R1"),     # needs 3, 2 remain
    ("nightx", 0, "R0"),   # no word starts with it
    ("ne", 2, ""),         # new has 1 syllable
    ("nev", 2, "R2"),      # never needs 2; position 4 is a word start
    ("n", 6, "R1"),        # line full
])
def test_check_partial_worked_examples(lex, partial, syl, expected):
    assert check_partial(partial, SPEC, syl, lex) == expected


def test_check_partial_r0_takes_priority_over_full_line(lex):
    assert check_partial("zzz", SPEC, 6, lex) == "R0"


def test_check_partial_empty_prefix_fits_any_open_line(lex):
    for syl in range(SPEC.n_syllables):
        assert check_partial("", SPEC, syl, lex) == ""
