"""Tests for the soft stress rule R3: stress_violations and penalty."""
from __future__ import annotations

import math

import pytest

from singback.constraints.spec import LineSpec
from singback.decode.state import penalty, stress_violations
from singback.text.cmu import WordInfo

# Memory line 1: 7 syllables, long notes at positions 1, 5 and 6, no pauses.
MEMORY_LINE1 = LineSpec(7, (1, 5, 6), ())

ANOTHER = WordInfo("another", True, 3, (0, 1, 0))
NIGHT = WordInfo("night", True, 1, (1,))
IS = WordInfo("is", True, 1, (0,))
OVER = WordInfo("over", True, 2, (1, 0))
THE = WordInfo("the", True, 1, (0,))


# --------------------------------------------------------------------------- #
# stress_violations
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("info,syl,expected", [
    (ANOTHER, 0, 1),   # positions 1-3; 1 is long and unstressed
    (NIGHT, 0, 0),     # position 1 long, stressed
    (IS, 4, 1),        # position 5 long, unstressed
    (OVER, 5, 0),      # 6 stressed; 7 not long
    (OVER, 4, 1),      # 5 stressed; 6 long and unstressed
    (THE, 1, 0),       # position 2 is not long
])
def test_stress_violations_worked_examples(info, syl, expected):
    assert stress_violations(MEMORY_LINE1, syl, info) == expected


def test_gold_memory_line_has_two_violations():
    # "another night is over": another@0, night@3, is@4, over@5
    total = sum(stress_violations(MEMORY_LINE1, syl, info)
                for info, syl in [(ANOTHER, 0), (NIGHT, 3), (IS, 4), (OVER, 5)])
    assert total == 2


def test_no_long_positions_means_no_violations():
    spec = LineSpec(4, (), ())
    assert stress_violations(spec, 0, WordInfo("x", True, 4, (0, 0, 0, 0))) == 0


def test_several_violations_in_one_word():
    spec = LineSpec(3, (1, 2, 3), ())
    assert stress_violations(spec, 0, WordInfo("x", True, 3, (0, 1, 0))) == 2


def test_missing_stress_raises():
    with pytest.raises(ValueError):
        stress_violations(MEMORY_LINE1, 0, WordInfo("zzz", False, 1, None))


# --------------------------------------------------------------------------- #
# penalty
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("violations,alpha,expected", [
    (0, 0.01, 0.0),
    (2, 0.01, 2 * math.log(0.01)),
    (1, 0.5, math.log(0.5)),
    (1, 1.0, 0.0),
    (1, 0, -math.inf),
    (0, 0, 0.0),
])
def test_penalty_worked_examples(violations, alpha, expected):
    assert penalty(violations, alpha) == pytest.approx(expected)


def test_penalty_known_values():
    assert penalty(2, 0.01) == pytest.approx(-9.21, abs=0.01)
    assert penalty(1, 0.5) == pytest.approx(-0.693, abs=0.001)


@pytest.mark.parametrize("alpha", [1, 0.5, 0.1, 0.01, 0])
def test_penalty_zero_violations_is_free_for_every_alpha(alpha):
    assert penalty(0, alpha) == 0.0


@pytest.mark.parametrize("alpha,expected_one", [
    (1, 0.0),
    (0.5, math.log(0.5)),
    (0.1, math.log(0.1)),
    (0.01, math.log(0.01)),
    (0, -math.inf),
])
def test_penalty_for_every_alpha(alpha, expected_one):
    assert penalty(1, alpha) == pytest.approx(expected_one)
    assert penalty(3, alpha) == pytest.approx(3 * expected_one)
