"""Tests for commit_word: the hard rules R0, R1, R2 on a finished word."""
from __future__ import annotations

import pytest

from singback.constraints.spec import CoupletSpec, LineSpec
from singback.decode.lexicon import Lexicon
from singback.decode.state import ConstraintState, commit_word
from singback.text.cmu import CmuDict

MEMORY = CoupletSpec((LineSpec(7, (1, 5, 6), ()), LineSpec(7, (1,), ())))
PAUSE = CoupletSpec((LineSpec(6, (3, 6), (4,)), LineSpec(6, (6,), (3,))))


@pytest.fixture(scope="module")
def lex(tiny_cmu_path):
    return Lexicon(CmuDict(tiny_cmu_path))


def _state(line, syl, partial, violations=0):
    return ConstraintState(line=line, syl=syl, partial=partial, violations=violations)


# --------------------------------------------------------------------------- #
# Memory spec (no pauses)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("before,after,new_v", [
    ((0, 0, "another", 0), (0, 3, "", 1), 1),   # unstressed "a" on long position 1
    ((0, 3, "night", 1), (0, 4, "", 1), 0),
    ((0, 4, "is", 1), (0, 5, "", 2), 1),        # position 5 is long
    ((0, 5, "over", 2), (0, 7, "", 2), 0),
    ((1, 0, "day", 2), (1, 1, "", 2), 0),       # line 2: position 1 long, "day" stressed
    ((1, 0, "another", 0), (1, 3, "", 1), 1),
])
def test_memory_allowed(lex, before, after, new_v):
    r = commit_word(_state(*before), MEMORY, lex)
    assert r.reason == ""
    assert r.state == ConstraintState(*after, done=False)
    assert r.new_violations == new_v


@pytest.mark.parametrize("before,reason", [
    ((0, 5, "another", 0), "R1"),   # 5 + 3 > 7
    ((0, 6, "over", 0), "R1"),
    ((0, 0, "nightx", 0), "R0"),
    ((0, 0, "", 0), "FORMAT"),
])
def test_memory_pruned(lex, before, reason):
    r = commit_word(_state(*before), MEMORY, lex)
    assert r.state is None
    assert r.new_violations == 0
    assert r.reason == reason


# --------------------------------------------------------------------------- #
# Pause spec (word starts at position 4 in line 1, position 3 in line 2)
# --------------------------------------------------------------------------- #
def test_pause_the_then_morning(lex):
    r1 = commit_word(_state(0, 0, "the"), PAUSE, lex)
    assert r1.state == _state(0, 1, "", 0) and r1.new_violations == 0
    r2 = commit_word(_state(0, 1, "morning", r1.state.violations), PAUSE, lex)
    # "morning" (1, 0) puts unstressed "-ning" on long position 3
    assert r2.state == _state(0, 3, "", 1) and r2.new_violations == 1


@pytest.mark.parametrize("before,after,new_v", [
    ((0, 3, "light", 1), (0, 4, "", 1), 0),         # a word starts at position 4
    ((0, 3, "beautiful", 0), (0, 6, "", 1), 1),     # starts at 4; unstressed "-ful" on long 6
    ((1, 2, "into", 0), (1, 4, "", 0), 0),
])
def test_pause_allowed(lex, before, after, new_v):
    r = commit_word(_state(*before), PAUSE, lex)
    assert r.reason == ""
    assert r.state == _state(*after)
    assert r.new_violations == new_v


@pytest.mark.parametrize("before", [
    (0, 1, "beautiful", 0),   # positions 2-4; non-initial syllable on position 4
    (0, 2, "morning", 0),     # positions 3-4
    (1, 1, "into", 0),        # positions 2-3; position 3 is a word start
])
def test_pause_pruned_r2(lex, before):
    r = commit_word(_state(*before), PAUSE, lex)
    assert r.state is None and r.reason == "R2" and r.new_violations == 0


# --------------------------------------------------------------------------- #
# Order of checks and invariants
# --------------------------------------------------------------------------- #
def test_r1_checked_before_r2(lex):
    # "beautiful" at syl 1 in a 3-syllable line with a pause at 2: both R1 and R2 apply
    spec = CoupletSpec((LineSpec(3, (), (2,)), LineSpec(1, (), ())))
    assert commit_word(_state(0, 1, "beautiful"), spec, lex).reason == "R1"


def test_commit_does_not_set_done_or_change_line(lex):
    r = commit_word(ConstraintState(line=1, syl=0, partial="day", done=True), MEMORY, lex)
    assert r.state.line == 1 and r.state.done is False


# --------------------------------------------------------------------------- #
# The full gold Memory couplet, word by word
# --------------------------------------------------------------------------- #
def test_gold_memory_couplet(lex):
    state = ConstraintState()
    per_line = []
    for line, words in enumerate([["another", "night", "is", "over"],
                                  ["another", "day", "is", "dawning"]]):
        if line == 1:
            state = ConstraintState(line=1, syl=0, partial="", violations=state.violations)
        start_v = state.violations
        for w in words:
            r = commit_word(ConstraintState(line=state.line, syl=state.syl, partial=w,
                                            violations=state.violations), MEMORY, lex)
            assert r.reason == "", f"{w!r} pruned with {r.reason}"
            state = r.state
        assert state.syl == 7
        per_line.append(state.violations - start_v)
    assert per_line == [2, 1]
    assert state.violations == 3
