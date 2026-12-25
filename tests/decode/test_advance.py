"""Tests for advance: one token step of the constraint state machine."""
from __future__ import annotations

import pytest

from singback.constraints.spec import CoupletSpec, LineSpec
from singback.decode.lexicon import Lexicon
from singback.decode.state import ConstraintState, StepResult, advance
from singback.decode.token_table import EOS, NEWLINE, OTHER, WORD_CONT, WORD_START
from singback.text.cmu import CmuDict

SMALL = CoupletSpec((LineSpec(2, (1,), ()), LineSpec(1, (), ())))
MEMORY = CoupletSpec((LineSpec(7, (1, 5, 6), ()), LineSpec(7, (1,), ())))


@pytest.fixture(scope="module")
def lex(tiny_cmu_path):
    return Lexicon(CmuDict(tiny_cmu_path))


def run(tokens, spec, lex, alpha, start=None) -> list[StepResult]:
    """Fold (kind, text) tokens through advance; stop at the first pruned result."""
    state = start if start is not None else ConstraintState()
    results = []
    for kind, text in tokens:
        r = advance(state, kind, text, spec, lex, alpha)
        results.append(r)
        if r.state is None:
            break
        state = r.state
    return results


def _tuple(s: ConstraintState):
    return (s.line, s.syl, s.partial, s.violations, s.done)


# "night falls\nday" + EOS
NIGHT_FALLS_DAY = [(WORD_CONT, "night"), (WORD_START, "falls"), (NEWLINE, ""), (WORD_CONT, "day"), (EOS, "")]
AFTER_NEWLINE = ConstraintState(line=1, syl=0, partial="", violations=0)


# --------------------------------------------------------------------------- #
# Worked example: the full small couplet
# --------------------------------------------------------------------------- #
def test_small_couplet_step_by_step(lex):
    results = run(NIGHT_FALLS_DAY, SMALL, lex, 0.01)
    assert [_tuple(r.state) for r in results] == [
        (0, 0, "night", 0, False),
        (0, 1, "falls", 0, False),   # committed "night" on long position 1, stressed
        (1, 0, "", 0, False),        # committed "falls"; line has 2 syllables
        (1, 0, "day", 0, False),
        (1, 1, "", 0, True),
    ]
    assert [r.new_violations for r in results] == [0, 0, 0, 0, 0]
    assert all(r.reason == "" for r in results)


# --------------------------------------------------------------------------- #
# Other listed cases
# --------------------------------------------------------------------------- #
def _last(tokens, lex, alpha=0.01, start=None):
    return run(tokens, SMALL, lex, alpha, start)[-1]


def test_word_start_as_first_token_is_format(lex):
    r = _last([(WORD_START, "night")], lex)
    assert r.state is None and r.reason == "FORMAT"


def test_stress_violation_counted_on_commit(lex):
    results = run([(WORD_CONT, "the"), (WORD_START, "night")], SMALL, lex, 0.01)
    assert results[1].new_violations == 1              # "the" unstressed on long position 1
    assert _tuple(results[1].state) == (0, 1, "night", 1, False)


def test_alpha_zero_prunes_violation_r3(lex):
    r = _last([(WORD_CONT, "the"), (WORD_START, "night")], lex, alpha=0)
    assert r.state is None and r.reason == "R3" and r.new_violations == 0


def test_newline_before_line_full_is_r1(lex):
    r = _last([(WORD_CONT, "night"), (NEWLINE, "")], lex)
    assert r.state is None and r.reason == "R1"


def test_word_start_on_full_line_is_r1(lex):
    r = _last([(WORD_CONT, "night"), (WORD_START, "falls"), (WORD_START, "day")], lex)
    assert r.state is None and r.reason == "R1"


def test_unknown_letters_is_r0(lex):
    r = _last([(WORD_CONT, "night"), (WORD_CONT, "x")], lex)
    assert r.state is None and r.reason == "R0"


def test_eos_in_line_one_is_format(lex):
    r = _last([(WORD_CONT, "night"), (EOS, "")], lex)
    assert r.state is None and r.reason == "FORMAT"


def test_second_newline_is_format(lex):
    r = _last([(NEWLINE, "")], lex, start=AFTER_NEWLINE)
    assert r.state is None and r.reason == "FORMAT"


def test_too_many_words_in_line_two_is_r1(lex):
    r = _last([(WORD_CONT, "day"), (WORD_START, "is")], lex, start=AFTER_NEWLINE)
    assert r.state is None and r.reason == "R1"


def test_too_long_first_word_is_r1(lex):
    r = _last([(WORD_CONT, "another")], lex)
    assert r.state is None and r.reason == "R1"


@pytest.mark.parametrize("start", [
    ConstraintState(),
    ConstraintState(line=0, syl=0, partial="night"),
    AFTER_NEWLINE,
    ConstraintState(line=1, syl=0, partial="day"),
])
def test_other_token_is_format_anywhere(lex, start):
    r = advance(start, OTHER, "", SMALL, lex, 0.01)
    assert r.state is None and r.reason == "FORMAT"


def test_two_token_word_equals_one_token(lex):
    two = run([(WORD_CONT, "da"), (WORD_CONT, "y")], SMALL, lex, 0.01, AFTER_NEWLINE)
    one = run([(WORD_CONT, "day")], SMALL, lex, 0.01, AFTER_NEWLINE)
    assert two[-1].state == one[-1].state
    assert two[-1].state.partial == "day"


# --------------------------------------------------------------------------- #
# Remaining rows of the rule table
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", [OTHER, WORD_CONT, WORD_START, NEWLINE, EOS])
def test_any_token_after_done_is_format(lex, kind):
    done = ConstraintState(line=1, syl=1, partial="", violations=0, done=True)
    r = advance(done, kind, "day", SMALL, lex, 0.01)
    assert r.state is None and r.reason == "FORMAT"


def test_newline_with_empty_partial_is_format(lex):
    r = advance(ConstraintState(), NEWLINE, "", SMALL, lex, 0.01)
    assert r.state is None and r.reason == "FORMAT"


def test_eos_with_empty_partial_is_format(lex):
    r = advance(AFTER_NEWLINE, EOS, "", SMALL, lex, 0.01)
    assert r.state is None and r.reason == "FORMAT"


def test_eos_before_line_two_full_is_r1(lex):
    spec = CoupletSpec((LineSpec(2, (1,), ()), LineSpec(2, (), ())))
    r = run([(WORD_CONT, "day"), (EOS, "")], spec, lex, 0.01, AFTER_NEWLINE)[-1]
    assert r.state is None and r.reason == "R1"


def test_commit_failure_is_passed_through(lex):
    # "nigh" is a valid prefix but not a word: committing it on WORD_START gives R0
    r = _last([(WORD_CONT, "nigh"), (WORD_START, "day")], lex)
    assert r.state is None and r.reason == "R0"


def test_newline_carries_violations_into_line_two(lex):
    results = run([(WORD_CONT, "the"), (WORD_START, "night"), (NEWLINE, "")], SMALL, lex, 0.01)
    assert _tuple(results[-1].state) == (1, 0, "", 1, False)
    assert results[-1].new_violations == 0   # "night" itself adds none


def test_newline_reports_violation_of_last_word(lex):
    spec = CoupletSpec((LineSpec(1, (1,), ()), LineSpec(1, (), ())))
    r = advance(ConstraintState(partial="the"), NEWLINE, "", spec, lex, 0.01)
    assert _tuple(r.state) == (1, 0, "", 1, False) and r.new_violations == 1
    r0 = advance(ConstraintState(partial="the"), NEWLINE, "", spec, lex, 0)
    assert r0.state is None and r0.reason == "R3"


def test_eos_alpha_zero_prunes_last_word_violation(lex):
    spec = CoupletSpec((LineSpec(1, (), ()), LineSpec(1, (1,), ())))
    start = ConstraintState(line=1, syl=0, partial="the")
    assert advance(start, EOS, "", spec, lex, 0.01).state.done is True
    r = advance(start, EOS, "", spec, lex, 0)
    assert r.state is None and r.reason == "R3"


# --------------------------------------------------------------------------- #
# The full gold Memory couplet as tokens
# --------------------------------------------------------------------------- #
MEMORY_TOKENS = [
    (WORD_CONT, "another"), (WORD_START, "night"), (WORD_START, "is"), (WORD_START, "over"),
    (NEWLINE, ""),
    (WORD_CONT, "another"), (WORD_START, "day"), (WORD_START, "is"), (WORD_START, "dawning"),
    (EOS, ""),
]


def test_gold_memory_couplet_alpha_001(lex):
    results = run(MEMORY_TOKENS, MEMORY, lex, 0.01)
    assert len(results) == len(MEMORY_TOKENS)
    final = results[-1].state
    assert final.done is True
    assert final.violations == 3
    assert sum(r.new_violations for r in results) == 3


def test_gold_memory_couplet_alpha_0(lex):
    results = run(MEMORY_TOKENS, MEMORY, lex, 0)
    assert len(results) == 2                 # pruned at the second token
    assert results[-1].state is None and results[-1].reason == "R3"
