"""Tests for compile_line_spec / compile_couplet_spec."""
from __future__ import annotations

import dataclasses

import pytest

from singback.constants import PAUSE_MIN_REST
from singback.constraints.spec import CoupletSpec, LineSpec, compile_couplet_spec, compile_line_spec


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _notes(durations, rests=None):
    """Notes as [pitch, duration, rest_before]; rests default to 0."""
    rests = rests if rests is not None else [0.0] * len(durations)
    return [[60 + i, d, r] for i, (d, r) in enumerate(zip(durations, rests))]


def _rests(n, **at):
    """A rest list of length n with the given {position: rest} entries (1-based positions as strings p3=...)."""
    out = [0.0] * n
    for key, value in at.items():
        out[int(key[1:]) - 1] = value
    return out


# --------------------------------------------------------------------------- #
# The card's worked example
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("durations,rests,expected", [
    ([4, 0.5, 0.5, 0.5, 3, 3, 1], [0] * 7, LineSpec(7, (1, 5, 6), ())),       # median 1.0; the last note equals it
    ([4, 1, 3, 3, 3, 3, 3], [0] * 7, LineSpec(7, (1,), ())),                    # median 3
    ([1, 1, 2, 1, 1, 2], _rests(6, p4=1.0), LineSpec(6, (3, 6), (4,))),
    ([1, 1, 1, 1, 1, 2], _rests(6, p3=2.0), LineSpec(6, (6,), (3,))),
    ([1, 1, 1, 1], [0] * 4, LineSpec(4, (), ())),
    ([1, 2], [0, 0.5], LineSpec(2, (2,), ())),                                  # median 1.5; a 0.5 rest is not a pause
    ([2, 1], [4.0, 0], LineSpec(2, (1,), ())),                                  # position 1 is never a word start
])
def test_worked_example_rows(durations, rests, expected):
    assert compile_line_spec(_notes(durations, rests)) == expected


def test_memory_couplet_from_the_fixture(memory):
    assert compile_couplet_spec(memory) == CoupletSpec((LineSpec(7, (1, 5, 6), ()), LineSpec(7, (1,), ())))


def test_fixpause_couplet_from_the_fixture(tiny_couplets):
    couplet = next(c for c in tiny_couplets if c["couplet_id"] == "fixpause:0")
    assert compile_couplet_spec(couplet) == CoupletSpec((LineSpec(6, (3, 6), (4,)), LineSpec(6, (6,), (3,))))


@pytest.mark.parametrize("empty", [[], ()])
def test_empty_line_raises_value_error(empty):
    with pytest.raises(ValueError):
        compile_line_spec(empty)


# --------------------------------------------------------------------------- #
# Long notes: strictly above the median of the line
# --------------------------------------------------------------------------- #
def test_equal_to_the_median_is_not_long():
    assert compile_line_spec(_notes([1, 2, 3])).long_positions == (3,)           # the middle note (2) is the median
    assert compile_line_spec(_notes([2, 2, 2])).long_positions == ()


def test_median_of_an_even_number_of_notes_is_the_mean_of_the_middle_two():
    assert compile_line_spec(_notes([1, 2, 3, 4])).long_positions == (3, 4)      # median 2.5
    assert compile_line_spec(_notes([1, 1, 3, 3])).long_positions == (3, 4)      # median 2.0


def test_the_median_rule_is_not_the_mean_rule():
    # 4 1 3 3 3 3 3: the mean rule (mean 2.86) would make 6 of 7 notes long; the median rule only the first.
    spec = compile_line_spec(_notes([4, 1, 3, 3, 3, 3, 3]))
    assert spec.long_positions == (1,)
    mean = sum([4, 1, 3, 3, 3, 3, 3]) / 7
    assert (1, 3, 4, 5, 6, 7) == tuple(j for j, d in enumerate([4, 1, 3, 3, 3, 3, 3], 1) if d > mean)


def test_durations_are_not_rounded():
    assert compile_line_spec(_notes([1.0, 1.0, 1.0000001])).long_positions == (3,)


def test_long_positions_are_one_based_and_ascending():
    spec = compile_line_spec(_notes([5, 1, 4, 1, 5, 1, 6, 1]))                  # median 2.5
    assert spec.long_positions == (1, 3, 5, 7)
    assert list(spec.long_positions) == sorted(spec.long_positions)
    assert 0 not in spec.long_positions


def test_a_single_note_line():
    assert compile_line_spec(_notes([3])) == LineSpec(1, (), ())


def test_integer_durations_and_tuple_notes_are_accepted():
    assert compile_line_spec([(60, 2, 0), (61, 1, 0)]) == LineSpec(2, (1,), ())


# --------------------------------------------------------------------------- #
# Word starts: a rest of at least one beat before a note after the first
# --------------------------------------------------------------------------- #
def test_pause_threshold_is_the_project_constant():
    assert PAUSE_MIN_REST == 1.0


def test_a_rest_of_exactly_one_beat_is_a_pause():
    assert compile_line_spec(_notes([1, 1, 1], [0, 1.0, 0])).word_start_positions == (2,)


def test_rests_below_one_beat_are_not_pauses():
    spec = compile_line_spec(_notes([1, 1, 1, 1], [0, 0.5, 0.25, 0.999]))
    assert spec.word_start_positions == ()


def test_position_one_is_never_a_word_start():
    for rest in (0, 1.0, 4.0, 100.0):
        assert 1 not in compile_line_spec(_notes([1, 1, 1], [rest, 0, 0])).word_start_positions


def test_several_pauses_are_listed_in_order():
    spec = compile_line_spec(_notes([1, 1, 1, 1, 1], [3.0, 1.0, 0, 2.5, 1.0]))
    assert spec.word_start_positions == (2, 4, 5)


def test_a_pause_does_not_change_which_notes_are_long():
    plain = compile_line_spec(_notes([1, 1, 2, 1], [0, 0, 0, 0]))
    paused = compile_line_spec(_notes([1, 1, 2, 1], [0, 3.0, 0, 1.0]))
    assert plain.long_positions == paused.long_positions == (3,)
    assert paused.word_start_positions == (2, 4)


# --------------------------------------------------------------------------- #
# Shape of the result
# --------------------------------------------------------------------------- #
def test_n_syllables_is_the_number_of_notes():
    for n in (1, 2, 5, 9):
        assert compile_line_spec(_notes([1] * n)).n_syllables == n


def test_result_types():
    spec = compile_line_spec(_notes([4, 1, 3], [0, 2.0, 0]))
    assert isinstance(spec.n_syllables, int)
    assert isinstance(spec.long_positions, tuple) and isinstance(spec.word_start_positions, tuple)
    assert all(type(p) is int for p in spec.long_positions + spec.word_start_positions)


def test_specs_are_frozen_and_hashable():
    spec = compile_line_spec(_notes([1, 2]))
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.n_syllables = 3
    assert hash(spec) == hash(compile_line_spec(_notes([1, 2])))
    assert len({spec, compile_line_spec(_notes([1, 2]))}) == 1


def test_the_input_notes_are_not_modified():
    notes = _notes([4, 1, 3], [0, 2.0, 0])
    before = [list(n) for n in notes]
    compile_line_spec(notes)
    assert notes == before


# --------------------------------------------------------------------------- #
# compile_couplet_spec
# --------------------------------------------------------------------------- #
def _couplet(first_notes, second_notes):
    return {"couplet_id": "s:0", "lines": [{"notes": first_notes}, {"notes": second_notes}]}


def test_each_line_gets_its_own_median_and_pauses():
    couplet = _couplet(_notes([1, 1, 5, 1]), _notes([2, 2, 2, 9], [0, 0, 1.0, 0]))
    spec = compile_couplet_spec(couplet)
    assert spec == CoupletSpec((LineSpec(4, (3,), ()), LineSpec(4, (4,), (3,))))


def test_couplet_spec_has_exactly_two_line_specs():
    spec = compile_couplet_spec(_couplet(_notes([1, 2]), _notes([2, 1, 1])))
    assert isinstance(spec.lines, tuple) and len(spec.lines) == 2
    assert all(isinstance(line, LineSpec) for line in spec.lines)
    assert [line.n_syllables for line in spec.lines] == [2, 3]


def test_a_couplet_with_an_empty_line_raises():
    with pytest.raises(ValueError):
        compile_couplet_spec(_couplet(_notes([1, 2]), []))


def test_couplet_spec_works_on_json_style_notes(memory):
    # notes in the data file are [int, float, float] lists
    assert all(isinstance(n, list) for n in memory["lines"][0]["notes"])
    assert compile_couplet_spec(memory).lines[0].n_syllables == len(memory["lines"][0]["notes"])
