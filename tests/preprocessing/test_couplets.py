"""Tests for build_couplets."""
from __future__ import annotations

import json
import random

import pytest

from singback.preprocessing.clean import CleanLine, build_couplets


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _line(line_idx: int, song_id: str = "s", words=("la", "night"), spw=(1, 1), notes=None) -> CleanLine:
    if notes is None:
        notes = tuple((60 + line_idx + i, 1.0 + i, 0.0) for i in range(sum(spw)))
    return CleanLine(song_id, line_idx, tuple(words), tuple(spw), tuple(notes))


def _assert_json_types_only(obj):
    """Fail if anything other than dict / list / str / int / float shows up (tuples included)."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            assert isinstance(key, str)
            _assert_json_types_only(value)
    elif isinstance(obj, list):
        for value in obj:
            _assert_json_types_only(value)
    else:
        assert type(obj) in (str, int, float), f"not a plain JSON type: {type(obj)} {obj!r}"


# --------------------------------------------------------------------------- #
# The card's worked example
# --------------------------------------------------------------------------- #
def test_worked_example_lines_3_4_5_9():
    lines = [_line(3, words=("a", "b")), _line(4, words=("c", "d")), _line(5, words=("e", "f")), _line(9)]
    couplets = build_couplets(lines)
    assert [c["couplet_id"] for c in couplets] == ["s:3", "s:4"]      # line 9 is alone: no couplet
    assert couplets[0]["lines"][1]["words"] == ["c", "d"]             # the word list of line 4
    assert couplets[0]["lines"][0]["words"] == ["a", "b"]
    assert couplets[1]["lines"][0]["words"] == ["c", "d"]             # line 4 is reused: couplets overlap
    assert couplets[1]["lines"][1]["words"] == ["e", "f"]


def test_record_has_the_agreed_fields():
    (couplet,) = build_couplets([_line(28), _line(29)])
    assert list(couplet) == ["couplet_id", "song_id", "line_idx", "lines"]
    assert couplet["couplet_id"] == "s:28"
    assert couplet["song_id"] == "s"
    assert couplet["line_idx"] == 28
    assert len(couplet["lines"]) == 2
    for line in couplet["lines"]:
        assert list(line) == ["words", "syllables_per_word", "notes"]


def test_line_content_is_copied_over():
    first = _line(0, words=("another", "night"), spw=(3, 1), notes=((61, 4.0, 0.0), (65, 0.5, 0.0), (63, 0.5, 0.0), (61, 0.5, 1.0)))
    (couplet,) = build_couplets([first, _line(1)])
    assert couplet["lines"][0] == {
        "words": ["another", "night"],
        "syllables_per_word": [3, 1],
        "notes": [[61, 4.0, 0.0], [65, 0.5, 0.0], [63, 0.5, 0.0], [61, 0.5, 1.0]],
    }


# --------------------------------------------------------------------------- #
# Which lines make couplets
# --------------------------------------------------------------------------- #
def test_empty_list_gives_no_couplets():
    assert build_couplets([]) == []


def test_single_line_gives_no_couplets():
    assert build_couplets([_line(4)]) == []


def test_non_consecutive_lines_give_no_couplets():
    assert build_couplets([_line(3), _line(5), _line(8)]) == []


def test_two_consecutive_lines_give_one_couplet():
    assert [c["couplet_id"] for c in build_couplets([_line(0), _line(1)])] == ["s:0"]


def test_a_run_of_n_lines_gives_n_minus_1_overlapping_couplets():
    couplets = build_couplets([_line(i) for i in range(10, 16)])
    assert [c["line_idx"] for c in couplets] == [10, 11, 12, 13, 14]


def test_separate_runs_in_one_song():
    lines = [_line(i) for i in (1, 2, 3, 7, 8, 20)]
    assert [c["couplet_id"] for c in build_couplets(lines)] == ["s:1", "s:2", "s:7"]


def test_output_is_sorted_whatever_the_input_order():
    lines = [_line(i) for i in (5, 3, 9, 4, 6)]
    expected = build_couplets(sorted(lines, key=lambda line: line.line_idx))
    assert [c["line_idx"] for c in expected] == [3, 4, 5]
    for _ in range(5):
        random.shuffle(lines)
        assert build_couplets(lines) == expected


# --------------------------------------------------------------------------- #
# One song only
# --------------------------------------------------------------------------- #
def test_lines_from_two_songs_raise_value_error():
    with pytest.raises(ValueError):
        build_couplets([_line(0, song_id="a"), _line(1, song_id="b")])


def test_two_songs_raise_even_when_the_lines_are_far_apart():
    with pytest.raises(ValueError):
        build_couplets([_line(0, song_id="a"), _line(50, song_id="b")])


def test_song_id_with_a_colon_is_kept_in_the_couplet_id():
    (couplet,) = build_couplets([_line(2, song_id="x:y"), _line(3, song_id="x:y")])
    assert couplet["couplet_id"] == "x:y:2"


# --------------------------------------------------------------------------- #
# JSON-readiness
# --------------------------------------------------------------------------- #
def test_couplets_survive_json_dumps_and_loads():
    couplets = build_couplets([_line(i) for i in range(4)])
    assert json.loads(json.dumps(couplets)) == couplets


def test_only_plain_json_types_are_used_and_notes_are_int_float_float():
    couplets = build_couplets([_line(i, spw=(2, 1)) for i in range(3)])
    _assert_json_types_only(couplets)
    for couplet in couplets:
        for line in couplet["lines"]:
            assert isinstance(line["words"], list)
            assert isinstance(line["syllables_per_word"], list)
            for note in line["notes"]:
                assert isinstance(note, list) and len(note) == 3
                pitch, duration, rest = note
                assert type(pitch) is int and type(duration) is float and type(rest) is float


def test_integer_valued_durations_become_floats():
    line = _line(0, words=("la",), spw=(1,), notes=((60, 2, 0),))        # ints in, floats out
    (couplet,) = build_couplets([line, _line(1)])
    note = couplet["lines"][0]["notes"][0]
    assert note == [60, 2.0, 0.0] and type(note[1]) is float and type(note[2]) is float


def test_returned_lists_are_not_shared_between_couplets():
    couplets = build_couplets([_line(0), _line(1), _line(2)])
    couplets[0]["lines"][1]["words"].append("changed")                  # line 1 appears in both couplets
    assert "changed" not in couplets[1]["lines"][0]["words"]
