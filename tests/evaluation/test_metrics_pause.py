"""Tests for pause_counts (T-083): boundary recall counts and intra-word rests. CPU only."""
import pytest

from singback.evaluation.constraint import pause_counts
from singback.text.cmu import CmuDict
from singback.text.syllabify import analyze_line


@pytest.fixture(scope="module")
def cmu(tiny_cmu_path):
    return CmuDict(tiny_cmu_path)


@pytest.fixture(scope="module")
def fixpause(tiny_couplets):
    c = tiny_couplets[1]
    assert c["couplet_id"] == "fixpause:0"
    return c


def _counts(total, hits, nonfirst, on_pause):
    return {"pause_total": total, "pause_hits": hits, "nonfirst_total": nonfirst, "nonfirst_on_pause": on_pause}


@pytest.mark.parametrize("text,word_start,expected", [
    ("the morning light is gone", (True, True, False, True, True, True), _counts(1, 1, 1, 0)),
    ("so beautiful and new", (True, True, False, False, True, True), _counts(1, 0, 2, 1)),
    ("the morning", (True, True, False), _counts(0, 0, 1, 0)),
    ("", (), _counts(0, 0, 0, 0)),
])
def test_line0_rows(cmu, fixpause, text, word_start, expected):
    an = analyze_line(text, cmu)
    assert an.word_start == word_start
    assert pause_counts(an, fixpause["lines"][0]["notes"]) == expected


def test_line1_rest_of_two_beats(cmu, fixpause):
    an = analyze_line("we walk into the sun", cmu)
    assert an.word_start == (True, True, True, False, True, True)
    assert pause_counts(an, fixpause["lines"][1]["notes"]) == _counts(1, 1, 1, 0)


def test_half_beat_rest_is_not_a_pause(cmu, fixpause):
    notes = [list(n) for n in fixpause["lines"][0]["notes"]]
    notes[3][2] = 0.5
    an = analyze_line("the morning light is gone", cmu)
    assert pause_counts(an, notes)["pause_total"] == 0


def test_rest_on_note_one_is_ignored(cmu, fixpause):
    notes = [list(n) for n in fixpause["lines"][0]["notes"]]
    notes[0][2] = 4.0
    an = analyze_line("the morning light is gone", cmu)
    assert pause_counts(an, notes) == _counts(1, 1, 1, 0)


def test_empty_notes(cmu):
    an = analyze_line("the morning light is gone", cmu)
    assert pause_counts(an, []) == _counts(0, 0, 0, 0)
