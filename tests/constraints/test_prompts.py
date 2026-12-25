import pytest

from singback.constraints.prompts import (
    build_prompt,
    fmt_num,
    normalize_output_line,
    parse_output,
    serialize_notes_line,
    serialize_spec_line,
    target_text,
)
from singback.constraints.spec import CoupletSpec, LineSpec


def test_fmt_num():
    assert fmt_num(4.0) == "4"
    assert fmt_num(0.5) == "0.5"
    assert fmt_num(0.25) == "0.25"
    assert fmt_num(1.5) == "1.5"


def test_build_prompt_plain():
    assert build_prompt("plain", ["night", "day"]) == "keywords: night, day\nlyrics:\n"


def test_build_prompt_spec():
    spec = CoupletSpec((LineSpec(7, (1, 5, 6), ()), LineSpec(7, (1,), ())))
    assert build_prompt("spec", ["night", "day"], spec=spec) == (
        "keywords: night, day\nline 1: 7 syllables, stress at 1 5 6\n"
        "line 2: 7 syllables, stress at 1\nlyrics:\n"
    )


def test_serialize_spec_line():
    assert serialize_spec_line(1, LineSpec(6, (3, 6), (4,))) == \
        "line 1: 6 syllables, stress at 3 6, word starts at 4"
    assert serialize_spec_line(2, LineSpec(4, (), ())) == "line 2: 4 syllables"
    assert serialize_spec_line(1, LineSpec(5, (), (3,))) == "line 1: 5 syllables, word starts at 3"


def test_build_prompt_notes(memory):
    notes = [memory["lines"][0]["notes"], memory["lines"][1]["notes"]]
    assert build_prompt("notes", ["night", "day"], notes=notes) == (
        "keywords: night, day\nline 1 notes: 4 0.5 0.5 0.5 3 3 1\n"
        "line 2 notes: 4 1 3 3 3 3 3\nlyrics:\n"
    )


def test_serialize_notes_line_with_rest():
    notes = [[60, 1.0, 0.0], [62, 1.0, 0.0], [64, 2.0, 0.0],
             [62, 1.0, 1.0], [60, 1.0, 0.0], [59, 2.0, 0.0]]
    assert serialize_notes_line(1, notes) == "line 1 notes: 1 1 2 r1 1 1 2"


def test_target_text(memory):
    assert target_text(memory) == "another night is over\nanother day is dawning"


@pytest.mark.parametrize("raw, expected", [
    ("Another night is over,\nanother day is dawning!",
     (["another night is over", "another day is dawning"], True)),
    ("only one line", (["only one line", ""], False)),
    ("", (["", ""], False)),
    ("a\n\nb\nc", (["a", "b"], False)),
    ("Don’t  stop\n\nme now\n", (["don't stop", "me now"], True)),
])
def test_parse_output(raw, expected):
    assert parse_output(raw) == expected


def test_normalize_output_line():
    assert normalize_output_line("  `Tis   the ‘SEASON’ -- 2day! ") == "'tis the 'season' day"


def test_build_prompt_errors(memory):
    with pytest.raises(ValueError):
        build_prompt("chat", ["night"])
    with pytest.raises(ValueError):
        build_prompt("spec", ["night"])
    with pytest.raises(ValueError):
        build_prompt("notes", ["night"])
