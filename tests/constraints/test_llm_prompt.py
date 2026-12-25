import pytest

from singback.constraints.llm_prompt import (
    FEW_SHOT,
    SYSTEM_MESSAGE,
    build_llm_messages,
    spec_to_english,
)
from singback.constraints.spec import CoupletSpec, LineSpec

KW = ["night", "day"]
SPEC = CoupletSpec((LineSpec(7, (1, 5, 6), ()), LineSpec(7, (1,), ())))
FILLER = LineSpec(3, (), ())


def test_system_message_exact():
    assert SYSTEM_MESSAGE == (
        "You are a songwriter. You write two-line song lyrics that fit a melody: one syllable per note. "
        "Follow the syllable counts exactly. Answer with exactly two lines of lyrics and nothing else."
    )


def test_spec_to_english_worked_example():
    assert spec_to_english(KW, SPEC) == (
        "Write two song lines about: night, day.\n"
        "Line 1 must have exactly 7 syllables, with stressed syllables at positions 1, 5 and 6.\n"
        "Line 2 must have exactly 7 syllables, with a stressed syllable at position 1.\n"
        "Answer with the two lines only."
    )


def _sentence(k, line):
    spec = CoupletSpec((line, FILLER)) if k == 1 else CoupletSpec((FILLER, line))
    return spec_to_english(["x"], spec).split("\n")[k]


@pytest.mark.parametrize("k, line, expected", [
    (1, LineSpec(6, (3, 6), (4,)),
     "Line 1 must have exactly 6 syllables, with stressed syllables at positions 3 and 6, "
     "and a new word must start at position 4."),
    (2, LineSpec(5, (), (3, 5)),
     "Line 2 must have exactly 5 syllables, and a new word must start at positions 3 and 5."),
    (1, LineSpec(4, (), ()), "Line 1 must have exactly 4 syllables."),
    (1, LineSpec(1, (), ()), "Line 1 must have exactly 1 syllable."),
])
def test_line_sentences(k, line, expected):
    assert _sentence(k, line) == expected


def test_few_shot_constants():
    assert len(FEW_SHOT) == 3
    assert [ex["keywords"] for ex in FEW_SHOT] == [["river", "home"], ["fire"], ["summer", "rain"]]
    assert FEW_SHOT[0]["spec"] == CoupletSpec((LineSpec(6, (2, 6), ()), LineSpec(6, (2, 6), ())))
    assert FEW_SHOT[1]["spec"] == CoupletSpec((LineSpec(7, (2, 4, 6), ()), LineSpec(6, (2, 4), (4,))))
    assert FEW_SHOT[2]["spec"] == CoupletSpec((LineSpec(7, (1, 3), (3,)), LineSpec(7, (1, 5, 7), ())))
    assert [ex["lines"] for ex in FEW_SHOT] == [
        ["the river takes me home", "i follow where it flows"],
        ["we danced around the fire", "until the morning came"],
        ["summer rain is falling down", "washing all my tears away"],
    ]


def test_build_llm_messages():
    msgs = build_llm_messages(KW, SPEC)
    assert len(msgs) == 8
    assert [m["role"] for m in msgs] == ["system"] + ["user", "assistant"] * 3 + ["user"]
    assert msgs[0]["content"] == SYSTEM_MESSAGE
    assert msgs[1]["content"] == (
        "Write two song lines about: river, home.\n"
        "Line 1 must have exactly 6 syllables, with stressed syllables at positions 2 and 6.\n"
        "Line 2 must have exactly 6 syllables, with stressed syllables at positions 2 and 6.\n"
        "Answer with the two lines only."
    )
    assert msgs[2]["content"] == "the river takes me home\ni follow where it flows"
    assert msgs[-1]["content"] == spec_to_english(KW, SPEC)
