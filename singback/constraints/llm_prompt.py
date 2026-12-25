"""Prompted-LLM messages: English instructions and few-shot examples."""
from __future__ import annotations

from collections.abc import Sequence

from singback.constraints.spec import CoupletSpec, LineSpec

SYSTEM_MESSAGE: str = (
    "You are a songwriter. You write two-line song lyrics that fit a melody: one syllable per note. "
    "Follow the syllable counts exactly. Answer with exactly two lines of lyrics and nothing else."
)

# Keep lyrics as is
FEW_SHOT: list[dict] = [
    {
        "keywords": ["river", "home"],
        "spec": CoupletSpec((LineSpec(6, (2, 6), ()), LineSpec(6, (2, 6), ()))),
        "lines": ["the river takes me home", "i follow where it flows"],
    },
    {
        "keywords": ["fire"],
        "spec": CoupletSpec((LineSpec(7, (2, 4, 6), ()), LineSpec(6, (2, 4), (4,)))),
        "lines": ["we danced around the fire", "until the morning came"],
    },
    {
        "keywords": ["summer", "rain"],
        "spec": CoupletSpec((LineSpec(7, (1, 3), (3,)), LineSpec(7, (1, 5, 7), ()))),
        "lines": ["summer rain is falling down", "washing all my tears away"],
    },
]


def _join_positions(positions: Sequence[int]) -> str:
    """"5"; "1 and 5"; "1, 5 and 6"."""
    items = [str(p) for p in positions]
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def _line_sentence(k: int, spec: LineSpec) -> str:
    n = spec.n_syllables
    text = f"Line {k} must have exactly {n} " + ("syllable" if n == 1 else "syllables")
    long_pos = spec.long_positions
    if long_pos:
        if len(long_pos) == 1:
            text += f", with a stressed syllable at position {long_pos[0]}"
        else:
            text += f", with stressed syllables at positions {_join_positions(long_pos)}"
    starts = spec.word_start_positions
    if starts:
        word = "position" if len(starts) == 1 else "positions"
        text += f", and a new word must start at {word} {_join_positions(starts)}"
    return text + "."


def spec_to_english(keywords: Sequence[str], spec: CoupletSpec) -> str:
    """Describe the keywords and spec in English."""
    return "\n".join([
        f"Write two song lines about: {', '.join(keywords)}.",
        _line_sentence(1, spec.lines[0]),
        _line_sentence(2, spec.lines[1]),
        "Answer with the two lines only.",
    ])


def build_llm_messages(keywords: Sequence[str], spec: CoupletSpec) -> list[dict]:
    """Chat messages (system, few-shot, user) for the prompted LLM."""
    messages = [{"role": "system", "content": SYSTEM_MESSAGE}]
    for example in FEW_SHOT:
        messages.append({"role": "user", "content": spec_to_english(example["keywords"], example["spec"])})
        messages.append({"role": "assistant", "content": "\n".join(example["lines"])})
    messages.append({"role": "user", "content": spec_to_english(keywords, spec)})
    return messages
