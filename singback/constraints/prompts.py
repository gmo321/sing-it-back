"""Prompt templates, target text and output parsing.

All input strings of the fine-tuned prompt kinds ("plain", "spec", "notes") live here
and nowhere else. Every prompt ends with "lyrics:\\n"; lines are joined with "\\n".
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from singback.constraints.spec import CoupletSpec, LineSpec

PROMPT_KINDS = ("plain", "spec", "notes")

_APOSTROPHES = str.maketrans({"`": "'", "’": "'", "‘": "'"})
_NOT_ALLOWED = re.compile(r"[^a-z' ]")
_SPACES = re.compile(r" +")


def fmt_num(x: float) -> str:
    """Format a number for a prompt: 4.0 -> "4", 0.5 -> "0.5"."""
    return f"{x:g}"


def serialize_spec_line(k: int, spec: LineSpec) -> str:
    """Serialize the spec of line k (1 or 2)."""
    text = f"line {k}: {spec.n_syllables} syllables"
    if spec.long_positions:
        text += ", stress at " + " ".join(str(p) for p in spec.long_positions)
    if spec.word_start_positions:
        text += ", word starts at " + " ".join(str(p) for p in spec.word_start_positions)
    return text


def serialize_notes_line(k: int, notes: Sequence[Sequence[float]]) -> str:
    """Serialize the notes ([pitch, duration, rest_before]) of line k (1 or 2)."""
    items: list[str] = []
    for note in notes:
        duration, rest_before = note[1], note[2]
        if rest_before > 0:
            items.append("r" + fmt_num(rest_before))
        items.append(fmt_num(duration))
    return f"line {k} notes: " + " ".join(items)


def build_prompt(kind: str, keywords: Sequence[str], spec: CoupletSpec | None = None,
                 notes: Sequence[Sequence[Sequence[float]]] | None = None) -> str:
    """Build the model input for kind "plain", "spec" or "notes"."""
    if kind not in PROMPT_KINDS:
        raise ValueError(f"unknown prompt kind {kind!r}; expected one of {PROMPT_KINDS}")
    parts = ["keywords: " + ", ".join(keywords)]
    if kind == "spec":
        if spec is None:
            raise ValueError('kind="spec" requires a CoupletSpec')
        parts += [serialize_spec_line(k, line) for k, line in enumerate(spec.lines, start=1)]
    elif kind == "notes":
        if notes is None:
            raise ValueError('kind="notes" requires the two lines\' note lists')
        parts += [serialize_notes_line(k, line) for k, line in enumerate(notes, start=1)]
    parts.append("lyrics:")
    return "\n".join(parts) + "\n"


def target_text(couplet: dict) -> str:
    """Target string; same as split.couplet_text."""
    lines = couplet["lines"]
    return " ".join(lines[0]["words"]) + "\n" + " ".join(lines[1]["words"])


def normalize_output_line(text: str) -> str:
    """Normalize one generated line."""
    text = text.lower().translate(_APOSTROPHES)
    text = _NOT_ALLOWED.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def parse_output(raw: str) -> tuple[list[str], bool]:
    """Split raw model output into ([line1, line2], ok)."""
    pieces = [p for p in (normalize_output_line(s) for s in raw.split("\n")) if p]
    lines = (pieces[:2] + ["", ""])[:2]
    return lines, len(pieces) == 2
