"""Constraint state machine used inside beam search."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from singback.decode.token_table import EOS, NEWLINE, OTHER, WORD_CONT, WORD_START

if TYPE_CHECKING:
    from singback.constraints.spec import CoupletSpec, LineSpec
    from singback.decode.lexicon import Lexicon
    from singback.text.cmu import WordInfo


@dataclass(frozen=True)
class ConstraintState:
    line: int = 0               # 0 or 1: line being written
    syl: int = 0                # syllables completed in this line
    partial: str = ""           # letters of the unfinished word ("" at a line start)
    violations: int = 0         # R3 stress violations so far
    done: bool = False


@dataclass(frozen=True)
class StepResult:
    state: ConstraintState | None   # None = pruned
    new_violations: int             # R3 violations added by this step
    reason: str                     # "" if allowed, else "R0" | "R1" | "R2" | "R3" | "FORMAT"


def stress_violations(spec: LineSpec, syl: int, info: WordInfo) -> int:
    """R3 violations of a word placed after `syl` syllables.

    The word occupies positions syl+1 ... syl+len(stress). A violation is a long
    position inside the word whose syllable is unstressed (stress 0).
    """
    if info.stress is None:
        raise ValueError(f"word {info.word!r} has no stress pattern (not a lexicon word)")
    long_positions = set(spec.long_positions)
    return sum(
        1
        for offset, stressed in enumerate(info.stress)
        if stressed == 0 and (syl + 1 + offset) in long_positions
    )


def penalty(violations: int, alpha: float) -> float:
    """Score penalty: 0.0, violations * log(alpha), or -inf."""
    if violations == 0:
        return 0.0
    if alpha == 0:
        return -math.inf                     # alpha = 0 forbids violations; the caller prunes
    return violations * math.log(alpha)


def max_word_syllables(spec: LineSpec, syl: int) -> int:
    """Most syllables the next word may have after `syl` syllables.

    The word starts at position syl+1 and may not run past the end of the line, nor
    across the next word-start position (a pause) after syl+1.
    """
    if syl >= spec.n_syllables:
        return 0
    last = spec.n_syllables                  # last position the word may occupy
    for w in spec.word_start_positions:      # sorted ascending
        if w > syl + 1:
            last = min(last, w - 1)
            break
    return last - syl


def check_partial(partial: str, spec: LineSpec, syl: int, lex: Lexicon) -> str:
    """Return "" if the unfinished word can still fit, else "R0", "R1" or "R2"."""
    m = lex.min_syllables(partial)
    if m is None:
        return "R0"                          # no dictionary word starts with these letters
    if m > spec.n_syllables - syl:
        return "R1"                          # too many syllables for the rest of the line
    if m > max_word_syllables(spec, syl):
        return "R2"                          # the word would cross a pause
    return ""


def _pruned(reason: str) -> StepResult:
    return StepResult(None, 0, reason)


def commit_word(state: ConstraintState, spec: CoupletSpec, lex: Lexicon) -> StepResult:
    """Commit the finished word in state.partial (rules R0, R1, R2).

    Checks, in order: nothing to commit (FORMAT); not an allowed word (R0); too many
    syllables for the line (R1); a non-initial syllable would sit on a word-start
    position, i.e. the word would be split by a pause (R2). Otherwise the word's
    syllables and stress violations are added. Does not apply alpha, does not change line.
    """
    if state.partial == "":
        return _pruned("FORMAT")
    info = lex.info(state.partial)
    if info is None:
        return _pruned("R0")
    ls = spec.lines[state.line]
    s = info.n_syllables
    if state.syl + s > ls.n_syllables:
        return _pruned("R1")
    if any(state.syl + 2 <= p <= state.syl + s for p in ls.word_start_positions):
        return _pruned("R2")
    v = stress_violations(ls, state.syl, info)
    new_state = ConstraintState(
        line=state.line,
        syl=state.syl + s,
        partial="",
        violations=state.violations + v,
        done=False,
    )
    return StepResult(new_state, v, "")


def _commit_checked(state: ConstraintState, spec: CoupletSpec, lex: Lexicon, alpha: float) -> StepResult:
    """commit_word, plus the hard stress rule: with alpha == 0 any violation prunes (R3)."""
    c = commit_word(state, spec, lex)
    if c.state is not None and alpha == 0 and c.new_violations > 0:
        return _pruned("R3")
    return c


def advance(state: ConstraintState, kind: int, text: str, spec: CoupletSpec, lex: Lexicon, alpha: float) -> StepResult:
    """Advance the state by one token.

    The output must be: line 1, one newline, line 2, EOS, with exactly
    spec.lines[k].n_syllables syllables in line k. `kind` is a token kind from
    singback.decode.token_table; for WORD_START, `text` is the token without its space.
    """
    if state.done or kind == OTHER:
        return _pruned("FORMAT")
    ls = spec.lines[state.line]

    if kind == WORD_CONT:                         # grow the word in progress
        p = state.partial + text
        r = check_partial(p, ls, state.syl, lex)
        if r:
            return _pruned(r)
        return StepResult(replace(state, partial=p), 0, "")

    if kind == WORD_START:                        # finish the current word, start a new one
        if state.partial == "":
            return _pruned("FORMAT")              # a line's first word has no leading space
        c = _commit_checked(state, spec, lex, alpha)
        if c.state is None:
            return c
        r = check_partial(text, ls, c.state.syl, lex)
        if r:
            return _pruned(r)
        return StepResult(replace(c.state, partial=text), c.new_violations, "")

    if kind == NEWLINE:                           # finish line 1
        if state.line == 1 or state.partial == "":
            return _pruned("FORMAT")
        c = _commit_checked(state, spec, lex, alpha)
        if c.state is None:
            return c
        if c.state.syl != ls.n_syllables:
            return _pruned("R1")
        new_state = ConstraintState(line=1, syl=0, partial="", violations=c.state.violations)
        return StepResult(new_state, c.new_violations, "")

    if kind == EOS:                               # finish line 2 and the output
        if state.line == 0 or state.partial == "":
            return _pruned("FORMAT")
        c = _commit_checked(state, spec, lex, alpha)
        if c.state is None:
            return c
        if c.state.syl != ls.n_syllables:
            return _pruned("R1")
        return StepResult(replace(c.state, done=True), c.new_violations, "")

    return _pruned("FORMAT")                      # unknown kind
