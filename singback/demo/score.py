"""Lyric-to-note alignment, note timing and the staff drawing of the sing-along page.

Pure Python (no dependencies beyond the package). A note is `[pitch, duration, rest_before]`
with an int MIDI pitch and floats in beats. One syllable goes on one note: syllable i of a
line is sung on note i. A line whose syllable count differs from its note count keeps that
rule: leftover notes are not sung (only their tone plays) and are marked with a grey dash, and
extra syllables are shown after the line and not sung.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from statistics import median

from singback.text.syllabify import analyze_gold_line, analyze_line

# Written note values in beats (quarter note = 1), longest first, for split_duration.
NOTE_VALUES = (4.0, 3.0, 2.0, 1.5, 1.0, 0.75, 0.5, 0.375, 0.25, 0.125)
MAX_REST_BEATS = 4.0      # longer rests are drawn and played as 4 beats, labelled with the true length
LINE_GAP_BEATS = 1.0      # minimum silence between the two lines
LEAD_IN_S = 0.4           # silence before the first note
UNSUNG_MARK = "\u2013"    # shown under notes that have no syllable (they are played, not sung)

_VOWELS = set("aeiouy")
# Pitch class -> (letter index C=0..B=6, sharp?)
_SPELLING = [(0, False), (0, True), (1, False), (1, True), (2, False), (3, False),
             (3, True), (4, False), (4, True), (5, False), (5, True), (6, False)]
_BOTTOM_LINE = {"treble": 4 * 7 + 2, "bass": 2 * 7 + 4}   # diatonic number of E4 / G2


# --------------------------------------------------------------------------- #
# Alignment
# --------------------------------------------------------------------------- #
@dataclass
class LineAlignment:
    """One lyric line laid on one melody line.

    `syllables[k]` is the display text of syllable k ("an-", "oth-", "er"), `word_of[k]` the
    index into `words` of its word. Notes 0..n_sung-1 carry syllables 0..n_sung-1.
    """
    words: list[str]
    syllables: list[str]
    word_of: list[int]
    notes: list[list[float]]
    text: str = ""

    @property
    def n_notes(self) -> int:
        return len(self.notes)

    @property
    def n_syllables(self) -> int:
        return len(self.syllables)

    @property
    def n_sung(self) -> int:
        """Number of notes that carry a syllable."""
        return min(self.n_notes, self.n_syllables)


def chunk_word(word: str, n: int) -> list[str]:
    """Cut `word` into `n` non-empty display pieces that join back to `word`.

    Display only: the project knows syllable counts, not where to cut the letters. Cut
    before a consonant that is followed by a vowel letter and preceded somewhere by a vowel,
    except before a final "e"/"es"; if there are more such cut points than needed, keep the
    ones closest to equal-length pieces; if there are too few, cut into equal-length pieces.
    When `n` exceeds the number of letters, the last pieces are "~".
    """
    if n <= 1 or not word:
        return [word] if n >= 1 else []
    if n > len(word):
        return list(word) + ["~"] * (n - len(word))
    cuts = [i for i in range(1, len(word) - 1)
            if word[i] not in _VOWELS and word[i + 1] in _VOWELS
            and any(ch in _VOWELS for ch in word[:i])
            and word[i + 1:] not in ("e", "es")]          # silent final e: "a-lone", not "alo-ne"
    if len(cuts) >= n - 1:
        chosen: list[int] = []
        for k in range(1, n):
            target = k * len(word) / n
            best = min((c for c in cuts if c not in chosen and all(c > x for x in chosen)),
                       key=lambda c: abs(c - target), default=None)
            if best is None:
                break
            chosen.append(best)
        if len(chosen) == n - 1:
            bounds = [0, *chosen, len(word)]
            return [word[a:b] for a, b in zip(bounds, bounds[1:])]
    size, extra = divmod(len(word), n)
    pieces, pos = [], 0
    for k in range(n):
        step = size + (1 if k < extra else 0)
        pieces.append(word[pos:pos + step])
        pos += step
    return pieces


def _line_from_analysis(analysis, notes: list[list[float]], text: str) -> LineAlignment:
    words, syllables, word_of = [], [], []
    for wi, info in enumerate(analysis.words):
        words.append(info.word)
        pieces = chunk_word(info.word, info.n_syllables)
        for k, piece in enumerate(pieces):
            syllables.append(piece + ("-" if k < len(pieces) - 1 else ""))
            word_of.append(wi)
    return LineAlignment(words, syllables, word_of, [list(n) for n in notes], text)


def align(couplet: dict, cmu, lines_text: list[str] | None = None) -> list[LineAlignment]:
    """Align two lyric lines with the couplet's two melody lines.

    `lines_text=None` uses the gold lyric (its `syllables_per_word` picks the pronunciation,
    as in evaluation); otherwise each string is analysed with `analyze_line` (first CMUdict
    pronunciation, heuristic count for unknown words), like the generated outputs.
    """
    out = []
    for i, line in enumerate(couplet["lines"]):
        if lines_text is None:
            an = analyze_gold_line(line, cmu)
            text = " ".join(line["words"])
        else:
            text = lines_text[i] if i < len(lines_text) else ""
            an = analyze_line(text, cmu)
        out.append(_line_from_analysis(an, line["notes"], text))
    return out


# --------------------------------------------------------------------------- #
# Timing
# --------------------------------------------------------------------------- #
def note_times(lines_notes: list[list[list[float]]], bpm: float) -> list[list[tuple[float, float]]]:
    """Start and end time in seconds of every note, per line.

    One beat lasts 60/bpm seconds. Playback starts after LEAD_IN_S. A note's `rest_before`
    is silence before it, capped at MAX_REST_BEATS; the first note of line 1 ignores its
    rest; the second line starts at least LINE_GAP_BEATS after the first one ends.
    """
    beat = 60.0 / bpm
    t = LEAD_IN_S
    out = []
    for li, notes in enumerate(lines_notes):
        times = []
        for ni, (_, dur, rest) in enumerate(notes):
            r = min(rest, MAX_REST_BEATS)
            if ni == 0:
                r = 0.0 if li == 0 else max(r, LINE_GAP_BEATS)
            t += r * beat
            times.append((t, t + dur * beat))
            t += dur * beat
        out.append(times)
    return out


# --------------------------------------------------------------------------- #
# Notation
# --------------------------------------------------------------------------- #
def split_duration(beats: float) -> list[float]:
    """Break a length in beats into tied written values from NOTE_VALUES, longest first.

    Greedy. A remainder shorter than the smallest value (1/32 note) is dropped, so the
    written values sum to `beats` rounded down to 1/32; a length under 1/32 gives [0.125].
    """
    out, left = [], beats
    for v in NOTE_VALUES:
        while left >= v - 1e-9:
            out.append(v)
            left -= v
    return out or [NOTE_VALUES[-1]]


def choose_clef(pitches: list[int]) -> str:
    """Treble when the median pitch is middle C (60) or above, else bass."""
    return "treble" if pitches and median(pitches) >= 60 else "bass"


def staff_position(pitch: int, clef: str) -> tuple[int, bool]:
    """Staff step of a pitch (0 = bottom line, 1 = first space, ..., 8 = top line) and whether it needs a sharp.

    Black keys are spelled as sharps (C#, not Db).
    """
    letter, sharp = _SPELLING[pitch % 12]
    diatonic = (pitch // 12 - 1) * 7 + letter
    return diatonic - _BOTTOM_LINE[clef], sharp


# Layout constants (pixels).
_S = 10                 # distance between staff lines
_HALF = _S / 2
_STEM = 34
_LEFT = 70              # room for the clef
_SCALE = 1.5            # display size relative to the drawing units
_CHAR_W = 9.8           # estimated width of one lyric character (17.5 px font), for spacing
_TEXT_GAP = 8           # minimum gap between neighbouring lyric texts


def _text_width(text: str) -> float:
    """Estimated drawn width of a lyric text."""
    return _CHAR_W * len(text)


def _flags(value: float) -> int:
    base = value / 1.5 if value in (0.375, 0.75, 1.5, 3.0) else value
    return {0.5: 1, 0.25: 2, 0.125: 3}.get(base, 0)


def _dotted(value: float) -> bool:
    return value in (0.375, 0.75, 1.5, 3.0)


def _width(value: float) -> float:
    return 26 + 22 * value ** 0.5


def _rest_svg(x: float, value: float, y_of) -> str:
    """One rest symbol of written `value` at x."""
    mid = y_of(4)
    if value >= 4:
        return f'<rect x="{x - 6:.1f}" y="{y_of(6):.1f}" width="12" height="{_HALF:.1f}" class="rest"/>'
    if value >= 2:
        s = f'<rect x="{x - 6:.1f}" y="{y_of(4) - _HALF:.1f}" width="12" height="{_HALF:.1f}" class="rest"/>'
        return s + (f'<circle cx="{x + 10:.1f}" cy="{y_of(5):.1f}" r="1.8" class="rest"/>' if value == 3 else "")
    glyph = {1.0: "\U0001D13D", 1.5: "\U0001D13D", 0.5: "\U0001D13E", 0.75: "\U0001D13E"}.get(value, "\U0001D13F")
    s = f'<text x="{x:.1f}" y="{mid + 2:.1f}" class="restglyph">{glyph}</text>'
    return s + (f'<circle cx="{x + 10:.1f}" cy="{y_of(5):.1f}" r="1.8" class="rest"/>' if _dotted(value) else "")


def _head_svg(x: float, step: int, value: float, y_of, sharp: bool) -> list[str]:
    """SVG parts of one written note at x: head, accidental, stem, flags, dot and ledger lines.

    Heads: a whole note (value 4) is a wide, untilted filled oval (class `head whole`) with a
    narrow hole tilted clockwise (class `hole`, background-coloured); a half note (2 or 3) is
    a tilted hollow oval (`head hollow`); shorter values are a tilted filled oval (`head`).
    """
    y = y_of(step)
    parts = []
    if value >= 4:
        parts.append(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="7.0" ry="5.0" class="head whole"/>')
        parts.append(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="2.9" ry="4.4" transform="rotate(18 {x:.1f} {y:.1f})" '
                     f'class="hole"/>')
    else:
        hollow = value >= 2
        parts.append(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="6.2" ry="4.4" transform="rotate(-20 {x:.1f} {y:.1f})" '
                     f'class="head{" hollow" if hollow else ""}"/>')
    if sharp:
        parts.append(f'<text x="{x - 17:.1f}" y="{y + 4.5:.1f}" class="acc">♯</text>')
    if value < 4:
        up = step < 4
        if up:
            sx, y1, y2 = x + 5.6, y - 1, y - _STEM
        else:
            sx, y1, y2 = x - 5.6, y + 1, y + _STEM
        parts.append(f'<line x1="{sx:.1f}" y1="{y1:.1f}" x2="{sx:.1f}" y2="{y2:.1f}" class="stem"/>')
        for f in range(_flags(value)):
            fy = y2 + (f * 7 if up else -f * 7)
            d = (f"M{sx:.1f},{fy:.1f} c 2,7 10,9 9,19 c 0,-6 -4,-10 -9,-12" if up
                 else f"M{sx:.1f},{fy:.1f} c 2,-7 10,-9 9,-19 c 0,6 -4,10 -9,12")
            parts.append(f'<path d="{d}" class="flag"/>')
    if _dotted(value):
        dy = y - _HALF if step % 2 == 0 else y
        parts.append(f'<circle cx="{x + 11:.1f}" cy="{dy:.1f}" r="1.9" class="dot"/>')
    for ls in range(-2, step - 1, -2):
        parts.append(f'<line x1="{x - 10:.1f}" y1="{y_of(ls):.1f}" x2="{x + 10:.1f}" y2="{y_of(ls):.1f}" class="ledger"/>')
    for ls in range(10, step + 1, 2):
        parts.append(f'<line x1="{x - 10:.1f}" y1="{y_of(ls):.1f}" x2="{x + 10:.1f}" y2="{y_of(ls):.1f}" class="ledger"/>')
    return parts


@dataclass
class StaffSvg:
    """The SVG markup of one staff and the x position of each note, for the playhead."""
    svg: str
    note_x: list[float] = field(default_factory=list)


def render_staff_svg(lines: list[LineAlignment], times: list[list[tuple[float, float]]], clef: str) -> StaffSvg:
    """Draw the whole couplet on one continuous five-line staff, with the syllables underneath.

    No bar lines and no time signature. The two lyric lines follow each other on the same
    staff: between them come the rests of the line gap (the second line's `rest_before`, at
    least LINE_GAP_BEATS, as in note_times) and a breath mark. Each note is split into tied
    written values (split_duration); inside a line a `rest_before` of 1 beat or more is drawn
    as rests (shorter rests are stored as 0 in the data). Rests are capped at MAX_REST_BEATS,
    with the true length written above. Every note group (`g.note`) and syllable (`text.syl`)
    carries `data-start`/`data-end` in seconds and `data-line`/`data-i`; notes without a
    syllable are class `nosyl` with a grey UNSUNG_MARK, and extra syllables of a line are class
    `extra` after its last note, without times. Notes are spaced so that no two lyric texts
    overlap (widths estimated from the character count). `note_x` lists every note in
    couplet order.
    """
    steps = [[staff_position(int(p), clef) for p, _, _ in line.notes] for line in lines]
    flat = [s for line in steps for s, _ in line]
    lo = min([0, *flat]) - 7      # stems below
    hi = max([8, *flat]) + 7      # stems above
    top_pad = 14
    staff_top = top_pad + (hi - 8) * _HALF
    lyric_y = top_pad + (hi - lo) * _HALF + 22
    height = lyric_y + 14

    def y_of(step: int) -> float:
        return staff_top + (8 - step) * _HALF

    body: list[str] = []
    note_x: list[float] = []
    x = _LEFT
    text_right = 0.0        # right edge of the last lyric text drawn, so texts never overlap

    def rests(beats: float) -> None:
        nonlocal x
        shown = min(beats, MAX_REST_BEATS)
        for v in split_duration(shown):
            body.append(_rest_svg(x + 6, v, y_of))
            x += _width(v)
        if beats > MAX_REST_BEATS:
            body.append(f'<text x="{x - 30:.1f}" y="{staff_top - 6:.1f}" class="restlabel">{beats:g} beats</text>')

    for li, (line, line_steps, line_times) in enumerate(zip(lines, steps, times)):
        for ni, ((pitch, dur, rest), (step, sharp), (t0, t1)) in enumerate(zip(line.notes, line_steps, line_times)):
            if ni == 0 and li > 0:
                body.append(f'<text x="{x - 4:.1f}" y="{staff_top - 4:.1f}" class="breath">,</text>')
                x += 8
                rests(max(rest, LINE_GAP_BEATS))
            elif ni > 0 and rest >= 1.0:
                rests(rest)
            pieces = split_duration(dur)
            sung = ni < line.n_sung
            syl = line.syllables[ni] if sung else UNSUNG_MARK
            # leave room for this syllable, centred under its note, after the previous text
            first_head = x + (14 if sharp else 0) + 8
            x += max(0.0, text_right + _TEXT_GAP + _text_width(syl) / 2 - first_head)
            cls = "note" if sung else "note nosyl"
            g = [f'<g class="{cls}" data-start="{t0:.3f}" data-end="{t1:.3f}" data-line="{li}" data-i="{ni}">']
            head_x = []
            x += 14 if sharp else 0
            for v in pieces:
                head_x.append(x + 8)
                g.extend(_head_svg(x + 8, step, v, y_of, sharp and not head_x[:-1]))
                x += _width(v)
            for a, b in zip(head_x, head_x[1:]):          # ties
                y = y_of(step) + (7 if step < 4 else -7)
                bend = 6 if step < 4 else -6
                g.append(f'<path d="M{a + 4:.1f},{y:.1f} Q{(a + b) / 2:.1f},{y + bend:.1f} {b - 4:.1f},{y:.1f}" class="tie"/>')
            g.append("</g>")
            body.extend(g)
            note_x.append(head_x[0])
            text_right = head_x[0] + _text_width(syl) / 2
            body.append(f'<text x="{head_x[0]:.1f}" y="{lyric_y:.1f}" class="syl{"" if sung else " nosyl"}" '
                        f'data-start="{t0:.3f}" data-end="{t1:.3f}" data-line="{li}" data-i="{ni}">'
                        f'{html.escape(syl)}</text>')
        if line.n_syllables > line.n_notes:
            extra = " ".join(line.syllables[line.n_notes:]).replace("- ", "-")
            ex = max(x, text_right) + _TEXT_GAP + 4
            body.append(f'<text x="{ex:.1f}" y="{lyric_y:.1f}" class="syl extra" text-anchor="start">'
                        f'{html.escape(extra)}</text>')
            text_right = ex + _text_width(extra)
            x = text_right + _TEXT_GAP
    width = max(x, text_right) + 24
    staff_lines = "".join(
        f'<line x1="10" y1="{y_of(s):.1f}" x2="{width - 10:.1f}" y2="{y_of(s):.1f}" class="staffline"/>'
        for s in (0, 2, 4, 6, 8))
    clef_svg = (f'<text x="12" y="{y_of(2) + 15:.1f}" class="clef">\U0001D11E</text>' if clef == "treble"
                else f'<text x="14" y="{y_of(6) + 10:.1f}" class="clef bass">\U0001D122</text>')
    playhead = f'<line class="playhead" x1="0" x2="0" y1="{y_of(10):.1f}" y2="{y_of(-2):.1f}"/>'
    svg = (f'<svg class="staff" width="{width * _SCALE:.0f}" height="{height * _SCALE:.0f}" '
           f'viewBox="0 0 {width:.0f} {height:.0f}" xmlns="http://www.w3.org/2000/svg">'
           f'{staff_lines}{clef_svg}{"".join(body)}{playhead}</svg>')
    return StaffSvg(svg, note_x)
