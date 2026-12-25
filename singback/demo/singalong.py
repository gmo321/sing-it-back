"""Sing-along page for one couplet: the melody on a staff, a computer voice, karaoke colouring.

CLI: python -m singback.demo.singalong [--couplet-id SONG_ID:LINE_IDX] [--systems all|S,S,... | --system S | --text "A / B"]
     [--default-tab S] [--bpm B] [--voice NAME] [--no-guide] [--no-voice] [--seed N] [--config PATH]
     [--out FILE] [--no-open]

Writes one self-contained HTML file (staff SVG, sung WAVs, JavaScript; works offline) and opens
it in the browser. The page has one tab per system; each tab sings that system's lyric on the
couplet's melody. `gold` is the dataset lyric; every other system is read from
`outputs/<system>_test500/gen.jsonl`. `--systems all` (the default) uses gold plus every
system whose outputs contain the couplet; `--system X` makes a one-tab page; `--text
"line one / line two"` sings your own lyric. Without `--couplet-id` a random test500 couplet
is picked.

The default output is `runs/demo/<song8>_<line_idx>_all.html` (or `_<system>.html` for one
tab). runs/ is git-ignored, which matters because the page contains the (copyrighted) lyrics.
"""
from __future__ import annotations

import argparse
import html
import json
import random
import sys
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from singback.config import cmudict_path, couplets_path, load_config, project_root, runs_dir
from singback.constants import SYSTEMS
from singback.demo.score import (LineAlignment, align, choose_clef, note_times, render_staff_svg)
from singback.demo.voice import SR, sing, to_wav_base64, tones
from singback.preprocessing.load import load_couplets
from singback.text.cmu import CmuDict
from singback.utils import read_jsonl

TEMPLATE = Path(__file__).with_name("singalong.html")


def outputs_gen_path(system: str) -> Path:
    """Path of a system's committed test500 generations."""
    return project_root() / "outputs" / f"{system}_test500" / "gen.jsonl"


def generated_lines(system: str, couplet_id: str) -> list[str]:
    """The two generated lines of `couplet_id` in the system's test500 outputs."""
    path = outputs_gen_path(system)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: no committed test500 outputs for system {system!r}")
    for row in read_jsonl(path):
        if row["couplet_id"] == couplet_id:
            lines = list(row.get("lines") or [])
            return (lines + ["", ""])[:2]
    raise KeyError(f"{couplet_id} is not in {path}; use a test500 couplet ID or --system gold")


def parse_text(text: str) -> list[str]:
    """Split "line one / line two" into two lines."""
    parts = [p.strip() for p in text.split("/")]
    if len(parts) != 2:
        raise ValueError('--text needs exactly two lines separated by "/"')
    return parts


TAB_NAMES = {"gold": "Gold", "text": "Custom"}
# Shown on the Gold tab only: the gold lyric is the real song lyric.
GOLD_NOTICE = ("<b>Original lyric.</b> From the aligned lyrics\u2013melody dataset of Yu, Srivastava and "
               "Canales (2021), built from songs in the Lakh MIDI dataset. The lyric is copyrighted by "
               "its rights holders; shown for research only.")
DEFAULT_TAB = "decoding"


def _badge(line: LineAlignment) -> str:
    ok = line.n_syllables == line.n_notes
    return (f'<span class="badge{"" if ok else " bad"}">{line.n_syllables} syllables / '
            f'{line.n_notes} notes</span>')


def _tab_label(name: str, lines: list[LineAlignment]) -> str:
    """Tab text: the system name, then a check mark if every line fits its notes, else the counts."""
    title = TAB_NAMES.get(name, name.capitalize())
    if all(ln.n_syllables == ln.n_notes for ln in lines):
        return f'{html.escape(title)} <span class="fit">\u2713</span>'
    counts = " ".join(f"{ln.n_syllables}/{ln.n_notes}" for ln in lines)
    return f'{html.escape(title)} <span class="misfit">{counts}</span>'


def resolve_systems(spec: str, couplet_id: str) -> tuple[list[str], list[str]]:
    """Systems for the tabs, in display order, and notes about the ones skipped.

    `spec` is "all" or a comma list. "all" means gold plus every other system in SYSTEMS whose
    `outputs/<system>_test500/gen.jsonl` contains the couplet; a listed system that has no such
    row is skipped with a note too. Gold always comes first.
    """
    wanted = (["gold", *(s for s in SYSTEMS if s != "gold")] if spec.strip() == "all"
              else [s.strip() for s in spec.split(",") if s.strip()])
    unknown = [s for s in wanted if s not in SYSTEMS]
    if unknown:
        raise ValueError(f"unknown system(s) {unknown}; choose from {list(SYSTEMS)} or 'all'")
    kept, notes = [], []
    for s in sorted(dict.fromkeys(wanted), key=lambda x: (x != "gold", wanted.index(x))):
        if s == "gold":
            kept.append(s)
            continue
        try:
            generated_lines(s, couplet_id)
            kept.append(s)
        except (FileNotFoundError, KeyError) as e:
            notes.append(f"skipped {s}: {e}")
    return kept, notes


def build_page(couplet: dict, entries: list[tuple[str, list[LineAlignment]]], bpm: float,
               default: str | None = DEFAULT_TAB, voice: str | None = None, guide: bool = True,
               use_voice: bool = True) -> str:
    """Render the full HTML page as a string, with one tab per `(name, lines)` entry.

    All tabs share the couplet's melody, so the note times, clef and the melody track (soft
    tones at the written pitches and lengths) are computed once. Each tab has its own staff
    colouring (grey unsung notes, red extra syllables), lyric lines with badges, and sung voice.
    The tab named `default` is selected when the page opens (else the first one). The page
    has a Voice and a Melody checkbox and a slider for the melody volume (default 45%);
    `guide=True` (the default) ticks Melody when the page opens; `guide=False` leaves it off. A tab whose voice failed (no TTS engine, or
    `use_voice=False`) plays the melody tones as its main track, with a notice. The Gold tab
    also carries GOLD_NOTICE (the lyric is copyrighted; where the dataset comes from).
    """
    if not entries:
        raise ValueError("build_page needs at least one (name, lines) entry")
    first = entries[0][1]
    times = note_times([line.notes for line in first], bpm)
    flat_times = [t for ts in times for t in ts]
    pitches = [int(p) for line in first for p, _, _ in line.notes]
    clef = choose_clef(pitches)
    melody = tones(first, times, gain=0.5)          # loudest setting; the page slider scales it down
    names = [name for name, _ in entries]
    active = default if default in names else names[0]

    tabs, panels, voice_info = [], [], None
    any_voice = False
    for i, (name, lines) in enumerate(entries):
        samples, info = (sing(lines, times, voice=voice) if use_voice
                         else (None, {"error": "voice turned off (--no-voice)"}))
        has_voice = samples is not None
        any_voice |= has_voice
        if has_voice and voice_info is None:
            voice_info = info
        notice = (f'<div class="notice info">{GOLD_NOTICE}</div>' if name == "gold" else "")
        notice += "" if has_voice else (
            f'<div class="notice">No singing voice: {html.escape(info.get("error", "unknown error"))}. '
            f"Playing the melody as tones instead.</div>")
        st = render_staff_svg(lines, times, clef)
        note_x = [[round(x, 1), round(a, 3), round(b, 3)] for x, (a, b) in zip(st.note_x, flat_times)]
        lyrics = "".join(f'<p class="lyric">{html.escape(line.text) or "<i>(empty)</i>"}{_badge(line)}</p>'
                         for line in lines)
        on = name == active
        key = f' title="key {i + 1}"' if i < 9 else ""
        tabs.append(f'<button class="tab{" active" if on else ""}" data-sys="{html.escape(name)}"{key}>'
                    f"{_tab_label(name, lines)}</button>")
        wav = to_wav_base64(samples if has_voice else melody, SR)
        panels.append(
            f'<div class="panel" data-sys="{html.escape(name)}" data-voice="{int(has_voice)}"'
            f'{"" if on else " hidden"}>{lyrics}{notice}'
            f'<div class="staves"><div class="staffrow">{st.svg}</div></div>'
            f'<audio class="voice" preload="auto" src="data:audio/wav;base64,{wav}"></audio>'
            f'<script type="application/json" class="notex">{json.dumps(note_x)}</script></div>')

    meta_bits = [f"Couplet id: <code>{html.escape(couplet['couplet_id'])}</code>", f"{bpm:g} bpm", f"{clef} clef"]
    if voice_info is not None:
        sh = voice_info.get("shift", 0)
        meta_bits.append(f"voice: {html.escape(voice_info['voice'])}"
                         + (f" (sung {abs(sh) // 12} octave{'s' if abs(sh) > 12 else ''} "
                            f"{'up' if sh > 0 else 'down'})" if sh else ""))
    foot = "".join(f"<li>{item}</li>" for item in (
        # "One syllable per note.",
        # "Grey note with \u2013: no syllable for it (the lyric is too short); the note plays but is not sung.",
        # "Red, struck through: syllables with no note (the lyric is too long); not sung.",
        # "Rests longer than 4 beats are shortened to 4.",
        "Space bar plays and pauses; number keys switch tabs.",))
    page = TEMPLATE.read_text(encoding="utf-8")
    for key, value in {
        "TITLE": "Sing It Back - Demo",
        "META": " · ".join(meta_bits),
        "TABS": "".join(tabs) if len(entries) > 1 else "",
        "TABS_STYLE": "" if len(entries) > 1 else ' style="display:none"',
        "PANELS": "".join(panels), "FOOT": foot,
        "MELODY_WAV": to_wav_base64(melody if any_voice else melody[:1] * 0, SR),
        "MIX_STYLE": "" if any_voice else ' style="display:none"',
        "MELODY_CHECKED": " checked" if guide else "",
    }.items():
        page = page.replace("{{" + key + "}}", value)
    return page


def default_out(couplet_id: str, system: str, cfg: dict) -> Path:
    """Default page path: runs/demo/<first 8 chars of song_id>_<line_idx>_<system>.html.

    `system` is "all" for a multi-tab page.
    """
    song, _, idx = couplet_id.partition(":")
    return runs_dir(cfg) / "demo" / f"{song[:8]}_{idx}_{system}.html"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--couplet-id", help="<song_id>:<line_idx>; default: a random test500 couplet")
    ap.add_argument("--systems", default="all",
                    help='tabs: "all" (gold + every system with test500 outputs for the couplet, the '
                         'default) or a comma list such as gold,plain,both')
    ap.add_argument("--system", choices=SYSTEMS, help="a one-tab page for this system (overrides --systems)")
    ap.add_argument("--default-tab", default=DEFAULT_TAB,
                    help=f"tab selected when the page opens (default {DEFAULT_TAB}; else the first tab)")
    ap.add_argument("--text", help='your own lyric: "line one / line two" (one "Custom" tab; overrides --systems)')
    ap.add_argument("--bpm", type=float, default=100.0, help="tempo in beats per minute (default 100)")
    ap.add_argument("--voice", help="part of a TTS voice name, e.g. Zira or David (default: chosen by range)")
    ap.add_argument("--no-guide", action="store_true",
                    help="start with the melody tones switched off (default: on)")
    ap.add_argument("--no-voice", action="store_true", help="skip the voice and play tones only")
    ap.add_argument("--seed", type=int, default=None, help="seed for the random couplet")
    ap.add_argument("--config", default=None, help="config file (default configs/default.yaml)")
    ap.add_argument("--out", type=Path, default=None, help="output HTML path")
    ap.add_argument("--no-open", action="store_true", help="do not open the page in the browser")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    couplets = load_couplets(couplets_path(cfg))
    if args.couplet_id is None:
        pool = [c for c in couplets if c["subset"] == "test500"]
        couplet = random.Random(args.seed).choice(pool)
        print(f"picked couplet {couplet['couplet_id']}")
    else:
        found = [c for c in couplets if c["couplet_id"] == args.couplet_id]
        if not found:
            print(f"error: no couplet {args.couplet_id!r} in {couplets_path(cfg)}", file=sys.stderr)
            return 2
        couplet = found[0]

    cid = couplet["couplet_id"]
    try:
        if args.text:
            texts = {"text": parse_text(args.text)}
        else:
            systems, notes = resolve_systems(args.system or args.systems, cid)
            for note in notes:
                print(note)
            if not systems:
                print("error: no system has a lyric for this couplet", file=sys.stderr)
                return 2
            texts = {s: (None if s == "gold" else generated_lines(s, cid)) for s in systems}
    except (FileNotFoundError, KeyError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    cmu = CmuDict(cmudict_path(cfg))
    entries = [(name, align(couplet, cmu, text)) for name, text in texts.items()]
    page = build_page(couplet, entries, args.bpm, default=args.default_tab, voice=args.voice,
                      guide=not args.no_guide, use_voice=not args.no_voice)
    out = args.out or default_out(cid, entries[0][0] if len(entries) == 1 else "all", cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out}")
    if not args.no_open:
        webbrowser.open(out.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
