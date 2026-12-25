"""Tests for the sing-along demo (singback/demo/score.py, voice.py, singalong.py)."""
from __future__ import annotations

import base64
import importlib.util
import re

import numpy as np
import pytest

from singback.demo.score import (align, choose_clef, chunk_word, note_times, render_staff_svg,
                                 split_duration, staff_position)
from singback.demo.singalong import build_page, default_out, main, parse_text, resolve_systems
from singback.demo.voice import octave_shift, to_wav_base64, tones
from singback.text.cmu import CmuDict


@pytest.fixture
def cmu(tiny_cmu_path):
    return CmuDict(tiny_cmu_path)


@pytest.mark.parametrize("beats, values", [
    (4.0, [4.0]), (5.0, [4.0, 1.0]), (3.0, [3.0]), (0.75, [0.75]), (2.5, [2.0, 0.5]),
    (16.0, [4.0] * 4), (6.5, [4.0, 2.0, 0.5]), (0.25, [0.25]), (0.05, [0.125]),
])
def test_split_duration(beats, values):
    assert split_duration(beats) == values


@pytest.mark.parametrize("pitch, clef, step, sharp", [
    (64, "treble", 0, False),     # E4 bottom line
    (60, "treble", -2, False),    # C4 one ledger line below
    (66, "treble", 1, True),      # F#4 first space
    (77, "treble", 8, False),     # F5 top line
    (43, "bass", 0, False),       # G2 bottom line
    (60, "bass", 10, False),      # C4 one ledger line above
    (57, "bass", 8, False),       # A3 top line
])
def test_staff_position(pitch, clef, step, sharp):
    assert staff_position(pitch, clef) == (step, sharp)


def test_choose_clef():
    assert choose_clef([60, 64, 67]) == "treble"
    assert choose_clef([48, 50, 59]) == "bass"


def test_chunk_word():
    pieces = chunk_word("another", 3)
    assert len(pieces) == 3 and all(pieces) and "".join(pieces) == "another"
    assert chunk_word("night", 1) == ["night"]
    assert chunk_word("alone", 2) == ["a", "lone"]
    assert "".join(chunk_word("beautiful", 3)) == "beautiful"
    assert chunk_word("hmm", 2) == ["hm", "m"]          # no vowel: equal pieces
    assert chunk_word("ok", 3) == ["o", "k", "~"]


def test_align_gold_memory(memory, cmu):
    lines = align(memory, cmu)
    assert [ln.n_syllables for ln in lines] == [7, 7]
    assert [ln.n_sung for ln in lines] == [7, 7]
    assert lines[0].syllables[-2:] == ["o-", "ver"]
    assert lines[0].syllables[0].endswith("-")           # first piece of "another"
    assert lines[0].word_of == [0, 0, 0, 1, 2, 3, 3]


def test_align_mismatch(memory, cmu):
    lines = align(memory, cmu, ["night is over", "another day is dawning again"])
    short, long_ = lines
    assert short.n_syllables == 4 and short.n_sung == 4 and short.n_notes == 7
    assert long_.n_syllables == 9 and long_.n_sung == 7


def test_note_times_memory(memory):
    times = note_times([ln["notes"] for ln in memory["lines"]], bpm=100)
    flat = [t for line in times for t in line]
    assert all(a < b for a, b in flat)
    assert all(b <= c + 1e-9 for (_, b), (c, _) in zip(flat, flat[1:]))
    # 12.5 beats, a 1-beat gap, 20 beats, 0.6 s per beat, 0.4 s lead-in
    assert times[1][-1][1] == pytest.approx(0.4 + 33.5 * 0.6)
    assert times[1][0][0] - times[0][-1][1] == pytest.approx(0.6)


def test_note_times_rest_cap():
    times = note_times([[[60, 1.0, 0.0], [62, 1.0, 32.0]]], bpm=60)
    assert times[0][1][0] - times[0][0][1] == pytest.approx(4.0)


def test_staff_svg_memory(memory, cmu):
    lines = align(memory, cmu)
    times = note_times([ln.notes for ln in lines], 100)
    st = render_staff_svg(lines, times, "treble")
    svg = st.svg
    assert svg.count("<svg") == 1                           # one continuous staff for the couplet
    syl = re.findall(r'class="syl[^"]*" data-start="([\d.]+)" data-end="([\d.]+)"', svg)
    assert len(syl) == 14
    assert all(float(a) < float(b) for a, b in syl)
    assert len(re.findall(r'<g class="note"', svg)) == 14
    assert svg.count('<line x1="10"') == 5                  # 5 staff lines
    assert 'class="tie"' not in svg                         # memory needs no ties
    assert svg.count('class="breath"') == 1                 # one breath mark between the lines
    assert len(st.note_x) == 14 and st.note_x == sorted(st.note_x)
    # line 2 starts after the line-gap rest: its first note is right of line 1's last
    assert 'data-line="1" data-i="0"' in svg


def test_staff_svg_mismatch_and_rests(tiny_couplets, cmu):
    pause = next(c for c in tiny_couplets if c["couplet_id"] == "fixpause:0")
    lines = align(pause, cmu, ["the light", "we walk into the sun and the moon"])
    times = note_times([ln.notes for ln in lines], 100)
    svg = render_staff_svg(lines, times, "treble").svg
    assert svg.count('class="note nosyl"') == lines[0].n_notes - 2
    assert 'class="syl extra"' in svg and "moon" in svg
    assert svg.count("restglyph") >= 2                      # 1-beat rest in line 1, line-gap rest


def test_tones_and_wav(memory, cmu):
    lines = align(memory, cmu)
    times = note_times([ln.notes for ln in lines], 100)
    x = tones(lines, times)
    assert x.dtype == np.float32 and len(x) > 20 * 22050 and np.max(np.abs(x)) <= 1.0
    raw = base64.b64decode(to_wav_base64(x))
    assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"


def test_octave_shift():
    assert octave_shift([72, 74, 76], 67) == -12
    assert octave_shift([48, 50, 52], 67) == 12
    assert octave_shift([], 60) == 0


def test_parse_text():
    assert parse_text("a b / c d") == ["a b", "c d"]
    with pytest.raises(ValueError):
        parse_text("only one line")


def test_build_page_without_voice(memory, cmu):
    page = build_page(memory, [("gold", align(memory, cmu))], 100, use_voice=False)
    assert "{{" not in page
    assert "data:audio/wav;base64," in page
    assert "fixmemory:28" in page and "No singing voice" in page
    assert page.count('class="staffrow"') == 1
    assert 'class="tabs" style="display:none"' in page      # one entry: no tab bar


def test_default_out():
    cfg = {"paths": {"data_dir": "data", "runs_dir": "runs"}}
    p = default_out("0123456789abcdef:24", "both", cfg)
    assert p.parent.name == "demo" and p.name == "01234567_24_both.html"


def test_main_unknown_id(tmp_path, tiny_couplets, monkeypatch):
    (tmp_path / "processed").mkdir()
    src = "\n".join(__import__("json").dumps(c) for c in tiny_couplets)
    (tmp_path / "processed" / "couplets.jsonl").write_text(src, encoding="utf-8")
    monkeypatch.setenv("SINGBACK_DATA_DIR", str(tmp_path))
    assert main(["--couplet-id", "nope:0", "--no-open"]) == 2


_HAVE_VOICE = all(importlib.util.find_spec(m) for m in ("pyttsx3", "parselmouth"))


@pytest.mark.skipif(not _HAVE_VOICE, reason="pyttsx3 / praat-parselmouth not installed")
def test_sing_memory(memory, cmu):
    from singback.demo.voice import sing
    lines = align(memory, cmu)
    times = note_times([ln.notes for ln in lines], 100)
    x, info = sing(lines, times)
    if x is None:
        pytest.skip(f"no TTS engine here: {info.get('error')}")
    assert len(x) == pytest.approx((times[1][-1][1] + 0.5) * 22050, abs=2)
    # sound during the first note, silence in the lead-in
    a, b = (int(t * 22050) for t in times[0][0])
    assert np.max(np.abs(x[a:b])) > 0.05
    assert np.max(np.abs(x[: int(0.3 * 22050)])) < 1e-3


def test_build_page_has_melody_toggle(memory, cmu, monkeypatch):
    import singback.demo.singalong as sa
    fake = lambda lines, times, voice=None: (np.zeros(22050 * 22, dtype=np.float32), {"voice": "Test", "shift": 0})
    monkeypatch.setattr(sa, "sing", fake)
    page = build_page(memory, [("gold", align(memory, cmu))], 100)   # Melody is on by default
    assert 'id="melodyOn" checked' in page and 'id="voiceOn" checked' in page
    assert 'class="mix" style="display:none"' not in page
    melody_src = re.search(r'id="melody" preload="auto" src="data:audio/wav;base64,([^"]+)"', page).group(1)
    assert len(melody_src) > 10000                          # a real melody track, not the silent stub
    off = build_page(memory, [("gold", align(memory, cmu))], 100, guide=False)
    assert 'id="melodyOn" checked' not in off


@pytest.mark.skipif(not _HAVE_VOICE, reason="pyttsx3 / praat-parselmouth not installed")
def test_sing_holds_long_notes(memory, cmu):
    """Long notes (up to 4 beats = 2.4 s here) are held to their end, not cut off.

    Praat's overlap-add stretches at most ~3x per pass; a single pass used to leave the end
    of long notes silent.
    """
    from singback.demo.voice import sing
    lines = align(memory, cmu)
    times = note_times([ln.notes for ln in lines], 100)
    x, info = sing(lines, times)
    if x is None:
        pytest.skip(f"no TTS engine here: {info.get('error')}")
    for line, ts in zip(lines, times):
        for (_, dur, _), (t0, t1) in zip(line.notes, ts):
            tail = x[int((t1 - 0.25 * (t1 - t0)) * 22050):int((t1 - 0.03) * 22050)]
            assert np.max(np.abs(tail)) > 0.02, f"silent end of a {dur}-beat note at {t0:.2f}s"


def _fake_sing(monkeypatch):
    import singback.demo.singalong as sa
    fake = lambda lines, times, voice=None: (np.zeros(22050 * 22, dtype=np.float32), {"voice": "Test", "shift": 0})
    monkeypatch.setattr(sa, "sing", fake)


def test_build_page_tabs(memory, cmu, monkeypatch):
    _fake_sing(monkeypatch)
    entries = [("gold", align(memory, cmu)),
               ("plain", align(memory, cmu, ["night is over", "another day is dawning again"])),
               ("decoding", align(memory, cmu, ["another night is over", "another day is dawning"]))]
    page = build_page(memory, entries, 100)
    assert "{{" not in page
    assert page.count('<div class="panel"') == 3
    assert page.count('<audio class="voice"') == 3 and page.count('id="melody"') == 1
    assert re.search(r'<div class="panel" data-sys="decoding" data-voice="1">', page)        # shown
    assert re.search(r'<div class="panel" data-sys="gold" data-voice="1" hidden>', page)     # hidden
    assert 'class="tab active" data-sys="decoding"' in page
    tabs = dict(re.findall(r'data-sys="(\w+)" title="key \d">(.*?)</button>', page))
    assert "\u2713" in tabs["gold"] and "\u2713" in tabs["decoding"]
    assert "4/7 9/7" in tabs["plain"]
    assert page.count('class="notex"') == 3


def test_build_page_default_tab_fallback(memory, cmu, monkeypatch):
    _fake_sing(monkeypatch)
    entries = [("gold", align(memory, cmu)), ("plain", align(memory, cmu))]
    page = build_page(memory, entries, 100)                 # no decoding tab: the first is active
    assert 'class="tab active" data-sys="gold"' in page
    assert 'class="tab active" data-sys="plain"' not in page
    page = build_page(memory, entries, 100, default="plain")
    assert 'class="tab active" data-sys="plain"' in page


def test_resolve_systems(monkeypatch, tmp_path):
    import json
    import singback.demo.singalong as sa
    for s, ids in {"plain": ["a:0"], "decoding": ["a:0", "b:1"], "both": ["b:1"]}.items():
        d = tmp_path / f"{s}_test500"
        d.mkdir()
        rows = [json.dumps({"couplet_id": i, "lines": ["x", "y"]}) for i in ids]
        (d / "gen.jsonl").write_text("\n".join(rows), encoding="utf-8")
    monkeypatch.setattr(sa, "outputs_gen_path", lambda s: tmp_path / f"{s}_test500" / "gen.jsonl")
    kept, notes = resolve_systems("all", "a:0")
    assert kept == ["gold", "plain", "decoding"]            # gold first, then SYSTEMS order
    assert len(notes) == 4                                  # training, both, notes, prompted skipped
    kept, notes = resolve_systems("both, gold", "b:1")
    assert kept == ["gold", "both"] and notes == []
    with pytest.raises(ValueError):
        resolve_systems("gold,nonsense", "a:0")


def test_default_out_all():
    cfg = {"paths": {"data_dir": "data", "runs_dir": "runs"}}
    assert default_out("0123456789abcdef:24", "all", cfg).name == "01234567_24_all.html"


def test_staff_svg_lyrics_never_overlap(tiny_couplets, cmu):
    """Lyric texts (sung, grey dashes and red extra syllables) do not run into each other,
    even on short notes (the extra syllables used to be drawn over the last sung one)."""
    from singback.demo.score import _TEXT_GAP, _text_width
    sixteenths = {"couplet_id": "x:0", "lines": [
        {"words": ["a"], "syllables_per_word": [1], "notes": [[60, 0.25, 0.0]] * 6},
        {"words": ["a"], "syllables_per_word": [1], "notes": [[62, 0.25, 0.0]] * 4}]}
    for lyric in (["beautiful forever beautiful forever", "another dancing golden"],
                  ["night", "beautiful forever beautiful"]):
        lines = align(sixteenths, cmu, lyric)
        times = note_times([ln.notes for ln in lines], 100)
        svg = render_staff_svg(lines, times, "treble").svg
        spans = []
        for x, cls, anchor, text in re.findall(
                r'<text x="([\d.]+)" y="[\d.]+" class="(syl[^"]*)"( text-anchor="start")?[^>]*>([^<]*)</text>', svg):
            w = _text_width(text)
            left = float(x) if anchor else float(x) - w / 2
            spans.append((left, left + w, text))
        spans.sort()
        assert any("extra" in c for c in re.findall(r'class="(syl[^"]*)"', svg))
        for (l1, r1, t1), (l2, r2, t2) in zip(spans, spans[1:]):
            assert r1 + _TEXT_GAP - 0.5 <= l2, f"{t1!r} overlaps {t2!r}"


def test_template_left_aligns_extra_syllables():
    """The page CSS centres .syl texts; CSS beats the SVG text-anchor attribute, so the
    extra-syllable rule must set text-anchor: start itself (else it overlaps the last note's text)."""
    from singback.demo.singalong import TEMPLATE
    rule = re.search(r"\.syl\.extra \{([^}]*)\}", TEMPLATE.read_text(encoding="utf-8")).group(1)
    assert "text-anchor: start" in rule


def test_gold_notice_only_on_gold_tab(memory, cmu, monkeypatch):
    _fake_sing(monkeypatch)
    entries = [("gold", align(memory, cmu)), ("decoding", align(memory, cmu))]
    page = build_page(memory, entries, 100)
    panels = {m.group(1): m.group(0) for m in re.finditer(
        r'<div class="panel" data-sys="(\w+)".*?(?=<div class="panel"|<audio id="melody")', page, re.S)}
    assert "copyrighted" in panels["gold"] and "Yu, Srivastava" in panels["gold"]
    assert "copyrighted" not in panels["decoding"]
    assert "Couplet id: <code>fixmemory:28</code>" in page
    assert "<h1>Sing It Back - Demo</h1>" in page
    assert page.count("<li>") == 1


@pytest.mark.skipif(not _HAVE_VOICE, reason="pyttsx3 / praat-parselmouth not installed")
def test_sing_unsung_notes_play_tone_only(memory, cmu):
    """Notes without a syllable are not sung: the track holds only their soft tone there."""
    from singback.demo.voice import UNSUNG_GAIN, sing
    lines = align(memory, cmu, ["night is over", "another day is dawning"])   # line 1: 4 syllables, 7 notes
    times = note_times([ln.notes for ln in lines], 100)
    x, info = sing(lines, times)
    if x is None:
        pytest.skip(f"no TTS engine here: {info.get('error')}")
    only_tone = tones(lines, times, gain=UNSUNG_GAIN, unsung_only=True)[: len(x)]
    for k in range(lines[0].n_sung, lines[0].n_notes):         # notes 5-7 of line 1
        t0, t1 = times[0][k]
        a, b = int((t0 + 0.05) * 22050), int((t1 - 0.05) * 22050)
        assert np.max(np.abs(only_tone[a:b])) > 0.1              # the note sounds ...
        assert np.allclose(x[a:b], only_tone[a:b], atol=1e-3)   # ... and nothing is sung over it
