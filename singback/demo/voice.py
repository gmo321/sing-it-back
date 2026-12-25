"""A computer voice that sings a couplet: OS text-to-speech, retuned and stretched with Praat.

Each word is spoken once by the operating system's TTS engine (pyttsx3: SAPI on Windows,
NSSpeechSynthesizer on macOS, eSpeak on Linux). Praat (praat-parselmouth) then cuts the word
into equal parts, one per syllable, stretches each part to the length of its note (mostly
its voiced middle, so consonants stay short), sets its pitch to the note's frequency with a
little vibrato on long notes, and resynthesizes it (PSOLA overlap-add). The result sounds
robotic but the words can be understood.

Both packages are optional (see requirements.txt). If either is missing or the
engine fails, `sing` returns None and the caller can use `tones` instead.

Notes without a syllable (the lyric is too short) are not sung: the voice is silent there and
the note is played as a soft tone in the same track, so the whole melody is still heard.
"""
from __future__ import annotations

import base64
import io
import math
import tempfile
import wave
from pathlib import Path
from statistics import median

import numpy as np

from singback.demo.score import LineAlignment

SR = 22050
UNSUNG_GAIN = 0.3        # loudness of the tone played on notes with no syllable (voice peak is 0.85)
_FEMALE_HINTS = ("zira", "hazel", "susan", "eva", "samantha", "victoria", "karen", "moira",
                 "tessa", "fiona", "female", "woman")


def midi_to_hz(pitch: float) -> float:
    """Frequency of a MIDI pitch (A4 = 69 = 440 Hz)."""
    return 440.0 * 2 ** ((pitch - 69) / 12)


def octave_shift(pitches: list[int], center: int) -> int:
    """Whole octaves (in semitones) that bring the median pitch closest to `center`.

    The voice sings the melody transposed by this many semitones so that it stays in a
    comfortable range; the staff still shows the written pitches.
    """
    if not pitches:
        return 0
    return 12 * round((center - median(pitches)) / 12)


# --------------------------------------------------------------------------- #
# Fallback / guide tone
# --------------------------------------------------------------------------- #
def tones(lines: list[LineAlignment], times: list[list[tuple[float, float]]], sr: int = SR,
          shift: int = 0, gain: float = 0.25, unsung_only: bool = False) -> np.ndarray:
    """A soft organ-like tone for every note, at its written length.

    Used as the melody track and as the fallback when no voice is available. `shift`
    transposes by semitones; `unsung_only=True` plays only the notes that carry no syllable.
    """
    end = max(t1 for line in times for _, t1 in line) + 0.5
    out = np.zeros(int(end * sr) + 1, dtype=np.float32)
    for line, ts in zip(lines, times):
        for k, ((pitch, _, _), (t0, t1)) in enumerate(zip(line.notes, ts)):
            if unsung_only and k < line.n_sung:
                continue
            n = int((t1 - t0) * sr)
            t = np.arange(n) / sr
            f = midi_to_hz(pitch + shift)
            wave_ = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t) + 0.1 * np.sin(6 * np.pi * f * t)
            env = np.minimum(1.0, np.minimum(t / 0.02, (n / sr - t) / 0.05))
            a = int(t0 * sr)
            out[a:a + n] += (gain / 1.4 * wave_ * env).astype(np.float32)
    return out


# --------------------------------------------------------------------------- #
# Voice
# --------------------------------------------------------------------------- #
def _pick_voice(engine, want: str | None, high: bool):
    """Voice id: the first whose name contains `want`; else a female-sounding one for high melodies."""
    voices = engine.getProperty("voices") or []
    if want:
        for v in voices:
            if want.lower() in (v.name or "").lower():
                return v
        raise ValueError(f"no TTS voice matches {want!r}; available: {[v.name for v in voices]}")
    def is_female(v) -> bool:
        gender = (getattr(v, "gender", None) or "").lower()
        return gender.startswith("f") or any(h in (v.name or "").lower() for h in _FEMALE_HINTS)
    english = [v for v in voices if "en" in str(getattr(v, "languages", "")).lower()
               or "english" in (v.name or "").lower()] or voices
    for v in english:
        if is_female(v) == high:
            return v
    return english[0] if english else None


def _speak_words(words: list[str], folder: Path, voice: str | None, high: bool) -> tuple[list[Path], str]:
    """Save one WAV per word with the OS TTS engine; return the paths and the voice name."""
    import pyttsx3
    engine = pyttsx3.init()
    v = _pick_voice(engine, voice, high)
    if v is not None:
        engine.setProperty("voice", v.id)
    engine.setProperty("rate", 150)
    paths = []
    for i, w in enumerate(words):
        p = folder / f"w{i:03d}.wav"
        engine.save_to_file(w, str(p))
        paths.append(p)
    engine.runAndWait()
    try:
        engine.stop()
    except Exception:
        pass
    return paths, (v.name if v is not None else "default")


def _trim(sound, threshold_db: float = 35.0):
    """Cut leading and trailing silence (frames more than `threshold_db` below the peak)."""
    x = sound.values[0]
    sr = sound.sampling_frequency
    hop = int(0.01 * sr)
    frames = [float(np.sqrt(np.mean(x[i:i + hop] ** 2)) + 1e-9) for i in range(0, len(x) - hop, hop)]
    if not frames:
        return sound
    peak = max(frames)
    loud = [i for i, e in enumerate(frames) if 20 * math.log10(e / peak) > -threshold_db]
    a = max(0, loud[0] - 1) * hop / sr
    b = min(len(x), (loud[-1] + 2) * hop) / sr
    return sound.extract_part(from_time=a, to_time=b, preserve_times=False)


_MAX_STRETCH = 2.8   # Praat's overlap-add lengthens by at most ~3x per pass; beyond that it pads silence


def _duration_tier(geoms: list[tuple[float, float, float, float]], factors: list[float], end: float):
    """DurationTier: factor 1 outside each part's core [v0, v1], `factors[k]` inside it."""
    from parselmouth.praat import call
    tier = call("Create DurationTier", "d", 0, end)
    eps = 1e-4
    for (a, v0, v1, b), f in zip(geoms, factors):
        for t, val in ((a + eps, 1.0), (v0 - eps, 1.0), (v0 + eps, f), (v1 - eps, f), (v1 + eps, 1.0), (b - eps, 1.0)):
            if a <= t <= b:
                call(tier, "Add point", t, val)
    return tier


def _stretched(geoms, factors):
    """Part geometry after each core [v0, v1] is lengthened by its factor."""
    out, t = [], 0.0
    for (a, v0, v1, b), f in zip(geoms, factors):
        pre, core, post = v0 - a, (v1 - v0) * f, b - v1
        out.append((t, t + pre, t + pre + core, t + pre + core + post))
        t += pre + core + post
    return out


def _sing_word(sound, notes: list[tuple[float, float, float]], n_parts: int):
    """Sing the first len(notes) of `n_parts` equal parts of `sound`, one per note.

    `notes` holds (start, end, frequency in Hz). Returns a parselmouth Sound whose length
    is about notes[-1].end - notes[0].start.

    Each part is held mostly on its loud voiced core (the vowel), so consonants keep their
    natural length. Praat's overlap-add lengthens by at most about 3x per pass, so cores
    that need more are first lengthened in passes of at most _MAX_STRETCH; the last pass
    also sets the pitch.
    """
    from parselmouth.praat import call

    sound = _trim(sound)
    part = sound.get_total_duration() / n_parts
    m = len(notes)
    if m < n_parts:
        sound = sound.extract_part(from_time=0, to_time=part * m, preserve_times=False)
    pitch = sound.to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=600)
    # The part to hold: voiced frames that are also loud (within 12 dB of the word's peak), so
    # the stretch lands on the vowel and not on the faint voiced fade-out at the word's end.
    intensity = sound.to_intensity(minimum_pitch=100, time_step=0.01)
    peak_db = max(intensity.values[0])

    def loud(t: float) -> bool:
        v = intensity.get_value(t)
        return v is not None and not math.isnan(v) and v >= peak_db - 12

    voiced_t = [t for t, f in zip(pitch.xs(), pitch.selected_array["frequency"]) if f > 0 and loud(t)]

    # Geometry (a, v0, v1, b) per part, and the factor its core needs to fill its note.
    geoms, need = [], []
    for k, (t0, t1, _) in enumerate(notes):
        a, b = k * part, (k + 1) * part
        target = t1 - t0
        vs = [t for t in voiced_t if a <= t <= b]
        v0, v1 = (vs[0], vs[-1]) if len(vs) >= 3 else (a, b)
        unvoiced = (v0 - a) + (b - v1)
        if not (unvoiced < 0.6 * target and v1 - v0 > 0.02):
            v0, v1, unvoiced = a, b, 0.0                 # hold the whole part instead
        geoms.append((a, v0, v1, b))
        need.append((target - unvoiced) / (v1 - v0))

    # Pre-passes: lengthen cores (keeping the speech pitch) until no core needs > _MAX_STRETCH.
    for _ in range(6):
        if max(need) <= _MAX_STRETCH:
            break
        pre = [min(_MAX_STRETCH, f) if f > _MAX_STRETCH else 1.0 for f in need]
        manip = call(sound, "To Manipulation", 0.01, 75, 600)
        call([_duration_tier(geoms, pre, geoms[-1][3]), manip], "Replace duration tier")
        sound = call(manip, "Get resynthesis (overlap-add)")
        geoms = _stretched(geoms, pre)
        need = [f / p for f, p in zip(need, pre)]

    # Final pass: the remaining stretch, plus the note pitches.
    src_end = geoms[-1][3]
    manip = call(sound, "To Manipulation", 0.01, 75, 600)
    ptier = call("Create PitchTier", "p", 0, src_end)
    eps = 1e-4
    for (a, v0, v1, b), (t0, t1, hz) in zip(geoms, notes):
        target = t1 - t0
        # pitch: steady note, vibrato after 0.3 s on notes longer than 0.6 s
        call(ptier, "Add point", a + eps, hz)
        n_pts = max(2, int(target / 0.02))
        for j in range(n_pts + 1):
            tt = j / n_pts * target                   # time inside the sung note
            src = v0 + (v1 - v0) * j / n_pts          # matching source time (core)
            cents = 0.0
            if target > 0.6 and tt > 0.3:
                depth = min(1.0, (tt - 0.3) / 0.3) * 30.0
                cents = depth * math.sin(2 * math.pi * 5.5 * (tt - 0.3))
            call(ptier, "Add point", min(max(src, a + 2 * eps), b - 2 * eps), hz * 2 ** (cents / 1200))
        call(ptier, "Add point", b - eps, hz)
    call([ptier, manip], "Replace pitch tier")
    call([_duration_tier(geoms, need, src_end), manip], "Replace duration tier")
    return call(manip, "Get resynthesis (overlap-add)")


def _place(out: np.ndarray, sound, start: float, length: float, sr: int) -> None:
    """Add `sound` into `out` at `start`, cut or padded to `length` seconds, with short fades."""
    if sound.sampling_frequency != sr:
        sound = sound.resample(sr)
    x = np.asarray(sound.values[0], dtype=np.float32)
    n = int(length * sr)
    x = x[:n]
    fade = min(len(x), int(0.012 * sr))
    if fade > 1:
        x[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        x[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    a = int(start * sr)
    out[a:a + len(x)] += x[: max(0, len(out) - a)]


def sing(lines: list[LineAlignment], times: list[list[tuple[float, float]]], sr: int = SR,
         voice: str | None = None, shift: int | None = None) -> tuple[np.ndarray | None, dict]:
    """Sing the aligned couplet; return (samples or None, info).

    Syllable i of a line is sung on note i. Leftover notes are not sung: they are played as
    soft tones (UNSUNG_GAIN, written pitch) in the same track. Extra syllables are not sung.
    `shift` transposes the sung melody by semitones (default: octave_shift towards the
    voice's range). `info` has `voice`, `shift` and, on failure, `error`.
    """
    info: dict = {}
    try:
        import parselmouth
    except ImportError as e:
        info["error"] = f"praat-parselmouth is not installed ({e})"
        return None, info

    pitches = [int(p) for line in lines for p, _, _ in line.notes]
    high = voice is None and bool(pitches) and median(pitches) >= 60
    # Each job: (text to speak, number of parts, [(start, end, pitch)] for the sung parts)
    jobs: list[tuple[str, int, list[tuple[float, float, int]]]] = []
    for line, ts in zip(lines, times):
        for wi, word in enumerate(line.words):
            ks = [k for k, w in enumerate(line.word_of) if w == wi]
            sung = [k for k in ks if k < line.n_sung]
            if sung:
                jobs.append((word, len(ks), [(ts[k][0], ts[k][1], line.notes[k][0]) for k in sung]))
    end = max(t1 for line in times for _, t1 in line) + 0.5
    out = np.zeros(int(end * sr) + 1, dtype=np.float32)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            # a lyric with no syllables still asks the engine for its name (one throwaway word)
            paths, name = _speak_words([j[0] for j in jobs] or ["la"], Path(tmp), voice, high)
            paths = paths[: len(jobs)]
            info["voice"] = name
            center = 67 if any(h in name.lower() for h in _FEMALE_HINTS) else 55
            info["shift"] = sh = octave_shift(pitches, center) if shift is None else shift
            for (word, n_parts, notes), p in zip(jobs, paths):
                if not p.is_file() or p.stat().st_size < 100:
                    raise RuntimeError(f"the TTS engine wrote no audio for {word!r}")
                snd = parselmouth.Sound(str(p))
                if snd.n_channels > 1:
                    snd = snd.convert_to_mono()
                sung = _sing_word(snd, [(a, b, midi_to_hz(pc + sh)) for a, b, pc in notes], n_parts)
                _place(out, sung, notes[0][0], notes[-1][1] - notes[0][0], sr)
    except Exception as e:                                     # any engine problem: fail soft
        info["error"] = f"{type(e).__name__}: {e}"
        return None, info
    peak = float(np.max(np.abs(out))) or 1.0
    out = 0.85 * out / peak + tones(lines, times, sr, gain=UNSUNG_GAIN, unsung_only=True)[: len(out)]
    return np.clip(out, -1, 1).astype(np.float32), info


def to_wav_base64(samples: np.ndarray, sr: int = SR) -> str:
    """16-bit mono WAV of `samples` (floats in [-1, 1]) as a base64 string."""
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return base64.b64encode(buf.getvalue()).decode("ascii")
