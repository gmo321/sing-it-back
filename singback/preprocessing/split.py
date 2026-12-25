"""Title groups, deterministic split, cross-split dedup and the dev200 / test500 subsets."""
from __future__ import annotations

import re

from singback.constants import SEED
from singback.utils import stable_hash01

_NOT_A_LETTER = re.compile(r"[^a-z]")
# File-name tokens that carry no title information (karaoke markers, version tags, ...).
_DROPPED_TOKENS = frozenset({"l", "k", "pm", "kar", "mid", "midi", "karaoke", "version", "ver"})
# Titles starting like this are generic or junk ("Poly 674", "Track 1", ...): no shared group.
_JUNK_PREFIXES = ("poly", "track", "untitled", "unknown", "song", "midi", "new")
_MIN_TITLE_LENGTH = 4


def normalize_title(midi_path: str) -> str:
    """Normalized song title from a MIDI path ("" for junk titles).

    Steps: take the file name and drop its extension; keep the part after the last " - ";
    lowercase and turn everything except a-z into spaces; drop the noise tokens; join the
    rest without spaces; return "" if the result is shorter than 4 characters or starts with
    a junk prefix.
    """
    name = midi_path.replace("\\", "/").rsplit("/", 1)[-1]      # file name; both separators count
    if "." in name:
        name = name.rsplit(".", 1)[0]                           # remove the extension
    if " - " in name:
        name = name.rsplit(" - ", 1)[1]                         # "Artist - Title" -> "Title"
    tokens = _NOT_A_LETTER.sub(" ", name.lower()).split()
    title = "".join(t for t in tokens if t not in _DROPPED_TOKENS)
    if len(title) < _MIN_TITLE_LENGTH or title.startswith(_JUNK_PREFIXES):
        return ""
    return title


def title_group(song_id: str, midi_path: str | None) -> str:
    """Group key used to keep songs with the same title in one split.

    A song with no usable title is its own group ("id:<song_id>").
    """
    title = normalize_title(midi_path) if midi_path is not None else ""
    return title if title else "id:" + song_id


def assign_split(group: str, seed: int = SEED) -> str:
    """Return "train", "dev" or "test" for a title group (about 80 / 10 / 10 of the groups).

    The split depends only on the group and the seed, so every couplet of every song with the
    same title group lands in the same split, on every machine and in every run.
    """
    h = stable_hash01(f"{seed}:split:{group}")
    if h < 0.8:
        return "train"
    if h < 0.9:
        return "dev"
    return "test"


def couplet_text(couplet: dict) -> str:
    """Return "<line 1>\\n<line 2>": each line's words joined by single spaces."""
    first, second = couplet["lines"][0], couplet["lines"][1]
    return " ".join(first["words"]) + "\n" + " ".join(second["words"])


def dedup_across_splits(couplets: list[dict]) -> list[dict]:
    """Remove couplets whose text also appears in another split.

    Input couplets already carry "split". A dev couplet is removed if its text occurs in train;
    a test couplet is removed if its text occurs in train or dev (dev as it was before any
    removal). Train is never reduced, and the order of the remaining couplets is preserved.
    """
    train_texts = {couplet_text(c) for c in couplets if c["split"] == "train"}
    dev_texts = {couplet_text(c) for c in couplets if c["split"] == "dev"}
    kept = []
    for c in couplets:
        text = couplet_text(c)
        if c["split"] == "dev" and text in train_texts:
            continue
        if c["split"] == "test" and (text in train_texts or text in dev_texts):
            continue
        kept.append(c)
    return kept


def choose_subset(couplets: list[dict], split: str, n: int, seed: int = SEED) -> set[str]:
    """Choose n non-overlapping couplet_ids from a split.

    Couplets of the split are sorted by a seeded hash of their id (ties by id). Walking that
    order, a couplet is taken unless its text equals one already taken or it shares a line with
    one already taken (same song, line_idx differing by exactly 1). Stops at n or the end of the
    list; having fewer than n candidates is not an error.
    """
    candidates = [c for c in couplets if c["split"] == split]
    candidates.sort(key=lambda c: (stable_hash01(f"{seed}:subset:{c['couplet_id']}"), c["couplet_id"]))

    taken: list[str] = []
    taken_texts: set[str] = set()
    taken_positions: set[tuple[str, int]] = set()          # (song_id, line_idx) of the taken couplets
    for c in candidates:
        if len(taken) >= n:
            break
        text = couplet_text(c)
        song_id, line_idx = c["song_id"], c["line_idx"]
        if text in taken_texts:
            continue
        if (song_id, line_idx - 1) in taken_positions or (song_id, line_idx + 1) in taken_positions:
            continue                                        # the two couplets would share a line
        taken.append(c["couplet_id"])
        taken_texts.add(text)
        taken_positions.add((song_id, line_idx))
    return set(taken)
