"""Tests for the data pipeline (build.py) and the loader (load.py). The build tests need the real keyword sampler because every written couplet gets keywords."""
from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from singback.config import couplets_path, load_config
from singback.preprocessing import build
from singback.preprocessing.build import build_all
from singback.preprocessing.load import line_text, load_couplets
from singback.utils import sha256_file, write_jsonl
from tests.helpers import write_object_npy

FIXTURE_COUPLETS = Path(__file__).parent.parent / "fixtures" / "couplets_tiny.jsonl"

# A small dictionary with every word the synthetic songs use.
TINY_DICT = """\
another AH0 N AH1 DH ER0
night N AY1 T
is IH1 Z
over OW1 V ER0
day D EY1
dawning D AO1 N IH0 NG
the DH AH0
morning M AO1 R N IH0 NG
light L AY1 T
gone G AO1 N
"""

# word, syllables of that word
L0 = [("another", ["a", "noth", "er"]), ("night", ["night"]), ("is", ["is"]), ("over", ["o", "ver"])]
L1 = [("another", ["a", "noth", "er"]), ("day", ["day"]), ("is", ["is"]), ("dawning", ["dawn", "ing"])]
L2 = [("the", ["the"]), ("morning", ["morn", "ing"]), ("light", ["light"]), ("is", ["is"]), ("gone", ["gone"])]
LB = [("another", ["a", "noth", "er"]), ("night", ["night"])]


# --------------------------------------------------------------------------- #
# Synthetic raw data
# --------------------------------------------------------------------------- #
def _write_song(yu, song_id, lines, first_pitch=60):
    """Write both parsings of a song. `lines` is a list of lines, each a list of (word, syllables)."""
    discrete_flat, syllables_flat = [], []
    discrete_words, words, syllables_words = [], [], []
    pitch = first_pitch
    for line in lines:
        flat_notes, flat_syls, line_notes, line_words, line_syls = [], [], [], [], []
        for word, syls in line:
            notes = []
            for _ in syls:
                notes.append([float(pitch), 1.0, 0.0])
                pitch += 1
            flat_notes.extend(notes)
            flat_syls.extend(syls)
            line_notes.append(notes)
            line_words.append([word] * len(syls))
            line_syls.append(list(syls))
        discrete_flat.append(flat_notes)
        syllables_flat.append(flat_syls)
        discrete_words.append(line_notes)
        words.append(line_words)
        syllables_words.append(line_syls)

    sentence = np.empty((1, 3), dtype=object)
    sentence[0, 0] = [[0.0, 1.0]]
    sentence[0, 1] = discrete_flat
    sentence[0, 2] = syllables_flat
    word_level = np.empty((1, 4), dtype=object)
    word_level[0, 0] = [[0.0, 1.0]]
    word_level[0, 1] = discrete_words
    word_level[0, 2] = words
    word_level[0, 3] = syllables_words
    write_object_npy(yu / "Sentence_Parsing" / f"{song_id}.npy", sentence)
    write_object_npy(yu / "Sentence_and_Word_Parsing" / f"{song_id}.npy", word_level)


@pytest.fixture
def raw_data(tmp_path, monkeypatch):
    """A synthetic raw folder with two songs; returns the config pointing at it."""
    monkeypatch.setenv("SINGBACK_DATA_DIR", str(tmp_path))
    yu = tmp_path / "raw" / "yu2021" / "lmd-full_MIDI_dataset"
    (yu / "Sentence_Parsing").mkdir(parents=True)
    (yu / "Sentence_and_Word_Parsing").mkdir(parents=True)
    _write_song(yu, "aaaa", [L0, L1, L2])
    _write_song(yu, "bbbb", [LB], first_pitch=40)
    # two files of the same title, so they form one title group
    (yu / "listSongID.txt").write_text("aaaa    A/Another Night.mid\nbbbb    B/Another Night L.mid\n", encoding="utf-8")
    cmu_dir = tmp_path / "raw" / "cmudict"
    cmu_dir.mkdir(parents=True)
    (cmu_dir / "cmudict.dict").write_text(TINY_DICT, encoding="utf-8")
    cfg = {"paths": {"data_dir": str(tmp_path), "runs_dir": str(tmp_path / "runs")}}
    return cfg


def _read_rows(cfg):
    return [json.loads(line) for line in couplets_path(cfg).read_text(encoding="utf-8").splitlines() if line.strip()]


# --------------------------------------------------------------------------- #
# build_all: the card's worked example
# --------------------------------------------------------------------------- #
def test_worked_example_counts(raw_data):
    counts = build_all(raw_data)["counts"]
    assert counts["songs_read"] == 2
    assert counts["sentence_lines"] == 4
    assert counts["clean_lines"] == 4
    assert counts["songs_with_clean_lines"] == 2
    assert counts["cmu_consistent_lines"] == 4
    assert counts["couplets_before_dedup"] == 2
    assert counts["songs_with_couplets"] == 1
    assert counts["couplets"] == 2
    assert counts["train"] + counts["dev"] + counts["test"] == 2
    assert counts["title_groups"] == 1
    assert counts["title_groups_multi_song"] == 1          # aaaa and bbbb share the title "anothernight"


def test_worked_example_written_couplets(raw_data):
    build_all(raw_data)
    rows = _read_rows(raw_data)
    assert [r["couplet_id"] for r in rows] == ["aaaa:0", "aaaa:1"]
    for row in rows:
        assert set(row) == {"couplet_id", "song_id", "line_idx", "title_group", "split", "subset", "lines", "keywords"}
        assert 1 <= len(row["keywords"]) <= 2
        assert all(isinstance(k, str) for k in row["keywords"])
        assert row["title_group"] == "anothernight"
        assert len(row["lines"]) == 2
    assert rows[0]["split"] == rows[1]["split"]            # same song, same group, same split
    assert rows[0]["lines"][0]["words"] == ["another", "night", "is", "over"]
    assert rows[0]["lines"][1]["words"] == ["another", "day", "is", "dawning"]
    assert rows[1]["lines"][1]["words"] == ["the", "morning", "light", "is", "gone"]
    assert rows[0]["lines"][0]["syllables_per_word"] == [3, 1, 1, 2]
    assert rows[0]["lines"][0]["notes"][0] == [60, 1.0, 0.0]


def test_subset_counts_match_the_written_file(raw_data):
    manifest = build_all(raw_data)
    rows = _read_rows(raw_data)
    assert manifest["counts"]["test500"] == sum(r["subset"] == "test500" for r in rows)
    assert manifest["counts"]["dev200"] == sum(r["subset"] == "dev200" for r in rows)
    split = rows[0]["split"]
    # the two couplets share line 1, so at most one of them can be in a subset
    assert manifest["counts"]["test500"] == (1 if split == "test" else 0)
    assert manifest["counts"]["dev200"] == (1 if split == "dev" else 0)
    assert all(r["subset"] in (None, "test500", "dev200") for r in rows)


def test_manifest_on_disk_matches_the_returned_one(raw_data):
    manifest = build_all(raw_data)
    path = couplets_path(raw_data).parent / "manifest.json"
    assert json.loads(path.read_text(encoding="utf-8")) == manifest
    assert manifest["sha256"]["couplets.jsonl"] == sha256_file(couplets_path(raw_data))
    assert manifest["seed"] == 13
    assert manifest["yu_commit"] == "7971979181bb93c0da7d82cf5e9885a0982bf298"
    assert manifest["cmudict_sha256"] == sha256_file(Path(raw_data["paths"]["data_dir"]) / "raw" / "cmudict" / "cmudict.dict")
    assert set(manifest) == {"counts", "sha256", "seed", "yu_commit", "cmudict_sha256"}
    assert set(manifest["counts"]) == {
        "songs_read", "sentence_lines", "clean_lines", "songs_with_clean_lines", "cmu_consistent_lines",
        "couplets_before_dedup", "songs_with_couplets", "couplets", "train", "dev", "test", "dev200", "test500",
        "title_groups", "title_groups_multi_song"}


def test_manifest_is_written_with_sorted_keys_and_indent(raw_data):
    build_all(raw_data)
    text = (couplets_path(raw_data).parent / "manifest.json").read_text(encoding="utf-8")
    assert text == json.dumps(json.loads(text), indent=1, sort_keys=True) + "\n"     # indent=1, keys sorted


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #
def test_running_build_twice_gives_the_same_sha256(raw_data):
    first = build_all(raw_data)
    first_bytes = couplets_path(raw_data).read_bytes()
    second = build_all(raw_data)
    assert first["sha256"] == second["sha256"]
    assert first == second
    assert couplets_path(raw_data).read_bytes() == first_bytes


def test_rows_are_sorted_by_song_and_line(raw_data):
    build_all(raw_data)
    keys = [(r["song_id"], r["line_idx"]) for r in _read_rows(raw_data)]
    assert keys == sorted(keys)


# --------------------------------------------------------------------------- #
# Robustness
# --------------------------------------------------------------------------- #
def test_an_unreadable_song_is_skipped_with_a_warning(raw_data, monkeypatch):
    yu = Path(raw_data["paths"]["data_dir"]) / "raw" / "yu2021" / "lmd-full_MIDI_dataset"
    (yu / "Sentence_Parsing" / "cccc.npy").write_bytes(b"this is not an npy file")
    (yu / "Sentence_and_Word_Parsing" / "cccc.npy").write_bytes(b"this is not an npy file")
    warnings = []
    monkeypatch.setattr(build.log, "warning", lambda msg, *args: warnings.append(msg % args))
    counts = build_all(raw_data)["counts"]
    assert counts["songs_read"] == 2                         # cccc is not counted
    assert counts["couplets"] == 2
    assert any("cccc" in w for w in warnings)
    assert any("skipped" in w for w in warnings)


def test_missing_song_list_raises(raw_data):
    (Path(raw_data["paths"]["data_dir"]) / "raw" / "yu2021" / "lmd-full_MIDI_dataset" / "listSongID.txt").unlink()
    with pytest.raises(FileNotFoundError):
        build_all(raw_data)


def test_a_song_without_a_title_still_gets_a_group(raw_data):
    yu = Path(raw_data["paths"]["data_dir"]) / "raw" / "yu2021" / "lmd-full_MIDI_dataset"
    (yu / "listSongID.txt").write_text("aaaa    PAULMC5/77505_09.MID\n", encoding="utf-8")   # junk title; bbbb has no entry
    build_all(raw_data)
    rows = _read_rows(raw_data)
    assert {r["title_group"] for r in rows} == {"id:aaaa"}


# --------------------------------------------------------------------------- #
# The command line
# --------------------------------------------------------------------------- #
def test_main_prints_the_counts_and_the_sha256(raw_data, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["build"])
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        build.main()
    out = buffer.getvalue()
    assert "songs_read: 2" in out and "couplets: 2" in out
    assert f"sha256 couplets.jsonl: {sha256_file(couplets_path(raw_data))}" in out


# --------------------------------------------------------------------------- #
# load_couplets / line_text (on the fixture file)
# --------------------------------------------------------------------------- #
def test_load_all_keeps_file_order():
    rows = load_couplets(FIXTURE_COUPLETS)
    assert [r["couplet_id"] for r in rows] == [json.loads(line)["couplet_id"]
                                               for line in FIXTURE_COUPLETS.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_load_subset_test500_gives_two_couplets():
    rows = load_couplets(FIXTURE_COUPLETS, subset="test500")
    assert len(rows) == 2
    assert all(r["subset"] == "test500" for r in rows)


def test_load_split_train_gives_three_couplets():
    rows = load_couplets(FIXTURE_COUPLETS, split="train")
    assert len(rows) == 3
    assert all(r["split"] == "train" for r in rows)


def test_load_filters_can_be_combined():
    assert len(load_couplets(FIXTURE_COUPLETS, split="test", subset="test500")) == 2
    assert load_couplets(FIXTURE_COUPLETS, split="train", subset="test500") == []


def test_load_unknown_split_gives_nothing():
    assert load_couplets(FIXTURE_COUPLETS, split="validation") == []


def test_load_missing_file_has_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError) as info:
        load_couplets(tmp_path / "nope.jsonl")
    message = str(info.value)
    assert "python -m singback.preprocessing.setup_data" in message
    assert "python -m singback.preprocessing.build" in message


def test_load_accepts_a_string_path_and_round_trips(tmp_path):
    rows = [{"couplet_id": "a:0", "split": "train", "subset": None, "lines": []},
            {"couplet_id": "b:0", "split": "dev", "subset": "dev200", "lines": []}]
    path = tmp_path / "c.jsonl"
    write_jsonl(path, rows)
    assert load_couplets(str(path)) == rows
    assert load_couplets(path, subset="dev200") == [rows[1]]


def test_line_text_joins_the_words():
    assert line_text({"words": ["another", "night", "is", "over"]}) == "another night is over"
    assert line_text({"words": []}) == ""
