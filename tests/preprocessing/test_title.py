"""Tests for song-title normalization and grouping."""
from __future__ import annotations

import pytest

from singback.preprocessing.split import normalize_title, title_group


# --------------------------------------------------------------------------- #
# The card's worked example
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("midi_path,expected", [
    ("M/Memory L.mid", "memory"),
    ("H/Haddaway - What is Love L.mid", "whatislove"),
    ("Beatles/Ahardday.MID", "ahardday"),
    ("Sure.Polyphone.Midi/Poly 674.mid", ""),                 # starts with "poly"
    ("PAULMC5/77505_09.MID", ""),                              # no letters left
    ("J/james_blunt-same_mistake.mid", "jamesbluntsamemistake"),
    ("Mamas And The Papas/Mamas and the Papas - Dream a Little Dream of Me L.mid", "dreamalittledreamofme"),
    ("S/Stranded.mid", "stranded"),
    ("X/Up.mid", ""),                                          # too short
])
def test_normalize_title_worked_example(midi_path, expected):
    assert normalize_title(midi_path) == expected


def test_title_group_worked_example():
    assert title_group("abc", "M/Memory L.mid") == "memory"
    assert title_group("abc", "PAULMC5/77505_09.MID") == "id:abc"
    assert title_group("abc", None) == "id:abc"


# --------------------------------------------------------------------------- #
# File name and extension handling
# --------------------------------------------------------------------------- #
def test_backslash_is_a_path_separator():
    assert normalize_title("Beatles\\Ahardday.MID") == "ahardday"
    assert normalize_title("A\\B/Memory L.mid") == "memory"


def test_only_the_file_name_is_used():
    assert normalize_title("Some Artist Folder/Another Folder/Yesterday.mid") == "yesterday"


def test_no_extension_means_nothing_is_cut():
    assert normalize_title("M/Memory") == "memory"


def test_only_the_last_dot_is_removed():
    assert normalize_title("M/Mr. Brightside.mid") == "mrbrightside"


def test_path_without_a_folder():
    assert normalize_title("Memory L.mid") == "memory"


def test_empty_path():
    assert normalize_title("") == ""


# --------------------------------------------------------------------------- #
# " - " handling
# --------------------------------------------------------------------------- #
def test_keeps_the_part_after_the_last_spaced_dash():
    assert normalize_title("A/Artist - Album - Title Name.mid") == "titlename"


def test_dash_without_spaces_is_not_a_separator():
    assert normalize_title("A/jam-session-blues.mid") == "jamsessionblues"


# --------------------------------------------------------------------------- #
# Dropped tokens, case and characters
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("midi_path,expected", [
    ("A/Imagine KAR.kar", "imagine"),
    ("A/Hello Karaoke Version.mid", "hello"),
    ("A/Yesterday Ver.mid", "yesterday"),
    ("A/Yesterday PM.mid", "yesterday"),
    ("A/Yesterday K.mid", "yesterday"),
    ("A/Yesterday mid.mid", "yesterday"),
    ("A/Yesterday Midi.mid", "yesterday"),
])
def test_noise_tokens_are_dropped(midi_path, expected):
    assert normalize_title(midi_path) == expected


def test_only_whole_tokens_are_dropped():
    assert normalize_title("A/Kleenex Lover.mid") == "kleenexlover"      # "k" and "l" inside words stay
    assert normalize_title("A/Verse Chorus.mid") == "versechorus"        # "ver" inside "verse" stays


def test_case_is_ignored():
    assert normalize_title("M/MEMORY L.MID") == normalize_title("m/memory l.mid") == "memory"


def test_digits_and_punctuation_become_spaces():
    assert normalize_title("A/99 Red Balloons!!.mid") == "redballoons"
    assert normalize_title("A/Don't Stop (live).mid") == "dontstoplive"


def test_non_ascii_letters_act_as_separators():
    assert normalize_title("A/Beyonc\u00e9 Halo.mid") == "beyonchalo"


# --------------------------------------------------------------------------- #
# Junk titles
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("midi_path", [
    "A/Joy.mid",                # 3 letters
    "A/Up.mid",
    "A/.mid",
    "A/12345.mid",
    "A/Poly 12.mid",            # starts with poly
    "A/Polyphonic Thing.mid",
    "A/Track 01.mid",
    "A/Untitled.mid",
    "A/Unknown Artist.mid",
    "A/Song 2.mid",
    "A/Midimaster.mid",
    "A/New York.mid",           # the rule is a plain prefix check, so "new..." titles are junk too
])
def test_junk_titles_normalize_to_empty(midi_path):
    assert normalize_title(midi_path) == ""


def test_length_limit_is_four_characters():
    assert normalize_title("A/Love.mid") == "love"          # exactly 4: kept
    assert normalize_title("A/Joy.mid") == ""               # 3: junk


# --------------------------------------------------------------------------- #
# title_group
# --------------------------------------------------------------------------- #
def test_two_versions_of_a_song_share_a_group():
    a = title_group("id1", "H/Haddaway - What is Love L.mid")
    b = title_group("id2", "Haddaway/What Is Love.mid")
    assert a == b == "whatislove"


def test_junk_titles_get_their_own_group_per_song():
    assert title_group("id1", "Sure.Polyphone.Midi/Poly 674.mid") == "id:id1"
    assert title_group("id2", "Sure.Polyphone.Midi/Poly 674.mid") == "id:id2"


def test_group_key_of_a_real_title_does_not_start_with_id_prefix():
    assert not title_group("abc", "M/Memory L.mid").startswith("id:")


def test_empty_path_string_gives_an_own_group():
    assert title_group("abc", "") == "id:abc"
