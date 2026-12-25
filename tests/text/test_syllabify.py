"""Tests for T-080 line analysis (worked examples from the card)."""
from __future__ import annotations

import pytest

from singback.text.cmu import CmuDict
from singback.text.syllabify import analyze_gold_line, analyze_line

T, F = True, False


@pytest.fixture
def cmu(tiny_cmu_path):
    return CmuDict(tiny_cmu_path)


@pytest.mark.parametrize("text, n, stress, starts", [
    ("another night is over", 7, (0, 1, 0, 1, 0, 1, 0), (T, F, F, T, T, T, F)),
    ("night falls and the stars come out", 7, (1, 1, 0, 0, 1, 1, 0), (T,) * 7),
    ("so beautiful and new", 6, (0, 1, 0, 0, 0, 1), (T, T, F, F, T, T)),
    ("zzyzx night", 2, (None, 1), (T, T)),
    ("", 0, (), ()),
    ("Don’t go!", 2, (0, 1), (T, T)),
    ("our fire", 4, (1, 0, 1, 0), (T, F, T, F)),
])
def test_analyze_line(cmu, text, n, stress, starts):
    la = analyze_line(text, cmu)
    assert la.n_syllables == n
    assert la.stress == stress
    assert la.word_start == starts
    assert len(la.stress) == len(la.word_start) == la.n_syllables


def test_gold_our_fire(cmu):
    la = analyze_gold_line({"words": ["our", "fire"], "syllables_per_word": [1, 1], "notes": []}, cmu)
    assert la.n_syllables == 2
    assert la.stress == (0, 1)
    assert la.word_start == (T, T)


def test_gold_memory(cmu, memory):
    assert analyze_gold_line(memory["lines"][0], cmu).n_syllables == 7
