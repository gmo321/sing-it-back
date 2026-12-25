"""Tests for T-081: syllable-count metrics and stress on long notes (card worked examples)."""
from __future__ import annotations

import pytest

from singback.evaluation.constraint import count_metrics, stress_counts
from singback.text.cmu import CmuDict
from singback.text.syllabify import analyze_line


@pytest.fixture
def cmu(tiny_cmu_path):
    return CmuDict(tiny_cmu_path)


def _counts(lt, ls, st, ss):
    return {"long_total": lt, "long_stressed": ls, "short_total": st, "short_stressed": ss}


@pytest.mark.parametrize("text, stress, expected", [
    ("another night is over", (0, 1, 0, 1, 0, 1, 0), _counts(3, 1, 3, 2)),
    ("night falls and the stars come out", (1, 1, 0, 0, 1, 1, 0), _counts(3, 3, 3, 1)),
    ("i walk alone into the night", (0, 1, 0, 1, 1, 0, 0, 1), _counts(3, 1, 3, 2)),
    ("night falls", (1, 1), _counts(1, 1, 1, 1)),
    ("zzyzx night", (None, 1), _counts(0, 0, 1, 1)),
])
def test_stress_counts_line1(cmu, memory, text, stress, expected):
    notes = memory["lines"][0]["notes"]
    assert [n[1] for n in notes] == [4, 0.5, 0.5, 0.5, 3, 3, 1]
    an = analyze_line(text, cmu)
    assert an.stress == stress
    assert stress_counts(an, notes) == expected


def test_stress_counts_line2_gold(cmu, memory):
    notes = memory["lines"][1]["notes"]
    assert [n[1] for n in notes] == [4, 1, 3, 3, 3, 3, 3]
    an = analyze_line("another day is dawning", cmu)
    assert an.stress == (0, 1, 0, 1, 0, 1, 0)
    assert stress_counts(an, notes) == _counts(1, 0, 1, 1)


@pytest.mark.parametrize("n, target, expected", [
    (8, 7, {"count_ok": False, "abs_err": 1}),
    (7, 7, {"count_ok": True, "abs_err": 0}),
    (0, 7, {"count_ok": False, "abs_err": 7}),
])
def test_count_metrics(n, target, expected):
    assert count_metrics(n, target) == expected
