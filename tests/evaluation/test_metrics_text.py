"""Tests for T-084 text metrics (worked examples from the card)."""
import pytest

from singback.evaluation.text_metrics import (
    distinct_n,
    filler_share,
    is_degenerate,
    keyword_coverage,
    repetition,
    word_tokens,
)

FIRST = "Another night is over,\nanother day is dawning!"


def test_first_example():
    toks = word_tokens(FIRST)
    assert toks == ["another", "night", "is", "over", "another", "day", "is", "dawning"]
    assert repetition(toks) == pytest.approx(0.25)
    assert filler_share(toks) == 0.0
    assert not is_degenerate(repetition(toks), filler_share(toks))


def test_filler_example():
    toks = word_tokens("la la la la\noh yeah")
    assert len(toks) == 6 and len(set(toks)) == 3
    assert repetition(toks) == pytest.approx(0.5)
    assert filler_share(toks) == pytest.approx(1.0)
    assert is_degenerate(repetition(toks), filler_share(toks))


def test_repetition_degenerate():
    toks = ["go"] * 5 + ["now"]
    assert repetition(toks) == pytest.approx(1 - 2 / 6)
    assert is_degenerate(repetition(toks), filler_share(toks))


def test_edge_cases():
    assert repetition([]) == 0.0
    assert filler_share([]) == 0.0
    assert is_degenerate(0.5, 0.49) is False


def test_distinct_n():
    lists = [["a", "b", "a"], ["a", "b"]]
    assert distinct_n(lists, 1) == pytest.approx(0.4)
    assert distinct_n(lists, 2) == pytest.approx(2 / 3)
    assert distinct_n([["a"]], 2) == 0.0


def test_keyword_coverage():
    toks = word_tokens(FIRST)
    assert keyword_coverage(["night", "day"], toks) == pytest.approx(1.0)
    assert keyword_coverage(["night", "sun"], toks) == pytest.approx(0.5)
    assert keyword_coverage(["nigh"], toks) == 0.0
    assert keyword_coverage(["don't"], word_tokens("Don’t stop")) == pytest.approx(1.0)
    assert keyword_coverage([], toks) == 0.0
