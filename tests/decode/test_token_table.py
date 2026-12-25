"""Tests for singback.decode.token_table (T-061). The hub test loads only the Qwen3 tokenizer."""
import pytest

from singback.constants import BASE_MODEL
from singback.decode.token_table import (
    EOS, NEWLINE, OTHER, WORD_CONT, WORD_START, TokenTable, build_token_table,
)
from singback.models.loading import load_tokenizer


class FakeTok:
    eos_token_id = 0

    def __init__(self, pieces):
        self.pieces = list(pieces)

    def __len__(self):
        return len(self.pieces)

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)


# --------------------------------------------------------------------------- #
# Fake tokenizer: the card's worked example
# --------------------------------------------------------------------------- #
PIECES = ["<eos>", "\n", "night", " night", " falls", "'t", " '", "Night", " two words",
          "\n\n", ":\n", ",", "  the", "7", ""]


def test_worked_example():
    table = build_token_table(FakeTok(PIECES))
    assert isinstance(table, TokenTable)
    assert table.kinds == [EOS, NEWLINE, WORD_CONT, WORD_START, WORD_START, WORD_CONT, WORD_START,
                           OTHER, OTHER, OTHER, OTHER, OTHER, OTHER, OTHER, OTHER]
    assert table.texts == ["", "", "night", "night", "falls", "'t", "'", "", "", "", "", "", "", "", ""]
    assert table.eos_id == 0
    assert table.newline_id == 1


def test_no_newline_raises():
    with pytest.raises(ValueError):
        build_token_table(FakeTok(["<eos>", "night", " night"]))


def test_two_newlines_raise():
    with pytest.raises(ValueError):
        build_token_table(FakeTok(["<eos>", "\n", "\n"]))


def test_trailing_newline_is_not_a_word():
    # Python's "$" matches before a trailing "\n"; these must still be OTHER (fullmatch).
    table = build_token_table(FakeTok(["<eos>", "\n", "'\n", " '\n", "night\n", " night\n"]))
    assert table.kinds == [EOS, NEWLINE, OTHER, OTHER, OTHER, OTHER]
    assert table.texts == ["", "", "", "", "", ""]


def test_eos_wins_over_text_rules():
    tok = FakeTok(["night", "\n"])
    tok.eos_token_id = 0
    table = build_token_table(tok)
    assert table.kinds == [EOS, NEWLINE]
    assert table.texts == ["", ""]


# --------------------------------------------------------------------------- #
# Real Qwen3 tokenizer (skipped when the download fails)
# --------------------------------------------------------------------------- #
QWEN_ROWS = [  # (id, decoded text, kind, stored text), verified 2026-11-15
    (151643, "<|endoftext|>", EOS, ""),
    (198, "\n", NEWLINE, ""),
    (3729, " night", WORD_START, "night"),
    (9287, "night", WORD_CONT, "night"),
    (41963, "another", WORD_CONT, "another"),
    (944, "'t", WORD_CONT, "'t"),
    (364, " '", WORD_START, "'"),
    (50437, "Night", OTHER, ""),
    (510, ":\n", OTHER, ""),
    (271, "\n\n", OTHER, ""),
    (11, ",", OTHER, ""),
]


@pytest.fixture(scope="module")
def qwen():
    try:
        # Same loader the pipeline uses; it loads only the tokenizer (no model weights).
        tokenizer = load_tokenizer(BASE_MODEL)
    except Exception as err:  # network or hub failure -> skip, not fail
        pytest.skip(f"could not download the {BASE_MODEL} tokenizer: {err}")
    return tokenizer, build_token_table(tokenizer)


@pytest.mark.hub
@pytest.mark.parametrize("token_id,decoded,kind,stored", QWEN_ROWS)
def test_qwen_rows(qwen, token_id, decoded, kind, stored):
    tokenizer, table = qwen
    assert tokenizer.decode([token_id]) == decoded
    assert table.kinds[token_id] == kind
    assert table.texts[token_id] == stored


@pytest.mark.hub
def test_qwen_ids_and_counts(qwen):
    tokenizer, table = qwen
    assert len(table.kinds) == len(table.texts) == len(tokenizer)
    assert table.eos_id == 151643
    assert table.newline_id == 198
    assert table.kinds.count(WORD_START) > 20_000
    assert table.kinds.count(WORD_CONT) > 10_000
