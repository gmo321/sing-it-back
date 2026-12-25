"""Tests for T-041: training examples, encoding with prompt loss masking, collate."""
import types

import pytest

from singback.models.train_data import build_example, collate, encode_example
from singback.text.cmu import CmuDict


class FakeTok:
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return types.SimpleNamespace(input_ids=[ord(ch) for ch in text])


def test_plain(memory):
    assert build_example(memory, "plain") == (
        "keywords: night, day\nlyrics:\n",
        "another night is over\nanother day is dawning",
    )


def test_notes(memory):
    assert build_example(memory, "notes")[0] == (
        "keywords: night, day\nline 1 notes: 4 0.5 0.5 0.5 3 3 1\n"
        "line 2 notes: 4 1 3 3 3 3 3\nlyrics:\n"
    )


def test_spec_deterministic(memory, tiny_cmu_path):
    cmu = CmuDict(tiny_cmu_path)
    p1 = build_example(memory, "spec", cmu)[0]
    assert p1.startswith("keywords: night, day\nline 1: 7 syllables")
    assert p1.endswith("lyrics:\n")
    assert build_example(memory, "spec", cmu)[0] == p1


def test_errors(memory):
    with pytest.raises(ValueError):
        build_example(memory, "bogus")
    with pytest.raises(ValueError):
        build_example(memory, "spec", None)


def test_encode():
    assert encode_example(FakeTok(), "ab", "cd") == {
        "input_ids": [97, 98, 99, 100, 0],
        "labels": [-100, -100, 99, 100, 0],
    }
    with pytest.raises(ValueError):
        encode_example(FakeTok(), "ab", "cd", max_len=3)


def test_collate():
    import torch

    out = collate([{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}, {"input_ids": [4], "labels": [4]}], pad_id=9)
    assert out["input_ids"].tolist() == [[1, 2, 3], [4, 9, 9]]
    assert out["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert out["labels"].tolist() == [[-100, 2, 3], [4, -100, -100]]
    assert all(t.dtype == torch.long for t in out.values())


@pytest.mark.hub
def test_real_tokenizer(memory):
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-gpt2")
    except Exception as e:  # offline
        pytest.skip(f"hub unavailable: {e}")
    prompt, target = build_example(memory, "plain")
    enc = encode_example(tok, prompt, target)
    p = tok(prompt, add_special_tokens=False).input_ids
    assert enc["input_ids"][: len(p)] == p
    assert enc["input_ids"][-1] == tok.eos_token_id
