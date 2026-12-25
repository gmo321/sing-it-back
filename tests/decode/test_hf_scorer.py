"""Tests for HFScorer: next-token log-probabilities from a Hugging Face model."""
from __future__ import annotations

import pytest
import torch

from singback.constants import TINY_MODEL
from singback.decode.hf_scorer import HFScorer

PROMPT = "keywords: night, day\nlyrics:\n"
# Batch vs single-call results differ by floating-point noise that depends on the CPU kernels
# (about 5e-7 on macOS, about 1e-3 on the CSIL Linux machines). A real padding or position bug
# changes the log-probabilities by 0.4 or more on the tiny model, so 5e-3 still catches it.
BATCH_ATOL = 5e-3


# --------------------------------------------------------------------------- #
# Pure tests (no model needed)
# --------------------------------------------------------------------------- #
class _NoModel:
    def __call__(self, *args, **kwargs):
        raise AssertionError("the model must not be called")


def test_empty_prefix_list_raises():
    with pytest.raises(ValueError):
        HFScorer(_NoModel(), "cpu").next_log_probs([])


def test_empty_prefix_raises():
    with pytest.raises(ValueError):
        HFScorer(_NoModel(), "cpu").next_log_probs([[1, 2], []])


class _FakeOutput:
    def __init__(self, logits):
        self.logits = logits


class _EchoModel:
    """Logits at position t are a one-hot of the token at t (scaled), so rows are checkable."""

    vocab = 7

    def __init__(self):
        self.calls = []

    def __call__(self, input_ids, attention_mask):
        self.calls.append((input_ids.clone(), attention_mask.clone()))
        return _FakeOutput(torch.nn.functional.one_hot(input_ids, self.vocab).float() * 5.0)


def test_takes_logits_at_last_real_position_with_right_padding():
    model = _EchoModel()
    out = HFScorer(model, "cpu").next_log_probs([[1, 2, 3], [4]])
    assert out.shape == (2, _EchoModel.vocab) and out.dtype == torch.float32
    assert out.argmax(-1).tolist() == [3, 4]       # last real token of each row, not the padding
    ids, mask = model.calls[0]
    assert ids.tolist() == [[1, 2, 3], [4, 0, 0]]
    assert mask.tolist() == [[1, 1, 1], [1, 0, 0]]


def test_half_precision_logits_are_returned_as_float32():
    class _HalfModel(_EchoModel):
        def __call__(self, input_ids, attention_mask):
            return _FakeOutput(super().__call__(input_ids, attention_mask).logits.half())

    out = HFScorer(_HalfModel(), "cpu").next_log_probs([[1, 2]])
    assert out.dtype == torch.float32
    assert out.exp().sum().item() == pytest.approx(1.0, abs=1e-5)


# --------------------------------------------------------------------------- #
# Real tiny model (downloads a few MB; skipped when offline)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def tiny():
    from singback.models.loading import load_causal_lm, load_tokenizer

    try:
        tokenizer = load_tokenizer(TINY_MODEL)
        model = load_causal_lm(TINY_MODEL, device="cpu")
    except Exception as err:  # network or hub failure -> skip, not fail
        pytest.skip(f"could not download {TINY_MODEL}: {err}")
    return tokenizer, model


@pytest.mark.hub
def test_tiny_model_worked_example(tiny):
    tokenizer, model = tiny
    ids = tokenizer(PROMPT, add_special_tokens=False).input_ids
    scorer = HFScorer(model, "cpu")

    out = scorer.next_log_probs([ids])
    assert out.shape == (1, model.config.vocab_size)
    assert out.dtype == torch.float32
    assert out.exp().sum().item() == pytest.approx(1.0, abs=1e-4)

    with torch.no_grad():
        ref = torch.log_softmax(model(torch.tensor([ids])).logits[0, -1].float(), -1)
    assert torch.allclose(out[0], ref, atol=1e-4)

    padded = scorer.next_log_probs([ids, ids[:3]])[1]
    alone = scorer.next_log_probs([ids[:3]])[0]
    assert torch.allclose(padded, alone, atol=BATCH_ATOL)


@pytest.mark.hub
def test_tiny_model_batch_rows_match_single_calls(tiny):
    tokenizer, model = tiny
    ids = tokenizer(PROMPT, add_special_tokens=False).input_ids
    scorer = HFScorer(model, "cpu")
    prefixes = [ids, ids[:5], ids[:1]]
    batch = scorer.next_log_probs(prefixes)
    for row, p in enumerate(prefixes):
        assert torch.allclose(batch[row], scorer.next_log_probs([p])[0], atol=BATCH_ATOL)
