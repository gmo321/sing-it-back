"""Tests for singback.evaluation.ppl (T-086). CPU only; uses the tiny random GPT-2 (no gpt2-large)."""
import math
import subprocess
import sys

import pytest

from singback.constants import TINY_MODEL

T1 = "another night is over\nanother day is dawning"
T2 = "la la la"


def test_import_does_not_load_torch():
    code = "import singback.evaluation.ppl, sys; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.fixture(scope="module")
def scorer():
    from singback.evaluation.ppl import PplScorer
    try:
        return PplScorer(TINY_MODEL, device="cpu")
    except Exception as err:  # network or hub failure -> skip, not fail
        pytest.skip(f"could not download {TINY_MODEL}: {err}")


def _manual(scorer, text):
    import torch
    import torch.nn.functional as F
    tok = scorer.tokenizer
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    ids = [bos] + tok(text, add_special_tokens=False).input_ids
    with torch.no_grad():
        logits = scorer.model(torch.tensor([ids])).logits[0]
    nll = F.cross_entropy(logits[:-1], torch.tensor(ids[1:]))
    return math.exp(nll.item())


@pytest.mark.hub
def test_matches_manual_value(scorer):
    got = scorer.score([T1])[0]
    assert got == pytest.approx(_manual(scorer, T1), rel=1e-3)
    assert math.isfinite(got) and got > 1


@pytest.mark.hub
def test_padding_does_not_change_result(scorer):
    batched = scorer.score([T1, T2], batch_size=2)
    single = [scorer.score([T1])[0], scorer.score([T2])[0]]
    assert batched == pytest.approx(single, rel=1e-3)
    assert all(math.isfinite(v) and v > 1 for v in batched)


@pytest.mark.hub
def test_order_kept_across_batches(scorer):
    texts = [T2, T1, T2]
    assert scorer.score(texts, batch_size=2) == pytest.approx(
        [scorer.score([t])[0] for t in texts], rel=1e-3)


@pytest.mark.hub
def test_empty_text_raises(scorer):
    with pytest.raises(ValueError):
        scorer.score([""])


@pytest.mark.hub
def test_weights_are_float32(scorer):
    import torch
    assert next(scorer.model.parameters()).dtype == torch.float32
