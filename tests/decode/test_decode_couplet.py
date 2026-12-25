"""T-070: decode_couplet with dead-end recovery, on a scripted fake scorer and a fake tokenizer."""
from __future__ import annotations

import types

import pytest

from singback.constraints.spec import CoupletSpec, LineSpec
from singback.decode.lexicon import Lexicon
from singback.decode.run import decode_couplet
from singback.text.cmu import CmuDict
from tests.decoder_helpers import PIECES, ScriptScorer, fake_table

SPEC = CoupletSpec((LineSpec(2, (1,), ()), LineSpec(1, (), ())))
KEYS = {"restarts", "alpha_used", "beam_used", "topk_used", "fallback", "pruned", "score", "norm_score", "seconds"}


class FakeTok:
    def __call__(self, text, add_special_tokens=False):
        return types.SimpleNamespace(input_ids=[])

    def decode(self, ids, skip_special_tokens=True):
        return "".join(PIECES[i] for i in ids)


@pytest.fixture(scope="module")
def lex(tiny_cmu_path):
    return Lexicon(CmuDict(tiny_cmu_path))


def run(script, spec, lex, **kw):
    return decode_couplet(ScriptScorer(script, prompt_len=0), FakeTok(), fake_table(), lex, "prompt", spec, **kw)


def test_recovery_by_relaxing_alpha(lex):
    script = {(): {11: 1.0}, (11,): {3: 1.0}, (11, 3): {1: 1.0}, (11, 3, 1): {5: 1.0}, (11, 3, 1, 5): {0: 1.0}}
    text, info = run(script, SPEC, lex, alpha=0, beam=2, topk=5)
    assert set(info) == KEYS
    assert text == "the night\nday"
    assert info["restarts"] == 1
    assert info["alpha_used"] == 0.01
    assert info["fallback"] is None
    assert info["pruned"]["R3"] == 1


def test_fallback_unconstrained(lex):
    text, info = run({(): {2: 1.0}, (2,): {0: 1.0}}, SPEC, lex, alpha=0.01, beam=2, topk=5)
    assert set(info) == KEYS
    assert text == "night"
    assert info["fallback"] == "unconstrained"
    assert info["restarts"] == 2
    assert info["alpha_used"] is None
    assert info["pruned"]["FORMAT"] >= 1


def test_unconstrained_system():
    script = {(): {2: 0.6, 5: 0.4}, (2,): {4: 0.9, 0: 0.1}, (2, 4): {0: 1.0}, (5,): {0: 1.0}}
    text, info = run(script, None, None, alpha=0.01, beam=2, topk=50)
    assert set(info) == KEYS
    assert text == "night falls"      # the finished "night" (0.06) never enters the beam
    assert info["fallback"] is None
    assert info["restarts"] == 0
    assert info["alpha_used"] is None
    assert info["score"] is not None and info["seconds"] >= 0


def test_partial_has_all_keys():
    text, info = run({(): {2: 1.0}}, None, None, alpha=0.01, beam=2, topk=5, max_new_tokens=1)
    assert set(info) == KEYS
    assert text == "night"
    assert info["fallback"] == "partial"
    assert info["score"] is None and info["norm_score"] is None
