"""T-068: beam search with the rule checker, on a scripted fake scorer and the fixture lexicon."""
from __future__ import annotations

import math

import pytest

from singback.constraints.spec import CoupletSpec, LineSpec
from singback.decode.beam import beam_search
from singback.decode.lexicon import Lexicon
from singback.text.cmu import CmuDict
from tests.decoder_helpers import ScriptScorer, fake_table, text_of

SPEC_B = CoupletSpec((LineSpec(1, (), ()), LineSpec(1, (), ())))
SPEC_C = CoupletSpec((LineSpec(2, (1,), ()), LineSpec(1, (), ())))

SCRIPT_B = {(): {3: 0.7, 2: 0.3},
            (2,): {1: 0.5, 4: 0.5},
            (2, 1): {5: 1.0},
            (2, 1, 5): {0: 0.8, 8: 0.2}}

SCRIPT_C = {(): {11: 0.6, 2: 0.4},
            (11,): {3: 1.0}, (11, 3): {1: 1.0}, (11, 3, 1): {5: 1.0}, (11, 3, 1, 5): {0: 1.0},
            (2,): {4: 1.0}, (2, 4): {1: 1.0}, (2, 4, 1): {5: 1.0}, (2, 4, 1, 5): {0: 1.0}}


@pytest.fixture(scope="module")
def lex(tiny_cmu_path):
    return Lexicon(CmuDict(tiny_cmu_path))


def run(script, spec, lex, **kw):
    return beam_search(ScriptScorer(script, prompt_len=0), [], fake_table(), spec, lex, **kw)


def test_case_b_hard_rules(lex):
    r = run(SCRIPT_B, SPEC_B, lex, beam=2, alpha=0.01)
    assert r.tokens == [2, 1, 5]
    assert text_of(r.tokens) == "night\nday"
    assert r.score == pytest.approx(math.log(0.3) + math.log(0.5) + math.log(1.0) + math.log(0.8))
    assert r.pruned["R1"] == 1
    assert r.pruned["R0"] == 1
    assert r.pruned["FORMAT"] == 0


@pytest.mark.parametrize("alpha, text, score, r3", [
    (1.0, "the night\nday", math.log(0.6), 0),
    (0.5, "night falls\nday", math.log(0.4), 0),
    (0.01, "night falls\nday", math.log(0.4), 0),
    (0, "night falls\nday", math.log(0.4), 1),
])
def test_case_c_soft_stress(lex, alpha, text, score, r3):
    r = run(SCRIPT_C, SPEC_C, lex, beam=2, alpha=alpha)
    assert text_of(r.tokens) == text
    assert r.score == pytest.approx(score)
    assert r.pruned["R3"] == r3


def test_case_d_dead_end(lex):
    r = run({(): {2: 1.0}, (2,): {4: 1.0}}, SPEC_B, lex, beam=2)
    assert r.tokens is None
    assert r.pruned["R1"] == 1


def test_spec_without_lex_raises():
    with pytest.raises(ValueError):
        run(SCRIPT_B, SPEC_B, None)
