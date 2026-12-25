"""T-067: beam search loop with constraints off, on a scripted fake scorer."""
from __future__ import annotations

import math

import pytest

from singback.decode.beam import beam_search
from tests.decoder_helpers import ScriptScorer, fake_table, text_of

PROMPT = [7, 7]
SCRIPT = {(): {2: 0.6, 5: 0.4}, (2,): {4: 0.9, 0: 0.1}, (2, 4): {0: 1.0}, (5,): {0: 1.0}}


def run(**kw):
    scorer = ScriptScorer(SCRIPT, prompt_len=len(PROMPT))
    return beam_search(scorer, PROMPT, fake_table(), None, None, **kw), scorer


def test_beam1_is_greedy():
    # Step 2 ranks [2, 4] (0.54) above the finished [2] (0.06): with one slot, the EOS is dropped.
    r, _ = run(beam=1)
    assert r.tokens == [2, 4]
    assert text_of(r.tokens) == "night falls"
    assert r.score == pytest.approx(math.log(0.54))
    assert r.norm_score == pytest.approx(math.log(0.54) / 3)
    assert r.best_partial == []
    assert r.pruned == {"R0": 0, "R1": 0, "R2": 0, "R3": 0, "FORMAT": 0}


def test_beam2():
    # Step 2 keeps [2, 4] (0.54) and the finished [5] (0.4); the finished [2] (0.06) is outside the
    # beam. Step 3 finishes [2, 4], whose norm log(0.54)/3 beats log(0.4)/2.
    r, _ = run(beam=2)
    assert r.tokens == [2, 4]
    assert text_of(r.tokens) == "night falls"
    assert r.norm_score == pytest.approx(math.log(0.54) / 3)


def test_beam3():
    r, _ = run(beam=3)
    assert r.tokens == [2, 4]
    assert text_of(r.tokens) == "night falls"
    assert r.norm_score == pytest.approx(math.log(0.54) / 3)


def test_nothing_finished():
    r, _ = run(beam=2, max_new_tokens=1)
    assert r.tokens is None
    assert r.score == float("-inf") and r.norm_score == float("-inf")
    assert r.best_partial == [2]


def test_scorer_gets_full_prefixes():
    seen = []

    class Spy(ScriptScorer):
        def next_log_probs(self, prefixes):
            seen.append([list(p) for p in prefixes])
            return super().next_log_probs(prefixes)

    beam_search(Spy(SCRIPT, prompt_len=2), PROMPT, fake_table(), None, None, beam=2)
    assert seen[0] == [[7, 7]]
    assert seen[1] == [[7, 7, 2], [7, 7, 5]]


def test_topk1():
    r, _ = run(beam=2, topk=1)
    assert r.tokens == [2, 4]
    assert r.best_partial == []


def test_unlikely_eos_in_topk_does_not_end_the_search():
    # Regression: EOS is in every hypothesis's top-k but very unlikely. Counting each such EOS as
    # finished stopped the search after one token; ranked against the other continuations it never
    # enters the beam, and the likely three-token sequence wins.
    script = {(): {2: 0.5, 5: 0.5},
              (2,): {4: 0.99, 0: 0.01}, (5,): {6: 0.99, 0: 0.01},
              (2, 4): {7: 0.99, 0: 0.01}, (5, 6): {7: 0.99, 0: 0.01},
              (2, 4, 7): {0: 1.0}, (5, 6, 7): {0: 1.0}}
    r = beam_search(ScriptScorer(script, prompt_len=0), [], fake_table(), None, None, beam=2, topk=50)
    assert len(r.tokens) == 3
    assert text_of(r.tokens) in ("night falls is", "day day is")


def test_finished_count_only_includes_kept_continuations():
    # beam=2: at step 2 both hypotheses could end, but only the kept EOS continuation counts, so the
    # search goes on and finds the longer, more likely sequence.
    script = {(): {2: 0.9, 5: 0.1}, (2,): {4: 0.8, 0: 0.2}, (5,): {0: 1.0}, (2, 4): {0: 1.0}}
    r = beam_search(ScriptScorer(script, prompt_len=0), [], fake_table(), None, None, beam=2, topk=50)
    assert text_of(r.tokens) == "night falls"
