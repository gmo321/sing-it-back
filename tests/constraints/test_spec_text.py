"""Tests for lyric-derived specs and reproducible random masking."""
import random

from singback.constraints.spec import CoupletSpec, LineSpec, mask_line_spec, spec_from_words, training_spec
from singback.text.cmu import CmuDict


def test_spec_from_words_examples(tiny_cmu_path):
    cmu = CmuDict(tiny_cmu_path)
    assert spec_from_words(
        ["another", "night", "is", "over"], cmu, [3, 1, 1, 2]
    ) == LineSpec(7, (2, 4, 6), (4, 5, 6))
    assert spec_from_words(
        ["we", "walk", "into", "the", "sun"], cmu, [1, 1, 2, 1, 1]
    ) == LineSpec(6, (2, 3, 6), (2, 3, 5, 6))


def test_mask_extremes():
    full = LineSpec(7, (2, 4, 6), (4, 5, 6))
    assert mask_line_spec(full, random.Random(1), p_stress=1.0, p_word_start=0.0) == LineSpec(
        7, (2, 4, 6), ()
    )
    assert mask_line_spec(full, random.Random(1), p_stress=0.0, p_word_start=1.0) == LineSpec(
        7, (), (4, 5, 6)
    )


def test_mask_draw_order():
    class StubRng:
        def __init__(self):
            self.draws = iter([0.1, 0.9, 0.4, 0.2, 0.5, 0.25])
            self.calls = 0

        def random(self):
            self.calls += 1
            return next(self.draws)

    rng = StubRng()
    assert mask_line_spec(LineSpec(7, (2, 4, 6), (4, 5, 6)), rng) == LineSpec(
        7, (2, 6), (4, 6)
    )
    assert rng.calls == 6


def test_oov_increases_length_and_marks_word_start(tiny_cmu_path):
    cmu = CmuDict(tiny_cmu_path)
    base = spec_from_words(["night"], cmu, [1])
    with_oov = spec_from_words(["night", "zzyzx"], cmu, [1, 1])
    assert with_oov.n_syllables == base.n_syllables + 1
    assert with_oov.long_positions == base.long_positions
    assert with_oov.word_start_positions == (2,)


def test_training_spec_deterministic(tiny_cmu_path):
    cmu = CmuDict(tiny_cmu_path)
    couplet = {
        "couplet_id": "memory",
        "lines": [
            {"words": ["another", "night", "is", "over"], "syllables_per_word": [3, 1, 1, 2]},
            {"words": ["another", "night", "is", "over"], "syllables_per_word": [3, 1, 1, 2]},
        ],
    }
    a = training_spec(couplet, cmu)
    assert a == training_spec(couplet, cmu)
    assert isinstance(a, CoupletSpec)
    for line in a.lines:
        assert line.n_syllables == 7
        assert set(line.long_positions) <= {2, 4, 6}
        assert set(line.word_start_positions) <= {4, 5, 6}


def test_statistical_sanity_over_six_couplets(tiny_cmu_path, tiny_couplets):
    cmu = CmuDict(tiny_cmu_path)
    assert len(tiny_couplets) == 6
    total_possible = 0
    for couplet in tiny_couplets:
        for line in couplet["lines"]:
            total_possible += len(spec_from_words(line["words"], cmu, line["syllables_per_word"]).long_positions)
    assert total_possible > 0
    total_kept = sum(
        len(line.long_positions)
        for seed in range(200)
        for couplet in tiny_couplets
        for line in training_spec(couplet, cmu, seed=seed).lines
    )
    fraction = total_kept / (total_possible * 200)
    assert 0.20 <= fraction <= 0.80
