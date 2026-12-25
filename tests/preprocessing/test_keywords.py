"""Tests for the keyword sampler."""
from __future__ import annotations

import random

import pytest

from singback.constants import FILLERS, STOPWORDS
from singback.preprocessing import keywords
from singback.preprocessing.keywords import sample_keywords
from singback.text.cmu import CmuDict


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _couplet(first, second, couplet_id="x:0"):
    return {"couplet_id": couplet_id, "lines": [{"words": list(first)}, {"words": list(second)}]}


def _cmu(tmp_path, words):
    """A dictionary that contains exactly these words (the pronunciation itself does not matter here)."""
    path = tmp_path / "d.dict"
    path.write_text("".join(f"{w} AH1\n" for w in words), encoding="utf-8")
    return CmuDict(path)


def _first_appearance(couplet):
    order = []
    for line in couplet["lines"]:
        for w in line["words"]:
            if w not in order:
                order.append(w)
    return order


# --------------------------------------------------------------------------- #
# The card's three examples
# --------------------------------------------------------------------------- #
def test_memory_couplet(memory, tiny_cmu_path):
    cmu = CmuDict(tiny_cmu_path)
    candidates = ["another", "night", "day", "dawning"]          # "is" and "over" are stop words
    result = sample_keywords(memory, cmu)
    assert len(result) == 2
    assert all(w in candidates for w in result)
    assert result == [w for w in candidates if w in result]       # in couplet order
    assert result == sample_keywords(memory, cmu)                 # two calls agree


def test_no_candidates_falls_back_to_all_distinct_words(tmp_path):
    cmu = _cmu(tmp_path, ["oh", "la", "it", "is", "so"])
    couplet = _couplet(["oh", "la", "la"], ["it", "is", "so"])
    result = sample_keywords(couplet, cmu)
    assert len(result) == 2
    assert set(result) <= {"oh", "la", "it", "is", "so"}
    order = _first_appearance(couplet)
    assert result == sorted(result, key=order.index)              # couplet order
    assert result == sample_keywords(couplet, cmu)


def test_single_candidate(tmp_path):
    cmu = _cmu(tmp_path, ["love", "you", "and", "i"])
    assert sample_keywords(_couplet(["i", "love", "you"], ["you", "and", "i"]), cmu) == ["love"]


# --------------------------------------------------------------------------- #
# Candidate rules
# --------------------------------------------------------------------------- #
def test_seeds_give_different_results_on_the_memory_couplet(memory, tiny_cmu_path):
    cmu = CmuDict(tiny_cmu_path)
    results = {tuple(sample_keywords(memory, cmu, seed=s)) for s in range(1, 21)}
    assert len(results) >= 2


def test_word_not_in_the_dictionary_is_never_picked_while_candidates_exist(tmp_path):
    cmu = _cmu(tmp_path, ["night", "day", "another"])
    couplet = _couplet(["zzyzx", "night", "day"], ["zzyzx", "another"])
    for seed in range(1, 60):
        assert "zzyzx" not in sample_keywords(couplet, cmu, seed=seed)


def test_stop_words_are_never_picked_while_candidates_exist(tmp_path):
    words = ["night", "day", "over", "into", "about", "through"]
    cmu = _cmu(tmp_path, words)
    assert {"over", "into", "about", "through"} <= STOPWORDS
    couplet = _couplet(["night", "over", "into"], ["day", "about", "through"])
    for seed in range(1, 60):
        assert set(sample_keywords(couplet, cmu, seed=seed)) == {"night", "day"}


def test_fillers_are_never_picked_while_candidates_exist(tmp_path):
    cmu = _cmu(tmp_path, ["yeah", "night", "day", "ooh", "doo"])
    assert {"yeah", "ooh", "doo"} <= FILLERS
    couplet = _couplet(["yeah", "night", "ooh"], ["day", "doo", "yeah"])
    for seed in range(1, 40):
        assert set(sample_keywords(couplet, cmu, seed=seed)) == {"night", "day"}


def test_short_words_are_not_candidates(tmp_path):
    cmu = _cmu(tmp_path, ["go", "up", "night", "day"])
    couplet = _couplet(["go", "night", "up"], ["day", "go"])
    for seed in range(1, 40):
        assert set(sample_keywords(couplet, cmu, seed=seed)) == {"night", "day"}


def test_three_letter_words_are_long_enough(tmp_path):
    cmu = _cmu(tmp_path, ["sun", "sky"])
    assert sample_keywords(_couplet(["sun"], ["sky"]), cmu) == ["sun", "sky"]


def test_repeated_words_count_once(tmp_path):
    cmu = _cmu(tmp_path, ["night", "day"])
    couplet = _couplet(["night", "night", "day"], ["night"])
    assert sample_keywords(couplet, cmu) == ["night", "day"]      # 2 distinct candidates, both picked


# --------------------------------------------------------------------------- #
# Fallbacks, in order
# --------------------------------------------------------------------------- #
def test_fallback_1_takes_long_non_filler_words_even_if_not_in_the_dictionary(tmp_path):
    cmu = _cmu(tmp_path, ["night"])                               # none of the couplet's words is in it
    couplet = _couplet(["zzyzx", "flurp", "la"], ["la", "oh"])
    assert sample_keywords(couplet, cmu) == ["zzyzx", "flurp"]


def test_fallback_1_includes_stop_words(tmp_path):
    cmu = _cmu(tmp_path, ["you", "and"])
    couplet = _couplet(["you", "and", "la"], ["oh", "la"])
    assert sample_keywords(couplet, cmu) == ["you", "and"]


def test_fallback_1_can_give_a_single_word(tmp_path):
    cmu = _cmu(tmp_path, ["you"])
    assert sample_keywords(_couplet(["you", "la"], ["oh", "la"]), cmu) == ["you"]


def test_fallback_2_is_used_when_fallback_1_is_empty(tmp_path):
    cmu = _cmu(tmp_path, [])
    couplet = _couplet(["oh"], ["la"])                            # both short and fillers
    assert sample_keywords(couplet, cmu) == ["oh", "la"]


def test_candidates_beat_the_fallbacks(tmp_path):
    cmu = _cmu(tmp_path, ["night"])
    couplet = _couplet(["night", "zzyzx", "flurp"], ["love", "la"])
    for seed in range(1, 40):
        assert sample_keywords(couplet, cmu, seed=seed) == ["night"]   # the only real candidate


# --------------------------------------------------------------------------- #
# Result shape and determinism
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n_candidates", [1, 2, 3, 6])
def test_result_has_one_or_two_distinct_words(tmp_path, n_candidates):
    words = ["alpha", "bravo", "candle", "delta", "eagle", "falcon"][:n_candidates]
    cmu = _cmu(tmp_path, words)
    couplet = _couplet(words[:3], words[3:] or words[:1])
    result = sample_keywords(couplet, cmu)
    assert len(result) == min(2, n_candidates)
    assert len(result) == len(set(result))


def test_result_is_in_order_of_first_appearance_for_many_couplets(tmp_path):
    rng = random.Random(0)
    vocab = [f"word{chr(97 + i)}" for i in range(12)]
    cmu = _cmu(tmp_path, vocab)
    for n in range(40):
        first, second = rng.sample(vocab, 5), rng.sample(vocab, 5)
        couplet = _couplet(first, second, couplet_id=f"s:{n}")
        result = sample_keywords(couplet, cmu)
        order = _first_appearance(couplet)
        assert 1 <= len(result) <= 2
        assert result == sorted(result, key=order.index)


def test_same_inputs_give_the_same_result_each_time(memory, tiny_cmu_path):
    cmu_a, cmu_b = CmuDict(tiny_cmu_path), CmuDict(tiny_cmu_path)
    assert [sample_keywords(memory, cmu_a) for _ in range(5)] == [sample_keywords(memory, cmu_b)] * 5


def test_different_couplet_ids_can_get_different_keywords(tmp_path):
    cmu = _cmu(tmp_path, ["alpha", "bravo", "candle", "delta", "eagle", "falcon"])
    words = ["alpha", "bravo", "candle", "delta", "eagle", "falcon"]
    results = {tuple(sample_keywords(_couplet(words[:3], words[3:], couplet_id=f"s:{i}"), cmu)) for i in range(30)}
    assert len(results) > 1


def test_the_random_generator_is_seeded_with_seed_and_couplet_id(tmp_path, monkeypatch):
    seeds = []
    real_random = random.Random

    class Recording(real_random):
        def __init__(self, seed=None):
            seeds.append(seed)
            super().__init__(seed)

    monkeypatch.setattr(keywords.random, "Random", Recording)
    cmu = _cmu(tmp_path, ["night", "day"])
    sample_keywords(_couplet(["night"], ["day"], couplet_id="song:7"), cmu)
    sample_keywords(_couplet(["night"], ["day"], couplet_id="song:7"), cmu, seed=5)
    assert seeds == ["13:kw:song:7", "5:kw:song:7"]


def test_default_seed_is_the_project_seed(memory, tiny_cmu_path):
    from singback.constants import SEED

    cmu = CmuDict(tiny_cmu_path)
    assert sample_keywords(memory, cmu) == sample_keywords(memory, cmu, seed=SEED)


def test_the_couplet_is_not_modified(memory, tiny_cmu_path):
    import copy

    before = copy.deepcopy(memory)
    sample_keywords(memory, CmuDict(tiny_cmu_path))
    assert memory == before
