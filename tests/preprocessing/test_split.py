"""Tests for the split, dedup and subset functions."""
from __future__ import annotations

import random
from collections import Counter

import pytest

from singback.preprocessing import split
from singback.preprocessing.split import assign_split, choose_subset, couplet_text, dedup_across_splits


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _c(song_id, line_idx, text, split_name="test"):
    """A minimal couplet. `text` is "<line 1>|<line 2>" (words separated by spaces)."""
    first, second = text.split("|")
    return {
        "couplet_id": f"{song_id}:{line_idx}",
        "song_id": song_id,
        "line_idx": line_idx,
        "split": split_name,
        "lines": [{"words": first.split()}, {"words": second.split()}],
    }


def _ids(couplets):
    return [c["couplet_id"] for c in couplets]


# --------------------------------------------------------------------------- #
# couplet_text
# --------------------------------------------------------------------------- #
def test_couplet_text_of_the_memory_fixture(memory):
    assert couplet_text(memory) == "another night is over\nanother day is dawning"


def test_couplet_text_joins_words_with_single_spaces_and_one_newline():
    assert couplet_text(_c("s", 0, "a b c|d e")) == "a b c\nd e"
    assert not couplet_text(_c("s", 0, "a|b")).endswith("\n")


# --------------------------------------------------------------------------- #
# assign_split
# --------------------------------------------------------------------------- #
def test_assign_split_is_deterministic():
    assert [assign_split("memory") for _ in range(5)] == [assign_split("memory")] * 5


def test_assign_split_golden_values():
    # Pinned so the split can never silently change between machines or library versions.
    assert [assign_split(f"g{i}") for i in range(12)] == [
        "train", "train", "test", "test", "train", "train", "dev", "train", "train", "train", "train", "dev"]
    assert assign_split("memory") == "dev"
    assert assign_split("whatislove") == "train"
    assert assign_split("id:abc") == "train"


def test_assign_split_shares_over_1000_groups():
    counts = Counter(assign_split(f"g{i}") for i in range(1000))
    assert set(counts) == {"train", "dev", "test"}
    assert 0.75 <= counts["train"] / 1000 <= 0.85
    assert 0.06 <= counts["dev"] / 1000 <= 0.14
    assert 0.06 <= counts["test"] / 1000 <= 0.14


def test_assign_split_depends_on_the_seed():
    differing = sum(assign_split(f"g{i}", seed=13) != assign_split(f"g{i}", seed=14) for i in range(200))
    assert differing > 0


def test_assign_split_default_seed_is_the_project_seed():
    from singback.constants import SEED

    assert all(assign_split(f"g{i}") == assign_split(f"g{i}", seed=SEED) for i in range(50))


@pytest.mark.parametrize("h,expected", [
    (0.0, "train"), (0.7999, "train"),
    (0.8, "dev"), (0.8999, "dev"),
    (0.9, "test"), (0.9999, "test"),
])
def test_assign_split_thresholds(monkeypatch, h, expected):
    monkeypatch.setattr(split, "stable_hash01", lambda text: h)
    assert assign_split("anything") == expected


def test_assign_split_hashes_seed_and_group(monkeypatch):
    seen = []
    monkeypatch.setattr(split, "stable_hash01", lambda text: seen.append(text) or 0.0)
    assign_split("memory")
    assign_split("memory", seed=5)
    assert seen == ["13:split:memory", "5:split:memory"]


# --------------------------------------------------------------------------- #
# dedup_across_splits
# --------------------------------------------------------------------------- #
T1, T2, T3 = "a b|c d", "e f|g h", "i j|k l"


def test_dedup_worked_example():
    couplets = [
        _c("s1", 0, T1, "train"),
        _c("s2", 0, T1, "dev"), _c("s2", 1, T2, "dev"),
        _c("s3", 0, T2, "test"), _c("s3", 1, T3, "test"),
    ]
    kept = dedup_across_splits(couplets)
    assert [(c["split"], couplet_text(c)) for c in kept] == [
        ("train", couplet_text(couplets[0])),       # T1
        ("dev", couplet_text(couplets[2])),         # T2
        ("test", couplet_text(couplets[4])),        # T3
    ]


def test_test_couplet_matching_train_is_removed():
    kept = dedup_across_splits([_c("a", 0, T1, "train"), _c("b", 0, T1, "test"), _c("b", 1, T2, "test")])
    assert _ids(kept) == ["a:0", "b:1"]


def test_dev_couplet_matching_test_is_kept_and_test_one_is_removed():
    # the text is in dev and test only: dev stays, test goes
    kept = dedup_across_splits([_c("d", 0, T1, "dev"), _c("t", 0, T1, "test")])
    assert _ids(kept) == ["d:0"]


def test_train_is_never_reduced():
    train = [_c("a", 0, T1, "train"), _c("b", 0, T1, "train"), _c("c", 0, T1, "train")]   # identical texts
    assert dedup_across_splits(train) == train


def test_duplicates_inside_one_split_are_not_removed():
    dev = [_c("a", 0, T1, "dev"), _c("b", 0, T1, "dev")]
    assert _ids(dedup_across_splits(dev)) == ["a:0", "b:0"]


def test_dedup_preserves_the_input_order():
    couplets = [
        _c("t", 0, T3, "test"), _c("a", 0, T1, "train"), _c("d", 0, T2, "dev"),
        _c("t", 1, T1, "test"), _c("a", 1, T2, "train"), _c("d", 1, T3, "dev"),
    ]
    # removed: t:1 (T1 in train); d:0 (T2 in train); t:0 (T3 in dev, which is d:1)
    assert _ids(dedup_across_splits(couplets)) == ["a:0", "a:1", "d:1"]


def test_dedup_compares_text_exactly():
    kept = dedup_across_splits([_c("a", 0, "a b|c d", "train"), _c("b", 0, "a b|c e", "test")])
    assert _ids(kept) == ["a:0", "b:0"]


def test_dedup_of_an_empty_list():
    assert dedup_across_splits([]) == []


def test_dedup_returns_a_new_list_and_leaves_the_input_alone():
    couplets = [_c("a", 0, T1, "train"), _c("b", 0, T1, "test")]
    kept = dedup_across_splits(couplets)
    assert len(couplets) == 2 and kept is not couplets


# --------------------------------------------------------------------------- #
# choose_subset
# --------------------------------------------------------------------------- #
def _worked_example():
    return [_c("s", 3, "a b|c d"), _c("s", 4, "e f|g h"), _c("s", 5, "i j|k l"), _c("t", 0, "m n|o p")]


@pytest.mark.parametrize("seed", range(40))
def test_subset_worked_example_for_many_seeds(seed):
    chosen = choose_subset(_worked_example(), "test", 10, seed=seed)
    assert "t:0" in chosen
    assert not ({"s:3", "s:4"} <= chosen)            # they share line 4
    assert not ({"s:4", "s:5"} <= chosen)            # they share line 5
    assert len(chosen) in (2, 3)
    assert chosen in ({"s:4", "t:0"}, {"s:3", "s:5", "t:0"})


def test_subset_n_one_returns_exactly_one():
    assert len(choose_subset(_worked_example(), "test", 1)) == 1


def test_subset_is_deterministic():
    couplets = _worked_example()
    assert choose_subset(couplets, "test", 10) == choose_subset(list(reversed(couplets)), "test", 10)


def test_subset_returns_a_set_of_ids():
    chosen = choose_subset(_worked_example(), "test", 10)
    assert isinstance(chosen, set) and all(isinstance(i, str) for i in chosen)


def test_identical_texts_never_appear_together():
    couplets = [_c("a", 0, T1), _c("b", 7, T1), _c("c", 3, T1), _c("d", 0, T2)]
    chosen = choose_subset(couplets, "test", 10)
    assert len(chosen & {"a:0", "b:7", "c:3"}) == 1
    assert "d:0" in chosen


def test_fewer_candidates_than_n_is_not_an_error():
    assert choose_subset(_worked_example(), "test", 500) <= {"s:3", "s:4", "s:5", "t:0"}
    assert choose_subset([], "test", 10) == set()


def test_n_zero_gives_an_empty_set():
    assert choose_subset(_worked_example(), "test", 0) == set()


def test_only_couplets_of_the_requested_split_are_used():
    couplets = [_c("a", 0, T1, "train"), _c("b", 0, T2, "dev"), _c("c", 0, T3, "test")]
    assert choose_subset(couplets, "dev", 10) == {"b:0"}
    assert choose_subset(couplets, "test", 10) == {"c:0"}
    assert choose_subset(couplets, "train", 10) == {"a:0"}


def test_couplets_of_different_songs_do_not_conflict_on_line_idx():
    couplets = [_c("a", 3, T1), _c("b", 4, T2), _c("c", 2, T3)]
    assert choose_subset(couplets, "test", 10) == {"a:3", "b:4", "c:2"}


def test_couplets_two_lines_apart_do_not_share_a_line():
    couplets = [_c("s", 3, T1), _c("s", 5, T2)]
    assert choose_subset(couplets, "test", 10) == {"s:3", "s:5"}


def test_walk_follows_the_hash_order(monkeypatch):
    ranks = {"s:4": 0.1, "s:3": 0.2, "s:5": 0.3, "t:0": 0.4}
    monkeypatch.setattr(split, "stable_hash01", lambda text: ranks[text.split("subset:")[1]])
    assert choose_subset(_worked_example(), "test", 10) == {"s:4", "t:0"}        # s:4 first blocks s:3 and s:5
    assert choose_subset(_worked_example(), "test", 1) == {"s:4"}                # stops after n
    ranks.update({"s:3": 0.1, "s:4": 0.2, "s:5": 0.3})
    assert choose_subset(_worked_example(), "test", 10) == {"s:3", "s:5", "t:0"}


def test_hash_ties_are_broken_by_couplet_id(monkeypatch):
    monkeypatch.setattr(split, "stable_hash01", lambda text: 0.5)
    assert choose_subset(_worked_example(), "test", 10) == {"s:3", "s:5", "t:0"}  # ids in order: s:3, s:4, s:5, t:0
    assert choose_subset(_worked_example(), "test", 2) == {"s:3", "s:5"}


def test_subset_hashes_seed_and_couplet_id(monkeypatch):
    seen = []
    monkeypatch.setattr(split, "stable_hash01", lambda text: seen.append(text) or 0.5)
    choose_subset([_c("s", 3, T1)], "test", 5, seed=7)
    assert seen == ["7:subset:s:3"]


def test_different_seeds_can_choose_differently():
    rng = random.Random(0)
    couplets = [_c(f"s{i}", 0, f"w{i} x|y{i} z") for i in range(300)]
    rng.shuffle(couplets)
    assert choose_subset(couplets, "test", 20, seed=1) != choose_subset(couplets, "test", 20, seed=2)


def test_random_pool_never_has_overlapping_or_duplicate_couplets():
    rng = random.Random(1)
    couplets = []
    for song in range(15):
        for idx in range(40):
            if rng.random() < 0.6:                                   # a song's usable lines have gaps
                couplets.append(_c(f"s{song}", idx, f"w{rng.randrange(60)} a|w{rng.randrange(60)} b", "test"))
    rng.shuffle(couplets)
    chosen = choose_subset(couplets, "test", 100)
    by_id = {c["couplet_id"]: c for c in couplets}
    picked = [by_id[i] for i in chosen]
    assert len(picked) == 100
    assert len({couplet_text(c) for c in picked}) == len(picked)                              # unique texts
    positions = {(c["song_id"], c["line_idx"]) for c in picked}
    assert not any((s, i + 1) in positions for s, i in positions)                              # no shared line
    assert chosen == choose_subset(rng.sample(couplets, len(couplets)), "test", 100)          # order-independent
