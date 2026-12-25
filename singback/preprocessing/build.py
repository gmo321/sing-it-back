"""Data pipeline: raw corpus to couplets.jsonl + manifest.json. CLI: python -m singback.preprocessing.build"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

from tqdm import tqdm

from singback.config import cmudict_path, couplets_path, load_config, yu_dir
from singback.constants import SEED, YU_COMMIT
from singback.preprocessing.clean import build_couplets, extract_clean_lines, is_cmu_consistent
from singback.preprocessing.keywords import sample_keywords
from singback.preprocessing.raw import (
    list_song_ids,
    load_song_paths,
    read_sentence_parsing,
    read_sentence_word_parsing,
)
from singback.preprocessing.split import assign_split, choose_subset, dedup_across_splits, title_group
from singback.text.cmu import CmuDict
from singback.utils import get_logger, sha256_file, write_jsonl

log = get_logger("singback.build")

N_TEST_SUBSET = 500
N_DEV_SUBSET = 200

_COUNT_KEYS = (
    "songs_read", "sentence_lines", "clean_lines", "songs_with_clean_lines",
    "cmu_consistent_lines", "couplets_before_dedup", "songs_with_couplets",
    "couplets", "train", "dev", "test", "dev200", "test500",
    "title_groups", "title_groups_multi_song",
)


def build_all(cfg: dict) -> dict:
    """Run the pipeline, write couplets.jsonl + manifest.json, and return the manifest.

    Pipeline: read both parsings of every song, keep the clean CMU-consistent lines, build
    couplets, give each a title group and split, remove cross-split duplicates, pick the
    dev200 / test500 subsets, sample keywords, sort and write.
    """
    yu = yu_dir(cfg)
    cmu_file = cmudict_path(cfg)
    cmu = CmuDict(cmu_file)
    paths = load_song_paths(yu / "listSongID.txt")

    counts = dict.fromkeys(_COUNT_KEYS, 0)
    songs_in_group: defaultdict[str, set[str]] = defaultdict(set)   # only counted, never iterated for order
    couplets: list[dict] = []
    skipped = 0

    for song_id in tqdm(list_song_ids(yu), desc="songs"):
        try:
            sent_lines = read_sentence_parsing(yu / "Sentence_Parsing" / f"{song_id}.npy")
            word_lines = read_sentence_word_parsing(yu / "Sentence_and_Word_Parsing" / f"{song_id}.npy")
        except Exception as err:                                      # a bad file must not stop the run
            log.warning("skipping song %s: %s: %s", song_id, type(err).__name__, err)
            skipped += 1
            continue

        group = title_group(song_id, paths.get(song_id))
        songs_in_group[group].add(song_id)
        clean = extract_clean_lines(song_id, sent_lines, word_lines)
        consistent = [line for line in clean if is_cmu_consistent(line, cmu)]
        song_couplets = build_couplets(consistent)

        counts["songs_read"] += 1
        counts["sentence_lines"] += len(sent_lines)
        counts["clean_lines"] += len(clean)
        counts["songs_with_clean_lines"] += 1 if clean else 0
        counts["cmu_consistent_lines"] += len(consistent)
        counts["songs_with_couplets"] += 1 if song_couplets else 0     # counted before dedup

        split = assign_split(group)
        for couplet in song_couplets:
            couplet["title_group"] = group
            couplet["split"] = split
        couplets.extend(song_couplets)

    counts["couplets_before_dedup"] = len(couplets)
    couplets = dedup_across_splits(couplets)

    test500 = choose_subset(couplets, "test", N_TEST_SUBSET)
    dev200 = choose_subset(couplets, "dev", N_DEV_SUBSET)
    for couplet in couplets:
        if couplet["couplet_id"] in test500:
            couplet["subset"] = "test500"
        elif couplet["couplet_id"] in dev200:
            couplet["subset"] = "dev200"
        else:
            couplet["subset"] = None
        couplet["keywords"] = sample_keywords(couplet, cmu)

    couplets.sort(key=lambda c: (c["song_id"], c["line_idx"]))

    split_counts = Counter(c["split"] for c in couplets)
    counts["couplets"] = len(couplets)
    counts["train"] = split_counts["train"]
    counts["dev"] = split_counts["dev"]
    counts["test"] = split_counts["test"]
    counts["dev200"] = len(dev200)
    counts["test500"] = len(test500)
    counts["title_groups"] = len(songs_in_group)
    counts["title_groups_multi_song"] = sum(1 for songs in songs_in_group.values() if len(songs) > 1)

    out_path = couplets_path(cfg)
    write_jsonl(out_path, couplets)

    manifest = {
        "counts": counts,
        "sha256": {"couplets.jsonl": sha256_file(out_path)},
        "seed": SEED,
        "yu_commit": YU_COMMIT,
        "cmudict_sha256": sha256_file(cmu_file),
    }
    with open(out_path.parent / "manifest.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
        f.write("\n")

    if skipped:
        log.warning("%d song(s) skipped because a file could not be loaded", skipped)
    log.info("done: %d songs read, %d skipped, %d couplets written to %s", counts["songs_read"], skipped,
             counts["couplets"], out_path)
    return manifest


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Build data/processed/couplets.jsonl and manifest.json.")
    parser.add_argument("--config", default=None, help="path to a config YAML (default: configs/default.yaml)")
    args = parser.parse_args()

    manifest = build_all(load_config(args.config))
    for name, value in manifest["counts"].items():
        print(f"{name}: {value}")
    print(f"sha256 couplets.jsonl: {manifest['sha256']['couplets.jsonl']}")


if __name__ == "__main__":
    main()
