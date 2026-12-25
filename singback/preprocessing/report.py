"""Data report: statistics of couplets.jsonl and a check against the numbers claimed in the proposal.

CLI (run from project/):  python -m singback.preprocessing.report
Writes results/data_report.md. The report contains numbers and single keywords only, no lyrics.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from singback.config import couplets_path, load_config, project_root, yu_dir
from singback.constants import PAUSE_MIN_REST
from singback.preprocessing.load import load_couplets
from singback.utils import get_logger, sha256_file

log = get_logger("singback.report")

TOP_KEYWORDS = 15
SENTENCE_DIR = "Sentence_Parsing"
WORD_DIR = "Sentence_and_Word_Parsing"

# Values claimed at proposal time (see the T-020 card).
CLAIMED = {
    "files": (7574, 7489),
    "songs_read": 7489,
    "clean_lines": 72756,
    "clean_share": 22.9,
    "songs_with_clean_lines": 6058,
    "cmu_consistent_lines": 63114,
    "couplets_before_dedup": 27095,
    "songs_with_couplets": 4374,
    "length_max": 10,
    "length_median": 6,
    "title_groups_multi_song": 266,
}
TOLERANCE_CLEAN = 0.02          # R-V-02: +-2% relative
TOLERANCE_CMU = 0.03            # R-V-03: +-3% relative
TOLERANCE_COUPLETS = 0.15       # R-V-04: +-15% relative
MAX_LENGTH_LIMIT = 12           # R-V-05: max <= 12
MEDIAN_LENGTH_RANGE = (5, 7)    # R-V-05: median between 5 and 7


# --------------------------------------------------------------------------- #
# Small formatting helpers
# --------------------------------------------------------------------------- #
def _n(value) -> str:
    """Format a count with thousands separators ("n/a" if missing)."""
    return "n/a" if value is None else f"{value:,}"


def _g(value):
    """Show whole floats as integers (a median of 6.0 prints as 6)."""
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _pct(part: float, whole: float) -> str:
    return "n/a" if not whole else f"{100 * part / whole:.1f}%"


def _rel(measured, claimed) -> float | None:
    """Relative difference in percent (None if it cannot be computed)."""
    if measured is None or not claimed:
        return None
    return 100 * (measured - claimed) / claimed


def _rel_text(measured, claimed) -> str:
    rel = _rel(measured, claimed)
    return "n/a" if rel is None else f"{rel:+.2f}%"


def _table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _verdict(flags: list[bool | None]) -> str:
    """yes / no / n/a from per-quantity checks (None = not measured)."""
    if any(flag is False for flag in flags):
        return "no"
    if any(flag is None for flag in flags):
        return "n/a"
    return "yes"


def _within(measured, claimed, tolerance: float) -> bool | None:
    rel = _rel(measured, claimed)
    return None if rel is None else abs(rel) <= 100 * tolerance + 1e-9


# --------------------------------------------------------------------------- #
# Statistics over the couplets
# --------------------------------------------------------------------------- #
def _all_lines(couplets: list[dict]) -> list[dict]:
    """Both lines of every couplet (a line shared by two overlapping couplets counts twice)."""
    return [line for couplet in couplets for line in couplet["lines"]]


def _n_pauses(couplet: dict) -> int:
    """Pauses in a couplet: notes at position >= 2 of their line with rest_before >= PAUSE_MIN_REST."""
    return sum(
        1
        for line in couplet["lines"]
        for position, note in enumerate(line["notes"], start=1)
        if position >= 2 and note[2] >= PAUSE_MIN_REST
    )


def _duration_shares(lines: list[dict]) -> tuple[int, int, int]:
    """Notes strictly above, strictly below, and equal to the median duration of their line."""
    long = short = equal = 0
    for line in lines:
        durations = [note[1] for note in line["notes"]]
        if not durations:
            continue
        median = statistics.median(durations)
        long += sum(d > median for d in durations)
        short += sum(d < median for d in durations)
        equal += sum(d == median for d in durations)
    return long, short, equal


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #
def build_report(couplets: list[dict], manifest: dict) -> str:
    """Return the data report as Markdown (pure: no file access).

    `manifest` may carry an extra key "file_counts" ({"Sentence_Parsing": n, "Sentence_and_Word_Parsing": n}),
    which main() adds by counting the raw files.
    """
    counts = manifest.get("counts", {})
    get = counts.get
    lines = _all_lines(couplets)
    lengths = [len(line["notes"]) for line in lines]
    length_max = max(lengths) if lengths else None
    length_median = _g(statistics.median(lengths)) if lengths else None

    out: list[str] = ["# Data report", "",
                      "Statistics of `data/processed/couplets.jsonl`. Numbers and single keywords only: no lyrics.", ""]

    # ---- pipeline counts (from the manifest)
    out += ["## Pipeline counts", ""]
    clean, sentence = get("clean_lines"), get("sentence_lines")
    rows = [
        ["Songs read (both parsings present)", _n(get("songs_read")), ""],
        ["Sentence lines (all)", _n(sentence), ""],
        ["Clean lines", _n(clean), _pct(clean, sentence) + " of sentence lines" if clean is not None and sentence else ""],
        ["Songs with at least one clean line", _n(get("songs_with_clean_lines")), ""],
        ["CMU-consistent clean lines", _n(get("cmu_consistent_lines")),
         _pct(get("cmu_consistent_lines"), clean) + " of clean lines" if clean else ""],
        ["Couplets before dedup", _n(get("couplets_before_dedup")), ""],
        ["Songs with at least one couplet", _n(get("songs_with_couplets")), "counted before dedup"],
        ["Couplets after dedup (final)", _n(len(couplets)), ""],
        ["Couplets removed by dedup", _n(None if get("couplets_before_dedup") is None
                                         else get("couplets_before_dedup") - len(couplets)), ""],
        ["Title groups", _n(get("title_groups")), ""],
        ["Title groups with more than one song", _n(get("title_groups_multi_song")), ""],
    ]
    out += [_table(["Quantity", "Value", "Note"], rows), ""]

    # ---- splits and subsets
    split_couplets = Counter(c["split"] for c in couplets)
    split_songs = {name: len({c["song_id"] for c in couplets if c["split"] == name}) for name in ("train", "dev", "test")}
    total = len(couplets)
    out += ["## Splits and subsets", ""]
    rows = [[name, _n(split_couplets[name]), _pct(split_couplets[name], total), _n(split_songs[name])]
            for name in ("train", "dev", "test")]
    out += [_table(["Split", "Couplets", "Share of couplets", "Songs"], rows), ""]
    subset_sizes = Counter(c["subset"] for c in couplets)
    out += [_table(["Evaluation subset", "Couplets"],
                   [["dev200", _n(subset_sizes["dev200"])], ["test500", _n(subset_sizes["test500"])]]), "",
            "The split is by title group, so the couplet shares differ from the 80/10/10 split of the groups.", ""]

    # ---- syllables per line
    histogram = Counter(lengths)
    out += ["## Syllables per line", "",
            "Over all lines of all couplets (a line that belongs to two overlapping couplets is counted twice). "
            "The length of a line is its number of notes.", ""]
    rows = [[length, _n(histogram[length]), _pct(histogram[length], len(lengths))] for length in sorted(histogram)]
    out += [_table(["Syllables", "Lines", "Share"], rows), "",
            f"Maximum: {length_max if length_max is not None else 'n/a'}; "
            f"median: {length_median if length_median is not None else 'n/a'}.", ""]

    # ---- pauses per couplet
    pause_counts = Counter(min(_n_pauses(c), 3) for c in couplets)
    out += ["## Pauses per couplet", "",
            f"A pause is a note at position 2 or later in its line with a rest of at least {PAUSE_MIN_REST:g} beat before it.", ""]
    labels = {0: "0", 1: "1", 2: "2", 3: "3+"}
    rows = [[labels[k], _n(pause_counts[k]), _pct(pause_counts[k], total)] for k in range(4)]
    out += [_table(["Pauses", "Couplets", "Share"], rows), ""]

    # ---- note durations
    long, short, equal = _duration_shares(lines)
    notes_total = long + short + equal
    out += ["## Note durations", "",
            "Each note is compared with the median duration of its own line (strictly above = long).", ""]
    rows = [["long (above the median)", _n(long), _pct(long, notes_total)],
            ["short (below the median)", _n(short), _pct(short, notes_total)],
            ["equal to the median", _n(equal), _pct(equal, notes_total)]]
    out += [_table(["Notes", "Count", "Share"], rows), ""]

    # ---- keywords
    keyword_counts = Counter(word for c in couplets for word in c["keywords"])
    top = sorted(keyword_counts.items(), key=lambda item: (-item[1], item[0]))[:TOP_KEYWORDS]
    n_keywords = Counter(len(c["keywords"]) for c in couplets)
    out += ["## Keywords", ""]
    out += [_table(["Number of keywords", "Couplets"], [[k, _n(n_keywords[k])] for k in sorted(n_keywords)]), ""]
    out += [f"The {TOP_KEYWORDS} most frequent keywords (couplets that have the word as a keyword):", "",
            _table(["Keyword", "Couplets"], [[word, _n(count)] for word, count in top]), ""]

    # ---- comparison with the proposal
    file_counts = manifest.get("file_counts") or {}
    sent_files, word_files = file_counts.get(SENTENCE_DIR), file_counts.get(WORD_DIR)
    songs_read = get("songs_read")
    clean_share = None if not (clean is not None and sentence) else 100 * clean / sentence
    rows = []

    measured_files = (sent_files, word_files, songs_read)
    claimed_files = CLAIMED["files"] + (CLAIMED["songs_read"],)
    rows.append([
        "R-V-01", "Sentence_Parsing files / Sentence_and_Word_Parsing files / songs read",
        " / ".join(_n(v) for v in claimed_files), " / ".join(_n(v) for v in measured_files),
        " / ".join(_rel_text(m, c) for m, c in zip(measured_files, claimed_files)),
        _verdict([None if m is None else m == c for m, c in zip(measured_files, claimed_files)])
        + " (exact)",
    ])
    rows.append([
        "R-V-02", "clean lines; share of sentence lines; songs with a clean line",
        f"{_n(CLAIMED['clean_lines'])}; {CLAIMED['clean_share']}%; {_n(CLAIMED['songs_with_clean_lines'])}",
        f"{_n(clean)}; {'n/a' if clean_share is None else f'{clean_share:.1f}%'}; {_n(get('songs_with_clean_lines'))}",
        f"{_rel_text(clean, CLAIMED['clean_lines'])}; {_rel_text(clean_share, CLAIMED['clean_share'])}; "
        f"{_rel_text(get('songs_with_clean_lines'), CLAIMED['songs_with_clean_lines'])}",
        _verdict([_within(clean, CLAIMED["clean_lines"], TOLERANCE_CLEAN),
                  _within(clean_share, CLAIMED["clean_share"], TOLERANCE_CLEAN),
                  _within(get("songs_with_clean_lines"), CLAIMED["songs_with_clean_lines"], TOLERANCE_CLEAN)])
        + " (+-2%)",
    ])
    rows.append([
        "R-V-03", "CMU-consistent clean lines", _n(CLAIMED["cmu_consistent_lines"]), _n(get("cmu_consistent_lines")),
        _rel_text(get("cmu_consistent_lines"), CLAIMED["cmu_consistent_lines"]),
        _verdict([_within(get("cmu_consistent_lines"), CLAIMED["cmu_consistent_lines"], TOLERANCE_CMU)]) + " (+-3%)",
    ])
    rows.append([
        "R-V-04", "couplets before dedup; songs with a couplet",
        f"{_n(CLAIMED['couplets_before_dedup'])}; {_n(CLAIMED['songs_with_couplets'])}",
        f"{_n(get('couplets_before_dedup'))}; {_n(get('songs_with_couplets'))}",
        f"{_rel_text(get('couplets_before_dedup'), CLAIMED['couplets_before_dedup'])}; "
        f"{_rel_text(get('songs_with_couplets'), CLAIMED['songs_with_couplets'])}",
        _verdict([_within(get("couplets_before_dedup"), CLAIMED["couplets_before_dedup"], TOLERANCE_COUPLETS),
                  _within(get("songs_with_couplets"), CLAIMED["songs_with_couplets"], TOLERANCE_COUPLETS)])
        + " (+-15%)",
    ])
    length_flags = [None if length_max is None else length_max <= MAX_LENGTH_LIMIT,
                    None if length_median is None else MEDIAN_LENGTH_RANGE[0] <= length_median <= MEDIAN_LENGTH_RANGE[1]]
    rows.append([
        "R-V-05", "line length in syllables, over couplet lines: maximum; median",
        f"{CLAIMED['length_max']}; {CLAIMED['length_median']}",
        f"{length_max if length_max is not None else 'n/a'}; {length_median if length_median is not None else 'n/a'}",
        "n/a", _verdict(length_flags) + " (max <= 12, median 5-7)",
    ])
    rows.append([
        "R-V-10", "title groups with more than one song", f"{CLAIMED['title_groups_multi_song']} (different heuristic)",
        _n(get("title_groups_multi_song")), _rel_text(get("title_groups_multi_song"), CLAIMED["title_groups_multi_song"]),
        "informational only",
    ])
    out += ["## Comparison with the proposal", "",
            _table(["ID", "Quantity", "Claimed", "Measured", "Relative difference", "Within tolerance"], rows), ""]
    verdicts = [row[5].split(" ")[0] for row in rows[:5]]
    if "no" in verdicts:
        out += ["**At least one quantity is outside its tolerance: follow the escalation rule in the T-020 card.**", ""]
    elif "n/a" in verdicts:
        out += ["Some quantities could not be measured here (see n/a). All measured quantities are within tolerance.", ""]
    else:
        out += ["All quantities with a tolerance are within it.", ""]

    # ---- integrity
    sha = manifest.get("sha256", {}).get("couplets.jsonl", "n/a")
    out += ["## Integrity", "",
            _table(["Item", "Value"],
                   [["sha256 of couplets.jsonl", f"`{sha}`"], ["seed", manifest.get("seed", "n/a")],
                    ["Yu et al. commit", f"`{manifest.get('yu_commit', 'n/a')}`"],
                    ["cmudict.dict sha256", f"`{manifest.get('cmudict_sha256', 'n/a')}`"]]), ""]
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _count_npy(folder: Path) -> int | None:
    """Count the .npy files of a folder (they are only counted, never opened)."""
    return sum(1 for _ in folder.rglob("*.npy")) if folder.is_dir() else None


def main() -> None:
    """Load couplets.jsonl and manifest.json, write results/data_report.md and print its path."""
    parser = argparse.ArgumentParser(description="Write results/data_report.md from couplets.jsonl.")
    parser.add_argument("--config", default=None, help="path to a config YAML (default: configs/default.yaml)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_path = couplets_path(cfg)
    couplets = load_couplets(data_path)
    manifest_path = data_path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if sha256_file(data_path) != manifest.get("sha256", {}).get("couplets.jsonl"):
        log.warning("couplets.jsonl does not match the sha256 in manifest.json: run the build again")
    yu = yu_dir(cfg)
    manifest = {**manifest, "file_counts": {SENTENCE_DIR: _count_npy(yu / SENTENCE_DIR), WORD_DIR: _count_npy(yu / WORD_DIR)}}

    out_path = project_root() / "results" / "data_report.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_report(couplets, manifest) + "\n", encoding="utf-8")
    print(out_path)


if __name__ == "__main__":
    main()
