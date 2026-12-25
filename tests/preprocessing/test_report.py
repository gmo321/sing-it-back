"""Tests for the data report (T-020). CPU only, no network; the raw .npy files are only counted."""
from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import pytest

from singback.preprocessing import report
from singback.preprocessing.load import line_text, load_couplets
from singback.preprocessing.report import build_report
from singback.utils import sha256_file, write_jsonl

FIXTURE_COUPLETS = Path(__file__).parent.parent / "fixtures" / "couplets_tiny.jsonl"

# A manifest whose numbers are exactly the values claimed in the proposal.
CLAIMED_MANIFEST = {
    "counts": {
        "songs_read": 7489, "sentence_lines": 317855, "clean_lines": 72756, "songs_with_clean_lines": 6058,
        "cmu_consistent_lines": 63114, "couplets_before_dedup": 27095, "songs_with_couplets": 4374,
        "title_groups_multi_song": 266, "title_groups": 6000,
    },
    "file_counts": {"Sentence_Parsing": 7574, "Sentence_and_Word_Parsing": 7489},
    "sha256": {"couplets.jsonl": "abc123"}, "seed": 13, "yu_commit": "deadbeef", "cmudict_sha256": "cafe",
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _line(n_notes, durations=None, rests=None, words=None):
    durations = durations or [1.0] * n_notes
    rests = rests or [0.0] * n_notes
    words = words or [f"w{i}" for i in range(n_notes)]
    return {"words": words, "syllables_per_word": [1] * n_notes,
            "notes": [[60 + i, float(d), float(r)] for i, (d, r) in enumerate(zip(durations, rests))]}


def _couplet(song_id="s", line_idx=0, split="train", subset=None, keywords=("alpha",), first=None, second=None):
    return {"couplet_id": f"{song_id}:{line_idx}", "song_id": song_id, "line_idx": line_idx, "title_group": "g",
            "split": split, "subset": subset, "lines": [first or _line(5), second or _line(5)], "keywords": list(keywords)}


def _table_after(text, heading, index=0):
    """The rows (as lists of cells, without header and separator) of the index-th table under a '## heading'."""
    lines = text.splitlines()
    start = lines.index(f"## {heading}")
    tables, current = [], []
    for line in lines[start + 1:]:
        if line.startswith("## "):
            break
        if line.startswith("|"):
            current.append(line)
        elif current:
            tables.append(current)
            current = []
    if current:
        tables.append(current)
    rows = [[cell.strip() for cell in row.strip("|").split("|")] for row in tables[index][2:]]
    return rows


def _as_dict(rows):
    return {row[0]: row[1].replace(",", "") for row in rows}


def _comparison(text):
    return {row[0]: row for row in _table_after(text, "Comparison with the proposal")}


def _manifest(**count_overrides):
    manifest = json.loads(json.dumps(CLAIMED_MANIFEST))
    manifest["counts"].update(count_overrides)
    return manifest


# --------------------------------------------------------------------------- #
# The card's expected tables on the fixture file
# --------------------------------------------------------------------------- #
def test_pause_table_on_the_fixture():
    text = build_report(load_couplets(FIXTURE_COUPLETS), CLAIMED_MANIFEST)
    assert _as_dict(_table_after(text, "Pauses per couplet")) == {"0": "4", "1": "1", "2": "1", "3+": "0"}


def test_syllable_histogram_on_the_fixture():
    text = build_report(load_couplets(FIXTURE_COUPLETS), CLAIMED_MANIFEST)
    assert _as_dict(_table_after(text, "Syllables per line")) == {"5": "3", "6": "5", "7": "3", "8": "1"}


def test_fixture_report_mentions_the_fixture_split_and_subset_sizes():
    couplets = load_couplets(FIXTURE_COUPLETS)
    text = build_report(couplets, CLAIMED_MANIFEST)
    splits = _as_dict(_table_after(text, "Splits and subsets", 0))
    assert splits["train"] == "3"
    subsets = _as_dict(_table_after(text, "Splits and subsets", 1))
    assert subsets["test500"] == "2"


# --------------------------------------------------------------------------- #
# Pauses
# --------------------------------------------------------------------------- #
def test_only_internal_rests_of_at_least_one_beat_are_pauses():
    first = _line(4, rests=[5.0, 0.999, 0.5, 1.0])          # position 1 never counts; 0.999 does not; 1.0 does
    text = build_report([_couplet(first=first)], CLAIMED_MANIFEST)
    assert _as_dict(_table_after(text, "Pauses per couplet")) == {"0": "0", "1": "1", "2": "0", "3+": "0"}


def test_pauses_are_summed_over_both_lines_and_three_or_more_share_a_row():
    first = _line(5, rests=[0, 1.0, 2.0, 0, 1.0])
    second = _line(5, rests=[0, 1.0, 0, 0, 0])
    text = build_report([_couplet(first=first, second=second), _couplet(line_idx=1, second=_line(5, rests=[0, 2, 0, 0, 0]))],
                        CLAIMED_MANIFEST)
    assert _as_dict(_table_after(text, "Pauses per couplet")) == {"0": "0", "1": "1", "2": "0", "3+": "1"}


# --------------------------------------------------------------------------- #
# Note durations
# --------------------------------------------------------------------------- #
def test_long_short_and_equal_shares_use_the_median_of_each_line():
    first = _line(3, durations=[1, 1, 2])            # median 1: long 1, short 0, equal 2
    second = _line(3, durations=[1, 2, 3])           # median 2: long 1, short 1, equal 1
    text = build_report([_couplet(first=first, second=second)], CLAIMED_MANIFEST)
    rows = _table_after(text, "Note durations")
    counts = {row[0].split(" ")[0]: row[1] for row in rows}
    assert counts == {"long": "2", "short": "1", "equal": "3"}
    assert [row[2] for row in rows] == ["33.3%", "16.7%", "50.0%"]


# --------------------------------------------------------------------------- #
# Splits and subsets
# --------------------------------------------------------------------------- #
def test_split_table_counts_couplets_and_distinct_songs():
    couplets = [_couplet("a", 0), _couplet("a", 1), _couplet("b", 0), _couplet("c", 0, split="dev"),
                _couplet("d", 0, split="test", subset="test500"), _couplet("d", 5, split="test")]
    text = build_report(couplets, CLAIMED_MANIFEST)
    rows = {row[0]: row for row in _table_after(text, "Splits and subsets", 0)}
    assert (rows["train"][1], rows["train"][3]) == ("3", "2")
    assert (rows["dev"][1], rows["dev"][3]) == ("1", "1")
    assert (rows["test"][1], rows["test"][3]) == ("2", "1")
    assert rows["train"][2] == "50.0%"
    assert _as_dict(_table_after(text, "Splits and subsets", 1)) == {"dev200": "0", "test500": "1"}


# --------------------------------------------------------------------------- #
# Keywords
# --------------------------------------------------------------------------- #
def test_keyword_counts_and_top_list_order():
    couplets = [_couplet("a", 0, keywords=["love", "night"]), _couplet("a", 1, keywords=["love"]),
                _couplet("b", 0, keywords=["love", "day"]), _couplet("b", 1, keywords=["night", "zebra"])]
    text = build_report(couplets, CLAIMED_MANIFEST)
    assert _as_dict(_table_after(text, "Keywords", 0)) == {"1": "1", "2": "3"}
    top = _table_after(text, "Keywords", 1)
    assert [(row[0], row[1]) for row in top] == [("love", "3"), ("night", "2"), ("day", "1"), ("zebra", "1")]   # ties: alphabetical


def test_only_the_fifteen_most_frequent_keywords_are_listed():
    couplets = [_couplet("s", i, keywords=[f"word{chr(97 + i % 20)}"]) for i in range(40)]
    top = _table_after(build_report(couplets, CLAIMED_MANIFEST), "Keywords", 1)
    assert len(top) == 15


# --------------------------------------------------------------------------- #
# Comparison with the proposal
# --------------------------------------------------------------------------- #
def test_numbers_equal_to_the_claims_are_within_tolerance():
    # a couplet list that gives max 10 and median 6 over its lines
    couplets = [_couplet(first=_line(n), second=_line(m)) for n, m in [(10, 6), (6, 6), (5, 7)]]
    rows = _comparison(build_report(couplets, CLAIMED_MANIFEST))
    assert set(rows) == {"R-V-01", "R-V-02", "R-V-03", "R-V-04", "R-V-05", "R-V-10"}
    for rv in ("R-V-01", "R-V-02", "R-V-03", "R-V-04", "R-V-05"):
        assert rows[rv][5].startswith("yes"), rv
    assert rows["R-V-10"][5] == "informational only"


def test_clean_lines_at_the_edge_of_the_two_percent_tolerance():
    edge = int(72756 * 1.02)                                   # +1.9999...%: inside
    over = int(72756 * 1.0215)                                 # +2.15%: outside
    inside = _comparison(build_report([_couplet()], _manifest(clean_lines=edge)))["R-V-02"]
    outside = _comparison(build_report([_couplet()], _manifest(clean_lines=over)))["R-V-02"]
    assert inside[5].startswith("yes") and outside[5].startswith("no")


def test_cmu_consistent_lines_use_a_three_percent_tolerance():
    ok = _comparison(build_report([_couplet()], _manifest(cmu_consistent_lines=int(63114 * 1.029))))["R-V-03"]
    bad = _comparison(build_report([_couplet()], _manifest(cmu_consistent_lines=int(63114 * 1.032))))["R-V-03"]
    assert ok[5].startswith("yes") and bad[5].startswith("no")


def test_couplet_counts_use_a_fifteen_percent_tolerance():
    ok = _comparison(build_report([_couplet()], _manifest(couplets_before_dedup=int(27095 * 1.14))))["R-V-04"]
    bad = _comparison(build_report([_couplet()], _manifest(couplets_before_dedup=int(27095 * 0.8))))["R-V-04"]
    assert ok[5].startswith("yes") and bad[5].startswith("no")


def test_file_counts_must_match_exactly():
    manifest = json.loads(json.dumps(CLAIMED_MANIFEST))
    manifest["file_counts"]["Sentence_Parsing"] = 7573
    assert _comparison(build_report([_couplet()], manifest))["R-V-01"][5].startswith("no")


def test_line_length_limits():
    too_long = [_couplet(first=_line(13), second=_line(6))]
    assert _comparison(build_report(too_long, CLAIMED_MANIFEST))["R-V-05"][5].startswith("no")
    too_short = [_couplet(first=_line(3), second=_line(4))]                # median 3.5
    assert _comparison(build_report(too_short, CLAIMED_MANIFEST))["R-V-05"][5].startswith("no")


def test_an_out_of_tolerance_row_triggers_the_escalation_message():
    text = build_report([_couplet()], _manifest(cmu_consistent_lines=1))
    assert "escalation rule" in text


def test_a_clean_report_says_everything_is_within_tolerance():
    couplets = [_couplet(first=_line(10), second=_line(6)), _couplet(line_idx=1, first=_line(6), second=_line(6))]
    text = build_report(couplets, CLAIMED_MANIFEST)
    assert "All quantities with a tolerance are within it." in text


def test_relative_difference_is_shown_with_a_sign():
    row = _comparison(build_report([_couplet()], _manifest(cmu_consistent_lines=63265)))["R-V-03"]
    assert row[2] == "63,114" and row[3] == "63,265" and row[4] == "+0.24%"


def test_missing_file_counts_are_reported_as_not_measured():
    manifest = {k: v for k, v in CLAIMED_MANIFEST.items() if k != "file_counts"}
    row = _comparison(build_report([_couplet()], manifest))["R-V-01"]
    assert row[5].startswith("n/a")


# --------------------------------------------------------------------------- #
# Robustness, privacy, determinism
# --------------------------------------------------------------------------- #
def test_an_empty_manifest_and_no_couplets_do_not_crash():
    text = build_report([], {})
    assert "## Comparison with the proposal" in text and "n/a" in text


def test_report_is_deterministic():
    couplets = load_couplets(FIXTURE_COUPLETS)
    assert build_report(couplets, CLAIMED_MANIFEST) == build_report(couplets, CLAIMED_MANIFEST)


def test_report_contains_no_lyric_lines():
    couplets = load_couplets(FIXTURE_COUPLETS)
    text = build_report(couplets, CLAIMED_MANIFEST)
    for couplet in couplets:
        for line in couplet["lines"]:
            if len(line["words"]) > 1:
                assert line_text(line) not in text


def test_integrity_section_repeats_the_manifest_values():
    text = build_report([_couplet()], CLAIMED_MANIFEST)
    values = {row[0]: row[1] for row in _table_after(text, "Integrity")}
    assert values["sha256 of couplets.jsonl"] == "`abc123`"
    assert values["seed"] == "13"


def test_pipeline_counts_come_from_the_manifest():
    text = build_report([_couplet()] * 3, CLAIMED_MANIFEST)
    rows = {row[0]: row for row in _table_after(text, "Pipeline counts")}
    assert rows["Clean lines"][1] == "72,756" and rows["Clean lines"][2] == "22.9% of sentence lines"
    assert rows["Couplets after dedup (final)"][1] == "3"
    assert rows["Couplets removed by dedup"][1] == "27,092"


# --------------------------------------------------------------------------- #
# The command line
# --------------------------------------------------------------------------- #
@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """A data folder with couplets.jsonl, a manifest and a few empty .npy files (only counted)."""
    monkeypatch.setenv("SINGBACK_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(report, "project_root", lambda: tmp_path / "proj")
    processed = tmp_path / "data" / "processed"
    write_jsonl(processed / "couplets.jsonl", load_couplets(FIXTURE_COUPLETS))
    yu = tmp_path / "data" / "raw" / "yu2021" / "lmd-full_MIDI_dataset"
    for name, n in (("Sentence_Parsing", 3), ("Sentence_and_Word_Parsing", 2)):
        (yu / name).mkdir(parents=True)
        for i in range(n):
            (yu / name / f"{i}.npy").write_bytes(b"")
    manifest = json.loads(json.dumps(CLAIMED_MANIFEST))
    manifest["sha256"]["couplets.jsonl"] = sha256_file(processed / "couplets.jsonl")
    (processed / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


def _run_main(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["report"])
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        report.main()
    return buffer.getvalue().strip()


def test_main_writes_the_report_and_prints_its_path(data_dir, monkeypatch):
    printed = _run_main(monkeypatch)
    out = data_dir / "proj" / "results" / "data_report.md"
    assert printed == str(out) and out.is_file()
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# Data report") and "## Comparison with the proposal" in text
    assert _as_dict(_table_after(text, "Pauses per couplet"))["2"] == "1"


def test_main_counts_the_raw_files_without_opening_them(data_dir, monkeypatch):
    _run_main(monkeypatch)
    text = (data_dir / "proj" / "results" / "data_report.md").read_text(encoding="utf-8")
    assert _comparison(text)["R-V-01"][3] == "3 / 2 / 7,489"


def test_main_warns_when_the_manifest_does_not_match_the_file(data_dir, monkeypatch):
    manifest_path = data_dir / "data" / "processed" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sha256"]["couplets.jsonl"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    warnings = []
    monkeypatch.setattr(report.log, "warning", lambda msg, *args: warnings.append(msg % args))
    _run_main(monkeypatch)
    assert any("does not match" in w for w in warnings)


def test_main_fails_with_a_helpful_message_if_the_data_file_is_missing(data_dir, monkeypatch):
    (data_dir / "data" / "processed" / "couplets.jsonl").unlink()
    monkeypatch.setattr(sys, "argv", ["report"])
    with pytest.raises(FileNotFoundError) as info:
        report.main()
    assert "python -m singback.preprocessing.build" in str(info.value)
