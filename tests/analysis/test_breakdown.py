"""Tests for the error-analysis breakdowns by melody length and number of pauses."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from singback.analysis.breakdown import (
    breakdown,
    choose_examples,
    length_bucket,
    load_run,
    main,
    make_breakdown_markdown,
    pause_bucket,
)

FIXTURE_COUPLETS = Path(__file__).resolve().parent.parent / "fixtures" / "couplets_tiny.jsonl"

A = {"n_notes": 14, "n_pauses": 0, "count_ok": [True, True], "abs_err": [0, 0], "long_stressed": 4,
     "long_total": 4, "pause_hits": 0, "pause_total": 0, "ppl": 100, "keyword_cov": 1.0}
B = {"n_notes": 12, "n_pauses": 2, "count_ok": [True, False], "abs_err": [0, 2], "long_stressed": 1,
     "long_total": 3, "pause_hits": 1, "pause_total": 2, "ppl": 300, "keyword_cov": 0.5}


# --------------------------------------------------------------------------- #
# Buckets and the worked example
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n,bucket", [(1, "<=10"), (10, "<=10"), (11, "11-13"), (13, "11-13"),
                                      (14, "14-16"), (16, "14-16"), (17, ">=17"), (40, ">=17")])
def test_length_bucket_edges(n, bucket):
    assert length_bucket(n) == bucket


@pytest.mark.parametrize("n,bucket", [(0, "0"), (1, "1"), (2, "2"), (3, "3+"), (5, "3+")])
def test_pause_bucket_edges(n, bucket):
    assert pause_bucket(n) == bucket


def test_breakdown_worked_example():
    assert breakdown([A, B], pause_bucket) == {
        "0": {"n": 1, "count_acc": 1.0, "mae": 0.0, "lsr": 1.0, "br": None, "ppl_median": 100, "keyword_cov": 1.0},
        "2": {"n": 1, "count_acc": 0.5, "mae": 1.0, "lsr": pytest.approx(1 / 3), "br": 0.5, "ppl_median": 300,
              "keyword_cov": 0.5},
    }


def test_breakdown_by_length_pools_a_bucket():
    out = breakdown([A, B, dict(A, n_notes=13, ppl=200)], length_bucket)
    assert list(out) == ["11-13", "14-16"]                   # bucket order, empty buckets left out
    assert out["11-13"]["n"] == 2
    assert out["11-13"]["lsr"] == pytest.approx(5 / 7)        # ratio of sums: (1 + 4) / (3 + 4)
    assert out["11-13"]["ppl_median"] == 250


def test_null_ppl_is_ignored():
    out = breakdown([dict(A, ppl=None)], pause_bucket)
    assert out["0"]["ppl_median"] is None


def test_unknown_bucket_function_raises():
    with pytest.raises(ValueError):
        breakdown([A], lambda n: "x")


# --------------------------------------------------------------------------- #
# Markdown and examples
# --------------------------------------------------------------------------- #
def _run_dir(root, name, system, ids, gen_lines=True, ok=True):
    d = root / name
    d.mkdir()
    items, gens = [], []
    for i, cid in enumerate(ids):
        items.append(dict(A if i % 2 == 0 else B, couplet_id=cid, system=system, syl_counts=[7, 7],
                          targets=[7, 7 if ok else 6], count_ok=[True, ok]))
        gens.append({"couplet_id": cid, "system": system, "keywords": ["night"],
                     "lines": [f"{system} one {cid}", f"{system} two | {cid}"]})
    (d / "metrics_items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")
    if gen_lines:
        (d / "gen.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gens), encoding="utf-8")
    return str(d)


def test_markdown_rows_in_system_order(tmp_path):
    runs = [load_run(_run_dir(tmp_path, "p", "prompted", ["a", "b"])),
            load_run(_run_dir(tmp_path, "g", "gold", ["a", "b"], gen_lines=False))]
    md = make_breakdown_markdown(runs, pause_bucket, "By pauses")
    assert md.startswith("# By pauses")
    assert "| System | 0 | 1 | 2 | 3+ |" in md
    section = md.split("## BR: pauses at word boundaries (%)")[1]
    rows = [l for l in section.splitlines() if l.startswith("| ") and not l.startswith("| System")][:2]
    assert rows == ["| Gold (reference) | – | – | 50.0 | – |", "| Prompted LLM | – | – | 50.0 | – |"]


def test_choose_examples_uses_common_ids_and_seed(tmp_path):
    runs = [load_run(_run_dir(tmp_path, "p", "plain", ["a", "b", "c", "d"])),
            load_run(_run_dir(tmp_path, "q", "prompted", ["b", "c", "d", "e"]))]
    ids = choose_examples(runs, 2)
    assert len(ids) == 2 and set(ids) <= {"b", "c", "d"}
    assert ids == choose_examples(runs, 2)
    assert sorted(choose_examples(runs, 10)) == ["b", "c", "d"]


# --------------------------------------------------------------------------- #
# CLI on two run folders (with the tiny couplet fixture for the spec lines)
# --------------------------------------------------------------------------- #
def test_cli_writes_tables_charts_and_examples(tmp_path, capsys):
    ids = ["fixmemory:28", "fixpause:0", "fixsong:4"]
    runs = [_run_dir(tmp_path, "gold_test500", "gold", ids, gen_lines=False),
            _run_dir(tmp_path, "plain_test500", "plain", ids, ok=False)]
    out = tmp_path / "results"
    main(["--runs", *runs, "--out-dir", str(out), "--examples", "2", "--couplets", str(FIXTURE_COUPLETS)])
    for name in ("breakdown_length.md", "breakdown_pauses.md", "examples.md"):
        assert (out / name).stat().st_size > 0
    for name in ("breakdown_length_count_acc.pdf", "breakdown_pauses_br.pdf"):
        assert (out / name).stat().st_size > 1024

    examples = (out / "examples.md").read_text(encoding="utf-8")
    assert examples.count("\n## ") == 2
    assert "- line 1: " in examples                                    # spec lines from the couplet
    assert "| Gold (reference) | (not shown) — 7/7 ✓ | (not shown) — 7/7 ✓ |" in examples
    assert "plain two \\| " in examples and "— 7/6 ✗" in examples        # pipes escaped, count mark
    assert "another night" not in examples                              # no gold lyric text from the data


def test_cli_without_examples_needs_no_data(tmp_path):
    run = _run_dir(tmp_path, "plain_test500", "plain", ["x", "y"])
    main(["--runs", run, "--out-dir", str(tmp_path / "r"), "--examples", "0"])
    assert (tmp_path / "r" / "breakdown_length.md").exists()
    assert not (tmp_path / "r" / "examples.md").exists()
