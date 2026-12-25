"""Acceptance tests for T-088 results table generation."""
from __future__ import annotations

import json
import re

import pytest

from singback.analysis.tables import format_cell, load_metrics, main, make_latex, make_markdown


@pytest.mark.parametrize("key,value,expected", [
    ("count_acc", 0.4321, "43.2"),
    ("mae", 0.5, "0.50"),
    ("lift", 0.11, "+11.0"),
    ("lift", -0.023, "-2.3"),
    ("ppl_median", 250.123, "250.1"),
    ("repetition", 0.0769, "0.077"),
    ("br", None, "–"),
    ("system", "notes", "Note–lyric pair"),
    ("lsr", 0.25, "25.0"),
    ("filler", 0.1, "10.0"),
    ("degenerate_rate", 0.1, "10.0"),
    ("keyword_cov", 1.0, "100.0"),
    ("distinct1", 0.10124, "0.101"),
    ("distinct2", 0.20236, "0.202"),
])
def test_format_examples(key, value, expected):
    assert format_cell(key, value) == expected


def test_markdown_header_order_and_missing_values():
    rows = [({"system": "prompted", "count_acc": 0.5}, None), ({"system": "gold", "mae": 0.0}, None)]
    lines = make_markdown(rows).splitlines()
    assert lines[:2] == [
        "| System | Count acc. | MAE | LSR | Lift | BR | PPL | Rep. | Filler | Degen. | D-1 | D-2 | KW |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    assert lines[2].startswith("| Gold (reference) | – | 0.00 |")
    assert lines[3].startswith("| Prompted LLM | 50.0 | – |")


def test_all_systems_order_and_stable_duplicate_labels():
    rows = [
        ({"system": "prompted"}, None),
        ({"system": "plain"}, "old"),
        ({"system": "notes"}, None),
        ({"system": "gold"}, None),
        ({"system": "plain"}, "new"),
        ({"system": "both"}, None),
        ({"system": "training"}, None),
        ({"system": "decoding"}, None),
    ]
    actual = [line.split(" | ")[0][2:] for line in make_markdown(rows).splitlines()[2:]]
    assert actual == ["Gold (reference)", "Plain (old)", "Plain (new)", "Decoding-time", "Training-time", "Both", "Note–lyric pair", "Prompted LLM"]


def test_latex_booktabs_rows_and_escaping():
    rows = [
        ({"system": "prompted", "count_acc": 0.8}, "try_20% & more"),
        ({"system": "gold"}, None),
        ({"system": "notes"}, None),
    ]
    latex = make_latex(rows)
    assert "\\toprule" in latex and "\\bottomrule" in latex
    assert latex.count("\\midrule") == 2
    assert "Note--lyric pair" in latex
    assert "try\\_20\\% \\& more" in latex
    assert not re.search(r"(?<!\\)%", latex)
    # Every data row and only one per input run (header is an additional row).
    assert len([line for line in latex.splitlines() if line.rstrip().endswith(r"\\")]) == len(rows) + 1
    assert "--" in latex  # missing numerical metric


def test_load_metrics_labeled_and_unlabeled(tmp_path):
    one = tmp_path / "first"
    two = tmp_path / "second"
    one.mkdir(); two.mkdir()
    (one / "metrics.json").write_text(json.dumps({"system": "plain", "count_acc": 0.1}))
    (two / "metrics.json").write_text(json.dumps({"system": "gold"}))
    assert load_metrics([f"{one}=small", str(two)]) == [
        ({"system": "plain", "count_acc": 0.1}, "small"),
        ({"system": "gold"}, None),
    ]


def test_cli_creates_markdown_and_latex_and_prints(tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    (run / "metrics.json").write_text('{"system": "prompted", "count_acc": 0.4321}')
    out = tmp_path / "results" / "milestone_table"
    main(["--runs", str(run), "--out", str(out)])
    assert out.with_suffix(".md").is_file()
    assert out.with_suffix(".tex").is_file()
    assert capsys.readouterr().out == out.with_suffix(".md").read_text()
    assert "43.2" in out.with_suffix(".md").read_text()
