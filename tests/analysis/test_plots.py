"""Tests for the stress-penalty (α) trade-off plot and the results-table bar chart."""
from __future__ import annotations

import json

import pytest

from singback.analysis.plots import (collect_alpha_points, default_bar_out, main, make_alpha_markdown,
                                     plot_alpha, plot_bar, read_markdown_table, select_bar_errors,
                                     select_bar_values)


def _run(root, name, system, alpha, lsr, ppl, **extra):
    d = root / name
    d.mkdir()
    metrics = {"system": system, "lsr": lsr, "lift": lsr - 0.4, "ppl_median": ppl,
               "count_acc": 1.0, "keyword_cov": 0.9, "repetition": 0.1, **extra}
    (d / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (d / "config.json").write_text(json.dumps({"decode": {"alpha": alpha, "beam": 8}}), encoding="utf-8")
    return str(d)


@pytest.fixture
def worked(tmp_path):
    """The card's worked example, given out of order."""
    return [
        _run(tmp_path, "dec_a0", "decoding", 0.0, 0.95, 400),
        _run(tmp_path, "dec_a1", "decoding", 1.0, 0.45, 200),
        _run(tmp_path, "dec_a01", "decoding", 0.1, 0.60, 230),
    ]


# --------------------------------------------------------------------------- #
# Worked example
# --------------------------------------------------------------------------- #
def test_collect_orders_by_decreasing_alpha(worked):
    points = collect_alpha_points(worked)
    assert [p["alpha"] for p in points] == [1.0, 0.1, 0.0]
    assert [p["lsr"] for p in points] == [0.45, 0.60, 0.95]
    assert [p["ppl_median"] for p in points] == [200, 230, 400]
    assert points[0]["run"] == "dec_a1" and points[0]["system"] == "decoding"


def test_plot_writes_pdf_and_png(worked, tmp_path):
    out = tmp_path / "res" / "alpha_sweep"
    plot_alpha(collect_alpha_points(worked), str(out))
    for ext in (".pdf", ".png"):
        f = out.with_name(out.name + ext)
        assert f.exists() and f.stat().st_size > 1024


def test_markdown_has_one_row_per_run(worked):
    md = make_alpha_markdown(collect_alpha_points(worked))
    lines = md.strip().splitlines()
    assert lines[0] == "| System | α | LSR | Lift | PPL | Count acc. | KW | Rep. |"
    assert len(lines) == 2 + 3
    assert lines[2] == "| Decoding-time | 1 | 45.0 | +5.0 | 200.0 | 100.0 | 90.0 | 0.100 |"
    assert lines[4].startswith("| Decoding-time | 0 | 95.0 |")


# --------------------------------------------------------------------------- #
# Several systems, reference run, errors
# --------------------------------------------------------------------------- #
def test_systems_in_table_order_then_alpha(tmp_path):
    runs = [_run(tmp_path, "both_1", "both", 1.0, 0.5, 210),
            _run(tmp_path, "dec_0", "decoding", 0.0, 0.9, 380),
            _run(tmp_path, "both_001", "both", 0.01, 0.8, 260),
            _run(tmp_path, "dec_05", "decoding", 0.5, 0.55, 205)]
    points = collect_alpha_points(runs)
    assert [(p["system"], p["alpha"]) for p in points] == [
        ("decoding", 0.5), ("decoding", 0.0), ("both", 1.0), ("both", 0.01)]


def test_plot_with_reference_and_two_systems(tmp_path):
    runs = [_run(tmp_path, "d1", "decoding", 1.0, 0.45, 200), _run(tmp_path, "d0", "decoding", 0.0, 0.9, 390),
            _run(tmp_path, "b1", "both", 1.0, 0.5, 210), _run(tmp_path, "b0", "both", 0.0, 0.92, 360)]
    ref = {"system": "plain", "lsr": 0.40, "ppl_median": 83.3}
    out = tmp_path / "alpha"
    plot_alpha(collect_alpha_points(runs), str(out), ref=ref)
    assert (tmp_path / "alpha.pdf").stat().st_size > 1024


def test_run_without_alpha_raises(tmp_path):
    d = _run(tmp_path, "plain", "plain", None, 0.4, 83.3)
    with pytest.raises(ValueError, match="decode.alpha"):
        collect_alpha_points([d])


def test_plot_without_perplexity_raises(tmp_path):
    d = _run(tmp_path, "d", "decoding", 0.1, 0.6, None)
    with pytest.raises(ValueError, match="ppl_median"):
        plot_alpha(collect_alpha_points([d]), str(tmp_path / "x"))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_cli_writes_plot_and_table(worked, tmp_path, capsys):
    ref = _run(tmp_path, "plain_ref", "plain", None, 0.40, 83.3)
    out = tmp_path / "results" / "alpha_sweep"
    main(["alpha", "--runs", *worked, "--ref", ref, "--out", str(out)])
    printed = capsys.readouterr().out
    assert printed == (tmp_path / "results" / "alpha_sweep.md").read_text(encoding="utf-8")
    assert printed.count("| Decoding-time |") == 3
    for ext in (".pdf", ".png"):
        assert (tmp_path / "results" / f"alpha_sweep{ext}").stat().st_size > 1024


def test_cli_needs_a_plot_name():
    with pytest.raises(SystemExit):
        main([])


# --------------------------------------------------------------------------- #
# Bar chart of a Markdown results table
# --------------------------------------------------------------------------- #
_TABLE = """Some text before the table.

| System | Count acc. | Lift | Note |
|---|---|---|---|
| Plain | 14.0 | -0.3 | a |
| Decoding-time | 100.0 | +48.7 | b |
| Note–lyric pair | 83.3 | +1.4 | c |

Text after.
"""


@pytest.fixture
def table_file(tmp_path):
    path = tmp_path / "final_table.md"
    path.write_text(_TABLE, encoding="utf-8")
    return path


def test_read_markdown_table(table_file):
    header, rows = read_markdown_table(table_file)
    assert header == ["System", "Count acc.", "Lift", "Note"]
    assert [r[0] for r in rows] == ["Plain", "Decoding-time", "Note–lyric pair"]


def test_read_markdown_table_without_table_raises(tmp_path):
    path = tmp_path / "x.md"
    path.write_text("no table here\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no Markdown table"):
        read_markdown_table(path)


def test_select_all_rows_in_table_order(table_file):
    values = select_bar_values(*read_markdown_table(table_file), "Lift")
    assert values == [("Plain", -0.3, "-0.3"), ("Decoding-time", 48.7, "+48.7"), ("Note–lyric pair", 1.4, "+1.4")]


def test_select_named_rows_in_given_order(table_file):
    values = select_bar_values(*read_markdown_table(table_file), "Count acc.", ["Note–lyric pair", "Plain"])
    assert values == [("Note–lyric pair", 83.3, "83.3"), ("Plain", 14.0, "14.0")]


@pytest.mark.parametrize("column, rows, match", [
    ("LSR", None, "no column"),
    ("Lift", ["Both"], "unknown rows"),
    ("Note", None, "not a number"),
])
def test_select_errors(table_file, column, rows, match):
    with pytest.raises(ValueError, match=match):
        select_bar_values(*read_markdown_table(table_file), column, rows)


def test_default_bar_out():
    assert default_bar_out("Count acc.") == "results/bar_count_acc"
    assert default_bar_out("D-2") == "results/bar_d_2"


def test_plot_bar_with_negative_value(table_file, tmp_path):
    out = tmp_path / "figs" / "lift"
    plot_bar(select_bar_values(*read_markdown_table(table_file), "Lift"), str(out), "Lift")
    for ext in (".pdf", ".png"):
        assert out.with_name(out.name + ext).stat().st_size > 1024


@pytest.mark.parametrize("colors", [["#2F5FA7"], ["#F2A65A", "#C85A12", "#2F5FA7"]])
def test_plot_bar_with_colors(table_file, tmp_path, colors):
    out = tmp_path / "colored"
    plot_bar(select_bar_values(*read_markdown_table(table_file), "Lift"), str(out), "Lift", colors=colors)
    assert (tmp_path / "colored.png").stat().st_size > 1024


@pytest.mark.parametrize("colors, match", [(["#2F5FA7", "#C85A12"], "2 colors for 3 bars"),
                                           (["notacolor"], "not colors")])
def test_plot_bar_bad_colors_raise(table_file, tmp_path, colors, match):
    with pytest.raises(ValueError, match=match):
        plot_bar(select_bar_values(*read_markdown_table(table_file), "Lift"), str(tmp_path / "x"), "Lift",
                 colors=colors)


def test_plot_bar_background_in_png(table_file, tmp_path):
    from matplotlib.image import imread

    out = tmp_path / "bg"
    plot_bar(select_bar_values(*read_markdown_table(table_file), "Lift"), str(out), "Lift")
    corner = imread(tmp_path / "bg.png")[0, 0, :3]
    assert [round(float(c) * 255) for c in corner] == [0xF7, 0xF5, 0xF0]


def test_cli_bar_no_xlabels(table_file, tmp_path):
    out = tmp_path / "nolabel"
    main(["bar", "--table", str(table_file), "--no-xlabels", "--label-at", "y", "--label-size", "12",
          "--out", str(out)])
    assert (tmp_path / "nolabel.png").stat().st_size > 1024


def test_plot_bar_bad_label_at_raises(table_file, tmp_path):
    with pytest.raises(ValueError, match="label_at"):
        plot_bar(select_bar_values(*read_markdown_table(table_file), "Lift"), str(tmp_path / "x"), "Lift",
                 label_at="x")


def test_cli_bar_rejects_unknown_label_at(table_file):
    with pytest.raises(SystemExit):
        main(["bar", "--table", str(table_file), "--label-at", "left"])


def test_plot_bar_bad_background_raises(table_file, tmp_path):
    with pytest.raises(ValueError, match="not colors"):
        plot_bar(select_bar_values(*read_markdown_table(table_file), "Lift"), str(tmp_path / "x"), "Lift",
                 background="paperish")


def test_plot_bar_without_rows_raises(tmp_path):
    with pytest.raises(ValueError, match="no rows"):
        plot_bar([], str(tmp_path / "x"), "y")


def test_cli_bar(table_file, tmp_path, capsys):
    out = tmp_path / "bar_count"
    main(["bar", "--table", str(table_file), "--column", "Count acc.", "--rows", "Plain", "Decoding-time",
          "--label", "Count accuracy (%)", "--colors", "#F2A65A", "#1B1F3B", "--no-values", "--out", str(out)])
    assert "(2 bars)" in capsys.readouterr().out
    for ext in (".pdf", ".png"):
        assert (tmp_path / f"bar_count{ext}").stat().st_size > 1024


def test_cli_bar_default_out(table_file, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    main(["bar", "--table", str(table_file)])
    assert (tmp_path / "results" / "bar_count_acc.png").stat().st_size > 1024


# --------------------------------------------------------------------------- #
# Error bars from a CI table (singback.analysis.system_ci)
# --------------------------------------------------------------------------- #
_CI_TABLE = """| System | Count acc. | Lift | Note |
|---|---|---|---|
| Decoding-time | [100.0, 100.0] | [+45.0, +52.1] | – |
| Plain | [11.1, 17.2] | [-3.0, +2.5] | – |
"""


@pytest.fixture
def ci_file(tmp_path):
    path = tmp_path / "final_ci.md"
    path.write_text(_CI_TABLE, encoding="utf-8")
    return path


def test_select_bar_errors_follows_bar_order(ci_file):
    errors = select_bar_errors(*read_markdown_table(ci_file), "Lift", ["Plain", "Decoding-time"])
    assert errors == [(-3.0, 2.5), (45.0, 52.1)]


@pytest.mark.parametrize("column, rows, match", [
    ("LSR", ["Plain"], "no column"),
    ("Lift", ["Both"], "no rows"),
    ("Note", ["Plain"], "not an interval"),
])
def test_select_bar_errors_errors(ci_file, column, rows, match):
    with pytest.raises(ValueError, match=match):
        select_bar_errors(*read_markdown_table(ci_file), column, rows)


def test_plot_bar_with_errors(tmp_path):
    values = [("Plain", 14.0, "14.0"), ("Decoding-time", 100.0, "100.0")]
    plot_bar(values, str(tmp_path / "e"), "Count acc.", errors=[(11.1, 17.2), (100.0, 100.0)])
    assert (tmp_path / "e.png").stat().st_size > 1024


@pytest.mark.parametrize("errors, match", [
    ([(11.1, 17.2)], "2 bars"),
    ([(15.0, 17.2), (100.0, 100.0)], "outside its interval"),
])
def test_plot_bar_bad_errors_raise(tmp_path, errors, match):
    values = [("Plain", 14.0, "14.0"), ("Decoding-time", 100.0, "100.0")]
    with pytest.raises(ValueError, match=match):
        plot_bar(values, str(tmp_path / "e"), "Count acc.", errors=errors)


def test_cli_bar_with_ci(table_file, ci_file, tmp_path, capsys):
    out = tmp_path / "bar_lift"
    main(["bar", "--table", str(table_file), "--column", "Lift", "--rows", "Plain", "Decoding-time",
          "--ci", str(ci_file), "--out", str(out)])
    assert "(2 bars, with error bars)" in capsys.readouterr().out
    assert (tmp_path / "bar_lift.png").stat().st_size > 1024


def test_cli_bar_ci_missing_row_raises(table_file, ci_file, tmp_path):
    # Note–lyric pair is in the results table but not in the CI table
    with pytest.raises(ValueError, match="no rows"):
        main(["bar", "--table", str(table_file), "--column", "Lift", "--ci", str(ci_file),
              "--out", str(tmp_path / "x")])
