"""Tests for the per-system bootstrap confidence intervals."""
from __future__ import annotations

import json
import math

import pytest

from singback.analysis.system_ci import CI_METRICS, main, make_ci_markdown, system_ci


def _row(cid, system="plain", **over):
    row = {"couplet_id": cid, "system": system, "count_ok": [True, False], "abs_err": [0, 2],
           "long_stressed": 1, "long_total": 2, "short_stressed": 1, "short_total": 4,
           "pause_hits": 1, "pause_total": 1, "keyword_cov": 1.0, "repetition": 0.0,
           "filler": 0.0, "degenerate": False, "ppl": 100.0}
    row.update(over)
    return row


def _rows(n, **over):
    return [_row(f"c{i:03d}", **over) for i in range(n)]


@pytest.mark.parametrize("metric, expected", [
    ("count_acc", 0.5), ("mae", 1.0), ("lsr", 0.5), ("lift", 0.25), ("br", 1.0),
    ("repetition", 0.0), ("filler", 0.0), ("degenerate_rate", 0.0), ("keyword_cov", 1.0),
    ("ppl_median", 100.0),
])
def test_constant_rows_give_zero_width_interval(metric, expected):
    # every couplet is the same, so every resample gives the same value
    r = system_ci(_rows(20), metric, n_resamples=50)
    assert r["value"] == pytest.approx(expected)
    assert r["ci_low"] == pytest.approx(expected) and r["ci_high"] == pytest.approx(expected)


def test_value_is_ratio_of_sums_like_the_evaluator():
    rows = [_row("1", long_stressed=1, long_total=1), _row("2", long_stressed=0, long_total=3)]
    assert system_ci(rows, "lsr", n_resamples=0)["value"] == pytest.approx(0.25)   # (1+0)/(1+3)


def test_half_right_interval_contains_value_and_is_narrow():
    rows = _rows(250, count_ok=[True, True]) + _rows(250, count_ok=[False, False])
    r = system_ci(rows, "count_acc")
    assert r["value"] == 0.5
    assert r["ci_low"] < 0.5 < r["ci_high"]
    # binomial SE over 500 couplets is about 0.022, so the 95% CI is about ±0.044
    assert 0.40 < r["ci_low"] < 0.48 and 0.52 < r["ci_high"] < 0.60


def test_same_seed_same_interval():
    rows = [_row(f"c{i}", ppl=float(50 + i)) for i in range(40)]
    assert system_ci(rows, "ppl_median") == system_ci(rows, "ppl_median")


def test_ppl_median_skips_missing_perplexity():
    rows = [_row("a", ppl=10.0), _row("b", ppl=None), _row("c", ppl=30.0)]
    r = system_ci(rows, "ppl_median", n_resamples=0)
    assert r["n"] == 2 and r["value"] == 20.0


def test_no_pauses_gives_nan():
    r = system_ci(_rows(5, pause_hits=0, pause_total=0), "br", n_resamples=20)
    assert math.isnan(r["value"]) and math.isnan(r["ci_low"])


def test_unknown_metric_raises():
    with pytest.raises(ValueError, match="unknown metric"):
        system_ci(_rows(3), "distinct1")


def test_markdown_rows_in_table_order_with_formatted_cells():
    res = {m: {"metric": m, "n": 1, "value": 0.5, "ci_low": 0.4, "ci_high": 0.6} for m in CI_METRICS}
    res["ppl_median"] = {"metric": "ppl_median", "n": 1, "value": 150.0, "ci_low": 140.0, "ci_high": 162.5}
    md = make_ci_markdown([("decoding", res), ("gold", res)])
    lines = md.splitlines()
    assert lines[0].startswith("| System | Count acc. | MAE | LSR | Lift | BR | PPL |")
    assert lines[2].startswith("| Gold (reference) | [40.0, 60.0] | [0.40, 0.60] | [40.0, 60.0] | [+40.0, +60.0]")
    assert "| [140.0, 162.5] |" in lines[2]
    assert lines[3].startswith("| Decoding-time |")
    assert lines[3].endswith("| – | – | [40.0, 60.0] |")        # D-1, D-2 have no CI; KW does


def test_cli_writes_table(tmp_path, capsys):
    run = tmp_path / "plain_test500"
    run.mkdir()
    (run / "metrics_items.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in _rows(10)), encoding="utf-8")
    main(["--runs", str(run), "--out", str(tmp_path / "ci"), "--resamples", "20"])
    text = (tmp_path / "ci.md").read_text(encoding="utf-8")
    assert "| Plain | [50.0, 50.0] |" in text
    assert text == capsys.readouterr().out


def test_cli_rejects_mixed_systems(tmp_path):
    run = tmp_path / "mixed"
    run.mkdir()
    rows = [_row("a"), _row("b", system="gold")]
    (run / "metrics_items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="one system"):
        main(["--runs", str(run), "--out", str(tmp_path / "ci")])
