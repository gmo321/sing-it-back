"""Tests for the paired bootstrap significance test."""
from __future__ import annotations

import json
import math

import pytest

from singback.analysis.bootstrap import ALL_METRICS, METRICS, main, paired_bootstrap


def _row(cid, **over):
    row = {"couplet_id": cid, "count_ok": [True, False], "long_stressed": 1, "long_total": 2,
           "short_stressed": 1, "short_total": 4,
           "pause_hits": 1, "pause_total": 1, "keyword_cov": 1.0, "repetition": 0.0, "ppl": 100.0}
    row.update(over)
    return row


def _rows(n, **over):
    return [_row(f"c{i:03d}", **over) for i in range(n)]


# --------------------------------------------------------------------------- #
# Metric table
# --------------------------------------------------------------------------- #
def test_metric_table_rows():
    r = _row("x", count_ok=[True, True], long_stressed=2, long_total=3, pause_hits=0,
             pause_total=4, keyword_cov=0.5, repetition=0.25, ppl=math.e)
    assert METRICS["count_acc"](r) == (2.0, 2.0)
    assert METRICS["lsr"](r) == (2.0, 3.0)
    assert METRICS["br"](r) == (0.0, 4.0)
    assert METRICS["keyword_cov"](r) == (0.5, 1.0)
    assert METRICS["repetition"](r) == (0.25, 1.0)
    assert METRICS["log_ppl"](r) == pytest.approx((1.0, 1.0))


def test_ratio_of_sums_not_mean_of_ratios():
    a = [_row("1", long_stressed=1, long_total=1), _row("2", long_stressed=0, long_total=3)]
    r = paired_bootstrap(a, a, "lsr", n_resamples=10)
    assert r["a"] == pytest.approx(0.25)          # (1 + 0) / (1 + 3), not mean(1, 0) = 0.5


# --------------------------------------------------------------------------- #
# Worked examples
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("metric", sorted(ALL_METRICS))
def test_identical_systems(metric):
    a = _rows(30, long_total=2, pause_total=1)
    r = paired_bootstrap(a, [dict(x) for x in a], metric)
    assert r["delta"] == 0.0
    assert r["p_value"] == 1.0


def test_all_correct_vs_all_wrong():
    a = _rows(100, count_ok=[True, True])
    b = _rows(100, count_ok=[False, False])
    r = paired_bootstrap(a, b, "count_acc")
    assert r["n_pairs"] == 100
    assert r["a"] == 1.0 and r["b"] == 0.0 and r["delta"] == 1.0
    assert r["ci_low"] == r["ci_high"] == 1.0
    assert r["p_value"] == 0.0


def test_equal_means_with_noise():
    a = _rows(40, long_stressed=1, long_total=2)
    b = [_row(f"c{i:03d}", long_stressed=0 if i < 20 else 2, long_total=2) for i in range(40)]
    r = paired_bootstrap(a, b, "lsr")
    assert r["a"] == r["b"] == 0.5
    assert r["delta"] == 0.0
    assert r["ci_low"] < 0 < r["ci_high"]
    assert r["p_value"] > 0.5


def test_result_keys():
    r = paired_bootstrap(_rows(5), _rows(5), "count_acc", n_resamples=10)
    assert set(r) == {"metric", "n_pairs", "a", "b", "delta", "ci_low", "ci_high", "p_value"}
    assert r["metric"] == "count_acc"


# --------------------------------------------------------------------------- #
# Determinism and pairing
# --------------------------------------------------------------------------- #
def _noisy(n, seed_shift):
    return [_row(f"c{i:03d}", long_stressed=(i * 7 + seed_shift) % 3, long_total=2) for i in range(n)]


def test_deterministic_for_fixed_seed():
    a, b = _noisy(50, 0), _noisy(50, 1)
    assert paired_bootstrap(a, b, "lsr", seed=13) == paired_bootstrap(a, b, "lsr", seed=13)


def test_different_seed_changes_resamples():
    a, b = _noisy(50, 0), _noisy(50, 1)
    r1, r2 = paired_bootstrap(a, b, "lsr", seed=13), paired_bootstrap(a, b, "lsr", seed=14)
    assert r1["delta"] == r2["delta"]                         # observed delta does not depend on the seed
    assert (r1["ci_low"], r1["ci_high"]) != (r2["ci_low"], r2["ci_high"])


def test_unpaired_ids_are_dropped():
    a = _rows(10, count_ok=[True, True]) + [_row("only_a", count_ok=[False, False])]
    b = [_row("only_b", count_ok=[True, True])] + _rows(10, count_ok=[False, False])
    r = paired_bootstrap(a, b, "count_acc")
    assert r["n_pairs"] == 10
    assert r["a"] == 1.0 and r["b"] == 0.0


def test_pairing_is_by_id_not_by_order():
    a = [_row("x", count_ok=[True, True]), _row("y", count_ok=[False, False])]
    b = [_row("y", count_ok=[False, False]), _row("x", count_ok=[True, True])]
    r = paired_bootstrap(a, b, "count_acc")
    assert r["delta"] == 0.0 and r["p_value"] == 1.0


def test_log_ppl_drops_rows_with_null_ppl_in_either_system():
    a = _rows(4, ppl=math.e)
    b = _rows(4, ppl=math.e)
    a[0]["ppl"] = None
    b[1]["ppl"] = None
    r = paired_bootstrap(a, b, "log_ppl", n_resamples=10)
    assert r["n_pairs"] == 2
    assert r["a"] == pytest.approx(1.0)
    # other metrics keep all four pairs
    assert paired_bootstrap(a, b, "count_acc", n_resamples=10)["n_pairs"] == 4


def test_zero_denominator_gives_nan():
    a = _rows(5, pause_total=0, pause_hits=0)
    r = paired_bootstrap(a, a, "br", n_resamples=10)
    assert math.isnan(r["a"]) and math.isnan(r["b"])


def test_unknown_metric_raises():
    with pytest.raises(ValueError):
        paired_bootstrap(_rows(2), _rows(2), "bleu")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _write_run(dir_path, rows):
    dir_path.mkdir()
    (dir_path / "metrics_items.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_cli_prints_and_writes_markdown(tmp_path, capsys):
    _write_run(tmp_path / "sys_a", _rows(20, count_ok=[True, True]))
    _write_run(tmp_path / "sys_b", _rows(20, count_ok=[False, False]))
    out = tmp_path / "res" / "boot.md"
    main(["--a", str(tmp_path / "sys_a"), "--b", str(tmp_path / "sys_b"),
          "--metrics", "count_acc,lsr", "--out", str(out)])
    printed = capsys.readouterr().out
    assert printed == out.read_text(encoding="utf-8")
    rows = [l for l in printed.splitlines() if l.startswith("| count_acc") or l.startswith("| lsr")]
    assert len(rows) == 2
    assert "| count_acc | 20 | 1.0000 | 0.0000 | 1.0000 | [1.0000, 1.0000] | 0.000 |" in printed


def test_cli_default_metrics(tmp_path, capsys):
    _write_run(tmp_path / "a", _rows(5))
    _write_run(tmp_path / "b", _rows(5))
    main(["--a", str(tmp_path / "a"), "--b", str(tmp_path / "b")])
    printed = capsys.readouterr().out
    for m in ("count_acc", "lsr", "lift", "br", "keyword_cov", "repetition", "log_ppl"):
        assert f"| {m} |" in printed


def test_cli_unknown_metric_exits(tmp_path):
    _write_run(tmp_path / "a", _rows(2))
    _write_run(tmp_path / "b", _rows(2))
    with pytest.raises(SystemExit):
        main(["--a", str(tmp_path / "a"), "--b", str(tmp_path / "b"), "--metrics", "bleu"])


# --------------------------------------------------------------------------- #
# lift = lsr - short_rate (composite metric)
# --------------------------------------------------------------------------- #
def test_lift_is_lsr_minus_short_rate_as_ratios_of_sums():
    a = [_row("1", long_stressed=1, long_total=1, short_stressed=0, short_total=1),
         _row("2", long_stressed=0, long_total=3, short_stressed=1, short_total=3)]
    r = paired_bootstrap(a, a, "lift", n_resamples=10)
    assert r["a"] == pytest.approx(1 / 4 - 1 / 4)     # (1+0)/(1+3) - (0+1)/(1+3)


def test_lift_positive_vs_negative_is_significant():
    a = _rows(100, long_stressed=2, long_total=2, short_stressed=0, short_total=2)   # lift +1
    b = _rows(100, long_stressed=0, long_total=2, short_stressed=2, short_total=2)   # lift -1
    r = paired_bootstrap(a, b, "lift")
    assert r["a"] == 1.0 and r["b"] == -1.0 and r["delta"] == 2.0
    assert r["ci_low"] == r["ci_high"] == 2.0
    assert r["p_value"] == 0.0


def test_lift_matches_evaluator_definition():
    rows = [_row(f"c{i}", long_stressed=i % 3, long_total=3, short_stressed=(i * 5) % 4,
                 short_total=4) for i in range(12)]
    r = paired_bootstrap(rows, rows, "lift", n_resamples=1)
    lsr = sum(x["long_stressed"] for x in rows) / sum(x["long_total"] for x in rows)
    short = sum(x["short_stressed"] for x in rows) / sum(x["short_total"] for x in rows)
    assert r["a"] == pytest.approx(lsr - short)
