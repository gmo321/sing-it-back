"""Per-system bootstrap confidence intervals, for error bars on the results bar charts.

For one run, resample its couplets with replacement (1000 resamples, seed 13), recompute
each metric on every resample, and take the 2.5% / 97.5% percentiles as the 95% CI. Each
metric is computed exactly as in singback.evaluation.evaluate, so the full-data value equals
the number in results/final_table.md. This interval describes one system; whether two
systems differ is tested by the paired bootstrap in singback.analysis.bootstrap, which is
more sensitive (overlapping intervals do not mean "not significant").

CLI: python -m singback.analysis.system_ci --runs DIR [DIR ...] --out results/final_ci
         [--resamples 1000] [--seed 13]

Each DIR holds metrics_items.jsonl. Writes OUT.md: a pipe table with the same first column
(system names) and the same headers as results/final_table.md, one "[low, high]" cell per
metric, formatted like the table (percent for rates, signed for Lift). D-1 and D-2 are
computed over the whole run, not per couplet, and get "–".
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
from collections.abc import Callable, Sequence
from pathlib import Path

from singback.analysis.bootstrap import METRICS as PAIRED_METRICS
from singback.analysis.tables import _COLUMNS, _SYSTEM_NAMES, _SYSTEM_ORDER, format_cell
from singback.utils import read_jsonl

# metrics.json key -> row -> (numerator, denominator); metric = sum(num) / sum(den).
RATIO_METRICS: dict[str, Callable[[dict], tuple[float, float]]] = {
    "count_acc": PAIRED_METRICS["count_acc"],
    "mae": lambda r: (float(sum(r["abs_err"])), float(len(r["abs_err"]))),
    "lsr": PAIRED_METRICS["lsr"],
    "short_rate": PAIRED_METRICS["short_rate"],
    "br": PAIRED_METRICS["br"],
    "repetition": PAIRED_METRICS["repetition"],
    "filler": lambda r: (float(r["filler"]), 1.0),
    "degenerate_rate": lambda r: (1.0 if r["degenerate"] else 0.0, 1.0),
    "keyword_cov": PAIRED_METRICS["keyword_cov"],
}
# lift = lsr - short_rate; ppl_median = median of the per-couplet perplexities (null ones skipped)
CI_METRICS = (*(k for k in RATIO_METRICS if k != "short_rate"), "lift", "ppl_median")


def _percentile_ci(values: list[float]) -> tuple[float, float]:
    """2.5% / 97.5% percentiles, same indexing as singback.analysis.bootstrap; NaNs dropped."""
    vals = sorted(v for v in values if not math.isnan(v))
    if not vals:
        return math.nan, math.nan
    r = len(vals)
    return vals[int(0.025 * r)], vals[max(int(0.975 * r) - 1, 0)]


def system_ci(items: list[dict], metric: str, n_resamples: int = 1000, seed: int = 13) -> dict:
    """Bootstrap 95% CI of one metric for one run.

    Returns {"metric", "n", "value", "ci_low", "ci_high"} with value on all rows. n counts
    the rows used (for ppl_median, rows with a perplexity). NaN where undefined (no rows,
    or a denominator summing to 0).
    """
    if metric not in CI_METRICS:
        raise ValueError(f"unknown metric {metric!r}; choose from {list(CI_METRICS)}")
    if metric == "ppl_median":
        col = [float(r["ppl"]) for r in items if r.get("ppl") is not None]

        def value(idx: Sequence[int]) -> float:
            return statistics.median(col[i] for i in idx) if idx else math.nan
    else:
        parts = ("lsr", "short_rate") if metric == "lift" else (metric,)
        cols = []
        for part in parts:
            pairs = [RATIO_METRICS[part](r) for r in items]
            cols.append(([x for x, _ in pairs], [y for _, y in pairs]))
        col = items

        def value(idx: Sequence[int]) -> float:
            vals = []
            for num, den in cols:
                d = sum(den[i] for i in idx)
                vals.append(sum(num[i] for i in idx) / d if d else math.nan)
            return vals[0] if len(vals) == 1 else vals[0] - vals[1]

    n = len(col)
    result = {"metric": metric, "n": n, "value": value(range(n)), "ci_low": math.nan, "ci_high": math.nan}
    if n == 0 or n_resamples <= 0:
        return result
    rng = random.Random(seed)
    stats = [value([rng.randrange(n) for _ in range(n)]) for _ in range(n_resamples)]
    result["ci_low"], result["ci_high"] = _percentile_ci(stats)
    return result


def _ci_cell(key: str, res: dict | None) -> str:
    if res is None or math.isnan(res["ci_low"]):
        return "–"
    return f"[{format_cell(key, res['ci_low'])}, {format_cell(key, res['ci_high'])}]"


def make_ci_markdown(runs: list[tuple[str, dict[str, dict]]]) -> str:
    """Pipe table like results/final_table.md: runs = [(system, {metric: system_ci result})].

    Rows in the order of the results tables; cells "[low, high]", "–" where there is no CI.
    """
    header = "| " + " | ".join(title for _, title in _COLUMNS) + " |"
    lines = [header, "|" + "|".join("---" for _ in _COLUMNS) + "|"]
    ordered = sorted(runs, key=lambda run: _SYSTEM_ORDER.get(run[0], len(_SYSTEM_ORDER)))
    for system, results in ordered:
        cells = [_SYSTEM_NAMES.get(system, system)]
        cells += [_ci_cell(key, results.get(key)) for key, _ in _COLUMNS[1:]]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Per-system bootstrap 95% confidence intervals")
    parser.add_argument("--runs", nargs="+", required=True, type=Path, metavar="DIR",
                        help="run folders with metrics_items.jsonl")
    parser.add_argument("--out", required=True, metavar="PREFIX", help="output path without extension")
    parser.add_argument("--resamples", type=int, default=1000, help="bootstrap resamples (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=13, help="random seed (default: %(default)s)")
    args = parser.parse_args(argv)

    runs = []
    for run_dir in args.runs:
        items = read_jsonl(run_dir / "metrics_items.jsonl")
        systems = {r["system"] for r in items}
        if len(systems) != 1:
            raise ValueError(f"{run_dir}: expected one system in metrics_items.jsonl, got {sorted(systems)}")
        results = {m: system_ci(items, m, args.resamples, args.seed) for m in CI_METRICS}
        runs.append((systems.pop(), results))
    table = make_ci_markdown(runs)
    out = Path(f"{args.out}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(table, encoding="utf-8", newline="\n")
    print(table, end="")


if __name__ == "__main__":
    main()
