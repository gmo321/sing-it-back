"""Bootstrap significance tests.

Paired bootstrap over test couplets: is the difference between two systems on a metric
larger than resampling noise?

CLI: python -m singback.analysis.bootstrap --a DIR_A --b DIR_B
         [--metrics count_acc,lsr,lift,br,keyword_cov,repetition,log_ppl] [--out FILE.md]
"""
from __future__ import annotations

import argparse
import math
import random
from collections.abc import Callable, Sequence
from pathlib import Path

from singback.utils import read_jsonl

# name -> row -> (numerator, denominator); a metric is sum(numerators) / sum(denominators),
# matching the ratio-of-sums aggregates in singback.evaluation.evaluate.
METRICS: dict[str, Callable[[dict], tuple[float, float]]] = {
    "count_acc": lambda r: (float(sum(1 for ok in r["count_ok"] if ok)), 2.0),
    "lsr": lambda r: (float(r["long_stressed"]), float(r["long_total"])),
    "short_rate": lambda r: (float(r["short_stressed"]), float(r["short_total"])),
    "br": lambda r: (float(r["pause_hits"]), float(r["pause_total"])),
    "keyword_cov": lambda r: (float(r["keyword_cov"]), 1.0),
    "repetition": lambda r: (float(r["repetition"]), 1.0),
    "log_ppl": lambda r: (math.log(r["ppl"]), 1.0),
}

# Metrics that are a difference of two ratio metrics on the same couplets:
# lift = lsr - short_rate, as in singback.evaluation.evaluate.
COMPOSITE: dict[str, tuple[str, str]] = {"lift": ("lsr", "short_rate")}

DEFAULT_METRICS = ("count_acc", "lsr", "lift", "br", "keyword_cov", "repetition", "log_ppl")
ALL_METRICS = (*METRICS, *COMPOSITE)


def _ratio(num: float, den: float) -> float:
    return num / den if den != 0 else math.nan


def _pairs(items_a: list[dict], items_b: list[dict], metric: str) -> list[tuple[dict, dict]]:
    """Rows of A and B paired by couplet_id (in A's order); unpaired ids are dropped.

    For log_ppl, pairs where either system has no perplexity are dropped too.
    """
    by_id_b = {r["couplet_id"]: r for r in items_b}
    pairs = [(r, by_id_b[r["couplet_id"]]) for r in items_a if r["couplet_id"] in by_id_b]
    if metric == "log_ppl":
        pairs = [(a, b) for a, b in pairs if a.get("ppl") is not None and b.get("ppl") is not None]
    return pairs


def paired_bootstrap(items_a: list[dict], items_b: list[dict], metric: str,
                     n_resamples: int = 1000, seed: int = 13) -> dict:
    """Paired bootstrap of metric(A) - metric(B) over couplets.

    Returns {"metric", "n_pairs", "a", "b", "delta", "ci_low", "ci_high", "p_value"}:
    a, b and delta on the full paired data; the 2.5% / 97.5% percentiles of the resampled
    deltas; the two-sided p-value 2 * min(share of deltas <= 0, share >= 0), capped at 1.
    """
    if metric not in METRICS and metric not in COMPOSITE:
        raise ValueError(f"unknown metric {metric!r}; choose from {sorted(ALL_METRICS)}")
    parts = COMPOSITE.get(metric, (metric,))          # one ratio metric, or (plus, minus)
    pairs = _pairs(items_a, items_b, metric)
    n = len(pairs)
    # per part: numerators and denominators of A and of B, one entry per pair
    cols = []
    for part in parts:
        fn = METRICS[part]
        ra = [fn(a) for a, _ in pairs]
        rb = [fn(b) for _, b in pairs]
        cols.append(([x for x, _ in ra], [y for _, y in ra], [x for x, _ in rb], [y for _, y in rb]))

    def value(idx: Sequence[int], side: int) -> float:
        """Metric of system A (side 0) or B (side 1) on the rows idx."""
        vals = []
        for col in cols:
            num, den = col[2 * side], col[2 * side + 1]
            vals.append(_ratio(sum(num[i] for i in idx), sum(den[i] for i in idx)))
        return vals[0] if len(vals) == 1 else vals[0] - vals[1]

    full = range(n)
    a_val, b_val = value(full, 0), value(full, 1)
    result = {"metric": metric, "n_pairs": n, "a": a_val, "b": b_val, "delta": a_val - b_val,
              "ci_low": math.nan, "ci_high": math.nan, "p_value": math.nan}
    if n == 0 or n_resamples <= 0:
        return result

    rng = random.Random(seed)
    deltas = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        deltas.append(value(idx, 0) - value(idx, 1))

    # A resample whose denominator sums to 0 has no defined delta; it is left out of the
    # percentiles and the p-value (cannot happen when every row has a positive denominator).
    deltas = sorted(d for d in deltas if not math.isnan(d))
    r = len(deltas)
    if r == 0:
        return result
    result["ci_low"] = deltas[int(0.025 * r)]
    result["ci_high"] = deltas[max(int(0.975 * r) - 1, 0)]
    share_le = sum(1 for d in deltas if d <= 0) / r
    share_ge = sum(1 for d in deltas if d >= 0) / r
    result["p_value"] = min(1.0, 2 * min(share_le, share_ge))
    return result


def _fmt(x: float, digits: int = 4) -> str:
    return "–" if x is None or math.isnan(x) else f"{x:.{digits}f}"


def make_markdown(results: list[dict], name_a: str, name_b: str) -> str:
    """Markdown table: one row per metric."""
    lines = [
        f"Paired bootstrap: A = `{name_a}`, B = `{name_b}` (delta = A − B)",
        "",
        "| Metric | Pairs | A | B | Delta | 95% CI | p |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for r in results:
        ci = f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}]"
        lines.append(f"| {r['metric']} | {r['n_pairs']} | {_fmt(r['a'])} | {_fmt(r['b'])} | "
                     f"{_fmt(r['delta'])} | {ci} | {_fmt(r['p_value'], 3)} |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Paired bootstrap significance between two evaluated runs")
    parser.add_argument("--a", required=True, type=Path, help="run directory with metrics_items.jsonl (system A)")
    parser.add_argument("--b", required=True, type=Path, help="run directory with metrics_items.jsonl (system B)")
    parser.add_argument("--metrics", default=",".join(DEFAULT_METRICS),
                        help="comma-separated metric names (default: %(default)s)")
    parser.add_argument("--out", type=Path, help="also write the Markdown table to this file")
    args = parser.parse_args(argv)

    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    unknown = [m for m in metrics if m not in ALL_METRICS]
    if unknown:
        parser.error(f"unknown metric(s): {', '.join(unknown)}; choose from {', '.join(ALL_METRICS)}")

    items_a = read_jsonl(args.a / "metrics_items.jsonl")
    items_b = read_jsonl(args.b / "metrics_items.jsonl")
    results = [paired_bootstrap(items_a, items_b, m) for m in metrics]
    table = make_markdown(results, args.a.name, args.b.name)
    print(table, end="")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(table, encoding="utf-8")


if __name__ == "__main__":
    main()
