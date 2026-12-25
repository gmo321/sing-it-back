"""Error analysis breakdowns: metrics by melody length and by number of pauses, plus examples.

CLI: python -m singback.analysis.breakdown --runs DIR [DIR ...] --out-dir results [--examples 10]
         [--couplets PATH]

Each run folder needs metrics_items.jsonl (from singback.evaluation.evaluate); gen.jsonl is
used for the example lines when present. Writes, in --out-dir:
- breakdown_length.md, breakdown_pauses.md: one table per metric, rows = systems, columns = buckets;
- breakdown_length_count_acc.pdf, breakdown_pauses_br.pdf: grouped bar charts;
- examples.md: randomly chosen couplets with every system's lines and syllable counts
  (gold lyrics are never printed, only their counts).
"""
from __future__ import annotations

import argparse
import random
import statistics
from collections.abc import Callable, Sequence
from pathlib import Path

from singback.analysis.tables import _SYSTEM_ORDER, format_cell
from singback.utils import read_jsonl

LENGTH_BUCKETS = ("<=10", "11-13", "14-16", ">=17")
PAUSE_BUCKETS = ("0", "1", "2", "3+")
METRIC_KEYS = ("count_acc", "mae", "lsr", "br", "ppl_median", "keyword_cov")
_METRIC_TITLES = {
    "n": "Couplets",
    "count_acc": "Syllable-count accuracy (%)",
    "mae": "Syllable-count MAE",
    "lsr": "LSR: long notes on stressed syllables (%)",
    "br": "BR: pauses at word boundaries (%)",
    "ppl_median": "Perplexity (median)",
    "keyword_cov": "Keyword coverage (%)",
}
EXAMPLE_SEED = 13


def length_bucket(n_notes: int) -> str:
    """Melody length (notes in both lines) -> "<=10" | "11-13" | "14-16" | ">=17"."""
    if n_notes <= 10:
        return "<=10"
    if n_notes <= 13:
        return "11-13"
    if n_notes <= 16:
        return "14-16"
    return ">=17"


def pause_bucket(n_pauses: int) -> str:
    """Number of pauses -> "0" | "1" | "2" | "3+"."""
    return str(n_pauses) if n_pauses < 3 else "3+"


# which item field each bucket function reads, and the order of its buckets
_BUCKETING: dict[Callable[[int], str], tuple[str, tuple[str, ...]]] = {
    length_bucket: ("n_notes", LENGTH_BUCKETS),
    pause_bucket: ("n_pauses", PAUSE_BUCKETS),
}


def _mean(values: list) -> float | None:
    return sum(values) / len(values) if values else None


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


def _aggregate(items: list[dict]) -> dict:
    ppls = [it["ppl"] for it in items if it.get("ppl") is not None]
    return {
        "n": len(items),
        "count_acc": _mean([ok for it in items for ok in it["count_ok"]]),
        "mae": _mean([e for it in items for e in it["abs_err"]]),
        "lsr": _ratio(sum(it["long_stressed"] for it in items), sum(it["long_total"] for it in items)),
        "br": _ratio(sum(it["pause_hits"] for it in items), sum(it["pause_total"] for it in items)),
        "ppl_median": statistics.median(ppls) if ppls else None,
        "keyword_cov": _mean([it["keyword_cov"] for it in items]),
    }


def breakdown(items: list[dict], bucket_fn: Callable[[int], str]) -> dict[str, dict]:
    """bucket -> {"n", "count_acc", "mae", "lsr", "br", "ppl_median", "keyword_cov"}.

    bucket_fn is length_bucket (reads n_notes) or pause_bucket (reads n_pauses). Only buckets
    with at least one couplet appear, in bucket order. Ratios with a zero denominator are None.
    """
    if bucket_fn not in _BUCKETING:
        raise ValueError("bucket_fn must be length_bucket or pause_bucket")
    field, order = _BUCKETING[bucket_fn]
    groups: dict[str, list[dict]] = {}
    for it in items:
        groups.setdefault(bucket_fn(it[field]), []).append(it)
    return {b: _aggregate(groups[b]) for b in order if b in groups}


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #
def load_run(run_dir: str | Path) -> dict:
    """{"name", "system", "items", "gens"} of one run folder (gens = {} without gen.jsonl)."""
    path = Path(run_dir)
    items = read_jsonl(path / "metrics_items.jsonl")
    if not items:
        raise ValueError(f"{path}: metrics_items.jsonl is empty")
    gen_path = path / "gen.jsonl"
    gens = {g["couplet_id"]: g for g in read_jsonl(gen_path)} if gen_path.is_file() else {}
    return {"name": path.name, "system": items[0]["system"], "items": items, "gens": gens}


def _sort_runs(runs: list[dict]) -> list[dict]:
    """Standard system order (gold, plain, decoding, ...); stable for runs of one system."""
    return sorted(runs, key=lambda r: _SYSTEM_ORDER.get(r["system"], len(_SYSTEM_ORDER)))


def _labels(runs: list[dict]) -> list[str]:
    """System names; runs of a repeated system also get their folder name."""
    systems = [r["system"] for r in runs]
    return [format_cell("system", r["system"]) + (f" ({r['name']})" if systems.count(r["system"]) > 1 else "")
            for r in runs]


def _cell(key: str, value) -> str:
    if key == "n":
        return "–" if value is None else str(value)
    return format_cell(key, value)


def make_breakdown_markdown(runs: list[dict], bucket_fn: Callable[[int], str], title: str) -> str:
    """One table per metric (and one for the couplet counts): rows = runs, columns = buckets."""
    _field, order = _BUCKETING[bucket_fn]
    runs = _sort_runs(runs)
    tables = [breakdown(r["items"], bucket_fn) for r in runs]
    lines = [f"# {title}", ""]
    for key in ("n", *METRIC_KEYS):
        lines += [f"## {_METRIC_TITLES[key]}", "",
                  "| System | " + " | ".join(order) + " |",
                  "|---|" + "---:|" * len(order)]
        for label, table in zip(_labels(runs), tables):
            cells = [_cell(key, table[b][key]) if b in table else "–" for b in order]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def plot_breakdown(runs: list[dict], bucket_fn: Callable[[int], str], metric: str, out_path: str | Path,
                   xlabel: str) -> None:
    """Grouped bar chart: x = buckets, one bar per run. Percent metrics are shown in percent."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _field, order = _BUCKETING[bucket_fn]
    runs = _sort_runs(runs)
    scale = 1.0 if metric in ("mae", "ppl_median") else 100.0
    width = 0.8 / max(len(runs), 1)
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for i, (label, run) in enumerate(zip(_labels(runs), runs)):
        table = breakdown(run["items"], bucket_fn)
        heights = [(table[b][metric] or 0.0) * scale if b in table else 0.0 for b in order]
        xs = [j + (i - (len(runs) - 1) / 2) * width for j in range(len(order))]
        ax.bar(xs, heights, width=width, label=label)
    ax.set_xticks(range(len(order)), order)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(_METRIC_TITLES[metric])
    ax.legend(fontsize=7)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Examples
# --------------------------------------------------------------------------- #
def choose_examples(runs: list[dict], n: int, seed: int = EXAMPLE_SEED) -> list[str]:
    """n couplet ids present in every run, drawn with random.Random(seed).sample from the sorted ids."""
    common = set.intersection(*(set(it["couplet_id"] for it in r["items"]) for r in runs)) if runs else set()
    ids = sorted(common)
    return random.Random(seed).sample(ids, min(n, len(ids)))


def _count_text(item: dict, k: int) -> str:
    mark = "✓" if item["count_ok"][k] else "✗"
    return f"{item['syl_counts'][k]}/{item['targets'][k]} {mark}"


def _md(text: str) -> str:
    return text.replace("|", r"\|").replace("\n", " ")


def make_examples_markdown(runs: list[dict], ids: list[str], couplets: dict[str, dict]) -> str:
    """For each id: keywords, the spec lines, and every run's two lines with syllable counts.

    Gold lyrics are never printed: a gold run shows only its counts.
    """
    from singback.constraints.prompts import serialize_spec_line
    from singback.constraints.spec import compile_couplet_spec

    runs = _sort_runs(runs)
    labels = _labels(runs)
    items_by_run = [{it["couplet_id"]: it for it in r["items"]} for r in runs]
    lines = ["# Example outputs", "",
             f"{len(ids)} test couplets chosen with `random.Random({EXAMPLE_SEED}).sample` from the "
             "couplets present in every run. Each line shows its syllable count / the target count. "
             "Gold lyrics are not shown.", ""]
    for i, cid in enumerate(ids, 1):
        couplet = couplets.get(cid)
        keywords = couplet["keywords"] if couplet else next(
            (r["gens"][cid].get("keywords", []) for r in runs if cid in r["gens"]), [])
        lines += [f"## {i}. `{cid}`", "", f"Keywords: {', '.join(keywords) or '–'}", ""]
        if couplet:
            spec = compile_couplet_spec(couplet)
            lines += [f"- {serialize_spec_line(k + 1, spec.lines[k])}" for k in range(2)] + [""]
        lines += ["| System | Line 1 | Line 2 |", "|---|---|---|"]
        for label, run, items in zip(labels, runs, items_by_run):
            item = items[cid]
            gen = run["gens"].get(cid)
            cells = []
            for k in range(2):
                text = "(not shown)" if run["system"] == "gold" or gen is None else _md(gen["lines"][k])
                cells.append(f"{text} — {_count_text(item, k)}")
            lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Metrics by melody length and by number of pauses, and examples")
    parser.add_argument("--runs", nargs="+", required=True, metavar="DIR",
                        help="run folders with metrics_items.jsonl (and gen.jsonl)")
    parser.add_argument("--out-dir", required=True, type=Path, metavar="DIR")
    parser.add_argument("--examples", type=int, default=10, metavar="N", help="example couplets (0 = none)")
    parser.add_argument("--couplets", type=Path, metavar="PATH",
                        help="couplets.jsonl for the spec lines (default: data/processed/couplets.jsonl)")
    args = parser.parse_args(argv)

    runs = [load_run(d) for d in args.runs]
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    for bucket_fn, stem, title, metric, xlabel in (
        (length_bucket, "breakdown_length", "Metrics by melody length (notes in the couplet)", "count_acc",
         "Melody length (notes)"),
        (pause_bucket, "breakdown_pauses", "Metrics by number of pauses", "br", "Number of pauses"),
    ):
        (out / f"{stem}.md").write_text(make_breakdown_markdown(runs, bucket_fn, title), encoding="utf-8",
                                        newline="\n")
        plot_breakdown(runs, bucket_fn, metric, out / f"{stem}_{metric}.pdf", xlabel)
        print(f"wrote {out / stem}.md and {stem}_{metric}.pdf")

    if args.examples > 0:
        from singback.config import couplets_path, load_config
        from singback.preprocessing.load import load_couplets

        path = args.couplets or couplets_path(load_config())
        couplets = {c["couplet_id"]: c for c in load_couplets(path)}
        ids = choose_examples(runs, args.examples)
        (out / "examples.md").write_text(make_examples_markdown(runs, ids, couplets), encoding="utf-8",
                                         newline="\n")
        print(f"wrote {out / 'examples.md'} ({len(ids)} couplets)")


if __name__ == "__main__":
    main()
