"""Plots.

CLI: python -m singback.analysis.plots alpha --runs DIR [DIR ...] [--ref DIR] --out results/alpha_sweep
     python -m singback.analysis.plots bar [--table results/final_table.md] [--column "Count acc."]
                                           [--rows NAME [NAME ...]] [--label TEXT]
                                           [--label-at {title,y}] [--label-size PT]
                                           [--colors COLOR [COLOR ...]] [--background COLOR]
                                           [--no-xlabels] [--no-values] [--ci FILE] [--out PREFIX]

`alpha` draws the satisfaction-versus-fluency trade-off of the stress penalty: x = LSR
(stressed-syllable rate on long notes, percent), y = median perplexity, one line per system,
one point per run, ordered by α. Writes OUT.pdf, OUT.png and OUT.md (one table row per run).

`bar` draws one column of a Markdown results table (such as results/final_table.md) as a bar
chart, one bar per row: all rows in table order by default, or the rows named in --rows (matched
on the first column, drawn in the given order). Values are plotted as written in the table
(e.g. percentages stay 0–100). The metric name (--label, default the column header) is a bold
title above the chart by default (--label-at title, 16 pt) or the y-axis label (--label-at y);
--label-size sets its font size. --colors gives one colour for all bars or one per bar, in bar
order; --background sets the figure colour (default #F7F5F0, warm off-white); --no-xlabels
hides the row names under the bars. --ci FILE adds error bars: the "[low, high]" cells of the
same column and rows in a CI table written by singback.analysis.system_ci (e.g.
results/final_ci.md, per-system bootstrap 95% CIs). Writes OUT.pdf and OUT.png; OUT defaults
to results/bar_<column>.
"""
from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path

from singback.analysis.tables import _SYSTEM_NAMES, _SYSTEM_ORDER, format_cell

# metrics.json keys copied into each point
POINT_KEYS = ("system", "lsr", "lift", "ppl_median", "count_acc", "keyword_cov", "repetition")

# Markdown table: (point key, header)
_TABLE_COLUMNS = (
    ("system", "System"),
    ("alpha", "α"),
    ("lsr", "LSR"),
    ("lift", "Lift"),
    ("ppl_median", "PPL"),
    ("count_acc", "Count acc."),
    ("keyword_cov", "KW"),
    ("repetition", "Rep."),
)


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return data


def _alpha_label(alpha: float) -> str:
    return f"{alpha:g}"


def _system_key(system: str) -> tuple[int, str]:
    return (_SYSTEM_ORDER.get(system, len(_SYSTEM_ORDER)), system)


def collect_alpha_points(run_dirs: list[str]) -> list[dict]:
    """One point per run folder: the POINT_KEYS of metrics.json, `alpha` from config.json
    (decode.alpha) and `run` (the folder name).

    Sorted by system (in the order of the results tables) and then by decreasing α.
    A run without a numeric decode.alpha (an unconstrained run) raises ValueError; pass it
    as the reference instead.
    """
    points = []
    for run_dir in run_dirs:
        path = Path(run_dir)
        metrics = _read_json(path / "metrics.json")
        alpha = _read_json(path / "config.json").get("decode", {}).get("alpha")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
            raise ValueError(f"{path}: config.json has no numeric decode.alpha "
                             f"(got {alpha!r}); use an unconstrained run as --ref")
        point = {key: metrics.get(key) for key in POINT_KEYS}
        point["alpha"] = float(alpha)
        point["run"] = path.name
        points.append(point)
    return sorted(points, key=lambda p: (_system_key(str(p["system"])), -p["alpha"]))


def make_alpha_markdown(points: list[dict]) -> str:
    """Markdown table, one row per point (in the given order)."""
    lines = ["| " + " | ".join(title for _, title in _TABLE_COLUMNS) + " |",
             "|" + "|".join("---" for _ in _TABLE_COLUMNS) + "|"]
    for p in points:
        cells = [_alpha_label(p["alpha"]) if key == "alpha" else format_cell(key, p.get(key))
                 for key, _ in _TABLE_COLUMNS]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def plot_alpha(points: list[dict], out_base: str, ref: dict | None = None) -> None:
    """Draw the α trade-off curve; writes out_base + ".pdf" and ".png".

    ref (optional): a metrics.json dict (e.g. the unconstrained Plain run or gold), drawn as
    a dashed vertical line at its LSR and a dashed horizontal line at its median perplexity.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not points:
        raise ValueError("no points to plot")
    missing = [p["run"] for p in points if p.get("lsr") is None or p.get("ppl_median") is None]
    if missing:
        raise ValueError(f"runs without lsr or ppl_median (evaluated with --no-ppl?): {missing}")

    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    systems = sorted({p["system"] for p in points}, key=_system_key)
    for i, system in enumerate(systems):
        pts = sorted((p for p in points if p["system"] == system), key=lambda p: -p["alpha"])
        xs = [p["lsr"] * 100 for p in pts]
        ys = [p["ppl_median"] for p in pts]
        line, = ax.plot(xs, ys, marker="o", label=_SYSTEM_NAMES.get(system, system))
        # labels above the points for the first system, below for the next, so two curves don't overlap
        offset = (4, 5) if i % 2 == 0 else (4, -11)
        for p, x, y in zip(pts, xs, ys):
            ax.annotate(f"α={_alpha_label(p['alpha'])}", (x, y), textcoords="offset points",
                        xytext=offset, fontsize=8, color=line.get_color())

    if ref is not None:
        name = _SYSTEM_NAMES.get(str(ref.get("system")), str(ref.get("system")))
        if ref.get("lsr") is not None:
            ax.axvline(ref["lsr"] * 100, linestyle="--", color="grey", linewidth=1)
        if ref.get("ppl_median") is not None:
            ax.axhline(ref["ppl_median"], linestyle="--", color="grey", linewidth=1, label=name)

    ax.set_xlabel("LSR (% of long notes on stressed syllables)")
    ax.set_ylabel("Perplexity (median, lower is better)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = Path(out_base)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out_base}.pdf")
    fig.savefig(f"{out_base}.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Bar chart of one column of a Markdown results table
# --------------------------------------------------------------------------- #
DEFAULT_TABLE = "results/final_table.md"
DEFAULT_COLUMN = "Count acc."
DEFAULT_BAR_BACKGROUND = "#F7F5F0"  # "paper", warm off-white
BAR_LABEL_POSITIONS = ("title", "y")
DEFAULT_BAR_LABEL_AT = "title"
DEFAULT_BAR_LABEL_SIZE = 16.0  # points


def _split_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def read_markdown_table(path: str | Path) -> tuple[list[str], list[list[str]]]:
    """The first pipe table in a Markdown file: (header cells, body rows as cell lists).

    The table is the first line starting with "|" whose next line is a |---| separator; it
    ends at the first line that does not start with "|". Raises ValueError if there is no
    table or a row has the wrong number of cells.
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for i in range(len(lines) - 1):
        if lines[i].lstrip().startswith("|") and re.fullmatch(r"\s*\|?[\s:\-|]+\|?\s*", lines[i + 1]) \
                and "-" in lines[i + 1]:
            header = _split_row(lines[i])
            rows = []
            for line in lines[i + 2:]:
                if not line.lstrip().startswith("|"):
                    break
                cells = _split_row(line)
                if len(cells) != len(header):
                    raise ValueError(f"{path}: row has {len(cells)} cells, header has {len(header)}: {line!r}")
                rows.append(cells)
            return header, rows
    raise ValueError(f"no Markdown table in {path}")


def _parse_number(cell: str) -> float:
    # "+10.9" and "−2.1" (Unicode minus) are numbers; a trailing "%" is ignored
    return float(cell.replace("−", "-").rstrip("%").strip())


def select_bar_values(header: list[str], rows: list[list[str]], column: str,
                      row_names: Sequence[str] | None = None) -> list[tuple[str, float, str]]:
    """(row label, value, cell text) for each selected row of `column`.

    Rows are matched on the first column: all rows in table order when row_names is None or
    empty, otherwise exactly the named rows in the given order. An unknown column or row, or
    a cell that is not a number, raises ValueError naming what is available.
    """
    if column not in header:
        raise ValueError(f"no column {column!r}; columns: {header[1:]}")
    col = header.index(column)
    by_name = {r[0]: r for r in rows}
    if row_names:
        unknown = [name for name in row_names if name not in by_name]
        if unknown:
            raise ValueError(f"unknown rows {unknown}; rows: {list(by_name)}")
        chosen = [by_name[name] for name in row_names]
    else:
        chosen = rows
    values = []
    for r in chosen:
        try:
            values.append((r[0], _parse_number(r[col]), r[col]))
        except ValueError:
            raise ValueError(f"row {r[0]!r}, column {column!r}: {r[col]!r} is not a number") from None
    return values


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "column"


def default_bar_out(column: str) -> str:
    """Default output prefix for `bar`: results/bar_<column slug>, e.g. results/bar_count_acc."""
    return f"results/bar_{_slug(column)}"


def _parse_interval(cell: str) -> tuple[float, float]:
    # "[38.4, 43.1]" or "[+45.0, +52.1]" -> (low, high); anything else raises ValueError
    m = re.fullmatch(r"\s*\[([^,\]]+),([^\]]+)\]\s*", cell)
    if not m:
        raise ValueError(f"{cell!r} is not an interval like [low, high]")
    return _parse_number(m.group(1)), _parse_number(m.group(2))


def select_bar_errors(header: list[str], rows: list[list[str]], column: str,
                      row_names: Sequence[str]) -> list[tuple[float, float]]:
    """(low, high) of `column` for each name in row_names, from a CI table such as
    results/final_ci.md (written by singback.analysis.system_ci: same row names and headers as
    the results table, "[low, high]" cells). A missing column or row, or a cell that is not an
    interval (e.g. "–"), raises ValueError.
    """
    if column not in header:
        raise ValueError(f"CI table has no column {column!r}; columns: {header[1:]}")
    col = header.index(column)
    by_name = {r[0]: r for r in rows}
    missing = [name for name in row_names if name not in by_name]
    if missing:
        raise ValueError(f"CI table has no rows {missing}; rows: {list(by_name)}")
    errors = []
    for name in row_names:
        try:
            errors.append(_parse_interval(by_name[name][col]))
        except ValueError:
            raise ValueError(f"CI table, row {name!r}, column {column!r}: "
                             f"{by_name[name][col]!r} is not an interval [low, high]") from None
    return errors


def plot_bar(values: list[tuple[str, float, str]], out_base: str, label: str,
             show_values: bool = True, colors: Sequence[str] | None = None,
             background: str = DEFAULT_BAR_BACKGROUND, show_xlabels: bool = True,
             label_at: str = DEFAULT_BAR_LABEL_AT, label_size: float = DEFAULT_BAR_LABEL_SIZE,
             errors: Sequence[tuple[float, float]] | None = None) -> None:
    """One bar per (label, value, cell text), in the given order; writes out_base + ".pdf" and ".png".

    label (the metric name) goes where label_at says: "title" (default) puts it above the
    chart in bold, centred on the figure (which is widened if the title would not fit), "y" makes it the y-axis
    label; label_size is its font size in points (default DEFAULT_BAR_LABEL_SIZE). Any other
    label_at raises ValueError.
    show_values writes each bar's cell text (as written in the table) at its end. A zero line
    is drawn when some value is negative (e.g. Lift).
    colors: matplotlib colours (e.g. "#2F5FA7"), either one for every bar or one per bar in
    bar order; default matplotlib's first colour ("C0"). Any other count, or a string that is
    not a colour, raises ValueError.
    background: colour of the figure and plot area (default DEFAULT_BAR_BACKGROUND, warm
    off-white); also used in the saved PDF and PNG.
    show_xlabels=False hides the row names under the bars (and their tick marks), e.g. for a
    figure whose colours are explained by a shared legend elsewhere.
    errors: one (low, high) per bar, in the plotted units (e.g. a 95% CI from
    select_bar_errors), drawn as black error bars with caps; the value labels then sit above
    the error bars. An interval of zero width (e.g. a 100% by construction) draws no visible
    bar. A count that differs from the number of bars, or low > value or high < value beyond
    rounding (0.051), raises ValueError.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import is_color_like

    if not values:
        raise ValueError("no rows to plot")
    if label_at not in BAR_LABEL_POSITIONS:
        raise ValueError(f"label_at must be one of {BAR_LABEL_POSITIONS}, got {label_at!r}")
    colors = list(colors) if colors else ["C0"]
    if len(colors) not in (1, len(values)):
        raise ValueError(f"got {len(colors)} colors for {len(values)} bars; give 1 or {len(values)}")
    bad = [c for c in [*colors, background] if not is_color_like(c)]
    if bad:
        raise ValueError(f"not colors: {bad}")
    labels = [label for label, _, _ in values]
    heights = [value for _, value, _ in values]
    yerr = None
    if errors is not None:
        if len(errors) != len(values):
            raise ValueError(f"got {len(errors)} error intervals for {len(values)} bars")
        # table cells are rounded to 0.1 (or 0.001), so allow a value just outside its interval
        bad_ci = [lab for lab, h, (lo, hi) in zip(labels, heights, errors) if lo > h + 0.051 or hi < h - 0.051]
        if bad_ci:
            raise ValueError(f"value outside its interval for {bad_ci}")
        yerr = [[max(h - lo, 0.0) for h, (lo, _) in zip(heights, errors)],
                [max(hi - h, 0.0) for h, (_, hi) in zip(heights, errors)]]
    fig, ax = plt.subplots(figsize=(max(3.6, 0.75 * len(values) + 1.2), 3.2), facecolor=background)
    ax.set_facecolor(background)
    bars = ax.bar(range(len(values)), heights, width=0.6, color=colors, zorder=2,
                  yerr=yerr, capsize=4 if yerr else 0, error_kw={"elinewidth": 1, "zorder": 3})
    if show_values:
        ax.bar_label(bars, labels=[text for _, _, text in values], padding=2, fontsize=8)
    if min(heights) < 0:
        ax.axhline(0, color="black", linewidth=0.8, zorder=3)
    if show_xlabels:
        ax.set_xticks(range(len(values)), labels, rotation=30, ha="right", fontsize=8)
    else:
        ax.set_xticks([])
    if label_at == "title":
        # centred over the whole figure (not the axes, which the y tick labels push right), and
        # the figure is widened when the title is wider than it, so a long name is not cut off
        title = fig.suptitle(label, fontsize=label_size, fontweight="bold")
        title_width = title.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
        if title_width + 0.3 > fig.get_figwidth():
            fig.set_figwidth(title_width + 0.3)
    else:
        ax.set_ylabel(label, fontsize=label_size)
    ax.grid(axis="y", color="0.9", linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.12)
    fig.tight_layout()
    out = Path(out_base)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out_base}.pdf")
    fig.savefig(f"{out_base}.png", dpi=200)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Result plots")
    sub = parser.add_subparsers(dest="plot", required=True)
    bar = sub.add_parser("bar", help="bar chart of one column of a Markdown results table")
    bar.add_argument("--table", default=DEFAULT_TABLE, metavar="FILE",
                     help=f"Markdown file with a pipe table (default: {DEFAULT_TABLE})")
    bar.add_argument("--column", default=DEFAULT_COLUMN,
                     help=f"header of the column to plot (default: {DEFAULT_COLUMN!r})")
    bar.add_argument("--rows", nargs="+", metavar="NAME",
                     help="first-column names of the rows to plot, in this order (default: all rows)")
    bar.add_argument("--label", help="metric name shown on the chart (default: the column header)")
    bar.add_argument("--label-at", choices=BAR_LABEL_POSITIONS, default=DEFAULT_BAR_LABEL_AT,
                     help=f"where the name goes: bold title above the chart or y-axis label "
                          f"(default: {DEFAULT_BAR_LABEL_AT})")
    bar.add_argument("--label-size", type=float, default=DEFAULT_BAR_LABEL_SIZE, metavar="PT",
                     help=f"font size of the name in points (default: {DEFAULT_BAR_LABEL_SIZE:g})")
    bar.add_argument("--colors", nargs="+", metavar="COLOR",
                     help="bar colours (e.g. '#2F5FA7'): one for all bars or one per bar, in bar order "
                          "(default: matplotlib's C0)")
    bar.add_argument("--background", default=DEFAULT_BAR_BACKGROUND, metavar="COLOR",
                     help=f"figure background colour (default: {DEFAULT_BAR_BACKGROUND}, warm off-white)")
    bar.add_argument("--no-xlabels", action="store_true", help="don't write the row names under the bars")
    bar.add_argument("--no-values", action="store_true", help="don't write the value above each bar")
    bar.add_argument("--ci", metavar="FILE",
                     help="CI table from singback.analysis.system_ci (e.g. results/final_ci.md): "
                          "draw its [low, high] cells of the same column and rows as error bars")
    bar.add_argument("--out", metavar="PREFIX",
                     help="output path without extension (default: results/bar_<column>)")
    alpha = sub.add_parser("alpha", help="stress-penalty (α) trade-off curve")
    alpha.add_argument("--runs", nargs="+", required=True, metavar="DIR",
                       help="run folders with metrics.json and config.json (decode.alpha)")
    alpha.add_argument("--ref", metavar="DIR", help="reference run folder (metrics.json), drawn as dashed lines")
    alpha.add_argument("--out", required=True, metavar="PREFIX", help="output path without extension")
    args = parser.parse_args(argv)

    if args.plot == "bar":
        header, rows = read_markdown_table(args.table)
        values = select_bar_values(header, rows, args.column, args.rows)
        errors = None
        if args.ci:
            ci_header, ci_rows = read_markdown_table(args.ci)
            errors = select_bar_errors(ci_header, ci_rows, args.column, [name for name, _, _ in values])
        out = args.out or default_bar_out(args.column)
        plot_bar(values, out, args.label or args.column, show_values=not args.no_values, colors=args.colors,
                 background=args.background, show_xlabels=not args.no_xlabels,
                 label_at=args.label_at, label_size=args.label_size, errors=errors)
        print(f"wrote {out}.pdf and {out}.png ({len(values)} bars{', with error bars' if errors else ''})")
        return

    points = collect_alpha_points(args.runs)
    ref = _read_json(Path(args.ref) / "metrics.json") if args.ref else None
    plot_alpha(points, args.out, ref)
    table = make_alpha_markdown(points)
    Path(f"{args.out}.md").write_text(table, encoding="utf-8", newline="\n")
    print(table, end="")


if __name__ == "__main__":
    main()
