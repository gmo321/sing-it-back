"""Turn per-run metrics.json files into Markdown and LaTeX results tables (T-088)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from collections.abc import Sequence

_COLUMNS = (
    ("system", "System"),
    ("count_acc", "Count acc."),
    ("mae", "MAE"),
    ("lsr", "LSR"),
    ("lift", "Lift"),
    ("br", "BR"),
    ("ppl_median", "PPL"),
    ("repetition", "Rep."),
    ("filler", "Filler"),
    ("degenerate_rate", "Degen."),
    ("distinct1", "D-1"),
    ("distinct2", "D-2"),
    ("keyword_cov", "KW"),
)

_SYSTEM_NAMES = {
    "gold": "Gold (reference)",
    "plain": "Plain",
    "decoding": "Decoding-time",
    "training": "Training-time",
    "both": "Both",
    "notes": "Note–lyric pair",
    "prompted": "Prompted LLM",
}
_SYSTEM_ORDER = {system: i for i, system in enumerate(_SYSTEM_NAMES)}
_PERCENT_KEYS = {"count_acc", "lsr", "br", "filler", "degenerate_rate", "keyword_cov"}
_DECIMAL_THREE_KEYS = {"repetition", "distinct1", "distinct2"}


def load_metrics(run_dirs: list[str]) -> list[tuple[dict, str | None]]:
    """Read metrics.json in each DIR or DIR=LABEL, retaining CLI order."""
    rows: list[tuple[dict, str | None]] = []
    for entry in run_dirs:
        directory, separator, label = entry.rpartition("=")
        # An unlabeled directory may contain '=' in its name; to label it,
        # supply the documented DIR=LABEL form.
        path = Path(directory if separator else entry)
        with (path / "metrics.json").open(encoding="utf-8") as handle:
            metrics = json.load(handle)
        if not isinstance(metrics, dict):
            raise ValueError(f"Expected a JSON object in {path / 'metrics.json'}")
        rows.append((metrics, label if separator else None))
    return rows


def format_cell(key: str, value) -> str:
    """Format a metric for display; percentages omit the percent sign."""
    if value is None:
        return "–"
    if key == "system":
        return _SYSTEM_NAMES.get(str(value), str(value))
    if key in _PERCENT_KEYS:
        return f"{value * 100:.1f}"
    if key == "lift":
        return f"{value * 100:+.1f}"
    if key == "mae":
        return f"{value:.2f}"
    if key == "ppl_median":
        return f"{value:.1f}"
    if key in _DECIMAL_THREE_KEYS:
        return f"{value:.3f}"
    return str(value)


def _sorted_rows(rows: list[tuple[dict, str | None]]) -> list[tuple[dict, str | None]]:
    # Python sort is stable, preserving CLI order for multiple runs of a system.
    return sorted(rows, key=lambda row: _SYSTEM_ORDER.get(row[0].get("system"), len(_SYSTEM_ORDER)))


def _cells(metrics: dict, label: str | None) -> list[str]:
    cells = [format_cell(key, metrics.get(key)) for key, _ in _COLUMNS]
    if label is not None:
        cells[0] += f" ({label})"
    return cells


def make_markdown(rows: list[tuple[dict, str | None]]) -> str:
    """Render a pipe table, with systems in the canonical order."""
    header = "| " + " | ".join(title for _, title in _COLUMNS) + " |"
    separator = "|" + "|".join("---" for _ in _COLUMNS) + "|"
    lines = [header, separator]
    for metrics, label in _sorted_rows(rows):
        cells = [cell.replace("|", r"\|").replace("\n", " ") for cell in _cells(metrics, label)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _latex_escape(text: str) -> str:
    """Escape table-cell text for LaTeX (including user-provided labels)."""
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
        "–": "--",
    }
    return "".join(replacements.get(char, char) for char in text)


def make_latex(rows: list[tuple[dict, str | None]]) -> str:
    """Render a booktabs tabular suitable for inclusion in a LaTeX report."""
    sorted_rows = _sorted_rows(rows)
    lines = [
        r"\begin{tabular}{l" + "r" * (len(_COLUMNS) - 1) + "}",
        r"\toprule",
        " & ".join(_latex_escape(title) for _, title in _COLUMNS) + r" \\",
        r"\midrule",
    ]
    for i, (metrics, label) in enumerate(sorted_rows):
        lines.append(" & ".join(_latex_escape(cell) for cell in _cells(metrics, label)) + r" \\")
        if metrics.get("system") == "gold" and (i + 1 == len(sorted_rows) or sorted_rows[i + 1][0].get("system") != "gold"):
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Combine run metrics into Markdown and LaTeX tables")
    parser.add_argument("--runs", nargs="+", required=True, metavar="DIR[=LABEL]", help="Run directories containing metrics.json")
    parser.add_argument("--out", required=True, metavar="PREFIX", help="Output prefix without extension")
    args = parser.parse_args(argv)

    rows = load_metrics(args.runs)
    markdown = make_markdown(rows)
    latex = make_latex(rows)
    prefix = Path(args.out)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix(".md").write_text(markdown, encoding="utf-8", newline="\n")
    prefix.with_suffix(".tex").write_text(latex, encoding="utf-8", newline="\n")
    print(markdown, end="")


if __name__ == "__main__":
    main()
