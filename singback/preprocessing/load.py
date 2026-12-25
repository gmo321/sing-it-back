"""Loader for couplets.jsonl."""
from __future__ import annotations

from pathlib import Path

from singback.utils import read_jsonl


def load_couplets(path: str | Path, split: str | None = None, subset: str | None = None) -> list[dict]:
    """Load couplets.jsonl, optionally filtered by split and/or subset.

    The file order is kept. `split="test"` keeps only that split, `subset="test500"` keeps
    only that subset, and both filters can be combined.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found: run python -m singback.preprocessing.setup_data "
            "and python -m singback.preprocessing.build"
        )
    couplets = read_jsonl(path)
    if split is not None:
        couplets = [c for c in couplets if c["split"] == split]
    if subset is not None:
        couplets = [c for c in couplets if c["subset"] == subset]
    return couplets


def line_text(line: dict) -> str:
    """Return " ".join(line["words"])."""
    return " ".join(line["words"])
