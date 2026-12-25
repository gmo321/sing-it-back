"""Small shared helpers: seeding, logging, JSONL, hashing, run ids."""
from __future__ import annotations

import hashlib
import json
import logging
import random
import sys
import time
from collections.abc import Iterable
from pathlib import Path

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def set_seed(seed: int) -> None:
    """Seed random, numpy and torch (torch imported lazily; skipped if not installed)."""
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    """Return a logger writing INFO to stderr and, if given, to log_file."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False  # avoid duplicate lines when the root logger also has handlers (e.g. Colab)
    formatter = logging.Formatter(_FORMAT)
    has_stderr = any(type(h) is logging.StreamHandler and h.stream is sys.stderr for h in logger.handlers)
    if not has_stderr:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(formatter)
        logger.addHandler(h)
    if log_file is not None:
        target = str(Path(log_file).resolve())
        if not any(isinstance(h, logging.FileHandler) and h.baseFilename == target for h in logger.handlers):
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(target, encoding="utf-8")
            fh.setFormatter(formatter)
            logger.addHandler(fh)
    return logger


def _dumps(row: dict) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def read_jsonl(path: str | Path) -> list[dict]:
    """Read a JSONL file into a list of dicts."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    """Write rows as JSONL (sort_keys=True, ensure_ascii=False, newline-terminated)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(_dumps(row) + "\n")


def append_jsonl(path: str | Path, row: dict) -> None:
    """Append one row in the write_jsonl format and flush."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(_dumps(row) + "\n")
        f.flush()


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_hash01(text: str) -> float:
    """Map text to [0, 1): int(sha256(text.encode()).hexdigest()[:12], 16) / 16**12."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16) / 16**12


def make_run_id(system: str, tag: str = "") -> str:
    """Build a run id for a system and optional tag."""
    return time.strftime("%Y%m%d-%H%M%S") + "_" + system + ("_" + tag if tag else "")
