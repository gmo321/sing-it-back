"""Config loading and path resolution."""
from __future__ import annotations

import os
from pathlib import Path

import yaml


def project_root() -> Path:
    """Return the folder that contains singback/ (i.e. project/)."""
    return Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None) -> dict:
    """Load configs/default.yaml (or `path`) and apply env overrides."""
    # Env overrides (SINGBACK_DATA_DIR, SINGBACK_RUNS_DIR) are applied by data_dir() / runs_dir().
    if path is None:
        path = project_root() / "configs" / "default.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve(value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else project_root() / p


def data_dir(cfg: dict) -> Path:
    """Data folder: env SINGBACK_DATA_DIR, else cfg["paths"]["data_dir"], resolved against project_root()."""
    return _resolve(os.environ.get("SINGBACK_DATA_DIR") or cfg["paths"]["data_dir"])


def runs_dir(cfg: dict) -> Path:
    """Runs folder: env SINGBACK_RUNS_DIR, else cfg["paths"]["runs_dir"]."""
    return _resolve(os.environ.get("SINGBACK_RUNS_DIR") or cfg["paths"]["runs_dir"])


def yu_dir(cfg: dict) -> Path:
    """Return data_dir/raw/yu2021/lmd-full_MIDI_dataset."""
    return data_dir(cfg) / "raw" / "yu2021" / "lmd-full_MIDI_dataset"


def cmudict_path(cfg: dict) -> Path:
    """Return data_dir/raw/cmudict/cmudict.dict."""
    return data_dir(cfg) / "raw" / "cmudict" / "cmudict.dict"


def couplets_path(cfg: dict) -> Path:
    """Return data_dir/processed/couplets.jsonl."""
    return data_dir(cfg) / "processed" / "couplets.jsonl"
