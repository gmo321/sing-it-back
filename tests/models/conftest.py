"""Shared fixtures for the training tests (T-042, T-043)."""
import copy
import shutil
from pathlib import Path

import pytest

from singback.config import load_config

FIX = Path(__file__).resolve().parent.parent / "fixtures"


@pytest.fixture
def tiny_cfg(tmp_path, monkeypatch):
    """Default config on the fixture data, in temporary data/runs folders, sized for the tiny model."""
    data = tmp_path / "data"
    (data / "processed").mkdir(parents=True)
    (data / "raw" / "cmudict").mkdir(parents=True)
    shutil.copy(FIX / "couplets_tiny.jsonl", data / "processed" / "couplets.jsonl")
    shutil.copy(FIX / "cmudict_tiny.dict", data / "raw" / "cmudict" / "cmudict.dict")
    monkeypatch.setenv("SINGBACK_DATA_DIR", str(data))
    monkeypatch.setenv("SINGBACK_RUNS_DIR", str(tmp_path / "runs"))
    cfg = copy.deepcopy(load_config())
    cfg["train"].update(lora_target_modules=["c_attn"], batch_size=2, eval_every=2)
    return cfg
