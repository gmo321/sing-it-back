"""Tests for T-042: LoRA training with Hugging Face Trainer (CPU, tiny model)."""
import copy
import json
from pathlib import Path

import pytest

from singback.config import load_config
from singback.constants import TINY_MODEL

# tiny_cfg fixture: tests/models/conftest.py


def test_training_args_worked_example():
    from singback.models.train import _training_args

    args = _training_args(load_config(), Path("x"), None, "cpu", None, False)
    assert args.learning_rate == 2e-4
    assert args.warmup_steps == 0.03
    assert args.save_steps == 200
    assert args.eval_steps == 200
    assert args.save_total_limit == 1
    assert args.max_steps == -1
    assert args.fp16 is False and args.bf16 is False
    assert args.use_cpu is True
    assert args.remove_unused_columns is False


def test_precision_flags():
    import torch

    from singback.models.train import _precision_flags

    assert _precision_flags("cpu", None, False) == {"fp16": False, "bf16": False, "use_cpu": True}
    assert _precision_flags("cuda", torch.float16, False)["fp16"] is True
    assert _precision_flags("cuda", torch.float16, True)["fp16"] is False
    assert _precision_flags("cuda", torch.bfloat16, False)["bf16"] is True
    assert _precision_flags("cuda", torch.bfloat16, True)["bf16"] is False


@pytest.mark.hub
@pytest.mark.parametrize("adapter", ["plain", "training", "notes"])
def test_train_tiny_worked_example(tiny_cfg, adapter):
    transformers = pytest.importorskip("transformers")
    try:
        transformers.AutoTokenizer.from_pretrained(TINY_MODEL)
    except Exception as e:  # offline
        pytest.skip(f"hub unavailable: {e}")
    from singback.config import runs_dir
    from singback.models.train import train_adapter

    before = copy.deepcopy(tiny_cfg)
    path = train_adapter(adapter, tiny_cfg, base=TINY_MODEL, max_steps=3)
    assert tiny_cfg == before  # caller's config is not mutated
    out = runs_dir(tiny_cfg) / f"train_{adapter}"
    assert path == out / "adapter"
    assert (path / "adapter_config.json").exists()
    rows = [json.loads(l) for l in (out / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
    eval_steps = [r["step"] for r in rows if "eval_loss" in r]
    assert 2 in eval_steps and 3 in eval_steps
    info = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert info["adapter"] == adapter
    assert info["n_train_examples"] == 3
    assert info["steps_done"] == 3
    assert info["total_steps"] == 3
