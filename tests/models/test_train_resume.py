"""Tests for T-043: resume from the last Trainer checkpoint (CPU, tiny model)."""
import json

import pytest

from singback.constants import TINY_MODEL

# tiny_cfg fixture: tests/models/conftest.py


def _rows(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


class _GradProbe:
    """Records, at each training step, whether every LoRA parameter requires grad."""

    def __init__(self):
        self.ok = []

    def __call__(self, model):
        lora = [p for n, p in model.named_parameters() if "lora_" in n]
        self.ok.append(bool(lora) and all(p.requires_grad for p in lora))


@pytest.mark.hub
def test_resume_worked_example(tiny_cfg, capsys, monkeypatch):
    transformers = pytest.importorskip("transformers")
    try:
        transformers.AutoTokenizer.from_pretrained(TINY_MODEL)
    except Exception as e:  # offline
        pytest.skip(f"hub unavailable: {e}")
    from singback.config import runs_dir
    from singback.models import train as train_mod

    tiny_cfg["train"]["save_every"] = 2
    out = runs_dir(tiny_cfg) / "train_plain"
    log = out / "train_log.jsonl"

    # Probe LoRA requires_grad at every step: wrap the module's logging callback (train_adapter
    # looks up _JsonlLogger in its own module at call time).
    probe = _GradProbe()

    class _ProbedLogger(train_mod._JsonlLogger):
        def on_step_end(self, args, state, control, model=None, **kw):
            probe(model)

    monkeypatch.setattr(train_mod, "_JsonlLogger", _ProbedLogger)

    # 1. simulated disconnect after 3 steps
    with pytest.raises(KeyboardInterrupt):
        train_mod.train_adapter("plain", tiny_cfg, base=TINY_MODEL, stop_after=3)
    assert (out / "checkpoint-3").is_dir()

    # 2. resume: steps 4-6
    probe.ok.clear()
    path = train_mod.train_adapter("plain", tiny_cfg, base=TINY_MODEL)
    rows = _rows(log)
    assert {"step": 3, "event": "resume"} in rows
    assert (path / "adapter_config.json").exists()
    info = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert info["steps_done"] == 6 and info["total_steps"] == 6
    assert max(r["step"] for r in rows) == 6
    assert probe.ok == [True, True, True]  # LoRA params trainable on resumed steps 4, 5, 6

    # 3. already finished: same path, message, no new log rows
    n = len(rows)
    capsys.readouterr()
    assert train_mod.train_adapter("plain", tiny_cfg, base=TINY_MODEL) == path
    assert "already finished" in capsys.readouterr().out
    assert len(_rows(log)) == n

    # 4. fresh start with 1 step
    train_mod.train_adapter("plain", tiny_cfg, base=TINY_MODEL, fresh=True, max_steps=1)
    assert not any(r.get("event") == "resume" for r in _rows(log))
    info = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert info["steps_done"] == 1
