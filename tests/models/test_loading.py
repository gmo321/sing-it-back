"""Tests for singback.models.loading (T-006). CPU only; the hub test downloads a tiny model."""
import pytest
import torch

from singback.constants import TINY_MODEL
from singback.models import loading
from singback.models.loading import load_causal_lm, load_tokenizer, pick_device_dtype


# --------------------------------------------------------------------------- #
# pick_device_dtype
# --------------------------------------------------------------------------- #
def test_no_cuda_gives_cpu_float32(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert pick_device_dtype() == ("cpu", torch.float32, None)


def test_t4_gives_float32_weights_and_float16_autocast(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (7, 5))
    # Even if PyTorch claims bf16 support, a T4 must not use it.
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    assert pick_device_dtype() == ("cuda", torch.float32, torch.float16)


def test_ada_gives_bfloat16(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 9))
    assert pick_device_dtype() == ("cuda", torch.bfloat16, torch.bfloat16)


def test_ampere_boundary_gives_bfloat16(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 0))
    assert pick_device_dtype() == ("cuda", torch.bfloat16, torch.bfloat16)


# --------------------------------------------------------------------------- #
# Real loading of the tiny model (downloads a few MB; skipped when offline)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def tiny():
    try:
        tokenizer = load_tokenizer(TINY_MODEL)
        model = load_causal_lm(TINY_MODEL, device="cpu")
    except Exception as err:  # network or hub failure -> skip, not fail
        pytest.skip(f"could not download {TINY_MODEL}: {err}")
    return tokenizer, model


@pytest.mark.hub
def test_tiny_model_loads_and_runs_on_cpu(tiny):
    tokenizer, model = tiny
    assert tokenizer.pad_token is not None
    assert tokenizer.pad_token == tokenizer.eos_token
    assert not model.training
    assert next(model.parameters()).device.type == "cpu"
    inputs = tokenizer(loading.SMOKE_TEXT, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    assert logits.shape[:2] == inputs["input_ids"].shape
    assert torch.isfinite(logits).all()


@pytest.mark.hub
def test_tiny_model_weights_are_float32_on_cpu(tiny):
    _tokenizer, model = tiny
    assert next(model.parameters()).dtype == torch.float32


@pytest.mark.hub
def test_smoke_cli_prints_ok_line(tiny, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("sys.argv", ["loading", "--smoke", "--base", TINY_MODEL])
    with pytest.raises(SystemExit) as exit_info:
        loading.main()
    assert exit_info.value.code == 0
    out = capsys.readouterr().out.strip()
    assert out.startswith("SMOKE OK device=cpu weights=torch.float32 autocast=None")
    assert "finite=True" in out


@pytest.mark.hub
def test_smoke_exits_1_on_non_finite_logits(tiny, monkeypatch, capsys):
    _tokenizer, model = tiny
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    real_load = loading.load_causal_lm

    def load_with_nan(*args, **kwargs):
        m = real_load(*args, **kwargs)
        with torch.no_grad():
            next(m.parameters()).fill_(float("nan"))
        return m

    monkeypatch.setattr(loading, "load_causal_lm", load_with_nan)
    assert loading.smoke(TINY_MODEL) == 1
    assert "finite=False" in capsys.readouterr().out
