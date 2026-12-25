"""Model and tokenizer loading with automatic device and dtype.

Smoke test (proves that an environment can load and run the model):

    python -m singback.models.loading --smoke [--base NAME]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from singback.constants import BASE_MODEL

if TYPE_CHECKING:
    import torch

SMOKE_TEXT = "keywords: night, day\nlyrics:\n"


def pick_device_dtype() -> tuple[str, "torch.dtype", "torch.dtype | None"]:
    """Return (device, weight dtype, autocast dtype).

    - no CUDA: ("cpu", float32, None);
    - CUDA with compute capability >= 8 (Ampere and newer): ("cuda", bfloat16, bfloat16);
    - other CUDA, e.g. the Colab T4 (7.5): ("cuda", float32, float16).

    """
    import torch

    if not torch.cuda.is_available():
        return "cpu", torch.float32, None
    major, _minor = torch.cuda.get_device_capability()
    if major >= 8:
        return "cuda", torch.bfloat16, torch.bfloat16
    return "cuda", torch.float32, torch.float16


def load_tokenizer(name: str = BASE_MODEL):
    """Load a tokenizer; if it has no pad token, use its EOS token for padding.

    (Qwen3-0.6B-Base already has PAD = EOS = <|endoftext|>; tiny-random-gpt2 has no pad token.)
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_causal_lm(base: str = BASE_MODEL, adapter_dir: str | Path | None = None, device: str | None = None):
    """Load a causal LM, optionally with a LoRA adapter.

    The weights use the weight dtype of pick_device_dtype(). device=None means the device of
    pick_device_dtype(). An adapter is wrapped with PeftModel (not merged). The model is
    returned on the device, in eval() mode.
    """
    from transformers import AutoModelForCausalLM

    auto_device, weight_dtype, _autocast = pick_device_dtype()
    if device is None:
        device = auto_device
    # `dtype` is the current name of the argument formerly called `torch_dtype`
    # (transformers 5 keeps `torch_dtype` only for backward compatibility).
    model = AutoModelForCausalLM.from_pretrained(base, dtype=weight_dtype)
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.to(device)
    model.eval()
    return model


def smoke(base: str = BASE_MODEL) -> int:
    """Load tokenizer + model, run one forward pass, print one line; return the exit code."""
    import torch

    start = time.time()
    device, weight_dtype, autocast_dtype = pick_device_dtype()
    tokenizer = load_tokenizer(base)
    model = load_causal_lm(base, device=device)
    inputs = tokenizer(SMOKE_TEXT, return_tensors="pt").to(device)
    with torch.no_grad():
        if autocast_dtype is not None:
            with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                logits = model(**inputs).logits
        else:
            logits = model(**inputs).logits
    finite = bool(torch.isfinite(logits).all().item())
    seconds = time.time() - start
    print(
        f"SMOKE OK device={device} weights={weight_dtype} autocast={autocast_dtype} "
        f"logits_shape={tuple(logits.shape)} finite={finite} seconds={seconds:.1f}"
    )
    return 0 if finite else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Model loading smoke test.")
    parser.add_argument("--smoke", action="store_true", help="load the model and run one forward pass")
    parser.add_argument("--base", default=BASE_MODEL, help=f"model name or path (default: {BASE_MODEL})")
    args = parser.parse_args()
    if not args.smoke:
        parser.print_help()
        return
    sys.exit(smoke(args.base))


if __name__ == "__main__":
    main()
