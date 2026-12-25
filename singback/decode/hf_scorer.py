"""HFScorer: next-token log-probabilities from a Hugging Face model."""
from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


class HFScorer:
    """Scorer backed by a Hugging Face causal LM.

    Version 1 has no key-value cache: every call runs the model on the full sequences.
    """

    def __init__(self, model, device: str, autocast_dtype=None) -> None:
        """Wrap a loaded model (already on `device` and in eval() mode, see loading.load_causal_lm)."""
        self.model = model
        self.device = device
        self.autocast_dtype = autocast_dtype

    def next_log_probs(self, prefixes: list[list[int]]) -> "torch.Tensor":
        """Log-softmax of the next token for each prefix, shape [len(prefixes), vocab].

        Prefixes may differ in length: they are right-padded with 0 under an attention mask,
        and each row's logits are taken at its last real position. Returns float32 on the
        model's device.
        """
        if not prefixes:
            raise ValueError("next_log_probs needs at least one prefix")
        if any(len(p) == 0 for p in prefixes):
            raise ValueError("every prefix needs at least one token")

        import torch

        lengths = [len(p) for p in prefixes]
        width = max(lengths)
        input_ids = torch.zeros((len(prefixes), width), dtype=torch.long)
        attention_mask = torch.zeros((len(prefixes), width), dtype=torch.long)
        for row, p in enumerate(prefixes):
            input_ids[row, : len(p)] = torch.tensor(p, dtype=torch.long)
            attention_mask[row, : len(p)] = 1
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        last = torch.tensor(lengths, device=self.device) - 1

        autocast = (torch.autocast(device_type="cuda", dtype=self.autocast_dtype)
                    if self.autocast_dtype is not None else nullcontext())
        with torch.no_grad(), autocast:
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
        rows = torch.arange(len(prefixes), device=self.device)
        # float32 before log_softmax: half precision is not accurate enough for ranking
        return torch.log_softmax(logits[rows, last].float(), dim=-1)
