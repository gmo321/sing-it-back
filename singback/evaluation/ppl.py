"""Perplexity scorer under a separate language model."""
from __future__ import annotations

from singback.constants import PPL_MODEL


class PplScorer:
    """Perplexity of texts under PPL_MODEL (or another model).

    Recipe (identical for every system and for gold): ids = [bos] + tokens(text), where bos is
    tokenizer.bos_token_id or, if None, eos_token_id; perplexity = exp(mean natural-log NLL over
    the len(ids) - 1 real tokens). Weights are always float32, with no autocast, on any device.
    """

    def __init__(self, model_name: str = PPL_MODEL, device: str | None = None) -> None:
        """Load the scoring model."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        bos = self.tokenizer.bos_token_id
        self.bos_id = bos if bos is not None else self.tokenizer.eos_token_id
        if self.bos_id is None:
            raise ValueError(f"{model_name} tokenizer has neither a bos nor an eos token")
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
        self.model.to(device)
        self.model.eval()

    def _ids(self, text: str) -> list[int]:
        toks = self.tokenizer(text, add_special_tokens=False).input_ids
        if not toks:
            raise ValueError("cannot score an empty text (no tokens)")
        return [self.bos_id] + list(toks)

    def score(self, texts: list[str], batch_size: int = 16) -> list[float]:
        """Perplexity per text, in input order."""
        import math

        import torch
        import torch.nn.functional as F

        all_ids = [self._ids(t) for t in texts]  # validates every text before any compute
        out: list[float] = []
        for start in range(0, len(all_ids), batch_size):
            batch = all_ids[start:start + batch_size]
            width = max(len(ids) for ids in batch)
            input_ids = torch.full((len(batch), width), self.bos_id, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for i, ids in enumerate(batch):
                input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
                mask[i, :len(ids)] = 1
            input_ids, mask = input_ids.to(self.device), mask.to(self.device)
            with torch.no_grad():
                logits = self.model(input_ids=input_ids, attention_mask=mask).logits.float()
            shift_logits = logits[:, :-1, :]
            targets = input_ids[:, 1:]
            target_mask = mask[:, 1:].to(torch.float32)
            losses = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)), targets.reshape(-1), reduction="none"
            ).view(targets.shape)
            nll = (losses * target_mask).sum(dim=1) / target_mask.sum(dim=1)
            out.extend(math.exp(v) for v in nll.double().cpu().tolist())
        return out
