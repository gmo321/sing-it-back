"""Training examples and collator with prompt loss masking.

A couplet becomes a (prompt, target) pair for one of three prompt kinds
(adapter ``plain`` -> kind ``plain``, ``training`` -> ``spec``, ``notes`` -> ``notes``).
Prompt and target are tokenized separately without special tokens, so the
prompt ids match generation time exactly; only target + EOS carry loss.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from singback.constants import SEED
from singback.constraints.prompts import build_prompt, target_text

if TYPE_CHECKING:
    from singback.text.cmu import CmuDict

# prompt kind corresponding to adaptor type, in order, plain, training, notes.
PROMPT_KINDS = ("plain", "spec", "notes")


def build_example(couplet: dict, kind: str, cmu: CmuDict | None = None, seed: int = SEED) -> tuple[str, str]:
    """Return (prompt, target) for one couplet.

    kind "spec" uses the training-time spec (gold words, randomly masked, via
    ``training_spec``), never a stored spec or the melody spec; it needs ``cmu``.
    Raises ValueError for an unknown kind or for kind "spec" without ``cmu``.
    """
    keywords = couplet["keywords"]
    if kind == "plain":
        prompt = build_prompt("plain", keywords)
    elif kind == "spec":
        if cmu is None:
            raise ValueError("kind='spec' needs a CmuDict (cmu=None given)")
        from singback.constraints.spec import training_spec
        prompt = build_prompt("spec", keywords, spec=training_spec(couplet, cmu, seed))
    elif kind == "notes":
        lines = couplet["lines"]
        prompt = build_prompt("notes", keywords, notes=[lines[0]["notes"], lines[1]["notes"]])
    else:
        raise ValueError(f"unknown prompt kind {kind!r}; expected one of {PROMPT_KINDS}")
    return prompt, target_text(couplet)


def encode_example(tokenizer, prompt: str, target: str, max_len: int = 160) -> dict:
    """Tokenize to {"input_ids": prompt+target+[eos], "labels": [-100]*len(prompt)+target+[eos]}.

    No BOS is added. Raises ValueError if the result is longer than ``max_len``.
    """
    prompt_ids = list(tokenizer(prompt, add_special_tokens=False).input_ids)
    target_ids = list(tokenizer(target, add_special_tokens=False).input_ids)
    eos = tokenizer.eos_token_id
    input_ids = prompt_ids + target_ids + [eos]
    if len(input_ids) > max_len:
        raise ValueError(f"example has {len(input_ids)} tokens > max_len={max_len}")
    labels = [-100] * len(prompt_ids) + target_ids + [eos]
    return {"input_ids": input_ids, "labels": labels}


def collate(batch: list[dict], pad_id: int) -> dict:
    """Right-pad a batch to LongTensors input_ids (pad_id), attention_mask (1/0), labels (-100)."""
    import torch

    width = max(len(ex["input_ids"]) for ex in batch)
    ids, mask, labels = [], [], []
    for ex in batch:
        n = len(ex["input_ids"])
        pad = width - n
        ids.append(list(ex["input_ids"]) + [pad_id] * pad)
        mask.append([1] * n + [0] * pad)
        labels.append(list(ex["labels"]) + [-100] * pad)
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.tensor(mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }
