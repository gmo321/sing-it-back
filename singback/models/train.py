"""LoRA training with Hugging Face ``Trainer``.

CLI: python -m singback.models.train --adapter {plain,training,notes} [--base NAME] [--max-steps N]
     [--limit N] [--lora-targets a,b,c] [--batch-size N] [--epochs N] [--config PATH] [--no-amp] [--fresh]

``train_adapter`` builds the examples once (T-041: build_example + encode_example), wraps the base
model with LoRA (peft) and trains it with ``transformers.Trainer``, which does the shuffling, AdamW,
the linear warm-up/decay schedule, gradient clipping, gradient accumulation and mixed precision
(bf16 on Ampere+, fp16 on older CUDA, none on CPU). Outputs in ``runs/train_<adapter>/``:
``adapter/`` (LoRA weights), ``train_log.jsonl`` ({"step","loss","lr"} every 10 steps,
{"step","eval_loss"} rows and {"step","event":"resume"} rows; appended to, never truncated),
``config.json`` (effective settings and results), plus Trainer's ``checkpoint-<step>/`` (newest only).

Resume (T-043): re-running the same command continues from the newest ``checkpoint-<step>/``
(Trainer restores adapter weights, optimizer, scheduler, RNG and data position). A run that is
already finished for the same target step count returns at once without loading the model.
``--fresh`` deletes the run folder first. The hidden ``--stop-after N`` saves a checkpoint after N
steps of this call and raises KeyboardInterrupt (simulated disconnect, for tests).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import time
from pathlib import Path

from singback.constants import BASE_MODEL
from singback.models.train_data import build_example, collate, encode_example

ADAPTER_KIND = {"plain": "plain", "training": "spec", "notes": "notes"}
DEV_EVAL_N = 500
LOG_EVERY = 10

try:  # base class for the callback; transformers is a hard dependency of training anyway
    from transformers import TrainerCallback as _CallbackBase
except ImportError:  # pragma: no cover
    _CallbackBase = object


def _make_examples(couplets: list[dict], kind: str, tokenizer, cmu, seed: int, max_len: int) -> list[dict]:
    """Encode couplets into {"input_ids", "labels"} dicts for one prompt kind."""
    out = []
    for c in couplets:
        prompt, target = build_example(c, kind, cmu=cmu, seed=seed)
        out.append(encode_example(tokenizer, prompt, target, max_len=max_len))
    return out


class _JsonlLogger(_CallbackBase):
    """Write Trainer's loss / eval_loss logs to train_log.jsonl; fail fast on a non-finite loss."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def on_log(self, args, state, control, logs=None, **kwargs):
        from singback.utils import append_jsonl

        logs = logs or {}
        if "loss" in logs:
            loss = float(logs["loss"])
            if not math.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {state.global_step}; try --no-amp")
            append_jsonl(self.path, {"step": state.global_step, "loss": logs["loss"], "lr": logs["learning_rate"]})
        if "eval_loss" in logs:
            append_jsonl(self.path, {"step": state.global_step, "eval_loss": logs["eval_loss"]})


class _StopAfter(_CallbackBase):
    """Testing hook: after n optimizer steps in this call, save a checkpoint and raise KeyboardInterrupt."""

    def __init__(self, n: int):
        self.n, self.start = n, None

    def on_train_begin(self, args, state, control, **kwargs):
        self.start = state.global_step  # runs after a checkpoint is loaded, so this is the resumed step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step - self.start >= self.n:
            control.should_save = True

    def on_save(self, args, state, control, **kwargs):
        if state.global_step - self.start >= self.n:
            raise KeyboardInterrupt(f"stop_after={self.n}")


def _precision_flags(device: str, autocast_dtype, no_amp: bool) -> dict:
    """Return {"fp16", "bf16", "use_cpu"} for TrainingArguments from pick_device_dtype()'s output."""
    import torch

    return {
        "fp16": (autocast_dtype is torch.float16) and not no_amp,
        "bf16": (autocast_dtype is torch.bfloat16) and not no_amp,
        "use_cpu": device == "cpu",
    }


def _training_args(cfg: dict, out_dir: Path, max_steps: int | None, device: str, autocast_dtype, no_amp: bool):
    """Build TrainingArguments from cfg["train"] (exact mapping in card T-042)."""
    from transformers import TrainingArguments

    t = cfg["train"]
    return TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=t["batch_size"],
        per_device_eval_batch_size=t["batch_size"],
        gradient_accumulation_steps=t["grad_accum"],
        num_train_epochs=t["epochs"],
        max_steps=max_steps if max_steps is not None else -1,
        learning_rate=t["lr"],
        lr_scheduler_type="linear",
        warmup_steps=float(t["warmup_ratio"]),  # transformers 5: a value in [0, 1) is a ratio
        weight_decay=t["weight_decay"],
        max_grad_norm=1.0,
        optim="adamw_torch",
        eval_strategy="steps",
        eval_steps=t["eval_every"],
        save_strategy="steps",
        save_steps=t["save_every"],
        save_total_limit=1,
        logging_strategy="steps",
        logging_steps=LOG_EVERY,
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        remove_unused_columns=False,
        report_to="none",
        dataloader_num_workers=0,
        **_precision_flags(device, autocast_dtype, no_amp),
    )


def train_adapter(adapter: str, cfg: dict, base: str = BASE_MODEL, max_steps: int | None = None, limit: int | None = None,
                  fresh: bool = False, stop_after: int | None = None, no_amp: bool = False) -> Path:
    """Train a LoRA adapter with Trainer; return runs/train_<adapter>/adapter.

    Resumes from the newest checkpoint in runs/train_<adapter>/ if there is one, and returns at
    once if the run already finished with the same target step count. ``fresh`` deletes the run
    folder first. ``stop_after`` (testing) saves a checkpoint after that many steps of this call
    and raises KeyboardInterrupt. ``no_amp`` disables mixed precision.
    """
    if adapter not in ADAPTER_KIND:
        raise ValueError(f"unknown adapter {adapter!r}; expected one of {tuple(ADAPTER_KIND)}")

    import peft
    from transformers import AutoModelForCausalLM, Trainer
    from transformers.trainer_utils import get_last_checkpoint

    from singback.config import cmudict_path, couplets_path, runs_dir
    from singback.models.loading import load_tokenizer, pick_device_dtype
    from singback.preprocessing.load import load_couplets
    from singback.text.cmu import CmuDict
    from singback.utils import append_jsonl, get_logger, set_seed

    log = get_logger("singback.train")
    t = cfg["train"]
    seed = cfg["seed"]
    kind = ADAPTER_KIND[adapter]
    out_dir = runs_dir(cfg) / f"train_{adapter}"
    if fresh and out_dir.exists():
        shutil.rmtree(out_dir)
    log_path = out_dir / "train_log.jsonl"
    adapter_dir = out_dir / "adapter"

    train_c = load_couplets(couplets_path(cfg), split="train")
    if limit is not None:
        train_c = train_c[:limit]

    # "Already finished": same target step count, all steps done -> skip without loading the model.
    target = max_steps if max_steps is not None else (
        t["epochs"] * math.ceil(len(train_c) / (t["batch_size"] * t["grad_accum"])))
    cfg_path = out_dir / "config.json"
    if not fresh and adapter_dir.exists() and cfg_path.exists():
        done = json.loads(cfg_path.read_text(encoding="utf-8"))
        if done.get("steps_done") == done.get("total_steps") == target:
            log.info("already finished: %s", adapter_dir)
            print(f"already finished: {adapter_dir}")
            return adapter_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    tokenizer = load_tokenizer(base)
    cmu = CmuDict(cmudict_path(cfg)) if kind == "spec" else None
    dev_c = load_couplets(couplets_path(cfg), split="dev")[:DEV_EVAL_N]
    train_ex = _make_examples(train_c, kind, tokenizer, cmu, seed, t["max_len"])
    dev_ex = _make_examples(dev_c, kind, tokenizer, cmu, seed, t["max_len"])
    log.info("adapter=%s kind=%s train=%d dev=%d", adapter, kind, len(train_ex), len(dev_ex))

    device, weight_dtype, autocast_dtype = pick_device_dtype()
    model = AutoModelForCausalLM.from_pretrained(base, dtype=weight_dtype)
    model = peft.get_peft_model(model, peft.LoraConfig(
        r=t["lora_r"], lora_alpha=t["lora_alpha"], lora_dropout=t["lora_dropout"],
        target_modules=list(t["lora_target_modules"]), task_type="CAUSAL_LM"))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    log.info("trainable parameters: %d / %d (%.3f%%)", n_train, n_all, 100 * n_train / n_all)

    pad_id = tokenizer.pad_token_id
    callbacks = [_JsonlLogger(log_path)]
    if stop_after is not None:
        callbacks.append(_StopAfter(stop_after))
    trainer = Trainer(
        model=model,
        args=_training_args(cfg, out_dir, max_steps, device, autocast_dtype, no_amp),
        train_dataset=train_ex,
        eval_dataset=dev_ex,
        data_collator=lambda batch: collate(batch, pad_id),
        processing_class=tokenizer,
        callbacks=callbacks,
    )
    # resume_from_checkpoint=True raises when there is none, so look it up; None = from scratch.
    last = get_last_checkpoint(str(out_dir))
    if last is not None:
        resume_step = int(Path(last).name.rsplit("-", 1)[1])
        append_jsonl(log_path, {"step": resume_step, "event": "resume"})
        log.info("resuming from %s", last)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=last)
    final = trainer.evaluate()["eval_loss"]
    seconds = time.time() - t0

    model.save_pretrained(adapter_dir)
    info = {
        "train": t,
        "base": base,
        "adapter": adapter,
        "n_train_examples": len(train_ex),
        "total_steps": trainer.state.max_steps,
        "steps_done": trainer.state.global_step,
        "seconds": seconds,
        "final_eval_loss": final,
        "device": device,
        "weight_dtype": str(weight_dtype) if weight_dtype is not None else None,
        "autocast_dtype": str(autocast_dtype) if autocast_dtype is not None else None,
        "no_amp": no_amp,
    }
    (out_dir / "config.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log.info("saved adapter to %s (final eval loss %.4f, %.0f s)", adapter_dir, final, seconds)
    return adapter_dir


def main() -> None:
    """CLI entry point; flags override the matching cfg["train"] entries (on a copy of the config)."""
    from singback.config import load_config

    ap = argparse.ArgumentParser(description="Train a LoRA adapter with Hugging Face Trainer.")
    ap.add_argument("--adapter", required=True, choices=sorted(ADAPTER_KIND))
    ap.add_argument("--base", default=BASE_MODEL)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--lora-targets", default=None, help="comma-separated LoRA target modules")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    ap.add_argument("--fresh", action="store_true", help="delete runs/train_<adapter>/ and start over")
    ap.add_argument("--stop-after", type=int, default=None, help=argparse.SUPPRESS)  # testing hook
    a = ap.parse_args()

    cfg = copy.deepcopy(load_config(a.config))
    if a.lora_targets:
        cfg["train"]["lora_target_modules"] = [s.strip() for s in a.lora_targets.split(",") if s.strip()]
    if a.batch_size is not None:
        cfg["train"]["batch_size"] = a.batch_size
    if a.epochs is not None:
        cfg["train"]["epochs"] = a.epochs
    path = train_adapter(a.adapter, cfg, base=a.base, max_steps=a.max_steps, limit=a.limit, no_amp=a.no_amp,
                         fresh=a.fresh, stop_after=a.stop_after)
    print(path)


if __name__ == "__main__":
    main()
