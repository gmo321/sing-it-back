"""Prompted baseline (Qwen3-8B). CLI: python -m singback.models.prompted --subset test500 ...

Qwen3-8B (4-bit, thinking off) receives keywords + spec as English instructions with three
few-shot examples (constraints.llm_prompt) and writes couplets in the standard gen.jsonl format.
torch / transformers / bitsandbytes are imported only inside make_chat_fn.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from singback.config import couplets_path, load_config, runs_dir
from singback.constants import LLM_MODEL
from singback.constraints.llm_prompt import build_llm_messages
from singback.constraints.prompts import parse_output
from singback.constraints.spec import compile_couplet_spec
from singback.preprocessing.load import load_couplets
from singback.utils import append_jsonl, make_run_id, read_jsonl, set_seed

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_LABEL = re.compile(r"^(line\s*\d+\s*[:.)\-]|\d+\s*[:.)\-])\s*", re.IGNORECASE)
_QUOTES = "\"“”"


def clean_llm_output(raw: str) -> str:
    """Clean the LLM's raw reply (think block, line labels, quotes, empty lines)."""
    text = _THINK.sub("", raw)
    lines = []
    for line in text.split("\n"):
        line = _LABEL.sub("", line.strip())
        line = line.strip(_QUOTES)
        if line:
            lines.append(line)
    return "\n".join(lines)


def make_chat_fn(model_name: str, cfg: dict):
    """Return chat_fn(messages: list[dict]) -> str (loads the 8B model; GPU)."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    from singback.models.loading import load_tokenizer, pick_device_dtype

    pcfg = cfg["prompted"]
    _device, _weight_dtype, autocast_dtype = pick_device_dtype()
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=autocast_dtype or torch.float16,
    )
    tokenizer = load_tokenizer(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=quant, device_map="auto")
    model.eval()

    def chat_fn(messages: list[dict]) -> str:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                do_sample=True,
                temperature=pcfg["temperature"],
                top_p=pcfg["top_p"],
                top_k=pcfg["top_k"],
                max_new_tokens=pcfg["max_new_tokens"],
                pad_token_id=tokenizer.pad_token_id,
            )
        new_ids = out[0, inputs["input_ids"].shape[1]:]
        return tokenizer.decode(new_ids, skip_special_tokens=True)

    return chat_fn


def run_prompted(couplets: list[dict], chat_fn, out_path: Path, run_id: str, cfg: dict, seed: int) -> int:
    """Generate one row per couplet into out_path; return the number of rows written.

    Couplets whose couplet_id is already in out_path are skipped (resume).
    """
    out_path = Path(out_path)
    done = {r["couplet_id"] for r in read_jsonl(out_path)} if out_path.is_file() else set()
    pcfg = cfg["prompted"]
    decode = {
        "method": "sample", "constraints": False, "alpha": None, "beam": None,
        "topk": pcfg["top_k"], "max_new_tokens": pcfg["max_new_tokens"], "seed": seed,
        "temperature": pcfg["temperature"], "top_p": pcfg["top_p"],
        "load_in_4bit": pcfg["load_in_4bit"],
    }
    set_seed(seed)
    written = 0
    for couplet in couplets:
        if couplet["couplet_id"] in done:
            continue
        messages = build_llm_messages(couplet["keywords"], compile_couplet_spec(couplet))
        start = time.perf_counter()
        raw = chat_fn(messages)
        seconds = time.perf_counter() - start
        lines, ok = parse_output(clean_llm_output(raw))
        append_jsonl(out_path, {
            "run_id": run_id,
            "system": "prompted",
            "couplet_id": couplet["couplet_id"],
            "keywords": list(couplet["keywords"]),
            "lines": lines,
            "raw_text": raw,
            "ok": ok,
            "model": {"base": pcfg.get("model", LLM_MODEL), "adapter": None},
            "decode": decode,
            "decode_info": {"seconds": round(seconds, 3)},
        })
        done.add(couplet["couplet_id"])
        written += 1
    return written


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Prompted baseline (Qwen3-8B, 4-bit, thinking off).")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--subset", default=None, help="e.g. test500 or dev200 (default: test500)")
    group.add_argument("--split", default=None, help="e.g. test or dev")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--model", default=LLM_MODEL)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["prompted"] = {**cfg["prompted"], "model": args.model}  # recorded in each row
    seed = args.seed if args.seed is not None else cfg["seed"]
    subset = args.subset if (args.subset or args.split) else "test500"

    couplets = load_couplets(couplets_path(cfg), split=args.split, subset=subset)
    if args.limit is not None:
        couplets = couplets[:args.limit]

    run_id = args.run_id or make_run_id("prompted", subset or args.split)
    run_dir = runs_dir(cfg) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "run_id": run_id, "system": "prompted", "model": args.model,
        "subset": subset, "split": args.split, "limit": args.limit, "seed": seed,
        "prompted": cfg["prompted"], "n_couplets": len(couplets),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")

    chat_fn = make_chat_fn(args.model, cfg)
    out_path = run_dir / "gen.jsonl"
    written = run_prompted(couplets, chat_fn, out_path, run_id, cfg, seed)

    rows = read_jsonl(out_path)
    ok_share = sum(r["ok"] for r in rows) / len(rows) if rows else 0.0
    print(f"run folder: {run_dir}")
    print(f"rows written this call: {written}; total rows: {len(rows)}; ok share: {ok_share:.3f}")


if __name__ == "__main__":
    main()
