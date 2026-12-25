"""Unconstrained generation with Hugging Face generate (sanity checks and fallback only).

CLI: python -m singback.models.generate --system {plain,training,notes} [--subset S | --split S] [--limit N]
     [--method {hf_beam,sample}] [--run-id ID] [--adapter-dir DIR | --no-adapter] [--base NAME]
     [--seed N] [--config PATH]

One couplet at a time: the generation-time prompt (``prompt_for``; for spec prompts the spec comes
from the melody notes) is tokenized without special tokens, ``model.generate`` runs with
``hf_beam`` (num_beams=cfg["decode"]["beam"], greedy beams) or ``sample`` (top_p 0.9,
temperature 1.0), the new ids are decoded and parsed with ``parse_output``. One row per couplet is
appended to ``runs/<run_id>/gen.jsonl``; couplet ids already in the file are skipped (resume).
``runs/<run_id>/config.json`` holds the CLI arguments and the ``decode`` block.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from singback.constants import BASE_MODEL, SYSTEM_TO_ADAPTER, SYSTEM_TO_PROMPT

GEN_SYSTEMS = ("plain", "training", "notes")  # systems this CLI may run (unconstrained, fine-tuned)
METHODS = ("hf_beam", "sample")
SAMPLE_TOP_P = 0.9
SAMPLE_TEMPERATURE = 1.0


def prompt_for(system: str, couplet: dict) -> str:
    """Generation-time prompt for plain / decoding / training / both / notes.

    decoding -> plain prompt; training and both -> spec prompt with the spec compiled from the
    melody notes (compile_couplet_spec); notes -> raw notes prompt. Other systems raise ValueError.
    """
    if system not in SYSTEM_TO_PROMPT:
        raise ValueError(f"no generation prompt for system {system!r}; expected one of {tuple(SYSTEM_TO_PROMPT)}")
    from singback.constraints.prompts import build_prompt

    kind = SYSTEM_TO_PROMPT[system]
    keywords = couplet["keywords"]
    if kind == "plain":
        return build_prompt("plain", keywords)
    if kind == "spec":
        from singback.constraints.spec import compile_couplet_spec
        return build_prompt("spec", keywords, spec=compile_couplet_spec(couplet))
    lines = couplet["lines"]
    return build_prompt("notes", keywords, notes=[lines[0]["notes"], lines[1]["notes"]])


def _decode_block(method: str, cfg: dict, seed: int) -> dict:
    """The "decode" field of each row (and of config.json) for an unconstrained HF run."""
    d = cfg["decode"]
    block = {"method": method, "constraints": False, "alpha": None,
             "beam": d["beam"] if method == "hf_beam" else None,
             "topk": None, "max_new_tokens": d["max_new_tokens"], "seed": seed}
    if method == "sample":
        block.update(top_p=SAMPLE_TOP_P, temperature=SAMPLE_TEMPERATURE)
    return block


def generate_run(system: str, couplets: list[dict], model, tokenizer, out_path: Path, run_id: str, method: str, cfg: dict,
                 model_info: dict) -> int:
    """Generate one row per couplet into out_path; return the number of rows written.

    Couplets whose id is already in out_path are skipped. The seed in the decode block is cfg["seed"].
    """
    import torch

    from singback.constraints.prompts import parse_output
    from singback.utils import append_jsonl, read_jsonl

    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
    out_path = Path(out_path)
    done = {r["couplet_id"] for r in read_jsonl(out_path)} if out_path.exists() else set()
    decode = _decode_block(method, cfg, cfg["seed"])
    gen_kwargs = {"max_new_tokens": decode["max_new_tokens"],
                  "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id}
    if method == "hf_beam":
        gen_kwargs.update(num_beams=decode["beam"], do_sample=False)
    else:
        gen_kwargs.update(do_sample=True, top_p=SAMPLE_TOP_P, temperature=SAMPLE_TEMPERATURE)

    device = next(model.parameters()).device
    written = 0
    for c in couplets:
        if c["couplet_id"] in done:
            continue
        ids = tokenizer(prompt_for(system, c), add_special_tokens=False).input_ids
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            out = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), **gen_kwargs)
        raw_text = tokenizer.decode(out[0, len(ids):], skip_special_tokens=True)
        lines, ok = parse_output(raw_text)
        append_jsonl(out_path, {
            "run_id": run_id, "system": system, "couplet_id": c["couplet_id"], "keywords": c["keywords"],
            "lines": lines, "raw_text": raw_text, "ok": ok, "model": model_info, "decode": decode,
            "decode_info": {},
        })
        done.add(c["couplet_id"])
        written += 1
    return written


def main() -> None:
    """CLI entry point: prints the run folder and the share of rows with ok == true."""
    from singback.config import couplets_path, load_config, runs_dir
    from singback.models.loading import load_causal_lm, load_tokenizer
    from singback.preprocessing.load import load_couplets
    from singback.utils import make_run_id, read_jsonl, set_seed

    ap = argparse.ArgumentParser(description="Unconstrained generation with Hugging Face generate.")
    ap.add_argument("--system", required=True, choices=GEN_SYSTEMS)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--subset", default=None)
    which.add_argument("--split", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--method", default="hf_beam", choices=METHODS)
    ap.add_argument("--run-id", default=None, help="default: make_run_id(system, method)")
    ad = ap.add_mutually_exclusive_group()
    ad.add_argument("--adapter-dir", default=None, help="default: runs/train_<adapter>/adapter")
    ad.add_argument("--no-adapter", action="store_true", help="base model only (tests)")
    ap.add_argument("--base", default=BASE_MODEL)
    ap.add_argument("--seed", type=int, default=None, help="default: cfg seed")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.seed is not None:
        cfg = {**cfg, "seed": a.seed}
    set_seed(cfg["seed"])

    adapter = SYSTEM_TO_ADAPTER[a.system]
    if a.no_adapter:
        adapter_dir = None
    else:
        adapter_dir = Path(a.adapter_dir) if a.adapter_dir else runs_dir(cfg) / f"train_{adapter}" / "adapter"
        if not adapter_dir.is_dir():
            raise SystemExit(f"adapter not found: {adapter_dir} (train it, pass --adapter-dir, or --no-adapter)")

    couplets = load_couplets(couplets_path(cfg), split=a.split, subset=a.subset)
    if a.limit is not None:
        couplets = couplets[:a.limit]

    run_id = a.run_id or make_run_id(a.system, a.method)
    run_dir = runs_dir(cfg) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(
        {"args": vars(a), "decode": _decode_block(a.method, cfg, cfg["seed"])}, indent=2), encoding="utf-8")

    tokenizer = load_tokenizer(a.base)
    model = load_causal_lm(a.base, adapter_dir=adapter_dir)
    model_info = {"base": a.base, "adapter": None if adapter_dir is None else adapter}
    out_path = run_dir / "gen.jsonl"
    generate_run(a.system, couplets, model, tokenizer, out_path, run_id, a.method, cfg, model_info)

    rows = read_jsonl(out_path)
    share = sum(r["ok"] for r in rows) / len(rows) if rows else 0.0
    print(run_dir)
    print(f"ok: {share:.3f} ({sum(r['ok'] for r in rows)}/{len(rows)})")


if __name__ == "__main__":
    main()
