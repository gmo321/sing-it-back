"""Decode runs with our beam search (the generation path for all fine-tuned systems).

CLI: python -m singback.decode.run --system {plain,decoding,training,both,notes} [--subset S | --split S] [--limit N]
     [--alpha A] [--beam B] [--topk K] [--max-new-tokens N] [--run-id ID] [--adapter-dir DIR | --no-adapter]
     [--base NAME] [--config PATH]

The rule checker is on for decoding and both (SYSTEM_CONSTRAINED), off otherwise; beam, topk and
max_new_tokens default to cfg["decode"] for every system. One row per couplet is appended to
runs/<run_id>/gen.jsonl (resume skips couplet ids already there); runs/<run_id>/config.json holds the
CLI arguments and the decode block; the log goes to runs/<run_id>/log.txt.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

from singback.constants import BASE_MODEL, MAX_NEW_TOKENS, SYSTEM_CONSTRAINED, SYSTEM_TO_ADAPTER
from singback.decode.beam import beam_search

if TYPE_CHECKING:
    from singback.constraints.spec import CoupletSpec
    from singback.decode.beam import Scorer
    from singback.decode.lexicon import Lexicon
    from singback.decode.token_table import TokenTable


def decode_couplet(scorer: Scorer, tokenizer, table: TokenTable, lex: Lexicon | None, prompt: str, spec: CoupletSpec | None,
                   alpha: float, beam: int, topk: int, max_new_tokens: int = MAX_NEW_TOKENS) -> tuple[str, dict]:
    """Decode one couplet; return (raw_text, decode_info). Always returns some text.

    With a spec, tries (alpha, beam, topk); then (0.01, beam, topk) if alpha < 0.01; then (1.0, 2*beam, 2*topk);
    stops at the first attempt that finishes. If none does, falls back to an unconstrained search
    (fallback "unconstrained"), or to its best partial hypothesis if even that does not finish ("partial").
    Without a spec: a single unconstrained search, with the same "partial" fallback.
    decode_info keys: restarts, alpha_used, beam_used, topk_used, fallback, pruned (summed over attempts),
    score, norm_score (None for a partial output), seconds.
    """
    t0 = time.perf_counter()
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    pruned = {"R0": 0, "R1": 0, "R2": 0, "R3": 0, "FORMAT": 0}

    def search(s, lx, a, b, k):
        r = beam_search(scorer, prompt_ids, table, s, lx, alpha=a, beam=b, topk=k, max_new_tokens=max_new_tokens)
        for key, n in r.pruned.items():
            pruned[key] += n
        return r

    restarts, alpha_used, beam_used, topk_used = 0, None, beam, topk
    result, fallback, tokens = None, None, None
    if spec is not None:
        attempts = [(alpha, beam, topk)]
        if alpha < 0.01:
            attempts.append((0.01, beam, topk))
        attempts.append((1.0, 2 * beam, 2 * topk))
        for i, (a, b, k) in enumerate(attempts):
            r = search(spec, lex, a, b, k)
            if r.tokens is not None:
                result, restarts, alpha_used, beam_used, topk_used = r, i, a, b, k
                break
        else:
            restarts = len(attempts)
    if result is None:
        r = search(None, None, alpha, beam, topk)
        if r.tokens is not None:
            result = r
            if spec is not None:
                fallback = "unconstrained"
        else:
            fallback, tokens = "partial", r.best_partial
    if result is not None:
        tokens = result.tokens
    raw_text = tokenizer.decode(tokens, skip_special_tokens=True)
    info = {
        "restarts": restarts,
        "alpha_used": alpha_used,
        "beam_used": beam_used,
        "topk_used": topk_used,
        "fallback": fallback,
        "pruned": pruned,
        "score": result.score if result is not None else None,
        "norm_score": result.norm_score if result is not None else None,
        "seconds": time.perf_counter() - t0,
    }
    return raw_text, info


def _decode_block(system: str, alpha: float, beam: int, topk: int, max_new_tokens: int, seed: int) -> dict:
    """The "decode" field of each row (and of config.json); alpha is None for unconstrained systems."""
    constrained = SYSTEM_CONSTRAINED[system]
    return {"method": "beam", "constraints": constrained, "alpha": alpha if constrained else None,
            "beam": beam, "topk": topk, "max_new_tokens": max_new_tokens, "seed": seed}


def run_decode(system: str, couplets: list[dict], scorer, tokenizer, table, lex, out_path: Path, run_id: str,
               alpha: float, beam: int, topk: int, max_new_tokens: int, model_info: dict, seed: int) -> int:
    """Decode one row per couplet into out_path; return the number of rows written in this call.

    Prompt from generate.prompt_for; spec from compile_couplet_spec for constrained systems
    (SYSTEM_CONSTRAINED), else None; text from decode_couplet; lines/ok from parse_output.
    Couplets whose id is already in out_path are skipped (resume).
    """
    from singback.constraints.prompts import parse_output
    from singback.constraints.spec import compile_couplet_spec
    from singback.models.generate import prompt_for
    from singback.utils import append_jsonl, read_jsonl

    if system not in SYSTEM_CONSTRAINED:
        raise ValueError(f"unknown system {system!r}; expected one of {tuple(SYSTEM_CONSTRAINED)}")
    constrained = SYSTEM_CONSTRAINED[system]
    out_path = Path(out_path)
    done = {r["couplet_id"] for r in read_jsonl(out_path)} if out_path.exists() else set()
    decode = _decode_block(system, alpha, beam, topk, max_new_tokens, seed)
    written = 0
    for c in couplets:
        if c["couplet_id"] in done:
            continue
        spec = compile_couplet_spec(c) if constrained else None
        raw_text, info = decode_couplet(scorer, tokenizer, table, lex if constrained else None, prompt_for(system, c),
                                        spec, alpha, beam, topk, max_new_tokens)
        lines, ok = parse_output(raw_text)
        append_jsonl(out_path, {
            "run_id": run_id, "system": system, "couplet_id": c["couplet_id"], "keywords": c["keywords"],
            "lines": lines, "raw_text": raw_text, "ok": ok, "model": model_info, "decode": decode,
            "decode_info": info,
        })
        done.add(c["couplet_id"])
        written += 1
    return written


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Decode couplets for a fine-tuned system with our beam search.")
    ap.add_argument("--system", required=True, choices=tuple(SYSTEM_CONSTRAINED))
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--subset", default=None)
    which.add_argument("--split", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=None, help="default: cfg decode.alpha (constrained systems only)")
    ap.add_argument("--beam", type=int, default=None, help="default: cfg decode.beam")
    ap.add_argument("--topk", type=int, default=None, help="default: cfg decode.topk")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="default: cfg decode.max_new_tokens")
    ap.add_argument("--run-id", default=None, help="default: make_run_id(system, 'beam')")
    ad = ap.add_mutually_exclusive_group()
    ad.add_argument("--adapter-dir", default=None, help="default: runs/train_<adapter>/adapter")
    ad.add_argument("--no-adapter", action="store_true", help="base model only (tests)")
    ap.add_argument("--base", default=BASE_MODEL)
    ap.add_argument("--config", default=None)
    return ap


def main() -> None:
    """CLI entry point: decodes, then prints the run folder and summary statistics."""
    from singback.config import cmudict_path, couplets_path, load_config, runs_dir
    from singback.decode.hf_scorer import HFScorer
    from singback.decode.lexicon import Lexicon
    from singback.decode.token_table import build_token_table
    from singback.models.loading import load_causal_lm, load_tokenizer, pick_device_dtype
    from singback.preprocessing.load import load_couplets
    from singback.text.cmu import CmuDict
    from singback.utils import get_logger, make_run_id, read_jsonl, set_seed

    a = _parser().parse_args()
    cfg = load_config(a.config)
    d = cfg["decode"]
    alpha = d["alpha"] if a.alpha is None else a.alpha
    beam = d["beam"] if a.beam is None else a.beam
    topk = d["topk"] if a.topk is None else a.topk
    max_new_tokens = d["max_new_tokens"] if a.max_new_tokens is None else a.max_new_tokens
    seed = cfg["seed"]
    set_seed(seed)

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

    run_id = a.run_id or make_run_id(a.system, "beam")
    run_dir = runs_dir(cfg) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    decode = _decode_block(a.system, alpha, beam, topk, max_new_tokens, seed)
    (run_dir / "config.json").write_text(json.dumps({"args": vars(a), "decode": decode}, indent=2), encoding="utf-8")
    log = get_logger("singback.decode.run", run_dir / "log.txt")
    log.info("system=%s couplets=%d adapter_dir=%s decode=%s", a.system, len(couplets), adapter_dir, decode)

    tokenizer = load_tokenizer(a.base)
    model = load_causal_lm(a.base, adapter_dir=adapter_dir)
    device, _, autocast = pick_device_dtype()
    scorer = HFScorer(model, device, autocast)
    table = build_token_table(tokenizer)
    lex = Lexicon(CmuDict(cmudict_path(cfg)))
    model_info = {"base": a.base, "adapter": None if adapter_dir is None else adapter}
    out_path = run_dir / "gen.jsonl"
    written = run_decode(a.system, couplets, scorer, tokenizer, table, lex, out_path, run_id,
                         alpha, beam, topk, max_new_tokens, model_info, seed)
    log.info("wrote %d rows to %s", written, out_path)

    rows = read_jsonl(out_path) if out_path.exists() else []
    n = len(rows)

    def share(pred) -> float:
        return sum(1 for r in rows if pred(r)) / n if n else 0.0

    mean_s = sum(r["decode_info"]["seconds"] for r in rows) / n if n else 0.0
    print(run_dir)
    print(f"couplets: {n}")
    print(f"mean seconds per couplet: {mean_s:.2f}")
    print(f"ok: {share(lambda r: r['ok']):.3f}")
    print(f"fallback: {share(lambda r: r['decode_info']['fallback'] is not None):.3f}")
    print(f"restarts > 0: {share(lambda r: r['decode_info']['restarts'] > 0):.3f}")


if __name__ == "__main__":
    main()
