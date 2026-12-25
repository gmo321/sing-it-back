"""Evaluator: per-couplet metrics, aggregates and the gold reference row.
CLI: python -m singback.evaluation.evaluate --gen <gen.jsonl> [--no-ppl] [--ppl-model NAME] [--out-dir DIR]
     python -m singback.evaluation.evaluate --gold (--subset S | --split S | --all) [--no-ppl] [--ppl-model NAME] [--out-dir DIR]"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import TYPE_CHECKING

from singback.config import cmudict_path, couplets_path, load_config, runs_dir
from singback.constants import PAUSE_MIN_REST, PPL_MODEL
from singback.evaluation.constraint import count_metrics, pause_counts, stress_counts
from singback.evaluation.text_metrics import (
    distinct_n,
    filler_share,
    is_degenerate,
    keyword_coverage,
    repetition,
    word_tokens,
)
from singback.preprocessing.load import line_text, load_couplets
from singback.text.cmu import CmuDict
from singback.text.syllabify import analyze_gold_line, analyze_line
from singback.utils import read_jsonl, write_jsonl

if TYPE_CHECKING:
    from singback.evaluation.ppl import PplScorer

_STRESS_KEYS = ("long_total", "long_stressed", "short_total", "short_stressed")
_PAUSE_KEYS = ("pause_total", "pause_hits", "nonfirst_total", "nonfirst_on_pause")
_CC_KEYS = _STRESS_KEYS + ("pause_total", "pause_hits")


def gold_generations(couplets: list[dict]) -> list[dict]:
    """Generation rows with system "gold"."""
    rows = []
    for c in couplets:
        lines = [line_text(c["lines"][0]), line_text(c["lines"][1])]
        rows.append({
            "couplet_id": c["couplet_id"],
            "system": "gold",
            "run_id": "gold",
            "keywords": list(c["keywords"]),
            "lines": lines,
            "raw_text": "\n".join(lines),
            "ok": True,
            "model": {"base": None, "adapter": None},
            "decode": {"method": "gold"},
            "decode_info": {},
        })
    return rows


def _ppl_text(lines: list[str]) -> str | None:
    """Non-empty lines joined by "\\n"; None if both are empty (whitespace-only counts as empty)."""
    kept = [line for line in lines if line.strip()]
    return "\n".join(kept) if kept else None


def evaluate_items(gens: list[dict], couplets_by_id: dict[str, dict], cmu: CmuDict, ppl: PplScorer | None = None) -> list[dict]:
    """Per-couplet metrics for each generation row."""
    items: list[dict] = []
    for g in gens:
        c = couplets_by_id[g["couplet_id"]]                 # missing id -> KeyError
        row: dict = {"couplet_id": g["couplet_id"], "system": g["system"], "run_id": g["run_id"]}
        sums = dict.fromkeys(_STRESS_KEYS + _PAUSE_KEYS, 0)
        cc = dict.fromkeys(_CC_KEYS, 0)
        syl_counts, targets, count_ok, abs_err = [], [], [], []
        n_notes = n_pauses = n_words = oov_words = 0
        for k in (0, 1):
            notes = c["lines"][k]["notes"]
            if g["system"] == "gold":
                an = analyze_gold_line(c["lines"][k], cmu)
            else:
                an = analyze_line(g["lines"][k], cmu)
            cm = count_metrics(an.n_syllables, len(notes))
            syl_counts.append(an.n_syllables)
            targets.append(len(notes))
            count_ok.append(cm["count_ok"])
            abs_err.append(cm["abs_err"])
            line_counts = {**stress_counts(an, notes), **pause_counts(an, notes)}
            for key in sums:
                sums[key] += line_counts[key]
            if cm["count_ok"]:
                for key in cc:
                    cc[key] += line_counts[key]
            n_notes += len(notes)
            n_pauses += sum(1 for note in notes[1:] if note[2] >= PAUSE_MIN_REST)   # positions >= 2
            n_words += len(an.words)
            oov_words += sum(1 for w in an.words if not w.in_cmu)
        tokens = word_tokens(g["lines"][0] + "\n" + g["lines"][1])
        rep, fil = repetition(tokens), filler_share(tokens)
        row.update({
            "n_notes": n_notes, "n_pauses": n_pauses,
            "syl_counts": syl_counts, "targets": targets, "count_ok": count_ok, "abs_err": abs_err,
            **{key: sums[key] for key in _STRESS_KEYS},
            **{f"{key}_cc": cc[key] for key in _STRESS_KEYS},
            "pause_total": sums["pause_total"], "pause_hits": sums["pause_hits"],
            "pause_total_cc": cc["pause_total"], "pause_hits_cc": cc["pause_hits"],
            "nonfirst_total": sums["nonfirst_total"], "nonfirst_on_pause": sums["nonfirst_on_pause"],
            "n_words": n_words, "oov_words": oov_words,
            "repetition": rep, "filler": fil, "degenerate": is_degenerate(rep, fil),
            "keyword_cov": keyword_coverage(g["keywords"], tokens),
            "ppl": None,
        })
        items.append(row)
    if ppl is not None:
        texts = [_ppl_text(g["lines"]) for g in gens]
        idx = [i for i, t in enumerate(texts) if t is not None]
        scores = ppl.score([texts[i] for i in idx]) if idx else []   # one call for the whole run
        for i, s in zip(idx, scores, strict=True):
            items[i]["ppl"] = s
    return items


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


def _mean(values: list) -> float | None:
    return sum(values) / len(values) if values else None


def aggregate(items: list[dict], gens: list[dict]) -> dict:
    """Aggregate per-couplet metrics into run-level metrics."""
    def tot(key: str) -> int:
        return sum(it[key] for it in items)

    lsr = _ratio(tot("long_stressed"), tot("long_total"))
    short_rate = _ratio(tot("short_stressed"), tot("short_total"))
    lsr_cc = _ratio(tot("long_stressed_cc"), tot("long_total_cc"))
    short_rate_cc = _ratio(tot("short_stressed_cc"), tot("short_total_cc"))
    ppls = [it["ppl"] for it in items if it["ppl"] is not None]
    return {
        "system": gens[0]["system"] if gens else None,
        "run_id": gens[0]["run_id"] if gens else None,
        "n": len(items),
        "count_acc": _mean([ok for it in items for ok in it["count_ok"]]),
        "mae": _mean([e for it in items for e in it["abs_err"]]),
        "lsr": lsr,
        "short_rate": short_rate,
        "lift": lsr - short_rate if lsr is not None and short_rate is not None else None,
        "lsr_cc": lsr_cc,
        "lift_cc": lsr_cc - short_rate_cc if lsr_cc is not None and short_rate_cc is not None else None,
        "br": _ratio(tot("pause_hits"), tot("pause_total")),
        "br_cc": _ratio(tot("pause_hits_cc"), tot("pause_total_cc")),
        "iwr": _ratio(tot("nonfirst_on_pause"), tot("nonfirst_total")),
        "ppl_median": statistics.median(ppls) if ppls else None,
        "ppl_mean": _mean(ppls),
        "repetition": _mean([it["repetition"] for it in items]),
        "filler": _mean([it["filler"] for it in items]),
        "degenerate_rate": _mean([it["degenerate"] for it in items]),
        "distinct1": distinct_n([word_tokens(g["lines"][0] + "\n" + g["lines"][1]) for g in gens], 1),
        "distinct2": distinct_n([word_tokens(g["lines"][0] + "\n" + g["lines"][1]) for g in gens], 2),
        "keyword_cov": _mean([it["keyword_cov"] for it in items]),
        "oov_rate": _ratio(tot("oov_words"), tot("n_words")),
        "ok_rate": _mean([g["ok"] for g in gens]),
    }


def _run(gens: list[dict], couplets: list[dict], cmu: CmuDict, out_dir: Path, ppl_model: str | None) -> dict:
    ppl = None
    if ppl_model is not None:
        from singback.evaluation.ppl import PplScorer
        ppl = PplScorer(ppl_model)
    items = evaluate_items(gens, {c["couplet_id"]: c for c in couplets}, cmu, ppl)
    metrics = aggregate(items, gens)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "metrics_items.jsonl", items)
    with open(out_dir / "metrics.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(metrics, f, indent=2)
        f.write("\n")
    return metrics


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Compute all metrics for a generation run or for the gold lyrics.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gen", type=Path, metavar="PATH",
                      help="gen.jsonl of a run to evaluate; metrics are written next to it by default")
    mode.add_argument("--gold", action="store_true",
                      help="evaluate the gold lyrics from data/processed/couplets.jsonl (needs --subset, --split "
                           "or --all); metrics go to runs/gold_<subset|split|all>/ by default "
                           "(runs/ = SINGBACK_RUNS_DIR if set); the gold lyrics themselves are never written")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--subset", metavar="S", help="with --gold: only couplets of this subset (dev200, test500)")
    which.add_argument("--split", metavar="S", help="with --gold: only couplets of this split (train, dev, test)")
    which.add_argument("--all", action="store_true", help="with --gold: all couplets")
    parser.add_argument("--no-ppl", action="store_true", help="skip perplexity")
    parser.add_argument("--ppl-model", default=PPL_MODEL, metavar="NAME",
                        help=f"Hugging Face model used for perplexity (default: {PPL_MODEL})")
    parser.add_argument("--out-dir", type=Path, metavar="DIR",
                        help="write directory of metrics_items.jsonl and metrics.json instead of the default folder")
    args = parser.parse_args()

    cfg = load_config()
    couplets = load_couplets(couplets_path(cfg))
    cmu = CmuDict(cmudict_path(cfg))
    ppl_model = None if args.no_ppl else args.ppl_model

    if args.gen is not None:
        if args.subset or args.split or args.all:
            parser.error("--subset/--split/--all only go with --gold")
        gens = read_jsonl(args.gen)
        out_dir = args.out_dir or args.gen.parent
    else:
        if not (args.subset or args.split or args.all):
            parser.error("--gold needs one of --subset, --split or --all")
        if args.subset:
            chosen, name = [c for c in couplets if c["subset"] == args.subset], args.subset
        elif args.split:
            chosen, name = [c for c in couplets if c["split"] == args.split], args.split
        else:
            chosen, name = couplets, "all"
        gens = gold_generations(chosen)                     # never written to disk (copyright)
        out_dir = args.out_dir or runs_dir(cfg) / f"gold_{name}"
    metrics = _run(gens, couplets, cmu, out_dir, ppl_model)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
