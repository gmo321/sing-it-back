"""Beam search with an optional rule checker."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch

from singback.constants import MAX_NEW_TOKENS
from singback.decode.state import ConstraintState, advance, penalty
from singback.decode.token_table import OTHER, WORD_CONT

if TYPE_CHECKING:
    from singback.constraints.spec import CoupletSpec
    from singback.decode.lexicon import Lexicon
    from singback.decode.token_table import TokenTable


class Scorer(Protocol):
    def next_log_probs(self, prefixes: list[list[int]]) -> "torch.Tensor": ...   # shape [len(prefixes), vocab]; log-softmax of the next token


@dataclass
class BeamResult:
    tokens: list[int] | None    # generated token ids without EOS; None if no hypothesis finished
    score: float                # sum of token log-probs + R3 penalties
    norm_score: float           # score / (number of generated tokens incl. EOS)
    pruned: dict[str, int]      # counters for "R0", "R1", "R2", "R3", "FORMAT"
    best_partial: list[int]     # tokens of the best unfinished hypothesis when the search ended ([] if none)


@dataclass
class _Hyp:
    tokens: list[int]           # generated ids so far (no EOS)
    score: float                # sum of token log-probs + R3 penalties
    state: ConstraintState | None = None   # rule-checker state; None when unconstrained


def beam_search(scorer: Scorer, prompt_ids: list[int], table: TokenTable, spec: CoupletSpec | None, lex: Lexicon | None,
                alpha: float = 0.01, beam: int = 8, topk: int = 50, max_new_tokens: int = MAX_NEW_TOKENS) -> BeamResult:
    """Beam search from prompt_ids; constrained when spec is given (then lex is required).

    Each step expands every live hypothesis with its topk next tokens (skipping -inf) and ranks all these
    continuations together, finished ones (EOS) included (stable sort). Only the `beam` best are kept:
    the finished ones among them go to `finished`, the others are the next step's hypotheses. A finished
    continuation outside the top `beam` is dropped, as in standard beam search; counting every EOS in a
    hypothesis's top-k as finished made the search stop after a few tokens on unconstrained systems.
    Stops when no hypothesis is left, when `beam` hypotheses have finished, or after max_new_tokens
    steps. The result is the finished hypothesis with the best score / (len(tokens) + 1); ties go to the
    one finished first.

    Constrained mode: before top-k, a kind mask allows only WORD_CONT at a line start and every kind
    except OTHER elsewhere (masked tokens are not counted). Logit ids past the token table (padded
    vocabulary rows) are treated as OTHER. Each top-k token then goes through
    `advance`; pruned tokens increment pruned[reason], kept ones add penalty(new_violations, alpha).
    """
    constrained = spec is not None
    if constrained and lex is None:
        raise ValueError("beam_search: lex is required when spec is given")
    pruned = {"R0": 0, "R1": 0, "R2": 0, "R3": 0, "FORMAT": 0}
    hyps = [_Hyp(tokens=[], score=0.0, state=ConstraintState() if constrained else None)]
    finished: list[tuple[list[int], float, int]] = []   # (tokens without EOS, score, n_generated incl. EOS)
    line_start_ok = other_ok = None   # boolean kind masks, built on the scorer's device at the first step
    for _ in range(max_new_tokens):
        if not hyps:
            break
        logp = scorer.next_log_probs([list(prompt_ids) + h.tokens for h in hyps])
        if constrained:
            if line_start_ok is None:
                # The model's logit rows can be padded past len(tokenizer) (Qwen3: 151936 vs 151669);
                # ids beyond the token table are not real tokens, so they count as OTHER (never allowed).
                n_tab, n_logit = len(table.kinds), logp.shape[-1]
                if n_tab > n_logit:
                    raise ValueError(f"beam_search: token table ({n_tab}) is larger than the logits ({n_logit})")
                kinds = torch.full((n_logit,), OTHER, dtype=torch.long, device=logp.device)
                kinds[:n_tab] = torch.tensor(table.kinds, dtype=torch.long, device=logp.device)
                line_start_ok, other_ok = kinds == WORD_CONT, kinds != OTHER
            at_start = torch.tensor([h.state.partial == "" for h in hyps], device=logp.device)
            allowed = torch.where(at_start[:, None], line_start_ok[None, :], other_ok[None, :])
            logp = logp.masked_fill(~allowed, float("-inf"))
        k = min(topk, logp.shape[-1])
        top_vals, top_ids = logp.topk(k, dim=-1)
        top_vals, top_ids = top_vals.tolist(), top_ids.tolist()
        candidates: list[tuple[_Hyp, bool]] = []   # (hypothesis, ends with EOS); EOS is not in tokens
        for h, vals, ids in zip(hyps, top_vals, top_ids):
            for tok, lp in zip(ids, vals):
                if lp == float("-inf"):
                    continue
                if constrained:
                    r = advance(h.state, table.kinds[tok], table.texts[tok], spec, lex, alpha)
                    if r.state is None:
                        pruned[r.reason] += 1
                        continue
                    score = h.score + lp + penalty(r.new_violations, alpha)
                    if r.state.done:
                        candidates.append((_Hyp(tokens=h.tokens, score=score), True))
                    else:
                        candidates.append((_Hyp(tokens=h.tokens + [tok], score=score, state=r.state), False))
                    continue
                score = h.score + lp
                if tok == table.eos_id:
                    candidates.append((_Hyp(tokens=h.tokens, score=score), True))
                else:
                    candidates.append((_Hyp(tokens=h.tokens + [tok], score=score), False))
        kept = sorted(candidates, key=lambda c: c[0].score, reverse=True)[:beam]   # sorted() is stable
        hyps = []
        for c, ends in kept:
            if ends:
                finished.append((c.tokens, c.score, len(c.tokens) + 1))
            else:
                hyps.append(c)
        if len(finished) >= beam:
            break

    best_partial = list(hyps[0].tokens) if hyps else []
    if not finished:
        return BeamResult(tokens=None, score=float("-inf"), norm_score=float("-inf"), pruned=pruned,
                          best_partial=best_partial)
    best = None
    for tokens, score, n in finished:
        norm = score / n
        if best is None or norm > best[2]:     # strict: ties keep the earlier finisher
            best = (tokens, score, norm)
    return BeamResult(tokens=list(best[0]), score=best[1], norm_score=best[2], pruned=pruned,
                      best_partial=best_partial)
