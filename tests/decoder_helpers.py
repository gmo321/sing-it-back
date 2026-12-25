"""Shared fake vocabulary and scripted scorer for the decoder tests (T-067)."""
import math

import torch

from singback.decode.token_table import EOS, NEWLINE, OTHER, WORD_CONT, WORD_START, TokenTable

#        id: 0    1     2        3         4         5      6       7      8      9    10      11
PIECES = ["", "\n", "night", " night", " falls", "day", " day", " is", "ing", "!", " the", "the"]
KINDS = [EOS, NEWLINE, WORD_CONT, WORD_START, WORD_START, WORD_CONT, WORD_START, WORD_START, WORD_CONT, OTHER,
         WORD_START, WORD_CONT]
TEXTS = ["", "", "night", "night", "falls", "day", "day", "is", "ing", "", "the", "the"]


def fake_table():
    return TokenTable(kinds=list(KINDS), texts=list(TEXTS), eos_id=0, newline_id=1)


class ScriptScorer:
    """script: {tuple(generated ids so far): {token id: probability}}; every other token gets probability 0."""

    def __init__(self, script, prompt_len, vocab=len(PIECES)):
        self.script, self.prompt_len, self.vocab, self.calls = script, prompt_len, vocab, 0

    def next_log_probs(self, prefixes):
        self.calls += 1
        out = torch.full((len(prefixes), self.vocab), float("-inf"))
        for i, p in enumerate(prefixes):
            for tok, prob in self.script.get(tuple(p[self.prompt_len:]), {}).items():
                out[i, tok] = math.log(prob)
        return out


def text_of(tokens):
    return "".join(PIECES[t] for t in tokens)
