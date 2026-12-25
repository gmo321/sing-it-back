"""Token table: classify every tokenizer token for the decoder."""
from __future__ import annotations

import re
from dataclasses import dataclass

OTHER, WORD_START, WORD_CONT, NEWLINE, EOS = 0, 1, 2, 3, 4

# Text patterns for the WORD_START and WORD_CONT kinds.
# A token's decoded text must match a pattern in full, so always call .fullmatch(), never .match()
# other wise the Qwen token "'\n" would count as a word piece and hide a line break inside a word.
_WORD_START_RE = re.compile(r" [a-z']+")  # one space, then one or more of a-z or '   e.g. " night", " '"
_WORD_CONT_RE = re.compile(r"[a-z']+")    # one or more of a-z or ', no space         e.g. "night", "'t"


@dataclass
class TokenTable:
    kinds: list[int]            # one kind per token id
    texts: list[str]            # for WORD_START: text without the leading space; for WORD_CONT: the text; else ""
    eos_id: int
    newline_id: int


def build_token_table(tokenizer) -> TokenTable:
    """Classify every token id of a tokenizer.

    tokenizer needs: __len__, eos_token_id, decode(list[int]) -> str.
    Rules, checked in order: EOS id; text == "\\n"; " [a-z']+"; "[a-z']+"; otherwise OTHER.
    Raises ValueError unless exactly one id decodes to "\\n".
    """
    eos_id = tokenizer.eos_token_id
    kinds: list[int] = []
    texts: list[str] = []
    newline_ids: list[int] = []
    for token_id in range(len(tokenizer)):
        text = tokenizer.decode([token_id])
        if token_id == eos_id:
            kind, stored = EOS, ""
        elif text == "\n":
            kind, stored = NEWLINE, ""
            newline_ids.append(token_id)
        elif _WORD_START_RE.fullmatch(text):
            kind, stored = WORD_START, text[1:]
        elif _WORD_CONT_RE.fullmatch(text):
            kind, stored = WORD_CONT, text
        else:
            kind, stored = OTHER, ""
        kinds.append(kind)
        texts.append(stored)
    if len(newline_ids) != 1:
        raise ValueError(f"expected exactly one token that decodes to '\\n', found {len(newline_ids)}: {newline_ids}")
    return TokenTable(kinds=kinds, texts=texts, eos_id=eos_id, newline_id=newline_ids[0])
