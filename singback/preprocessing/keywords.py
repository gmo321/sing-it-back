"""Keyword sampler: 1-2 content words per couplet."""
from __future__ import annotations

import random
from typing import TYPE_CHECKING

from singback.constants import FILLERS, SEED, STOPWORDS

if TYPE_CHECKING:
    from singback.text.cmu import CmuDict

_MIN_LENGTH = 3


def sample_keywords(couplet: dict, cmu: CmuDict, seed: int = SEED) -> list[str]:
    """Sample 1 or 2 keywords from a couplet.

    Candidates are the distinct words of the couplet (in order of first appearance) that are
    not stop words or fillers, have at least 3 characters and are in CMUdict. If there are no
    candidates: first fall back to distinct words of at least 3 characters that are not
    fillers, then to all distinct words. Up to 2 candidates are picked with a random generator
    seeded by the seed and the couplet id, so the same couplet always gets the same keywords.
    The picked words are returned in order of first appearance in the couplet.
    """
    distinct: list[str] = []
    seen: set[str] = set()                      # membership only: the order comes from the list
    for line in couplet["lines"]:
        for word in line["words"]:
            if word not in seen:
                seen.add(word)
                distinct.append(word)

    candidates = [
        w for w in distinct
        if w not in STOPWORDS and w not in FILLERS and len(w) >= _MIN_LENGTH and w in cmu
    ]
    if not candidates:
        candidates = [w for w in distinct if len(w) >= _MIN_LENGTH and w not in FILLERS]
    if not candidates:
        candidates = distinct

    rng = random.Random(f"{seed}:kw:{couplet['couplet_id']}")
    picked = set(rng.sample(candidates, min(2, len(candidates))))
    return [w for w in distinct if w in picked]
