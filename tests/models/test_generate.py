"""Tests for T-044: generation-time prompts and Hugging Face generate runs."""
import json

import pytest

from singback.config import load_config
from singback.constants import TINY_MODEL
from singback.models.generate import prompt_for

PLAIN = "keywords: night, day\nlyrics:\n"
SPEC = "keywords: night, day\nline 1: 7 syllables, stress at 1 5 6\nline 2: 7 syllables, stress at 1\nlyrics:\n"
NOTES = "keywords: night, day\nline 1 notes: 4 0.5 0.5 0.5 3 3 1\nline 2 notes: 4 1 3 3 3 3 3\nlyrics:\n"
ROW_KEYS = {"run_id", "system", "couplet_id", "keywords", "lines", "raw_text", "ok", "model", "decode", "decode_info"}
DECODE_KEYS = {"method", "constraints", "alpha", "beam", "topk", "max_new_tokens", "seed"}


def test_prompt_for_all_systems(memory):
    assert prompt_for("plain", memory) == PLAIN
    assert prompt_for("decoding", memory) == PLAIN
    assert prompt_for("training", memory) == SPEC
    assert prompt_for("both", memory) == SPEC
    assert prompt_for("notes", memory) == NOTES


@pytest.mark.parametrize("system", ["prompted", "gold"])
def test_prompt_for_rejects(memory, system):
    with pytest.raises(ValueError):
        prompt_for(system, memory)


@pytest.mark.hub
def test_generate_run_tiny(tiny_couplets, tmp_path):
    transformers = pytest.importorskip("transformers")
    try:
        transformers.AutoTokenizer.from_pretrained(TINY_MODEL)
    except Exception as e:  # offline
        pytest.skip(f"hub unavailable: {e}")
    from singback.models.generate import generate_run
    from singback.models.loading import load_causal_lm, load_tokenizer

    cfg = load_config()
    couplets = [c for c in tiny_couplets if c["subset"] == "test500"]
    assert len(couplets) == 2
    tok = load_tokenizer(TINY_MODEL)
    model = load_causal_lm(TINY_MODEL, adapter_dir=None, device="cpu")
    out = tmp_path / "run" / "gen.jsonl"
    info = {"base": TINY_MODEL, "adapter": None}

    assert generate_run("plain", couplets, model, tok, out, "r1", "hf_beam", cfg, info) == 2
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    for r, c in zip(rows, couplets):
        assert set(r) == ROW_KEYS
        assert r["couplet_id"] == c["couplet_id"] and r["system"] == "plain" and r["run_id"] == "r1"
        assert len(r["lines"]) == 2 and isinstance(r["ok"], bool)
        assert set(r["decode"]) == DECODE_KEYS
        assert r["decode"]["method"] == "hf_beam" and r["decode"]["beam"] == 8
        assert r["decode"]["constraints"] is False and r["decode"]["max_new_tokens"] == 48
        assert r["decode"]["seed"] == cfg["seed"] and r["decode_info"] == {}
        assert r["model"] == info

    # resume: nothing new
    assert generate_run("plain", couplets, model, tok, out, "r1", "hf_beam", cfg, info) == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2
