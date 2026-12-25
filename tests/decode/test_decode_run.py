"""T-071: run_decode (tiny random model) and the decode.run CLI."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from singback.constants import TINY_MODEL
from singback.constraints.spec import compile_couplet_spec
from singback.decode.lexicon import Lexicon
from singback.text.cmu import CmuDict

ROW_KEYS = {"run_id", "system", "couplet_id", "keywords", "lines", "raw_text", "ok", "model", "decode", "decode_info"}
DECODE_KEYS = {"method", "constraints", "alpha", "beam", "topk", "max_new_tokens", "seed"}
INFO_KEYS = {"restarts", "alpha_used", "beam_used", "topk_used", "fallback", "pruned", "score", "norm_score", "seconds"}
EXPECTED = {"fixmemory:28": (7, 7, ()), "fixpause:0": (6, 6, (4,))}   # syllables line 1, line 2, line-1 word starts
FLAGS = ["--system", "--subset", "--split", "--limit", "--alpha", "--beam", "--topk", "--max-new-tokens", "--run-id",
         "--adapter-dir", "--no-adapter", "--base", "--config"]


@pytest.fixture(scope="module")
def tiny(tiny_couplets, tiny_cmu_path):
    transformers = pytest.importorskip("transformers")
    try:
        transformers.AutoTokenizer.from_pretrained(TINY_MODEL)
    except Exception as e:  # offline
        pytest.skip(f"hub unavailable: {e}")
    from singback.decode.hf_scorer import HFScorer
    from singback.decode.token_table import build_token_table
    from singback.models.loading import load_causal_lm, load_tokenizer

    tok = load_tokenizer(TINY_MODEL)
    model = load_causal_lm(TINY_MODEL, adapter_dir=None, device="cpu")
    return {
        "couplets": [c for c in tiny_couplets if c["subset"] == "test500"],
        "scorer": HFScorer(model, "cpu", None), "tok": tok, "table": build_token_table(tok),
        "lex": Lexicon(CmuDict(tiny_cmu_path)), "info": {"base": TINY_MODEL, "adapter": None},
    }


def _run(t, system, out, topk=200):
    from singback.decode.run import run_decode
    return run_decode(system, t["couplets"], t["scorer"], t["tok"], t["table"], t["lex"], out, "r1",
                      alpha=0.01, beam=4, topk=topk, max_new_tokens=48, model_info=t["info"], seed=13)


def _rows(out):
    return [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]


def _check_schema(r, system):
    assert set(r) == ROW_KEYS and set(r["decode"]) == DECODE_KEYS and set(r["decode_info"]) == INFO_KEYS
    assert r["system"] == system and r["run_id"] == "r1" and len(r["lines"]) == 2 and isinstance(r["ok"], bool)
    assert r["decode"]["method"] == "beam" and r["decode"]["beam"] == 4 and r["decode"]["max_new_tokens"] == 48


def _check_invariants(r, couplet, lex):
    n1, n2, starts = EXPECTED[r["couplet_id"]]
    spec = compile_couplet_spec(couplet)
    assert (spec.lines[0].n_syllables, spec.lines[1].n_syllables) == (n1, n2)
    assert spec.lines[0].word_start_positions == starts
    assert r["ok"] is True
    for line, n in zip(r["lines"], (n1, n2)):
        infos = [lex.info(w) for w in line.split()]
        assert all(i is not None for i in infos), line
        assert sum(i.n_syllables for i in infos) == n, line
    # line 1: every pause position must be the first syllable of a word
    pos, first = 1, set()
    for w in r["lines"][0].split():
        first.add(pos)
        pos += lex.info(w).n_syllables
    assert set(starts) <= first


@pytest.mark.hub
def test_run_decode_decoding_tiny(tiny, tmp_path):
    out = tmp_path / "run" / "gen.jsonl"
    assert _run(tiny, "decoding", out) == 2
    rows = _rows(out)
    if all(r["decode_info"]["fallback"] is not None for r in rows):   # card: widen top-k to the vocabulary
        out = tmp_path / "run_wide" / "gen.jsonl"
        assert _run(tiny, "decoding", out, topk=len(tiny["table"].kinds)) == 2
        rows = _rows(out)
    by_id = {c["couplet_id"]: c for c in tiny["couplets"]}
    for r in rows:
        _check_schema(r, "decoding")
        assert r["decode"]["constraints"] is True and r["decode"]["alpha"] == 0.01 and r["decode"]["seed"] == 13
        assert r["model"] == tiny["info"]
        if r["decode_info"]["fallback"] is None:
            _check_invariants(r, by_id[r["couplet_id"]], tiny["lex"])
    assert _run(tiny, "decoding", out) == 0          # resume: nothing new
    assert len(_rows(out)) == 2


@pytest.mark.hub
def test_run_decode_plain_tiny(tiny, tmp_path):
    out = tmp_path / "plain" / "gen.jsonl"
    assert _run(tiny, "plain", out) == 2
    for r in _rows(out):
        _check_schema(r, "plain")
        assert r["decode"]["constraints"] is False
        assert r["decode"]["alpha"] is None
        assert r["decode_info"]["alpha_used"] is None
        assert sum(r["decode_info"]["pruned"].values()) == 0


def test_cli_help_lists_all_flags():
    res = subprocess.run([sys.executable, "-m", "singback.decode.run", "--help"], capture_output=True, text=True, check=True)
    for flag in FLAGS:
        assert flag in res.stdout, flag
