"""Tests for singback.evaluation.evaluate (T-087). CPU only; a fake perplexity scorer, no model download."""
import json
import shutil
import sys

import pytest

from singback.evaluation import evaluate
from singback.evaluation.evaluate import aggregate, evaluate_items, gold_generations
from singback.text.cmu import CmuDict

GOOD_LINES = ["night falls and the stars come out", "day is waiting on the hill"]
BAD_LINES = ["i walk alone into the night", ""]


class FakePpl:
    def __init__(self):
        self.calls = []

    def score(self, texts, batch_size=16):
        self.calls.append(list(texts))
        return [float(len(t)) for t in texts]


def _gen(couplet_id, lines, ok=True, system="decoding"):
    return {"couplet_id": couplet_id, "system": system, "run_id": "r1", "keywords": ["night", "day"],
            "lines": lines, "raw_text": "\n".join(lines), "ok": ok,
            "model": {"base": "x", "adapter": "plain"}, "decode": {"method": "beam"}, "decode_info": {}}


@pytest.fixture(scope="module")
def cmu(tiny_cmu_path):
    return CmuDict(tiny_cmu_path)


@pytest.fixture(scope="module")
def by_id(tiny_couplets):
    return {c["couplet_id"]: c for c in tiny_couplets}


@pytest.fixture(scope="module")
def gens(memory):
    return [_gen(memory["couplet_id"], GOOD_LINES), _gen(memory["couplet_id"], BAD_LINES, ok=False)]


@pytest.fixture(scope="module")
def fake():
    return FakePpl()


@pytest.fixture(scope="module")
def items(gens, by_id, cmu, fake):
    return evaluate_items(gens, by_id, cmu, fake)


def test_row_keys(items):
    assert list(items[0]) == [
        "couplet_id", "system", "run_id", "n_notes", "n_pauses", "syl_counts", "targets", "count_ok", "abs_err",
        "long_total", "long_stressed", "short_total", "short_stressed",
        "long_total_cc", "long_stressed_cc", "short_total_cc", "short_stressed_cc",
        "pause_total", "pause_hits", "pause_total_cc", "pause_hits_cc", "nonfirst_total", "nonfirst_on_pause",
        "n_words", "oov_words", "repetition", "filler", "degenerate", "keyword_cov", "ppl"]


def test_good_item(items):
    it = items[0]
    assert it["syl_counts"] == [7, 7] and it["targets"] == [7, 7]
    assert it["count_ok"] == [True, True] and it["abs_err"] == [0, 0]
    assert (it["long_total"], it["long_stressed"], it["short_total"], it["short_stressed"]) == (4, 4, 4, 1)
    assert (it["long_total_cc"], it["long_stressed_cc"], it["short_total_cc"], it["short_stressed_cc"]) == (4, 4, 4, 1)
    assert (it["pause_total"], it["pause_hits"], it["nonfirst_total"], it["nonfirst_on_pause"]) == (0, 0, 1, 0)
    assert (it["n_notes"], it["n_pauses"], it["n_words"], it["oov_words"]) == (14, 0, 13, 0)
    assert it["repetition"] == pytest.approx(1 - 12 / 13)
    assert it["filler"] == 0.0 and it["degenerate"] is False and it["keyword_cov"] == 1.0
    assert it["ppl"] == float(len(GOOD_LINES[0] + "\n" + GOOD_LINES[1]))


def test_bad_item(items):
    it = items[1]
    assert it["syl_counts"] == [8, 0] and it["count_ok"] == [False, False] and it["abs_err"] == [1, 7]
    assert (it["long_total"], it["long_stressed"], it["short_total"], it["short_stressed"]) == (3, 1, 3, 2)
    assert all(it[k] == 0 for k in it if k.endswith("_cc"))
    assert it["keyword_cov"] == 0.5
    assert it["ppl"] == float(len(BAD_LINES[0]))


def test_ppl_scored_in_one_call(items, fake):
    assert len(fake.calls) == 1 and len(fake.calls[0]) == 2


def test_gold_item(memory, by_id, cmu):
    gold = gold_generations([memory])
    assert gold[0]["system"] == "gold" and gold[0]["run_id"] == "gold" and gold[0]["ok"] is True
    assert gold[0]["lines"] == [" ".join(memory["lines"][0]["words"]), " ".join(memory["lines"][1]["words"])]
    assert gold[0]["model"] == {"base": None, "adapter": None} and gold[0]["decode"] == {"method": "gold"}
    it = evaluate_items(gold, by_id, cmu)[0]
    assert it["syl_counts"] == [7, 7]
    assert (it["long_total"], it["long_stressed"], it["short_total"], it["short_stressed"]) == (4, 1, 4, 3)
    assert it["nonfirst_total"] == 6 and it["repetition"] == 0.25 and it["keyword_cov"] == 1.0
    assert it["ppl"] is None                            # no scorer given


def test_aggregate(items, gens):
    agg = aggregate(items, gens)
    assert agg["system"] == "decoding" and agg["run_id"] == "r1" and agg["n"] == 2
    assert agg["count_acc"] == 0.5 and agg["mae"] == 2.0
    assert agg["lsr"] == pytest.approx(5 / 7) and agg["short_rate"] == pytest.approx(3 / 7)
    assert agg["lift"] == pytest.approx(2 / 7)
    assert agg["lsr_cc"] == 1.0 and agg["br"] is None and agg["br_cc"] is None
    assert agg["ok_rate"] == 0.5 and agg["keyword_cov"] == 0.75


def test_missing_couplet_raises(by_id, cmu):
    with pytest.raises(KeyError):
        evaluate_items([_gen("nope:0", GOOD_LINES)], by_id, cmu)


def test_both_lines_empty_gives_null_ppl(memory, by_id, cmu):
    f = FakePpl()
    it = evaluate_items([_gen(memory["couplet_id"], ["", "  "], ok=False)], by_id, cmu, f)[0]
    assert it["ppl"] is None


# --------------------------------------------------------------------------- #
# CLI on a temporary data folder built from the fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture
def data_env(tmp_path, monkeypatch, tiny_cmu_path):
    from pathlib import Path
    fix = Path(tiny_cmu_path).parent
    (tmp_path / "processed").mkdir()
    (tmp_path / "raw" / "cmudict").mkdir(parents=True)
    shutil.copy(fix / "couplets_tiny.jsonl", tmp_path / "processed" / "couplets.jsonl")
    shutil.copy(tiny_cmu_path, tmp_path / "raw" / "cmudict" / "cmudict.dict")
    monkeypatch.setenv("SINGBACK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SINGBACK_RUNS_DIR", str(tmp_path / "runs"))
    return tmp_path


def _main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["evaluate", *argv])
    evaluate.main()


def test_cli_gen(data_env, monkeypatch, gens, capsys):
    run = data_env / "runs" / "r1"
    run.mkdir(parents=True)
    with open(run / "gen.jsonl", "w", encoding="utf-8") as f:
        for g in gens:
            f.write(json.dumps(g) + "\n")
    _main(monkeypatch, "--gen", str(run / "gen.jsonl"), "--no-ppl")
    assert (run / "metrics_items.jsonl").is_file()
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["count_acc"] == 0.5 and metrics["ppl_median"] is None
    assert json.loads(capsys.readouterr().out) == metrics


def test_cli_gold_split(data_env, monkeypatch):
    _main(monkeypatch, "--gold", "--split", "test", "--no-ppl")
    out = data_env / "runs" / "gold_test"
    assert (out / "metrics_items.jsonl").is_file()
    assert not (out / "gen.jsonl").exists()             # gold lyrics never written
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["count_acc"] == 1.0 and metrics["system"] == "gold"
