import subprocess
import sys

from singback.config import load_config
from singback.constraints.prompts import parse_output
from singback.models.prompted import clean_llm_output, run_prompted
from singback.utils import read_jsonl


def test_clean_removes_think_labels_quotes():
    raw = "<think>\nhmm\n</think>\n\n1. \"Night is falling on the town\"\nLine 2: A new day will come around\n"
    assert clean_llm_output(raw) == "Night is falling on the town\nA new day will come around"


def test_clean_keeps_chatter_so_parse_fails():
    cleaned = clean_llm_output("Sure! Here are the lines:\nnight falls\nday breaks")
    assert cleaned == "Sure! Here are the lines:\nnight falls\nday breaks"
    _lines, ok = parse_output(cleaned)
    assert ok is False


def test_clean_curly_quotes_and_label_variants():
    assert clean_llm_output("line1) “first”\n2- second") == "first\nsecond"


def test_run_prompted_writes_and_resumes(tiny_couplets, tmp_path):
    couplets = [c for c in tiny_couplets if c["subset"] == "test500"]
    assert len(couplets) == 2
    calls = []

    def chat_fn(messages):
        assert len(messages) == 8
        if couplets[0]["couplet_id"] == "fixmemory:28" and not calls:
            assert "exactly 7 syllables" in messages[-1]["content"]
        calls.append(messages)
        return "Night falls again\nDay is here"

    cfg = load_config()
    out = tmp_path / "gen.jsonl"
    assert run_prompted(couplets, chat_fn, out, "test_run", cfg, seed=13) == 2
    rows = read_jsonl(out)
    assert len(rows) == 2
    for row, couplet in zip(rows, couplets):
        assert row["lines"] == ["night falls again", "day is here"]
        assert row["ok"] is True
        assert row["system"] == "prompted"
        assert row["run_id"] == "test_run"
        assert row["couplet_id"] == couplet["couplet_id"]
        assert row["keywords"] == couplet["keywords"]
        assert row["raw_text"] == "Night falls again\nDay is here"
        assert row["model"] == {"base": "Qwen/Qwen3-8B", "adapter": None}
        assert row["decode"] == {
            "method": "sample", "constraints": False, "alpha": None, "beam": None, "topk": 20,
            "max_new_tokens": 64, "seed": 13, "temperature": 0.7, "top_p": 0.8, "load_in_4bit": True,
        }
        assert row["decode_info"]["seconds"] >= 0
    assert run_prompted(couplets, chat_fn, out, "test_run", cfg, seed=13) == 0
    assert len(read_jsonl(out)) == 2
    assert len(calls) == 2


def test_import_is_light():
    code = ("import singback.models.prompted, sys; "
            "assert 'bitsandbytes' not in sys.modules and 'torch' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)
