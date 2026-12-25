"""Tests for singback.config and singback.utils (T-003)."""
import logging
import re
from pathlib import Path

from singback import config, utils


# --- config ---------------------------------------------------------------

def test_project_root_contains_package():
    root = config.project_root()
    assert (root / "singback" / "config.py").is_file()
    assert (root / "configs" / "default.yaml").is_file()


def test_load_config_default():
    cfg = config.load_config()
    assert cfg["paths"] == {"data_dir": "data", "runs_dir": "runs"}
    assert cfg["seed"] == 13


def test_data_dir_default_ends_with_project_data(monkeypatch):
    monkeypatch.delenv("SINGBACK_DATA_DIR", raising=False)
    d = config.data_dir(config.load_config())
    assert d.is_absolute()
    assert d.parts[-2:] == ("project", "data")


def test_runs_dir_default(monkeypatch):
    monkeypatch.delenv("SINGBACK_RUNS_DIR", raising=False)
    assert config.runs_dir(config.load_config()) == config.project_root() / "runs"


def test_env_override_couplets_path(monkeypatch, tmp_path):
    # Worked example: with SINGBACK_DATA_DIR=<dir>, couplets_path == <dir>/processed/couplets.jsonl
    monkeypatch.setenv("SINGBACK_DATA_DIR", str(tmp_path / "x"))
    cfg = config.load_config()
    assert config.couplets_path(cfg) == tmp_path / "x" / "processed" / "couplets.jsonl"
    assert config.yu_dir(cfg) == tmp_path / "x" / "raw" / "yu2021" / "lmd-full_MIDI_dataset"
    assert config.cmudict_path(cfg) == tmp_path / "x" / "raw" / "cmudict" / "cmudict.dict"


def test_env_override_runs_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("SINGBACK_RUNS_DIR", str(tmp_path / "r"))
    assert config.runs_dir(config.load_config()) == tmp_path / "r"


def test_path_functions_do_not_create_folders(monkeypatch, tmp_path):
    monkeypatch.setenv("SINGBACK_DATA_DIR", str(tmp_path / "nothing"))
    config.couplets_path(config.load_config())
    assert not (tmp_path / "nothing").exists()


# --- utils: JSONL ---------------------------------------------------------

def test_write_jsonl_exact_bytes(tmp_path):
    # Worked example: sorted keys, non-ASCII kept, "\n" line end.
    p = tmp_path / "a.jsonl"
    utils.write_jsonl(p, [{"b": 1, "a": "é"}])
    assert p.read_bytes() == '{"a": "é", "b": 1}\n'.encode("utf-8")


def test_jsonl_round_trip_and_parent_creation(tmp_path):
    rows = [{"id": 1, "words": ["night", "day"]}, {"id": 2, "notes": [[60, 1.0, 0.0]]}]
    p = tmp_path / "sub" / "dir" / "rows.jsonl"
    utils.write_jsonl(p, rows)
    assert utils.read_jsonl(p) == rows


def test_read_jsonl_skips_empty_lines(tmp_path):
    p = tmp_path / "e.jsonl"
    p.write_bytes(b'{"a": 1}\n\n{"a": 2}\n\n')
    assert utils.read_jsonl(p) == [{"a": 1}, {"a": 2}]


def test_append_jsonl_adds_one_line(tmp_path):
    p = tmp_path / "log.jsonl"
    utils.write_jsonl(p, [{"a": 1}])
    utils.append_jsonl(p, {"a": 2})
    assert p.read_bytes() == b'{"a": 1}\n{"a": 2}\n'
    assert utils.read_jsonl(p) == [{"a": 1}, {"a": 2}]


# --- utils: hashing, run ids ----------------------------------------------

def test_sha256_file_abc(tmp_path):
    p = tmp_path / "abc.txt"
    p.write_bytes(b"abc")
    assert utils.sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_stable_hash01():
    # Worked example.
    v = utils.stable_hash01("13:split:memory")
    assert 0.0 <= v < 1.0
    assert utils.stable_hash01("13:split:memory") == v
    assert utils.stable_hash01("abc") == int("ba7816bf8f01", 16) / 16**12
    assert abs(utils.stable_hash01("abc") - 0.72839) < 1e-5


def test_make_run_id():
    assert re.fullmatch(r"\d{8}-\d{6}_plain_test500", utils.make_run_id("plain", "test500"))
    assert re.fullmatch(r"\d{8}-\d{6}_plain", utils.make_run_id("plain"))


# --- utils: logger, seed --------------------------------------------------

def test_get_logger_no_duplicate_handlers(tmp_path):
    log_file = tmp_path / "run" / "log.txt"
    a = utils.get_logger("singback.test_dup", log_file)
    b = utils.get_logger("singback.test_dup", log_file)
    assert a is b
    assert len(a.handlers) == 2  # one stderr, one file
    assert a.level == logging.INFO
    a.info("hello")
    for h in a.handlers:
        h.flush()
    assert "hello" in log_file.read_text(encoding="utf-8")
    for h in list(a.handlers):
        h.close()
        a.removeHandler(h)


def test_set_seed_repeatable():
    import random
    utils.set_seed(13)
    x = [random.random() for _ in range(3)]
    utils.set_seed(13)
    assert [random.random() for _ in range(3)] == x
