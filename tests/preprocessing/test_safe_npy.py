"""Tests for singback.preprocessing.safe_npy."""
from __future__ import annotations

import pickle
import struct
from pathlib import Path

import numpy as np
import pytest

from singback.preprocessing import safe_npy
from singback.preprocessing.safe_npy import ALLOWED_GLOBALS, load_npy_safe
from tests.helpers import write_npy_bytes, write_object_npy


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _sample_array() -> np.ndarray:
    a = np.empty((1, 3), dtype=object)
    a[0, 0] = [[0.0, 1.0]]
    a[0, 1] = [[60.0, 1.0, 0.0]]
    a[0, 2] = ["la"]
    return a


class Evil:
    """Pickling this makes the pickle call os.system when it is loaded."""

    def __reduce__(self):
        import os
        return (os.system, ("echo PWNED > pwned.txt",))


class EvilEval:
    def __reduce__(self):
        return (eval, ("__import__('os').system('echo PWNED > pwned.txt')",))


# --------------------------------------------------------------------------- #
# Loading benign files
# --------------------------------------------------------------------------- #
def test_benign_round_trip(tmp_path):
    path = tmp_path / "a.npy"
    write_object_npy(path, _sample_array())
    out = load_npy_safe(path)
    assert out.shape == (1, 3)
    assert out.dtype == object
    assert out[0][2] == ["la"]
    assert out[0][1][0] == [60.0, 1.0, 0.0]
    assert out[0][0] == [[0.0, 1.0]]


def test_path_can_be_a_string(tmp_path):
    path = tmp_path / "a.npy"
    write_object_npy(path, _sample_array())
    assert load_npy_safe(str(path)).shape == (1, 3)


def test_four_column_array(tmp_path):
    a = np.empty((1, 4), dtype=object)
    for i in range(4):
        a[0, i] = [[float(i)]]
    path = tmp_path / "b.npy"
    write_object_npy(path, a)
    assert load_npy_safe(path).shape == (1, 4)


def test_bytes_elements_use_the_allowed_codecs_global(tmp_path):
    a = _sample_array()
    a[0, 2] = [b"la"]
    payload = pickle.dumps(a, protocol=2)
    assert b"_codecs" in payload  # protocol 2 stores bytes via _codecs.encode
    path = tmp_path / "c.npy"
    write_npy_bytes(path, payload)
    assert load_npy_safe(path)[0][2] == [b"la"]


@pytest.mark.parametrize("spelling", ["numpy.core.multiarray", "numpy._core.multiarray"])
def test_both_numpy_module_spellings_load(tmp_path, spelling):
    payload = pickle.dumps(_sample_array(), protocol=2)
    # Force one spelling whatever NumPy version wrote it (GLOBAL opcodes are newline-terminated text).
    payload = payload.replace(b"numpy._core.multiarray", b"numpy.core.multiarray")
    payload = payload.replace(b"numpy.core.multiarray", spelling.encode())
    assert spelling.encode() in payload
    path = tmp_path / "d.npy"
    write_npy_bytes(path, payload)
    out = load_npy_safe(path)
    assert out.shape == (1, 3) and out[0][2] == ["la"]


def test_python2_style_strings_decode_as_latin1(tmp_path):
    # Hand-written protocol-2 pickle of a list holding one Python 2 'str' (SHORT_BINSTRING).
    payload = b"\x80\x02]q\x00U\x03la\xe9q\x01a."
    path = tmp_path / "e.npy"
    write_npy_bytes(path, payload)
    assert load_npy_safe(path) == ["la\xe9"]


def test_allowed_globals_match_the_card():
    assert ("numpy.core.multiarray", "_reconstruct") in ALLOWED_GLOBALS
    assert ("numpy._core.multiarray", "_reconstruct") in ALLOWED_GLOBALS
    assert ("numpy", "ndarray") in ALLOWED_GLOBALS
    assert ("numpy", "dtype") in ALLOWED_GLOBALS
    assert ("_codecs", "encode") in ALLOWED_GLOBALS
    assert len(ALLOWED_GLOBALS) == 5


# --------------------------------------------------------------------------- #
# Blocking bad files
# --------------------------------------------------------------------------- #
def test_malicious_pickle_is_blocked_and_has_no_side_effect(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "evil.npy"
    write_npy_bytes(path, pickle.dumps(Evil(), protocol=2))
    with pytest.raises(pickle.UnpicklingError, match="blocked global"):
        load_npy_safe(path)
    assert not (tmp_path / "pwned.txt").exists()


def test_eval_payload_is_blocked_and_has_no_side_effect(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "evil2.npy"
    write_npy_bytes(path, pickle.dumps(EvilEval(), protocol=2))
    with pytest.raises(pickle.UnpicklingError, match="blocked global"):
        load_npy_safe(path)
    assert not (tmp_path / "pwned.txt").exists()


def test_wrong_magic_bytes_raise_value_error(tmp_path):
    path = tmp_path / "bad.npy"
    path.write_bytes(b"NOTNPY" + b"\x00" * 100)
    with pytest.raises(ValueError):
        load_npy_safe(path)


def test_empty_file_raises_value_error(tmp_path):
    path = tmp_path / "empty.npy"
    path.write_bytes(b"")
    with pytest.raises(ValueError):
        load_npy_safe(path)


def test_non_object_descr_raises_value_error(tmp_path):
    path = tmp_path / "float.npy"
    write_npy_bytes(path, b"\x00" * 24, descr="<f8", shape=(3,))
    with pytest.raises(ValueError, match="descr"):
        load_npy_safe(path)


def test_garbled_header_raises_value_error(tmp_path):
    path = tmp_path / "garbled.npy"
    junk = b"this is not a dict literal"
    path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(junk)) + junk)
    with pytest.raises(ValueError):
        load_npy_safe(path)


def test_module_never_uses_the_numpy_pickle_loader():
    source = Path(safe_npy.__file__).read_text(encoding="utf-8")
    assert "allow_pickle" not in source
    assert "np.load" not in source and "numpy.load" not in source


# --------------------------------------------------------------------------- #
# Real data (skipped when the dataset has not been downloaded)
# --------------------------------------------------------------------------- #
@pytest.mark.realdata
def test_real_file_loads_with_expected_shape():
    from singback.config import load_config, yu_dir

    folder = yu_dir(load_config()) / "Sentence_Parsing"
    if not folder.is_dir():
        pytest.skip("data/raw/yu2021 not downloaded (run python -m singback.preprocessing.setup_data)")
    first = sorted(folder.glob("*.npy"))[0]
    out = load_npy_safe(first)
    assert out.shape == (1, 3)
