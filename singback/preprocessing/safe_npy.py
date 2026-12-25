"""Safe loader for the dataset's pickled .npy files.

The Yu et al. files are NumPy v1 files whose payload is a Python pickle. NumPy's own
loader with pickling switched on would run any code hidden in such a file, so it is
never used in this project. Everything that reads these files goes through
``load_npy_safe`` below, which only lets the pickle name a short list of harmless globals.
"""
from __future__ import annotations

import ast
import importlib
import pickle
import struct
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

_MAGIC = b"\x93NUMPY"

# The only globals the dataset's pickles reference (found by a static scan of the real
# files), plus the NumPy 2 spelling of _reconstruct.
ALLOWED_GLOBALS: frozenset[tuple[str, str]] = frozenset({
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("_codecs", "encode"),
})

_MULTIARRAY_MODULES = ("numpy.core.multiarray", "numpy._core.multiarray")


def _multiarray():
    """Return numpy's multiarray module under whichever name this NumPy version has."""
    with warnings.catch_warnings():
        # NumPy 2 keeps a numpy.core stub that warns; try the new name first and
        # never let a deprecation warning turn into an error.
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            return importlib.import_module("numpy._core.multiarray")
        except ImportError:
            return importlib.import_module("numpy.core.multiarray")


class _SafeUnpickler(pickle.Unpickler):
    """Unpickler that refuses every global outside ALLOWED_GLOBALS."""

    def find_class(self, module: str, name: str):
        if (module, name) not in ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"blocked global {module}.{name}")
        if module in _MULTIARRAY_MODULES:
            return getattr(_multiarray(), name)
        return super().find_class(module, name)


def _read_header(f) -> dict:
    """Read and check the .npy header; leave the file positioned at the payload."""
    if f.read(6) != _MAGIC:
        raise ValueError("not a .npy file (wrong magic bytes)")
    version = f.read(2)
    if len(version) != 2:
        raise ValueError("truncated .npy file")
    major = version[0]
    if major == 1:
        len_bytes, fmt = f.read(2), "<H"
    elif major in (2, 3):
        len_bytes, fmt = f.read(4), "<I"
    else:
        raise ValueError(f"unsupported .npy version {major}")
    if len(len_bytes) != struct.calcsize(fmt):
        raise ValueError("truncated .npy file")
    (header_len,) = struct.unpack(fmt, len_bytes)
    raw = f.read(header_len)
    if len(raw) != header_len:
        raise ValueError("truncated .npy header")
    try:
        header = ast.literal_eval(raw.decode("latin1"))
    except (ValueError, SyntaxError) as err:
        raise ValueError(f"unreadable .npy header: {err}") from err
    if not isinstance(header, dict) or "descr" not in header:
        raise ValueError("unreadable .npy header: no 'descr' entry")
    return header


def load_npy_safe(path: str | Path) -> np.ndarray:
    """Load an object-dtype .npy file with a whitelist unpickler.

    Raises ValueError if the magic bytes are wrong or descr is not '|O'.
    Raises pickle.UnpicklingError if the pickle references any global outside ALLOWED_GLOBALS.
    """
    with open(path, "rb") as f:
        header = _read_header(f)
        if header["descr"] != "|O":
            raise ValueError(f"expected an object array (descr '|O'), got {header['descr']!r}")
        # encoding="latin1": the files were written by Python 2, where text is bytes.
        return _SafeUnpickler(f, encoding="latin1").load()
