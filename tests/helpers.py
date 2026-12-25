"""Shared test helpers."""
from __future__ import annotations

import pickle
import struct


def _header(descr: str = "|O", shape=(1, 3)) -> bytes:
    text = ("{'descr': %r, 'fortran_order': False, 'shape': %r, }" % (descr, shape)).encode("latin1")
    text += b" " * ((64 - (10 + len(text) + 1) % 64) % 64) + b"\n"
    return text


def write_npy_bytes(path, payload: bytes, descr: str = "|O", shape=(1, 3)) -> None:
    """Write a v1.0 .npy file with the given raw payload."""
    header = _header(descr, shape)
    with open(path, "wb") as f:
        f.write(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header)
        f.write(payload)


def write_object_npy(path, obj_array) -> None:
    """Write an object array exactly like the dataset's files (pickle protocol 2)."""
    write_npy_bytes(path, pickle.dumps(obj_array, protocol=2), shape=obj_array.shape)
