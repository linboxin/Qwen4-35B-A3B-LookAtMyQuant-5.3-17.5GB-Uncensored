"""Minimal reader for a llama.cpp LoRA adapter in GGUF (v2/v3). Only numpy is needed."""
from __future__ import annotations

import struct

import numpy as np

_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_DTYPES = {0: np.float32, 1: np.float16}


def read_gguf(path):
    """Return (metadata dict, {name: (shape, dtype, offset)}, memmap of the file). Shapes are numpy order (rows first)."""
    data = np.memmap(path, dtype=np.uint8, mode="r")
    pos = 0

    def take(fmt):
        nonlocal pos
        size = struct.calcsize(fmt)
        value = struct.unpack_from(fmt, data, pos)[0]
        pos += size
        return value

    def string():
        nonlocal pos
        n = take("<Q")
        s = bytes(data[pos:pos + n]).decode("utf-8", "replace")
        pos += n
        return s

    def value(kind):
        if kind in _SCALARS:
            return take(_SCALARS[kind])
        if kind == 8:
            return string()
        if kind == 9:
            elem = take("<I")
            count = take("<Q")
            return [value(elem) for _ in range(count)]
        raise ValueError(f"unknown GGUF value type {kind}")

    if bytes(data[:4]) != b"GGUF":
        raise ValueError("not a GGUF file")
    pos = 4
    version = take("<I")
    n_tensors = take("<Q")
    n_kv = take("<Q")
    meta = {"_version": version}
    for _ in range(n_kv):
        key = string()
        meta[key] = value(take("<I"))
    infos = []
    for _ in range(n_tensors):
        name = string()
        nd = take("<I")
        dims = [take("<Q") for _ in range(nd)]
        kind = take("<I")
        off = take("<Q")
        infos.append((name, tuple(reversed(dims)), kind, off))
    align = int(meta.get("general.alignment", 32))
    base = (pos + align - 1) // align * align
    tensors = {}
    for name, shape, kind, off in infos:
        if kind not in _DTYPES:
            raise ValueError(f"{name}: unsupported tensor type {kind}")
        tensors[name] = (shape, _DTYPES[kind], base + off)
    return meta, tensors, data


def tensor(data, entry):
    shape, dtype, off = entry
    count = int(np.prod(shape))
    return np.frombuffer(data, dtype=dtype, count=count, offset=off).reshape(shape)
