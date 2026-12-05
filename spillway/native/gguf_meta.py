"""Read a GGUF file's metadata (key/values, including the tokenizer arrays) without touching the tensor data."""
from __future__ import annotations

import struct
from pathlib import Path

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_NUMPY = {0: "u1", 1: "i1", 2: "<u2", 3: "<i2", 4: "<u4", 5: "<i4", 6: "<f4", 7: "u1", 10: "<u8", 11: "<i8", 12: "<f8"}


class Meta(dict):
    """dict of key -> value; arrays come back as lists (strings) or numpy arrays (numbers)."""

    path: str
    n_tensors: int
    tensors: dict

    @property
    def arch(self) -> str:
        return self.get("general.architecture", "")

    def a(self, key, default=None):
        return self.get(f"{self.arch}.{key}", default)


def read(path: str | Path, tensors: bool = True) -> Meta:
    import numpy as np
    m = Meta()
    m.path = str(path)
    with open(path, "rb") as f:
        data = f.read(64 << 20)
        pos = 0

        def need(n):
            nonlocal data
            if pos + n > len(data):
                data += f.read(max(n, 64 << 20))

        def u32():
            nonlocal pos
            need(4); v = struct.unpack_from("<I", data, pos)[0]; pos += 4; return v

        def u64():
            nonlocal pos
            need(8); v = struct.unpack_from("<Q", data, pos)[0]; pos += 8; return v

        def s():
            nonlocal pos
            n = u64(); need(n); v = data[pos:pos + n].decode("utf-8", errors="replace"); pos += n; return v

        def scalar(t):
            nonlocal pos
            fmt = _SCALAR[t]; sz = struct.calcsize(fmt); need(sz)
            v = struct.unpack_from(fmt, data, pos)[0]; pos += sz; return v

        if data[:4] != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        pos = 4
        version = u32()
        nt, nkv = u64(), u64()
        for _ in range(nkv):
            key = s()
            t = u32()
            if t == 8:
                m[key] = s()
            elif t == 9:
                et, n = u32(), u64()
                if et == 8:
                    m[key] = [s() for _ in range(n)]
                elif et in _NUMPY:
                    sz = np.dtype(_NUMPY[et]).itemsize * n
                    need(sz)
                    m[key] = np.frombuffer(data, dtype=_NUMPY[et], count=n, offset=pos).copy()
                    pos += sz
                else:
                    raise ValueError(f"nested arrays not supported ({key})")
            else:
                m[key] = scalar(t)
        m.n_tensors = nt
        m.tensors = {}
        if tensors:
            for _ in range(nt):
                name = s()
                nd = u32()
                dims = [u64() for _ in range(nd)]
                ty = u32()
                off = u64()
                m.tensors[name] = (ty, dims, off)
    m["_version"] = version
    return m
