"""Read existing local flattened Zarr levels with VC Reader, for InkBatch."""

import ctypes as c
import os
from pathlib import Path

import numpy as np

from inkbatch import Surface
from inkbatch.source import slab109

_ERRORS = {
    -1: "VC Reader ABI mismatch",
    -2: "expected a single uint8 Zarr level",
    -3: "unsafe geometry",
    -4: "buffer shape mismatch",
    -5: "unexpected sampling result",
}


def library(path):
    lib = c.CDLL(str(Path(path).resolve(strict=True)))

    def bind(name, args, returns=c.c_int):
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = returns
        return fn

    V = c.c_void_p
    if not bind("ib_abi", [])():
        raise RuntimeError(_ERRORS[-1])
    bind("ib_open", [c.c_char_p, c.POINTER(c.c_int64), c.POINTER(V)])
    bind("ib_close", [V], None)
    bind("ib_error", [], c.c_char_p)
    bind(
        "ib_read",
        [V]
        + [c.c_int] * 5
        + [c.POINTER(c.c_float), c.c_size_t, c.POINTER(c.c_int8), c.c_size_t],
    )
    return lib


class NativeSurface(Surface):
    """An immutable single Zarr array, using an already built, trusted bridge.

    Consume inside a with statement. Never swap or edit the underlying chunks
    while reading. No pyramid fallback or external download. Default is strict.
    """

    def __init__(
        self, path, bridge, *, pool109=False, allow_missing=False, capacity=48
    ):
        super().__init__(
            Path(path).resolve(strict=True),
            pool109=pool109,
            allow_missing=allow_missing,
            capacity=capacity,
        )
        if (
            self.shape[0] != 17
            or max(self.cy, self.cx) > 512
            or max(self.shape) > 2**24
        ):
            raise ValueError(
                "need 17 usable planes, XY chunk edges <=512 and dimensions <=2^24"
            )
        self._lib = library(bridge)
        self._handle = c.c_void_p()
        self._active = False
        self.native_reads = 0
        self.native_samples = 0

    def _check(self, code):
        if code < 0:
            raise RuntimeError(_ERRORS[code])
        if code:
            raise RuntimeError(self._lib.ib_error().decode("utf8", "replace"))

    def __enter__(self):
        if self._active:
            raise RuntimeError("surface already open")
        self._active = True
        return self

    def _ensure_open(self):
        if not self._active:
            raise RuntimeError("use NativeSurface inside a with statement")
        if self._handle.value:
            return
        info = (c.c_int64 * 6)()
        self._check(
            self._lib.ib_open(os.fsencode(self.path), info, c.byref(self._handle))
        )
        if tuple(info) != (self.depth, *self.shape[1:], self.depth, self.cy, self.cx):
            self.clear()
            raise RuntimeError("metadata disagree")

    def clear(self):
        super().clear()
        if self._handle.value:
            self._lib.ib_close(self._handle)
            self._handle = c.c_void_p()

    def __exit__(self, *exc):
        self.clear()
        self._active = False

    def _read(self, y, x, h, w):
        self._ensure_open()
        a = np.full((self.depth, h, w), np.nan, dtype="f")
        levels = np.full((h, w), -2, dtype="i1")
        self._check(
            self._lib.ib_read(
                self._handle,
                x,
                y,
                w,
                h,
                self.depth,
                a.ctypes.data_as(c.POINTER(c.c_float)),
                a.size,
                levels.ctypes.data_as(c.POINTER(c.c_int8)),
                levels.size,
            )
        )
        if np.any(levels != 0) or not np.isfinite(a).all():
            raise ValueError("missing coverage in VC Reader")
        u = a.astype("u1")
        if not np.array_equal(a, u):
            raise ValueError("non-byte samples from native reader")
        self.native_reads += 1
        self.native_samples += a.size
        return u

    def chunk(self, j, i):
        if not self._active:
            raise RuntimeError("closed surface")
        _, height, width = self.shape
        y, x = j * self.cy, i * self.cx
        if not 0 <= y < height or not 0 <= x < width:
            raise IndexError("outside surface")
        key = self.sep.join(map(str, (0, j, i)))
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        try:
            size = (self.path / key).stat().st_size
        except FileNotFoundError:
            if not self.allow_missing:
                raise
            self.missing.add(key)
            a = np.zeros((17, self.cy, self.cx), "u1")
        else:
            if size != self.depth * self.cy * self.cx:
                raise ValueError("unexpected byte count for " + key)
            h, w = min(self.cy, height - y), min(self.cx, width - x)
            raw = self._read(y, x, h, w)
            a = slab109(raw) if self.pool109 else raw
            if (h, w) != (self.cy, self.cx):
                a = np.pad(a, ((0, 0), (0, self.cy - h), (0, self.cx - w)))
        self.loads += 1
        if self.capacity:
            self.cache[key] = a
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        return a
