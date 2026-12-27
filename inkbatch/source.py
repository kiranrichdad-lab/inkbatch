"""Array adapters for local surface volumes, in depth/row/column order."""

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np


def slab109(a):
    """Centred four-slice box integration with equal half-weight endpoints."""
    if a.ndim != 3 or a.shape[0] != 109 or a.dtype != np.uint8:
        raise ValueError("pool109 requires a 109-plane uint8 surface")
    i = np.arange(-8, 9) * 4 + 54
    f = a.astype(np.float32)
    return np.rint(
        (0.5 * f[i - 2] + f[i - 1] + f[i] + f[i + 1] + 0.5 * f[i + 2]) / 4
    ).astype("u1")


class Surface:
    """Read only touched XY chunks of a local, uncompressed Zarr v2 surface.

    To use other Zarr encodings, pass a preprocessed ZYX array-like directly
    to Engine. Missing chunks are errors unless explicitly permitted.
    """

    def __init__(self, path, *, pool109=False, allow_missing=False, capacity=48):
        self.path = Path(path)
        self.header = (self.path / ".zarray").read_bytes()
        m = json.loads(self.header)
        d, h, w = m["shape"]
        z, self.cy, self.cx = m["chunks"]
        if (
            m["zarr_format"] != 2
            or m["order"] != "C"
            or m["compressor"]
            or m.get("filters")
            or m["dtype"] != "|u1"
            or m["fill_value"] != 0
            or min(d, h, w, z, self.cy, self.cx) < 1
            or d != z
        ):
            raise ValueError(
                "need full-depth, raw C order uint8 Zarr v2 with zero fill"
            )
        self.sep = m.get("dimension_separator", ".")
        if self.sep not in (".", "/"):
            raise ValueError("bad dimension separator")
        if pool109 and d != 109:
            raise ValueError("expected 109 source planes")
        self.shape = (17 if pool109 else d, h, w)
        self.pool109 = pool109
        self.depth = d
        self.allow_missing = allow_missing
        self.cache = OrderedDict()
        self.capacity = max(0, capacity)
        self.missing = set()
        self.loads = 0

    def clear(self):
        """Call after editing underlying files, before requesting more regions."""
        self.cache.clear()
        self.missing.clear()

    def chunk(self, j, i):
        key = self.sep.join(map(str, (0, j, i)))
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        try:
            a = np.fromfile(self.path / key, "u1").reshape(self.depth, self.cy, self.cx)
        except FileNotFoundError:
            if not self.allow_missing:
                raise
            self.missing.add(key)
            a = np.zeros((self.depth, self.cy, self.cx), "u1")
        self.loads += 1
        if self.pool109:
            a = slab109(a)
        if self.capacity:
            self.cache[key] = a
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        return a

    def __getitem__(self, selection):
        z, rows, cols = selection
        if rows.step not in (None, 1) or cols.step not in (None, 1):
            raise ValueError("only unit XY steps are supported")
        t, b, _ = rows.indices(self.shape[1])
        left, r, _ = cols.indices(self.shape[2])
        a = np.empty((self.shape[0], b - t, r - left), "u1")
        for j in range(t // self.cy, (b - 1) // self.cy + 1):
            y = j * self.cy
            u, v = max(y, t), min(y + self.cy, b)
            for i in range(left // self.cx, (r - 1) // self.cx + 1):
                x = i * self.cx
                m, n = max(x, left), min(x + self.cx, r)
                a[:, u - t : v - t, m - left : n - left] = self.chunk(j, i)[
                    :, u - y : v - y, m - x : n - x
                ]
        return a[z]
