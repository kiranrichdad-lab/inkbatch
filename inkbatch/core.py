"""Batch parent-context ink inference with live regions and edit-aware reuse."""

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from numbers import Integral

import numpy as np


def _integer(v):
    if isinstance(v, bool) or not isinstance(v, Integral):
        raise ValueError("coordinates and sizes must be integers")
    return int(v)


def _starts(n, a, b, tile, stride):
    # Generate intersecting regular starts without enumerating the whole parent.
    last = max(0, n - tile)
    first = max(0, ((a - tile) // stride + 1) * stride)
    yield from range(first, min(last + 1, b), stride)
    if last % stride and last < b and last + tile > a:
        yield last


def plan(shape, regions, tile=256, stride=192):
    """Map each required parent tile to all of its consumers, in scan order."""
    h, w = map(_integer, shape)
    tile, stride = map(_integer, (tile, stride))
    if min(h, w, stride) < 1 or stride > tile:
        raise ValueError("positive shape and 1 <= stride <= tile required")
    boxes, visits = [], defaultdict(list)
    for k, box in enumerate(regions):
        y, b, x, r = map(_integer, box)
        if not (0 <= y < b <= h and 0 <= x < r <= w):
            raise ValueError(f"invalid region {k} for {(h, w)}")
        boxes.append((y, b, x, r))
        for j in _starts(h, y, b, tile, stride):
            for i in _starts(w, x, r, tile, stride):
                visits[j, i].append(k)
    return boxes, dict(sorted(visits.items()))


@dataclass
class Stats:
    separate_tiles: int = 0
    union_tiles: int = 0
    model_calls: int = 0
    hits: int = 0
    peak_live_regions: int = 0


class Engine:
    """A session owns one immutable predictor and a bounded prediction cache.

    The callable receives a normalized (1,1,D,T,T) float32 input and returns
    a probability array of shape (1,1,T,T). Do not mutate or swap the model.
    Use one engine per thread. Consume each run before starting the next.
    """

    def __init__(self, predict, *, tile=256, stride=192, cache_tiles=0):
        self.tile, self.stride = map(_integer, (tile, stride))
        self._capacity = _integer(cache_tiles)
        if self._capacity < 0 or not 1 <= self.stride <= self.tile:
            raise ValueError("bad geometry or capacity")
        self._predict = predict
        self._cache = OrderedDict()
        w = np.hanning(self.tile).astype("f")
        self._window = np.maximum(np.outer(w, w), 1e-3)
        self.stats = Stats()

    def clear(self):
        self._cache.clear()

    def _one(self, slab):
        _, h, w = slab.shape
        t = self.tile
        if h != t or w != t:
            slab = np.pad(slab, ((0, 0), (0, t - h), (0, t - w)))
        x = np.ascontiguousarray(slab, dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite input")
        if self._capacity:
            key = (x.shape, sha256(x).digest())
            if key in self._cache:
                self.stats.hits += 1
                self._cache.move_to_end(key)
                return self._cache[key]
        norm = (x - float(x.mean())) / max(float(x.std()), 1e-6)
        out = np.asarray(self._predict(norm[None, None]))
        self.stats.model_calls += 1
        if (
            out.shape != (1, 1, t, t)
            or not np.isfinite(out).all()
            or out.min() < 0
            or out.max() > 1
        ):
            raise ValueError("expected finite probabilities shaped 1,1,T,T")
        p = out[0, 0].astype("f", copy=True)
        if self._capacity:
            self._cache[key] = p
            if len(self._cache) > self._capacity:
                self._cache.popitem(last=False)
        return p

    def stream(self, volume, regions):
        """Yield (input index, probability map) on each region's last tile."""
        d, h, w = volume.shape
        if d < 1:
            raise ValueError("empty depth")
        t = self.tile
        boxes, visits = plan((h, w), regions, t, self.stride)

        def get(j, i):
            return self._tile(volume, j, i)

        yield from self._stitch(boxes, visits, get)

    def _tile(self, volume, j, i):
        d, h, w = volume.shape
        t = self.tile
        slab = volume[:, j : min(j + t, h), i : min(i + t, w)]
        if slab.shape != (d, min(t, h - j), min(t, w - i)):
            raise ValueError("surface returned a truncated slab")
        return self._one(slab)

    def _stitch(self, boxes, visits, get):
        t = self.tile
        last = {k: pos for pos, ids in visits.items() for k in ids}
        self.stats = Stats(sum(map(len, visits.values())), len(visits))
        live = {}
        for (j, i), ids in visits.items():
            p = get(j, i)
            for k in ids:
                y, b, x, r = boxes[k]
                if k not in live:
                    live[k] = np.zeros((2, b - y, r - x), "f")
                    self.stats.peak_live_regions = max(
                        self.stats.peak_live_regions, len(live)
                    )
                a, e = max(j, y), min(j + t, b)
                c, f = max(i, x), min(i + t, r)
                src = np.s_[a - j : e - j, c - i : f - i]
                dst = np.s_[a - y : e - y, c - x : f - x]
                acc, weight = live[k]
                win = self._window[src]
                acc[dst] += p[src] * win
                weight[dst] += win
                if last[k] == (j, i):
                    del live[k]
                    if not (weight > 0).all():
                        raise RuntimeError("uncovered output")
                    yield k, acc / weight

    def run(self, volume, regions):
        items = dict(self.stream(volume, regions))
        return [items[i] for i in range(len(items))]
