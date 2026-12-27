"""Track exactly which prediction patches depend on a local Zarr chunk."""

from dataclasses import dataclass

import numpy as np

from .core import Engine, _integer, plan
from .source import Surface


def dependencies(src, j, i, tile):
    """Raw Zarr keys intersecting this input, including off-screen context."""
    _, h, w = src.shape
    for y in range(j // src.cy, (min(h, j + tile) - 1) // src.cy + 1):
        for x in range(i // src.cx, (min(w, i + tile) - 1) // src.cx + 1):
            yield src.sep.join(map(str, (0, y, x)))


def exposure(src, box, missing, *, tile=256, stride=192):
    """True wherever any contributing tile used at least one omitted chunk."""
    boxes, visits = plan(src.shape[1:], [box], tile, stride)
    y, b, x, r = boxes[0]
    mask = np.zeros((b - y, r - x), bool)
    for j, i in visits:
        if not missing.isdisjoint(dependencies(src, j, i, tile)):
            mask[max(0, j - y) : j + tile - y, max(0, i - x) : i + tile - x] = True
    return mask


@dataclass(frozen=True)
class Frame:
    scores: tuple
    exposed: tuple
    missing: tuple
    changed: tuple
    model_calls: int
    loads: int
    stat_checks: int


class Refresh:
    """Serial, fixed-ROI session for a local, quiescent, raw Zarr v2 array.

    Publish complete chunks atomically between calls. Ordinary local file
    identity/timestamps are used as hints. Use force=True on uncertain storage.
    Recreate after geometry, preprocessing or predictor changes.
    """

    def __init__(
        self, source, predict, regions, *, tile=256, stride=192, max_tiles=128
    ):
        if not isinstance(source, Surface):
            raise TypeError("requires a local Surface")
        self._src = source
        self._engine = Engine(predict, tile=tile, stride=stride)
        self._boxes, self._visits = plan(source.shape[1:], regions, tile, stride)
        if not self._boxes or len(self._visits) > _integer(max_tiles):
            raise ValueError("empty request or more tiles than max_tiles")
        self._deps = {
            pos: tuple(dependencies(source, *pos, tile)) for pos in self._visits
        }
        self._keys = sorted({key for deps in self._deps.values() for key in deps})
        self._preds = {}
        self._versions = None

    def _scan(self):
        src = self._src
        if (src.path / ".zarray").read_bytes() != src.header:
            raise RuntimeError("array metadata changed, reopen the surface")
        versions = {}
        for key in self._keys:
            try:
                s = (src.path / key).stat()
            except FileNotFoundError:
                if not src.allow_missing:
                    raise
                versions[key] = None
                continue
            versions[key] = (
                s.st_dev,
                s.st_ino,
                s.st_size,
                s.st_mtime_ns,
                s.st_ctime_ns,
            )
        return versions

    def refresh(self, *, force=False):
        """Return fresh score and exposure arrays. Failure invalidates reuse."""
        src, eng = self._src, self._engine
        old, previous = self._preds, self._versions
        self._preds, self._versions = {}, None
        versions = self._scan()
        dirty = {
            key
            for key, v in versions.items()
            if force or previous is None or previous[key] != v
        }
        missing = {key for key, v in versions.items() if v is None}
        src.clear()
        initial = src.loads
        fresh = {}

        def get(j, i):
            pos = (j, i)
            if pos not in old or not dirty.isdisjoint(self._deps[pos]):
                fresh[pos] = eng._tile(src, j, i)
            else:
                fresh[pos] = old[pos]
            return fresh[pos]

        out = dict(eng._stitch(self._boxes, self._visits, get))
        masks = tuple(
            exposure(src, b, missing, tile=eng.tile, stride=eng.stride)
            for b in self._boxes
        )
        if versions != self._scan():
            raise RuntimeError("surface changed mid-pass, retry from a stable snapshot")
        self._versions = versions
        self._preds = fresh
        return Frame(
            tuple(out[i] for i in range(len(out))),
            masks,
            tuple(sorted(missing)),
            tuple(sorted(dirty)),
            eng.stats.model_calls,
            src.loads - initial,
            2 * len(versions),
        )

    def bounds(self):
        """Skip all input tiles that depend on any absent chunk.

        Only complete tiles touch the predictor. A quiescent local source is
        required. No cached predictions or missing-data estimates are used.
        """
        src, eng = self._src, self._engine
        versions = self._scan()
        missing = {key for key, v in versions.items() if v is None}
        src.clear()
        initial = src.loads
        known = {
            pos: eng._tile(src, *pos)
            for pos, deps in self._deps.items()
            if missing.isdisjoint(deps)
        }
        if src.missing or versions != self._scan():
            raise RuntimeError("surface changed mid-pass, retry from a stable snapshot")

        def endpoint(value):
            fill = np.full((eng.tile, eng.tile), value, dtype="f")
            scores = dict(
                eng._stitch(
                    self._boxes, self._visits, lambda j, i: known.get((j, i), fill)
                )
            )
            return tuple(scores[i] for i in range(len(scores)))

        return Bounds(
            endpoint(0),
            endpoint(1),
            tuple(sorted(missing)),
            len(known),
            len(self._visits) - len(known),
            src.loads - initial,
        )


@dataclass(frozen=True)
class Bounds:
    lower: tuple
    upper: tuple
    missing: tuple
    model_calls: int
    skipped: int
    loads: int

    def decisions(self, cutoff=0.5):
        """0 for below cutoff, 255 for at/above, 127 for indeterminate."""
        t = np.float32(cutoff)
        if not 0 <= t <= 1:
            raise ValueError("cutoff must be in [0,1]")
        return tuple(
            np.where(low >= t, 255, np.where(high < t, 0, 127)).astype("u1")
            for low, high in zip(self.lower, self.upper, strict=True)
        )
