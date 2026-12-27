"""Review bounded predictions before all model calls finish, on a fixed Zarr snapshot."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .core import _integer
from .patch import PatchQueue
from .refresh import Bounds, Refresh
from .source import Surface


def _schedule(session, order):
    """Rank tiles by their total share of requested output. No labels or scores."""
    visits, boxes, engine = session._visits, session._boxes, session._engine
    if order == "raster":
        return tuple(visits)
    if order not in ("weight", "area"):
        raise ValueError("order must be weight, area, raster or patch")
    by_box = [[] for _ in boxes]
    totals = dict.fromkeys(visits, 0.0)
    for (j, i), ids in visits.items():
        for k in ids:
            by_box[k].append((j, i))
    for (y, b, x, r), tiles in zip(boxes, by_box, strict=True):
        weights = np.zeros((b - y, r - x), "f")
        pieces = []
        for j, i in tiles:
            top, end = max(j, y), min(j + engine.tile, b)
            left, right = max(i, x), min(i + engine.tile, r)
            dest = np.s_[top - y : end - y, left - x : right - x]
            window = engine._window[top - j : end - j, left - i : right - i]
            weights[dest] += window
            pieces.append(((j, i), dest, window))
        for key, dest, window in pieces:
            totals[key] += (
                float((window / weights[dest]).sum(dtype=np.float64))
                if order == "weight"
                else window.size
            )
    return tuple(sorted(visits, key=lambda key: (-totals[key], key)))


class Progressive:
    """Fixed input, fixed predictor, increasing budgets. One instance per thread.

    Strict input by default. Allowing fill pins absent keys to Zarr's published
    value until the end of this session. Use Refresh.bounds for uncertain files.
    """

    def __init__(
        self,
        source,
        predict,
        regions,
        *,
        tile=256,
        stride=192,
        max_tiles=128,
        order="weight",
        pin_fill=False,
    ):
        if source.allow_missing and not pin_fill:
            raise ValueError("use a strict Surface or explicitly pin published fill")
        self._session = Refresh(
            source, predict, regions, tile=tile, stride=stride, max_tiles=max_tiles
        )
        self._queue = None
        if order == "patch":
            self._queue = PatchQueue(
                self._session._boxes, self._session._visits, self._session._engine.tile
            )
            self.order = tuple(sorted(self._session._visits, key=self._queue.rank))
        else:
            self.order = _schedule(self._session, order)
        self._focus = set()
        self._base = {p: i for i, p in enumerate(self.order)}
        self._versions = self._session._scan()
        self._missing = tuple(k for k, v in self._versions.items() if v is None)
        self._pred = {}
        self._failed = False
        source.clear()
        self._loads = source.loads

    def _verify(self):
        if self._session._scan() != self._versions:
            raise RuntimeError(
                "surface changed, discard previews and reopen the session"
            )

    def prioritize(self, region):
        """Finish a selected ROI first. Return a sufficient *additional* call count.

        Selecting another ROI replaces the focus. None restores normal priority.
        Any existing tile is reused. Only the uncomputed suffix may change.
        """
        if self._failed:
            raise RuntimeError("discard interrupted session")
        if region is not None and not 0 <= _integer(region) < len(self._session._boxes):
            raise ValueError("unknown region index")
        self._focus = {
            p
            for p, ids in self._session._visits.items()
            if region in ids and p not in self._pred
        }
        self._rerank()
        return len(self._focus)

    def _rerank(self):
        n = len(self._pred)

        def rank(pos):
            # Base rank is fixed for static policies, recomputed for patch.
            other = (
                self._queue.rank(pos) if self._queue is not None else self._base[pos]
            )
            return (pos not in self._focus, other)

        self.order = self.order[:n] + tuple(sorted(self.order[n:], key=rank))

    def advance(self, calls):
        """Evaluate up to this cumulative call count, then return fresh bounds."""
        calls = _integer(calls)
        if not len(self._pred) <= calls <= len(self.order):
            raise ValueError("budget must be monotone and within the schedule")
        if self._failed:
            raise RuntimeError("discard interrupted session")
        self._failed = True
        s = self._session
        engine = s._engine
        self._verify()
        while len(self._pred) < calls:
            pos = self.order[len(self._pred)]
            self._pred[pos] = engine._tile(s._src, *pos)
            self._focus.discard(pos)
            if self._queue is not None:
                self._queue.observe(pos, self._pred[pos])
                self._rerank()
        self._verify()

        def endpoint(value):
            unknown = np.full((engine.tile, engine.tile), value, "f")
            outputs = dict(
                engine._stitch(
                    s._boxes, s._visits, lambda j, i: self._pred.get((j, i), unknown)
                )
            )
            return tuple(outputs[i] for i in range(len(outputs)))

        result = Bounds(
            endpoint(0),
            endpoint(1),
            self._missing,
            len(self._pred),
            len(self.order) - len(self._pred),
            s._src.loads - self._loads,
        )
        self._failed = False
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("regions", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pool109", action="store_true")
    p.add_argument(
        "--pin-fill", action="store_true", help="only for known Zarr sparse zero fill"
    )
    p.add_argument(
        "--order", choices=["weight", "area", "raster", "patch"], default="weight"
    )
    p.add_argument(
        "--focus", type=int, help="zero-based requested region to complete first"
    )
    p.add_argument("--calls", type=int, help="preview budget, default half rounded up")
    p.add_argument(
        "--finish",
        action="store_true",
        help="resume in memory and save final scores too",
    )
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    if args.threads < 1:
        p.error("threads must be positive")
    from .__main__ import load_model

    src = Surface(args.source, pool109=args.pool109, allow_missing=args.pin_fill)
    if src.shape[0] != 17:
        p.error("expected 17 usable planes")
    boxes = json.loads(args.regions.read_text())
    if not isinstance(boxes, list) or not boxes:
        p.error("provide a nonempty rectangle list")
    run = Progressive(
        src,
        load_model(args.model, args.threads),
        boxes,
        pin_fill=args.pin_fill,
        order=args.order,
    )
    total = len(run.order)
    if args.focus is not None and not 0 <= args.focus < len(boxes):
        p.error("--focus must be a zero-based region index")
    default_budget = (
        run.prioritize(args.focus) if args.focus is not None else (total + 1) // 2
    )
    n = default_budget if args.calls is None else args.calls
    if not 1 <= n <= total:
        p.error(f"calls must be in [1,{total}]")
    args.out.mkdir(parents=True, exist_ok=False)
    record = dict(
        model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        order=args.order,
        focus=args.focus,
        regions=boxes,
        shape=src.shape,
        pin_fill=args.pin_fill,
        pool109=args.pool109,
        cutoff=0.5,
        codes={"0": "below", "127": "pending", "255": "at_or_above"},
    )
    for count in [n, total] if args.finish and n < total else [n]:
        result = run.advance(count)
        target = args.out / ("final" if count == total else "preview")
        target.mkdir()
        pending = 0
        for k, (lo, hi, decision) in enumerate(
            zip(result.lower, result.upper, result.decisions(), strict=True)
        ):
            name = f"region-{k:04d}"
            Image.fromarray(decision).save(target / (name + ".tif"))
            np.savez_compressed(target / (name + ".npz"), lower=lo, upper=hi)
            pending += int((decision == 127).sum())
        stats = dict(
            cumulative_calls=count,
            total=total,
            pending=pending,
            missing=result.missing,
            schedule=run.order,
            executed=run.order[:count],
            tentative=run.order[count:],
        )
        (target / "receipt.json").write_text(
            json.dumps({**record, **stats}, indent=2) + "\n"
        )
        print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
