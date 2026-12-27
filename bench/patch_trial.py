"""Reproduce the patch-order and focus experiments on the three pinned surfaces."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from inkbatch import Surface
from inkbatch.progressive import Progressive

from .controls import setup
from .early import OPTIONAL, write
from .fetch import verify
from .run import CASES, labels

ORDERS = ("weight", "area", "patch")
CUTS = (0.30, 0.40, 0.50, 0.60, 0.70)


def split(a, n=32):
    k = 128 // n
    return a.reshape(len(a), k, n, k, n).transpose(0, 1, 3, 2, 4).reshape(-1, n * n)


def measure(root, tag, runner, model, baseline, out):
    base = root / tag
    boxes = CASES[tag]["boxes"]

    def session(order, predict=None):
        src = Surface(base / "surface", pool109=True, allow_missing=True)
        return Progressive(src, predict, boxes, order=order, pin_fill=True)

    calls = 0

    def pred(x):
        nonlocal calls
        calls += 1
        return runner.predict_probs(x)

    # Live first. No labels, cached scores or access to reference.
    start = perf_counter()
    live = session("patch", pred)
    total = len(live.order)
    mid, quarter = total // 2, total // 4
    half = np.stack(live.advance(mid).decisions())
    elapsed = perf_counter() - start
    assert calls == mid
    done = live.advance(total)
    seconds = perf_counter() - start
    assert calls == total and len(live._pred) == total and len(set(live.order)) == total
    final = np.stack(done.lower)
    np.testing.assert_array_equal(final, done.upper)
    stem = model + "-" + tag
    ref = np.load(baseline / (stem + ".npz"))
    np.testing.assert_array_equal(final, ref["final"])

    # Re-execute scheduling and stitching with a lookup for the current tile only.
    def replay(order):
        run = session(order)

        def lookup(src, j, i):
            return live._pred[j, i]

        return run, patch.object(run._session._engine, "_tile", lookup)

    schedules = {}
    frames = {}
    for order in ORDERS:
        run, cache = replay(order)
        tick = np.zeros(final.shape, "u1")
        old_lo, old_hi = None, None
        with cache:
            for count in range(1, total + 1):
                prefix = run.order[: count - 1]
                b = run.advance(count)
                assert prefix == run.order[: count - 1] and len(run._pred) == count
                lo, hi = np.stack(b.lower), np.stack(b.upper)
                assert not np.any((lo > final) | (hi < final))
                if count > 1:
                    assert not np.any((lo < old_lo) | (hi > old_hi))
                old_lo, old_hi = lo, hi
                for cutoff in CUTS:
                    t = np.float32(cutoff)
                    known = (lo >= t) | (hi < t)
                    assert not np.any(known & ((lo >= t) != (final >= t)))
                d = np.stack(b.decisions())
                known = d != 127
                assert not np.any(known & ((d == 255) != (final >= 0.5)))
                tick[(tick == 0) & known] = count
                if count == mid:
                    np.testing.assert_array_equal(
                        d, half if order == "patch" else ref[order]
                    )
            assert tick.min() > 0
            np.testing.assert_array_equal(lo, final)
            if order == "patch":
                assert run.order == live.order
        schedules[order] = run.order
        frames[order] = tick
    # Evaluate every ROI choice after the same quarter prefix. Restore the same
    # prefix before each trial, with no selection by label.
    focus = []
    # Only neighbourhoods in their measured positions, with code 3 for unrequested space.
    views = np.full((len(boxes), 384, 384), 3, dtype="u1")
    for k in range(len(boxes)):
        run, cache = replay("patch")
        with cache:
            first = run.advance(quarter)
            assert run.order[:quarter] == live.order[:quarter]
            n = run.prioritize(k)
            b = run.advance(quarter + n)
            assert b.model_calls == quarter + n
            np.testing.assert_array_equal(b.lower[k], final[k])
            np.testing.assert_array_equal(b.upper[k], final[k])
            assert not np.any((np.stack(b.lower) > final) | (np.stack(b.upper) < final))
            center_y, _, center_x, _ = boxes[k]
            maps = b.decisions()
            for j, (y, _, x, _) in enumerate(boxes):
                dy, dx = y - center_y + 128, x - center_x + 128
                if 0 <= dy <= 256 and 0 <= dx <= 256:
                    d = maps[j]
                    assert not np.any((d != 127) & ((d == 255) != (final[j] >= 0.5)))
                    views[k, dy : dy + 128, dx : dx + 128] = np.where(
                        d == 127, 2, d == 255
                    )
            np.testing.assert_array_equal(views[k, 128:256, 128:256], final[k] >= 0.5)
            rest = run.advance(total)
            assert len(run._pred) == total
            np.testing.assert_array_equal(np.stack(rest.lower), final)
            np.testing.assert_array_equal(np.stack(rest.upper), final)
            auto = int(frames["patch"][k].max())
            focus.append(
                dict(
                    surface=tag,
                    model=model,
                    region=k,
                    row=boxes[k][0],
                    column=boxes[k][2],
                    start=quarter,
                    decision_auto=max(0, auto - quarter),
                    score_auto=max(
                        0,
                        max(
                            live.order.index(key) + 1
                            for key, ids in live._session._visits.items()
                            if k in ids
                        )
                        - quarter,
                    ),
                    focus_calls=n,
                    prior_done=int((first.decisions()[k] != 127).all()),
                )
            )
    # First use of validation masks and labels in this trial.
    ink = labels(base, boxes, "inklabels")
    valid = labels(base, boxes, "validation_mask")
    positive = ink & valid
    eligible = split(positive).sum(1) >= 32
    eligible64 = split(positive, 64).sum(1) >= 128
    binary = final >= np.float32(0.5)
    rows = []
    for order, tick in frames.items():
        finish = split(tick).max(1)
        larger = split(tick, 64).max(1)
        whole = tick.max((1, 2))
        for count in range(1, total + 1):
            seen = (tick <= count) & valid
            rows.append(
                dict(
                    model=model,
                    surface=tag,
                    order=order,
                    calls=count,
                    total=total,
                    eligible=int(eligible.sum()),
                    complete=int(((finish <= count) & eligible).sum()),
                    all_complete=int((finish <= count).sum()),
                    all_patches=len(finish),
                    large_eligible=int(eligible64.sum()),
                    large_complete=int(((larger <= count) & eligible64).sum()),
                    regions=len(boxes),
                    regions_complete=int((whole <= count).sum()),
                    valid=int(valid.sum()),
                    covered=int(seen.sum()),
                    errors=int(((binary != ink) & seen).sum()),
                    tp=int((seen & binary & ink).sum()),
                    fp=int((seen & binary & ~ink).sum()),
                    fn=int((seen & ~binary & ink).sum()),
                    positive=int(positive.sum()),
                    reversals=0,
                )
            )
    np.savez_compressed(
        out / (stem + ".npz"),
        **frames,
        final=binary,
        valid=valid,
        truth=ink,
        focused=views,
    )
    (out / (stem + ".json")).write_text(json.dumps(schedules))
    time = dict(
        model=model,
        surface=tag,
        preview=mid,
        all_calls=total,
        preview_s=round(elapsed, 4),
        finish_s=round(seconds, 4),
    )
    print(
        time,
        [
            (r["order"], r["calls"], r["complete"])
            for r in rows
            if r["calls"] in (quarter, mid)
        ],
        flush=True,
    )
    return rows, focus, time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "baseline", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--additional", type=Path)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions to verify this experiment")
    runner, backend = setup(a.data)
    a.output.mkdir(parents=True, exist_ok=False)
    rows = []
    focus = []
    times = []
    for name in ["reader-v3"] + (list(OPTIONAL) if a.additional else []):
        if name != "reader-v3":
            path = a.additional / (name + "-int8.onnx")
            verify(path, *OPTIONAL[name])
            runner = backend.ONNXInkRunner(path, threads=3)
            runner.predict_probs(np.zeros((1, 1, 17, 256, 256), "f"))
        for tag in CASES:
            tests, targets, time = measure(
                a.data, tag, runner, name, a.baseline, a.output
            )
            rows.extend(tests)
            focus.extend(targets)
            times.append(time)
            for fn, items in [
                ("patches", rows),
                ("focus", focus),
                ("patch_timing", times),
            ]:
                write(a.output / (fn + ".csv"), items)
    print(
        len(rows),
        "prefixes,",
        len(rows) * len(CUTS),
        "cutoff checks,",
        len(focus),
        "focus trials passed",
    )


if __name__ == "__main__":
    main()
