"""Compare live partial inference schedules against complete Lite output."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from inkbatch import Engine, Surface
from inkbatch.progressive import Progressive

from .controls import Memo, setup
from .fetch import verify
from .run import CASES, labels, reference

# Optional CPU exports from the same pinned revision as Reader v3.
OPTIONAL = {
    "reader-v4": (
        47924009,
        "6115f45dee9c1242efe31b6716b3567b543864bcec5e6b3b68a24bf9dfa303d6",
    ),
    "argus-v3": (
        37705841,
        "2e019f695d6ad08b5b0e0c8106bce5dc675edb91375a3606f93c4f888d0abadb",
    ),
}


def complete_mask(boxes, unfinished):
    # Reconstruct a conservative mask from geometry alone (fixed benchmark tile).
    complete = np.ones((len(boxes), 128, 128), bool)
    for k, (y, b, x, r) in enumerate(boxes):
        for j, i in unfinished:
            if y < j + 256 and b > j and x < i + 256 and r > i:
                complete[
                    k, max(0, j - y) : j + 256 - y, max(0, i - x) : i + 256 - x
                ] = False
    return complete


def patches(a):
    # Do not join across disconnected ROIs or count partial squares.
    return a.reshape(len(a), 4, 32, 4, 32).transpose(0, 1, 3, 2, 4).reshape(-1, 1024)


def measure(data, tag, boxes, model_name, runner, backend, out):
    # Inputs include only the five publicly sparse keys verified by setup().
    base = data / tag

    def surface():
        return Surface(base / "surface", pool109=True, allow_missing=True)

    # Live run first, with no prediction cache or reference. Include scheduling
    # and stitching. Exclude model load, file output and evaluation.
    calls = 0

    def predict(batch):
        nonlocal calls
        calls += 1
        return runner.predict_probs(batch)

    start = perf_counter()
    live = Progressive(surface(), predict, boxes, pin_fill=True)
    total = len(live.order)
    split = total // 2
    half = live.advance(split)
    prior = np.stack(half.decisions())
    elapsed = perf_counter() - start
    if calls != split:
        raise AssertionError("unexpected preview call count")
    done = live.advance(total)
    final = np.stack(done.lower)
    seconds = perf_counter() - start
    if calls != total:
        raise AssertionError("repeated inference")
    np.testing.assert_array_equal(final, done.upper)
    # Same warm model and union of tiles, no intermediate preview.
    start = perf_counter()
    ordinary = Engine(runner.predict_probs)
    full = np.stack(ordinary.run(surface(), boxes))
    ordinary_seconds = perf_counter() - start
    if ordinary.stats.model_calls != total:
        raise AssertionError("different work for the ordinary batch")
    np.testing.assert_array_equal(full, final)
    # Independent upstream tiler. Memo is empty before the reference call.
    memo = Memo(runner)
    ref, _ = reference(memo, surface(), boxes, backend, False)
    np.testing.assert_array_equal(final, ref)
    truth = labels(base, boxes, "inklabels")
    valid = labels(base, boxes, "validation_mask")
    timing = dict(
        model=model_name,
        surface=tag,
        calls=split,
        total=total,
        preview_s=round(elapsed, 5),
        ordinary_full_s=round(ordinary_seconds, 5),
        finish_cumulative_s=round(seconds, 5),
    )
    print(timing, flush=True)
    rows = []
    eligible = patches(valid & truth).sum(1) >= 32
    panels = dict(final=final, valid=valid, truth=truth)
    for order in ("raster", "area", "weight"):
        # Replay all budgets on exactly the same tile scores, no timings here.
        run = Progressive(
            surface(), memo.predict_probs, boxes, order=order, pin_fill=True
        )
        previous = None
        for count in sorted({1, total // 4, split, 3 * total // 4, total}):
            b = run.advance(count)
            lo, hi = np.stack(b.lower), np.stack(b.upper)
            if np.any((lo > ref) | (hi < ref)):
                raise AssertionError("reference outside bounds")
            if previous is not None and (
                np.any(lo < previous[0]) or np.any(hi > previous[1])
            ):
                raise AssertionError("bounds widened")
            previous = (lo, hi)
            complete = complete_mask(boxes, run.order[count:])
            np.testing.assert_array_equal(complete, lo == hi)
            if count == split:
                panels[order + "_complete"] = complete
            for t in (0.3, 0.4, 0.5, 0.6, 0.7):
                d = np.stack(b.decisions(t))
                keep = d != 127
                pos = d == 255
                if np.any(keep & (pos != (ref >= np.float32(t)))):
                    raise AssertionError("early decision changed")
                if count == split and t == 0.5:
                    panels[order] = d
                    if order == "weight":
                        np.testing.assert_array_equal(prior, d)
                rows.append(
                    dict(
                        model=model_name,
                        surface=tag,
                        order=order,
                        calls=count,
                        total=total,
                        cutoff=t,
                        all_pixels=d.size,
                        decided=int(keep.sum()),
                        reversals=int((keep & (pos != (ref >= np.float32(t)))).sum()),
                        eligible_patches=int(eligible.sum()),
                        complete_patches=int(
                            (eligible & patches(complete).all(1)).sum()
                        ),
                        decided_patches=int((eligible & patches(keep).all(1)).sum()),
                        extra_errors=int(
                            (valid & keep & ~complete & (pos != truth)).sum()
                        ),
                        valid=int(valid.sum()),
                        full_support=int((valid & (lo == hi)).sum()),
                        retained=int((valid & keep).sum()),
                        errors=int((valid & keep & (pos != truth)).sum()),
                        positives=int((valid & pos).sum()),
                        labelled_positive=int((valid & pos & truth).sum()),
                        final_positives=int((valid & (ref >= np.float32(t))).sum()),
                        true_ink=int((valid & truth).sum()),
                    )
                )
    np.savez_compressed(out / (model_name + "-" + tag + ".npz"), **panels)
    return rows, timing


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--additional",
        type=Path,
        help="directory with verified Reader v4 and Argus v3 INT8 exports",
    )
    args = parser.parse_args()
    data, out = args.data, args.output
    primary, backend = setup(data)
    out.mkdir(parents=True, exist_ok=False)
    rows, times = [], []
    for name in ["reader-v3"] + (list(OPTIONAL) if args.additional else []):
        if name == "reader-v3":
            runner = primary
        else:
            path = args.additional / (name + "-int8.onnx")
            verify(path, *OPTIONAL[name])
            runner = backend.ONNXInkRunner(path, threads=3)
            runner.predict_probs(np.zeros((1, 1, 17, 256, 256), "f"))
        for tag, cfg in CASES.items():
            tests, time = measure(data, tag, cfg["boxes"], name, runner, backend, out)
            times.append(time)
            rows.extend(tests)
            write(out / "early.csv", rows)
            write(out / "time.csv", times)
    print(len(rows), "checks passed", flush=True)


if __name__ == "__main__":
    main()
