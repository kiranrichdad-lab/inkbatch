"""Run from an InkBatch source checkout with the public data staged locally."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from inkbatch_vcr import NativeSurface

from bench.early import OPTIONAL
from bench.fetch import check, verify
from bench.run import CASES, labels
from inkbatch import Refresh, Surface, plan
from inkbatch.__main__ import load_model
from inkbatch.progressive import Progressive
from inkbatch.refresh import dependencies


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def same(a, b):
    np.testing.assert_array_equal(a, b)
    if digest(a) != digest(b):
        raise AssertionError("different bytes")


def check_input(path, boxes, bridge):
    raw = Surface(path, pool109=True, allow_missing=True)
    _, visits = plan(raw.shape[1:], boxes)
    keys = sorted({k for pos in visits for k in dependencies(raw, *pos, 256)})
    absent = []
    with NativeSurface(path, bridge, pool109=True, allow_missing=True) as native:
        for key in keys:
            p = path / key
            _, iy, ix = map(int, key.split(raw.sep))
            y, x = iy * raw.cy, ix * raw.cx
            h, w = min(raw.cy, raw.shape[1] - y), min(raw.cx, raw.shape[2] - x)
            if not p.exists():
                absent.append(key)
                continue
            original = np.fromfile(p, dtype="u1").reshape(109, raw.cy, raw.cx)
            same(native._read(y, x, h, w), original[:, :h, :w])
        samples = native.native_samples
        for j, i in visits:
            crop = np.s_[:, j : j + 256, i : i + 256]
            same(raw[crop], native[crop])
        if native.missing != set(absent):
            raise AssertionError("unexpected missing keys")
        for key in absent:
            _, iy, ix = map(int, key.split(raw.sep))
            with NativeSurface(path, bridge, pool109=True) as strict:
                try:
                    strict.chunk(iy, ix)
                except FileNotFoundError:
                    pass
                else:
                    raise AssertionError("silent missing input")
    return dict(
        available=len(keys) - len(absent),
        missing=absent,
        raw_samples=samples,
        tiles=len(visits),
        regions=len(boxes),
    )


def run(source, boxes, predict):
    session = Progressive(source, predict, boxes, pin_fill=True)
    n = len(session.order)
    half = session.advance(n // 2)
    full = session.advance(n)
    if full.model_calls != n or half.model_calls != n // 2:
        raise AssertionError("call count")
    same(full.lower, full.upper)
    return half, full


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bridge", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("report", type=Path)
    ap.add_argument("--additional", type=Path)
    args = ap.parse_args()
    if args.report.exists():
        ap.error("choose a new report path")
    check(args.data)
    data = {}
    result = dict(inkbatch="d6e73ed004ed60d005c49e46aad5651a789ed5db", surfaces=data)
    for tag, case in CASES.items():
        item = check_input(args.data / tag / "surface", case["boxes"], args.bridge)
        data[tag] = dict(**item, models={})
        print(tag, item, flush=True)
    for name in ["reader-v3"] + (list(OPTIONAL) if args.additional else []):
        model = (args.data if name == "reader-v3" else args.additional) / (
            name + "-int8.onnx"
        )
        if name in OPTIONAL:
            verify(model, *OPTIONAL[name])
        predict = load_model(model, threads=3)
        for tag, case in CASES.items():
            path = args.data / tag / "surface"
            boxes = case["boxes"]
            baseline = Surface(path, pool109=True, allow_missing=True)
            ref, done = run(baseline, boxes, predict)
            with NativeSurface(
                path, args.bridge, pool109=True, allow_missing=True
            ) as src:
                half, full = run(src, boxes, predict)
                if src.native_reads <= 0:
                    raise AssertionError("no native reads")
                for left, right in ((ref, half), (done, full)):
                    same(left.lower, right.lower)
                    same(left.upper, right.upper)
                    if left.missing != right.missing:
                        raise AssertionError("key mismatch")
                scores = np.stack(full.lower)
                for t in (0.3, 0.4, 0.5, 0.6, 0.7):
                    early = np.stack(half.decisions(t))
                    same(early, np.stack(ref.decisions(t)))
                    end = np.stack(full.decisions(t))
                    if np.any((early != 127) & (early != end)):
                        raise AssertionError("reversal")
                # Test genuinely unknown inputs separately from pinned Zarr fill.
                # Unavailable tiles are never sent to the model in bounds mode.
                if name == "reader-v3":
                    strict_bounds = Refresh(src, predict, boxes).bounds()
                    raw_bounds = Refresh(baseline, predict, boxes).bounds()
                    same(strict_bounds.lower, raw_bounds.lower)
                    same(strict_bounds.upper, raw_bounds.upper)
                    data[tag]["unknown_input_tiles_skipped"] = strict_bounds.skipped
            valid = labels(args.data / tag, boxes, "validation_mask")
            early = np.stack(half.decisions())
            record = dict(
                half_calls=half.model_calls,
                total_calls=full.model_calls,
                valid=int(valid.sum()),
                retained=int((valid & (early != 127)).sum()),
                output_pixels=int(scores.size),
                half_sha256=digest(early),
                final_sha256=digest(scores),
                unequal_scores=int((scores != np.stack(done.lower)).sum()),
                changed=int(
                    ((early != 127) & (early != np.stack(full.decisions()))).sum()
                ),
            )
            data[tag]["models"][name] = record
            print(name, tag, record["retained"], record["unequal_scores"], flush=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
