"""Write an early preview during inference, using VC Reader on a local InkBatch example."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from inkbatch_vcr import NativeSurface
from PIL import Image

from bench.fetch import check
from bench.run import CASES
from inkbatch.__main__ import load_model
from inkbatch.progressive import Progressive


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bridge", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--case", choices=list(CASES), default="pherc0814-46527")
    p.add_argument(
        "--order", choices=["weight", "area", "raster", "patch"], default="weight"
    )
    p.add_argument(
        "--focus",
        type=int,
        help="After one quarter, finish this region first (zero based)",
    )
    args = p.parse_args()
    check(args.data, args.case)
    model = load_model(args.data / "reader-v3-int8.onnx", threads=3)
    boxes = CASES[args.case]["boxes"]
    if args.focus is not None and not 0 <= args.focus < len(boxes):
        p.error("invalid region number")
    args.out.mkdir(parents=True, exist_ok=False)
    with NativeSurface(
        args.data / args.case / "surface", args.bridge, pool109=True, allow_missing=True
    ) as src:
        start = perf_counter()
        # Only the manifest's sparse omissions are pinned as zero.
        job = Progressive(src, model, boxes, order=args.order, pin_fill=True)
        n = len(job.order)
        count = n // 2 if args.focus is None else n // 4
        stages = (
            ["preview", "complete"]
            if args.focus is None
            else ["preview", "focus", "complete"]
        )
        before = None
        for stage in stages:
            if stage == "focus":
                count += job.prioritize(args.focus)
            elif stage == "complete":
                count = n
            frame = job.advance(count)
            d = np.stack(frame.decisions())
            if before is not None and np.any((before != 127) & (before != d)):
                raise RuntimeError("a decision changed, do not use this run")
            before = d.copy()
            if stage == "focus":
                np.testing.assert_array_equal(
                    frame.lower[args.focus], frame.upper[args.focus]
                )
            path = args.out / stage
            path.mkdir()
            for k, img in enumerate(d):
                Image.fromarray(img).save(path / f"region-{k:04d}.tif")
            if stage == "complete":
                np.save(path / "scores.npy", np.stack(frame.lower), allow_pickle=False)
            info = {
                "stage": stage,
                "sample": args.case,
                "tile_order": args.order,
                "executed": job.order[:count],
                "focus": args.focus,
                "regions": boxes,
                "model": "Reader v3 INT8",
                "calls": count,
                "total": n,
                "pending": int((d == 127).sum()),
                "cutoff": 0.5,
                "zero_fill": frame.missing,
                "native_chunk_reads": src.native_reads,
                "elapsed_seconds": perf_counter() - start,
            }
            (path / "receipt.json").write_text(json.dumps(info, indent=2) + "\n")
            print(
                stage,
                count,
                "of",
                n,
                "calls,",
                info["pending"],
                "pending pixels",
                flush=True,
            )


if __name__ == "__main__":
    main()
