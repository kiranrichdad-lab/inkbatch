"""Run a batch on a local 17-plane NPY or compatible Zarr v2 array."""

import hashlib
import json
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from . import Engine, Refresh, Surface, exposure, plan


def load_model(path, threads):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    inp = session.get_inputs()[0]

    def predict(batch):
        logits = session.run(None, {inp.name: batch})[0]
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))

    return predict


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument(
        "model", type=Path, help="Reader-style ONNX returning full-resolution logits"
    )
    p.add_argument(
        "regions", type=Path, help="JSON list of [row0,row1,col0,col1] rectangles"
    )
    p.add_argument("out", type=Path, help="new output directory")
    p.add_argument(
        "--pool109",
        action="store_true",
        help="centred 4:1 Z pooling for 109-plane Zarr",
    )
    p.add_argument(
        "--allow-missing",
        action="store_true",
        help="use Zarr zero fill for absent chunks",
    )
    p.add_argument(
        "--reverse", action="store_true", help="reverse depth before normalization"
    )
    p.add_argument(
        "--bounds-only",
        action="store_true",
        help="skip incomplete tiles, write lower and upper scores and a three-state threshold map (local Zarr only)",
    )
    p.add_argument(
        "--max-tiles",
        type=int,
        default=128,
        help="prediction tile limit for bounds mode",
    )
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--stride", type=int, default=192)
    args = p.parse_args()
    if args.threads < 1:
        p.error("threads must be positive")
    if args.bounds_only and (not args.source.is_dir() or args.allow_missing):
        p.error("--bounds-only requires a Zarr source and excludes --allow-missing")
    if args.source.is_dir():
        src = Surface(
            args.source,
            pool109=args.pool109,
            allow_missing=args.allow_missing or args.bounds_only,
        )
    else:
        if args.pool109 or args.allow_missing:
            p.error("pooling and sparse fill require a Zarr array directory")
        src = np.load(args.source, mmap_mode="r", allow_pickle=False)
    if len(src.shape) != 3 or src.shape[0] != 17:
        p.error("expected 17 usable planes")
    regions = json.loads(args.regions.read_text())
    if not isinstance(regions, list) or not regions:
        p.error("provide a nonempty list")
    boxes, _ = plan(src.shape[1:], regions, 256, args.stride)
    model = load_model(args.model, args.threads)
    if args.reverse:

        def predict(batch):
            return model(np.ascontiguousarray(batch[:, :, ::-1]))
    else:
        predict = model
    session = Engine(predict, stride=args.stride)
    args.out.mkdir(parents=True, exist_ok=False)
    records = []
    start = perf_counter()
    if args.bounds_only:
        result = Refresh(
            src, predict, boxes, stride=args.stride, max_tiles=args.max_tiles
        ).bounds()
        for k, decision in enumerate(result.decisions()):
            name = f"region-{k:04d}"
            np.savez_compressed(
                args.out / (name + ".npz"), lower=result.lower[k], upper=result.upper[k]
            )
            Image.fromarray(decision).save(args.out / (name + ".tif"))
            records.append(
                dict(
                    index=k,
                    bounds=boxes[k],
                    stem=name,
                    undecided=int((decision == 127).sum()),
                )
            )
        report = dict(
            mode="bounds",
            cutoff=0.5,
            codes={"0": "below", "127": "undecided", "255": "at_or_above"},
            model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
            seconds=perf_counter() - start,
            source_shape=list(src.shape),
            tile=256,
            stride=args.stride,
            reversed_depth=args.reverse,
            pool109=args.pool109,
            missing=result.missing,
            model_calls=result.model_calls,
            skipped=result.skipped,
            regions=records,
        )
        (args.out / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps(
                {
                    "skipped": result.skipped,
                    "model_calls": result.model_calls,
                    "undecided": sum(r["undecided"] for r in records),
                }
            )
        )
        return
    for k, score in session.stream(src, boxes):
        name = f"region-{k:04d}"
        np.save(args.out / (name + ".npy"), score, allow_pickle=False)
        Image.fromarray(np.rint(score * 255).astype("u1")).save(
            args.out / (name + ".tif")
        )
        entry = dict(index=k, bounds=boxes[k], stem=name)
        if args.allow_missing:
            # Streaming emits a region only after every contributing input tile
            # was visited. A missing key discovered later cannot affect it.
            mask = exposure(src, boxes[k], src.missing, stride=args.stride)
            entry.update(
                fill_mask=name + "-fill.tif", fill_exposed_pixels=int(mask.sum())
            )
            Image.fromarray(mask.astype("u1") * 255).save(args.out / entry["fill_mask"])
        records.append(entry)
    report = dict(
        stats=asdict(session.stats),
        seconds=perf_counter() - start,
        model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        source_shape=list(src.shape),
        stride=args.stride,
        tile=256,
        reversed_depth=args.reverse,
        pool109=args.pool109,
        allow_missing=args.allow_missing,
        zero_fill_chunks=sorted(getattr(src, "missing", ())),
        regions=sorted(records, key=lambda r: r["index"]),
    )
    (args.out / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["zero_fill_chunks"]:
        import sys

        n = sum(r["fill_exposed_pixels"] for r in records)
        print(
            f"Warning: {n} output pixels across requests use tiles with absent input. Inspect the -fill.tif masks.",
            file=sys.stderr,
        )
    print(json.dumps(report["stats"]))


if __name__ == "__main__":
    main()
