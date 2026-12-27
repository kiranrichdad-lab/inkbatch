"""Time shared work vs independent context-preserving Lite requests."""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from numcodecs import blosc

from inkbatch import Engine, Surface

ROOT = Path(__file__).resolve().parent
CASES = json.loads((ROOT / "cases.json").read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(runner, source, boxes, backend, crop):
    # Independent definition using a full enumeration of 1-D Lite starts.
    def axis(d):
        starts = list(range(0, d - 255, 192))
        return sorted(set(starts + [d - 256]))

    yy, xx = map(axis, source.shape[1:])
    outputs = []
    calls = 0

    def predict(x):
        nonlocal calls
        calls += 1
        return runner.predict_probs(x)

    for y, b, x, r in boxes:
        if crop:
            top, end, left, right = y, b, x, r
        else:
            rows = [i for i in yy if i < b and i + 256 > y]
            cols = [i for i in xx if i < r and i + 256 > x]
            top, end = rows[0], rows[-1] + 256
            left, right = cols[0], cols[-1] + 256
        part = source[:, top:end, left:right]
        p = backend.tiled_predict_2d(
            predict, part, tile_size=256, stride=192, input_depth=17, norm="zscore"
        )
        outputs.append(p[y - top : b - top, x - left : r - left].copy())
    return np.stack(outputs), calls


def labels(folder, boxes, key):
    out = []
    for y, b, x, r in boxes:
        p = folder / key / f"0.{y // 128}.{x // 128}"
        chunk = np.frombuffer(blosc.decompress(p.read_bytes()), "u1").reshape(
            21, 128, 128
        )
        out.append(chunk[10, : b - y, : r - x] > 0)
    return np.stack(out)


def metrics(y, p):
    # Average precision with equal values processed as a single group.
    idx = np.argsort(-p, kind="stable")
    cum = np.cumsum(y[idx])
    ends = np.r_[np.flatnonzero(np.diff(p[idx])), len(y) - 1]
    tp = cum[ends]
    ap = np.sum(np.diff(np.r_[0, tp]) * tp / (ends + 1)) / cum[-1]
    return dict(
        ap=float(ap),
        true_positive=int(((p >= 0.5) & y).sum()),
        false_positive=int(((p >= 0.5) & ~y).sum()),
    )


def case(tag, root, folder, runner, backend, reverse=False):
    cfg = CASES[tag]
    boxes = cfg["boxes"]
    base = root / tag
    valid = labels(base, boxes, "validation_mask")
    ink = labels(base, boxes, "inklabels")
    # Never use label values in the predictor, cache or schedule.
    maps = {}
    results = dict(
        requests=len(boxes), valid=int(valid.sum()), ink=int(ink[valid].sum())
    )
    order = ["separate", "batch", "crop"]
    for mode in order[::-1] if reverse else order:
        source = Surface(
            base / "surface", pool109=True, allow_missing=True, capacity=48
        )
        engine = Engine(runner.predict_probs)
        t0 = perf_counter()
        if mode == "batch":
            arr = np.stack(engine.run(source, boxes))
            n = engine.stats.model_calls
            results["engine"] = asdict(engine.stats)
        else:
            arr, n = reference(runner, source, boxes, backend, mode == "crop")
        seconds = perf_counter() - t0
        print(
            tag,
            mode,
            n,
            round(seconds, 2),
            "s",
            len(source.missing),
            "fill blocks",
            flush=True,
        )
        results[mode] = dict(
            calls=n,
            elapsed_s=seconds,
            chunk_reads=source.loads,
            missing=sorted(source.missing),
            **metrics(ink[valid], arr[valid]),
        )
        maps[mode] = arr
    results["pixels"] = int(maps["batch"].size)
    diff = np.abs(maps["batch"] - maps["separate"])
    results["max_abs_error"] = float(diff.max())
    results["unequal"] = int(np.count_nonzero(diff))
    results["crop_flips"] = int(
        ((maps["batch"][valid] >= 0.5) != (maps["crop"][valid] >= 0.5)).sum()
    )
    results["prediction_hash"] = hashlib.sha256(maps["batch"].tobytes()).hexdigest()
    np.savez_compressed(folder / (tag + ".npz"), **maps, ink=ink, valid=valid)
    (folder / (tag + ".json")).write_text(json.dumps(results, indent=2) + "\n")
    print(
        tag,
        results["max_abs_error"],
        results["unequal"],
        results["crop_flips"],
        flush=True,
    )
    np.testing.assert_allclose(maps["batch"], maps["separate"], rtol=0, atol=1e-6)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--only", choices=CASES)
    p.add_argument("--reverse-order", action="store_true")
    args = p.parse_args()
    root = args.data.resolve()
    from .fetch import check

    check(root, args.only)
    backend = root / "onnx_runner.py"
    weights = root / "reader-v3-int8.onnx"
    if (
        digest(backend)
        != "81341c8f521d71d0db4141e46263e865b2997b6508c69cf60f99277ae503dca2"
        or digest(weights)
        != "9acb11abba8e0e7f022fd9e21dad9fd96f5c1a9389e14f4f1f99ab8166527142"
    ):
        raise ValueError("backend or model differs from the pinned version")
    import importlib.util

    spec = importlib.util.spec_from_file_location("lite_reference", backend)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    import onnxruntime as ort

    ort.disable_telemetry_events()
    runner = module.ONNXInkRunner(weights, threads=3)
    runner.predict_probs(np.zeros((1, 1, 17, 256, 256), "f"))
    args.out.mkdir(exist_ok=True, parents=True)
    for tag in [args.only] if args.only else CASES:
        case(tag, root, args.out, runner, module, args.reverse_order)


if __name__ == "__main__":
    main()
