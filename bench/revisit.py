"""Replay one withheld CT chunk per surface. Restore it and check exact recovery."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from inkbatch import Engine, Surface

from .fetch import check
from .run import CASES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    check(args.data)
    spec = importlib.util.spec_from_file_location(
        "lite_reference", args.data / "onnx_runner.py"
    )
    backend = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = backend
    spec.loader.exec_module(backend)
    import onnxruntime as ort

    ort.disable_telemetry_events()
    runner = backend.ONNXInkRunner(args.data / "reader-v3-int8.onnx", threads=3)
    records = {}
    for tag, cfg in CASES.items():
        src = Surface(
            args.data / tag / "surface", pool109=True, allow_missing=True, capacity=512
        )
        boxes = cfg["boxes"]
        y, _, x, _ = boxes[len(boxes) // 2]
        # Simulate a late block in memory only. The underlying files are unchanged.
        part = src.chunk(y // 128, x // 128)
        original = part.copy()
        if not original.any():
            raise ValueError("test needs nonempty input")
        part.fill(0)
        eng = Engine(runner.predict_probs, cache_tiles=512)
        before = np.stack(eng.run(src, boxes))
        cold = eng.stats.model_calls
        again = np.stack(eng.run(src, boxes))
        np.testing.assert_array_equal(before, again)
        warm = eng.stats.model_calls
        part[:] = original
        updated = np.stack(eng.run(src, boxes))
        changed = eng.stats.model_calls
        with np.load(args.out / (tag + ".npz")) as saved:
            np.testing.assert_array_equal(updated, saved["separate"])
        records[tag] = dict(
            withheld_yx=[y, x],
            cold=cold,
            revisit=warm,
            restored_calls=changed,
            restored_unequal=0,
            changed_pixels=int((updated != before).sum()),
        )
        if warm or not (0 < changed < cold):
            raise AssertionError(records[tag])
        print(tag, records[tag], flush=True)
    (args.out / "revisit.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
