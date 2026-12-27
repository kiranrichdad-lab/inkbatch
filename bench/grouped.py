"""Stronger control: manually pack four-neighbour groups into bounding boxes."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from inkbatch import Surface

from .fetch import check
from .run import CASES, reference


def components(boxes):
    edges = {(y, x): k for k, (y, b, x, r) in enumerate(boxes)}
    while edges:
        todo = [min(edges)]
        result = []
        while todo:
            y, x = todo.pop()
            if (y, x) in edges:
                result.append(edges.pop((y, x)))
                todo.extend([(y + 128, x), (y - 128, x), (y, x + 128), (y, x - 128)])
        yield result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    check(args.data)
    spec = importlib.util.spec_from_file_location(
        "lite_reference", args.data / "onnx_runner.py"
    )
    backend = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = backend
    spec.loader.exec_module(backend)
    import onnxruntime as ort

    ort.disable_telemetry_events()
    model = backend.ONNXInkRunner(args.data / "reader-v3-int8.onnx", threads=3)
    results = {}
    for tag, cfg in CASES.items():
        source = Surface(args.data / tag / "surface", pool109=True, allow_missing=True)
        boxes = cfg["boxes"]
        ref = np.load(args.out / (tag + ".npz"))["batch"]
        groups = list(components(boxes))
        entries = json.loads((args.out / (tag + ".json")).read_text())
        runs = 0
        area = 0
        for group in groups:
            y, b, x, r = zip(*(boxes[k] for k in group))
            t, left = min(y), min(x)
            big = (t, max(b), left, max(r))
            arr, calls = reference(model, source, [big], backend, False)
            runs += calls
            area += arr.size
            for k in group:
                y0, y1, x0, x1 = boxes[k]
                np.testing.assert_array_equal(
                    ref[k], arr[0, y0 - t : y1 - t, x0 - left : x1 - left]
                )
        if sorted(source.missing) != entries["batch"]["missing"]:
            raise AssertionError(source.missing)
        results[tag] = {
            "calls": runs,
            "groups": len(groups),
            "area": area,
            "unequal": 0,
        }
        print(tag, results[tag], flush=True)
    (args.out / "grouped.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
