"""Compare compact connected groups and a simple prediction cache on the same requests."""

import argparse
import hashlib
import importlib.util
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from inkbatch import Engine, Surface

from .fetch import check
from .grouped import components
from .run import CASES, reference


def setup(data):
    check(data)
    spec = importlib.util.spec_from_file_location(
        "lite_reference", data / "onnx_runner.py"
    )
    backend = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = backend
    spec.loader.exec_module(backend)
    import onnxruntime as ort

    ort.disable_telemetry_events()
    model = backend.ONNXInkRunner(data / "reader-v3-int8.onnx", threads=3)
    model.predict_probs(np.zeros((1, 1, 17, 256, 256), "f"))
    return model, backend


class Memo:
    """Cache the upstream tiler's output per normalized input for one surface."""

    def __init__(self, model):
        self.model = model
        self.cache = {}

    def predict_probs(self, x):
        key = (x.shape, hashlib.sha256(np.ascontiguousarray(x)).digest())
        if key not in self.cache:
            self.cache[key] = self.model.predict_probs(x).copy()
        return self.cache[key]


def grouped(model, src, boxes, backend):
    n = 0
    outputs = [None] * len(boxes)
    for ids in components(boxes):
        y, b, x, r = zip(*(boxes[i] for i in ids))
        top, left = min(y), min(x)
        a, calls = reference(model, src, [(top, max(b), left, max(r))], backend, False)
        n += calls
        for k in ids:
            y, b, x, r = boxes[k]
            outputs[k] = a[0, y - top : b - top, x - left : r - left].copy()
    return np.stack(outputs), n


def evaluate(data, results, tag, method, model, backend):
    boxes = CASES[tag]["boxes"]
    with np.load(results / (tag + ".npz")) as f:
        ref = f["separate"]
    src = Surface(data / tag / "surface", pool109=True, allow_missing=True, capacity=48)
    start = perf_counter()
    if method == "group":
        values, n = grouped(model, src, boxes, backend)
        norms = n
    elif method == "memo":
        cached = Memo(model)
        values, norms = reference(cached, src, boxes, backend, False)
        n = len(cached.cache)
    elif method == "batch":
        engine = Engine(model.predict_probs)
        values = np.stack(engine.run(src, boxes))
        n = norms = engine.stats.model_calls
    else:
        raise ValueError(method)
    t = perf_counter() - start
    np.testing.assert_array_equal(ref, values)
    assert (
        sorted(src.missing)
        == json.loads((results / (tag + ".json")).read_text())["separate"]["missing"]
    )
    return dict(
        calls=n,
        normalizations=norms,
        seconds=t,
        chunk_loads=src.loads,
        unequal=int(np.count_nonzero(ref != values)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("results", type=Path)
    args = p.parse_args()
    model, backend = setup(args.data)
    methods = ["memo", "group", "batch"]
    runs = []
    for k in range(3):
        run = {}
        for method in methods[k:] + methods[:k]:
            run[method] = {
                tag: evaluate(args.data, args.results, tag, method, model, backend)
                for tag in CASES
            }
            print(k, method, run[method], flush=True)
        runs.append(run)
        report = {"runs": runs, "totals": {}}
        for m in methods:
            totals = {
                key: [sum(x[key] for x in r[m].values()) for r in runs]
                for key in (
                    "calls",
                    "normalizations",
                    "seconds",
                    "chunk_loads",
                    "unequal",
                )
            }
            totals["median_s"] = statistics.median(totals["seconds"])
            report["totals"][m] = totals
        (args.results / "controls.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["totals"])


if __name__ == "__main__":
    main()
