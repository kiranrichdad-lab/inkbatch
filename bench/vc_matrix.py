"""Exercise every BBox through a native project. Reuse fresh tile predictions for branching."""

import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np

from inkbatch.__main__ import load_model
from inkbatch.progressive import Progressive

from .early import OPTIONAL
from .fetch import check, verify
from .inkbatch_vcr import NativeSurface
from .run import CASES
from .vc_focus import Geometry, invoke


def audit(a, tag, model):
    check(a.data, tag)
    key = model + "-" + tag
    path = (a.data if model == "reader-v3" else a.models) / (model + "-int8.onnx")
    if model in OPTIONAL:
        verify(path, *OPTIONAL[model])
    pred = load_model(path, threads=3)
    boxes = CASES[tag]["boxes"]
    g = Geometry(boxes)
    folder = a.output / key
    folder.mkdir(parents=True)
    trial = a.runs / key
    invoke(a.tool, "create", folder, trial / ("CT-" + tag), trial / "01-Preview")
    with NativeSurface(
        a.data / tag / "surface", a.bridge, pool109=True, allow_missing=True
    ) as src:

        def fresh(predict):
            return Progressive(src, predict, boxes, order="patch", pin_fill=True)

        auto = fresh(pred)
        n = len(auto.order)
        q = n // 4
        maps = {}
        auto_wait = np.full(len(boxes), -1)
        for t in range(q, n + 1):
            full = auto.advance(t)
            d = np.stack(full.decisions())
            maps[t] = (d == 127).sum(axis=(1, 2))
            auto_wait[(maps[t] == 0) & (auto_wait < 0)] = t - q
        final = np.stack(full.lower)
        ref = np.load(a.baseline / (key + ".npz"))["final"]
        np.testing.assert_array_equal(final, ref)
        if np.any(auto_wait < 0):
            raise AssertionError("auto incomplete")
        for requested in range(len(boxes)):
            invoke(a.tool, "select", folder, *g.coords(requested))
            saved = invoke(a.tool, "inspect", folder)
            k = g.resolve(saved, "CT-" + tag)
            if k != requested:
                raise AssertionError("Incorrect native selection")
            session = fresh(None)

            def lookup(src, j, i):
                return auto._pred[j, i]

            with patch.object(session._session._engine, "_tile", lookup):
                session.advance(q)
                cost = session.prioritize(k)
                if session.order[:q] != auto.order[:q]:
                    raise AssertionError("changed prefix")
                for t in range(q, q + cost + 1):
                    frame = session.advance(t)
                    result = np.stack(frame.decisions())
                    if not np.any(result[k] == 127):
                        break
                if np.any(result[k] == 127):
                    raise AssertionError("target pending")
                safe = result != 127
                np.testing.assert_array_equal(result[safe] == 255, ref[safe] >= 0.5)
                other = int((result == 127).sum() - (maps[t].sum() - maps[t][k]))
                equal_budget_auto = int(maps[t][k])
                focused = session.advance(q + cost)
                np.testing.assert_array_equal(focused.lower[k], ref[k])
                np.testing.assert_array_equal(focused.upper[k], ref[k])
                end = session.advance(n)
                np.testing.assert_array_equal(np.stack(end.lower), ref)
                np.testing.assert_array_equal(np.stack(end.upper), ref)
                if len(session._pred) != n or len(set(session.order)) != n:
                    raise AssertionError("duplicate tile")
                yield dict(
                    surface=tag,
                    model=model,
                    region=k,
                    start=q,
                    auto_wait=int(auto_wait[k]),
                    focus_wait=t - q,
                    extra_to_exact=cost,
                    auto_pending_at_focus=equal_budget_auto,
                    other_pending_delta=other,
                    final_mismatches=0,
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["tool", "bridge", "data", "models", "runs", "baseline", "output"]:
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True)
    with (args.output / "native.csv").open("x", newline="") as out:
        writer = None
        for model in ["reader-v3", *OPTIONAL]:
            for tag in CASES:
                for row in audit(args, tag, model):
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                out.flush()
                print("Passed", tag, model, flush=True)


if __name__ == "__main__":
    main()
