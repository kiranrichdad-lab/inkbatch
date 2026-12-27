"""Generate manuscript figures as raw score panels and an auditable summary."""

import argparse
import json
from pathlib import Path

import numpy as np

from inkbatch import plan

from .run import CASES


def examples(boxes, val):
    # Choose a square by validation coverage before inspecting ink or predictions.
    where = {(r[0], r[2]): k for k, r in enumerate(boxes)}
    pool = []
    for y, x in sorted(where):
        indices = [where.get((y + dy, x + dx)) for dy in (0, 128) for dx in (0, 128)]
        if None not in indices:
            pool.append((int(val[indices].sum()), y, x, indices))
    return max(pool, key=lambda r: r[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    dest = args.out / "panels"
    dest.mkdir(exist_ok=True)
    items = {}
    for idx, (tag, cfg) in enumerate(CASES.items()):
        rec = json.loads((args.out / (tag + ".json")).read_text())
        a = np.load(args.out / (tag + ".npz"))
        np.testing.assert_array_equal(a["separate"], a["batch"])
        n, y, x, ix = examples(cfg["boxes"], a["valid"])
        rec["display"] = dict(row=y, col=x, valid=n)
        for j, key in enumerate(["ink", "crop", "separate", "batch"]):
            v = (
                np.where(a["valid"], 255 * a["ink"], 112)
                if key == "ink"
                else np.rint(a[key] * 255)
            )
            z = v[ix].reshape(2, 2, 128, 128).transpose(0, 2, 1, 3).reshape(256, 256)
            z.astype("u1").tofile(dest / f"{idx}-{j}.gray")
        rows, bottom, cols, right = zip(*cfg["boxes"])
        bound = (min(rows), max(bottom), min(cols), max(right))
        rec["bounding_box_planned"] = len(plan(cfg["shape"], [bound])[1])
        items[tag] = rec
    (args.out / "summary.json").write_text(json.dumps(items, indent=2) + "\n")
    for name in ["separate", "batch", "crop"]:
        print(
            name,
            sum(r[name]["calls"] for r in items.values()),
            sum(r[name]["elapsed_s"] for r in items.values()),
            [round(r[name]["ap"], 4) for r in items.values()],
        )
    print("Compared", sum(r["pixels"] for r in items.values()), "pixels.")


if __name__ == "__main__":
    main()
