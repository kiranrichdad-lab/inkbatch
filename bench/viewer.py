"""Build the offline half-budget viewer from early.py outputs and measured labels."""

import argparse
import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .grouped import components
from .run import CASES


def encode(a, boxes):
    """Keep native sampling, with 24 blank columns between disconnected groups."""
    parts = []
    for ids in components(boxes):
        y, b, x, r = zip(*(boxes[i] for i in ids))
        block = np.full((max(b) - min(y), max(r) - min(x)), 3, dtype="u1")
        for k in ids:
            row, _, col, _ = boxes[k]
            j, i = row - min(y), col - min(x)
            block[j : j + 128, i : i + 128] = a[k]
        parts.append(block)
    image = np.full(
        (
            max(len(part) for part in parts),
            sum(p.shape[1] for p in parts) + 24 * (len(parts) - 1),
        ),
        3,
        dtype="u1",
    )
    left = 0
    for part in parts:
        w = part.shape[1]
        image[: len(part), left : left + w] = part
        left += w + 24
    im = Image.fromarray(image)
    im.putpalette(
        [
            19,
            32,
            41,
            85,
            110,
            135,
            255,
            231,
            183,
            246,
            246,
            240,
            88,
            220,
            178,
            183,
            196,
            194,
        ]
    )
    f = io.BytesIO()
    im.save(f, format="PNG", bits=4)
    return base64.b64encode(f.getvalue()).decode("ascii")


def build(folder, target):
    with (folder / "early.csv").open() as f:
        rows = list(csv.DictReader(f))
    plots = {}
    results = {}
    for tag, cfg in CASES.items():
        for name in ("reader-v3", "reader-v4", "argus-v3"):
            case = name + "/" + tag
            data = np.load(folder / (name + "-" + tag + ".npz"))
            ref = data["final"] >= 0.5
            valid, truth = data["valid"], data["truth"]

            def add(key, a):
                plots[case + "/" + key] = encode(a.astype("u1"), cfg["boxes"])

            add("final", np.where(ref, 2, 0))
            if name == "reader-v3":
                add("labels", np.where(valid, np.where(truth, 2, 0), 5))
            for order in ("weight", "area", "raster"):
                complete = data[order + "_complete"]
                d = data[order]
                shown = d != 127
                pos = d == 255
                (row,) = [
                    r
                    for r in rows
                    if r["order"] == order
                    and r["surface"] == tag
                    and r["model"] == name
                    and float(r["cutoff"]) == 0.5
                    and int(r["calls"]) * 2 == int(r["total"])
                ]
                for key, test in [
                    ("full_support", complete),
                    ("retained", shown),
                    ("errors", shown & (pos != truth)),
                ]:
                    if int((test & valid).sum()) != int(row[key]):
                        raise ValueError((case, key))
                if np.any(shown & (pos != ref)) or np.any(complete & ~shown):
                    raise ValueError("invalid preview")
                results[case + "/" + order] = {
                    k: int(v)
                    for k, v in row.items()
                    if k not in ("surface", "model", "order", "cutoff")
                }
                add(order + "-mask", np.where(complete, np.where(ref, 2, 0), 1))
                add(order + "-preview", np.where(shown, np.where(pos, 2, 0), 1))
                add(
                    order + "-extra",
                    np.where(
                        shown, np.where(~complete & pos, 4, np.where(pos, 2, 0)), 1
                    ),
                )
    page = Path(__file__).with_name("viewer.html").read_text()
    target.write_text(
        page.replace("/*DATA*/", json.dumps([results, plots], separators=(",", ":")))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    build(args.folder, args.target)
