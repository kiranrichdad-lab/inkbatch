"""Plot measured Reader v3 threshold maps, with nearest-neighbour sampling."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .grouped import components
from .run import CASES


def plot(source, target):
    paper = "#F7F7EF"
    ink = "#17342F"
    muted = "#48625E"
    teal = "#00654F"
    image = Image.new("RGB", (1572, 1312), paper)
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size=19, color=ink):
        draw.text((x, y), text, color, font=ImageFont.load_default(size=size))

    def rgb(a):
        data = np.array([[19, 32, 41], [85, 110, 135], [255, 231, 183]], dtype="u1")[
            np.where(a == 255, 2, a == 127)
        ]
        return Image.fromarray(data)

    label(
        34, 26, "INKBATCH    /    HERCULANEUM PAPYRI    /    READER V3 INT8", 18, teal
    )
    label(32, 64, "Which predictions stay fixed halfway through a run?", 42)
    label(
        34,
        128,
        "The first three columns use half the model calls. Blue pixels still need a prediction. The right column uses every tile.",
        21,
        muted,
    )
    headers = [
        "Raster order",
        "Wait for all overlaps",
        "InkBatch preview",
        "Completed run",
    ]
    notes = [
        "With bounds",
        "Weighted order",
        "Weighted order + bounds",
        "Same cutoff of 0.50",
    ]
    with (source / "early.csv").open() as f:
        rows = list(csv.DictReader(f))
    for j in range(4):
        x = 195 + j * 343
        label(x, 187, headers[j], 22, teal if j == 2 else ink)
        label(x, 218, notes[j], 16, muted)
    for i, (tag, cfg) in enumerate(CASES.items()):
        a = np.load(source / ("reader-v3-" + tag + ".npz"))
        boxes = cfg["boxes"]
        final = np.where(a["final"] >= 0.5, 255, 0)
        support = np.where(a["weight_complete"], final, 127)
        if not np.array_equal(a["weight"][support != 127], support[support != 127]):
            raise AssertionError("different choice on completed pixels")
        row = next(
            r
            for r in rows
            if r["order"] == "weight"
            and r["model"] == "reader-v3"
            and r["surface"] == tag
            and float(r["cutoff"]) == 0.5
            and int(r["calls"]) * 2 == int(r["total"])
        )
        top = [257, 541, 829][i]
        label(34, top + 6, "PHerc. " + str(int(tag[5:9])), 24)
        label(34, top + 49, row["calls"] + " / " + row["total"] + " calls", 17, muted)
        label(34, top + 100, "Preview", 17, muted)
        label(
            34,
            top + 126,
            format(int(row["retained"]) / int(row["valid"]), ".1%"),
            29,
            teal,
        )
        label(34, top + 169, "coverage", 17, muted)
        label(34, top + 215, str(len(boxes)) + " regions", 16, muted)
        for j, data in enumerate((a["raster"], support, a["weight"], final)):
            left = 195 + j * 343
            size = (64, 52, 44)[i]
            axis = np.floor((np.arange(size) + 0.5) * 128 / size).astype(int)
            for ids in components(boxes):
                y0 = min(boxes[k][0] for k in ids)
                x0 = min(boxes[k][2] for k in ids)
                for k in ids:
                    y, _, x, _ = boxes[k]
                    panel = data[k][np.ix_(axis, axis)]
                    image.paste(
                        rgb(panel),
                        (left + (x - x0) // 128 * size, top + (y - y0) // 128 * size),
                    )
                left += (max(boxes[k][3] for k in ids) - x0) // 128 * size + 10
    for x, c, caption in [
        (34, "#132029", "Below 0.50"),
        (249, "#556E87", "Pending"),
        (438, "#FFE7B7", "At or above 0.50"),
    ]:
        draw.rectangle((x, 1170, x + 21, 1191), fill=c)
        label(x + 31, 1170, caption, 18)
    label(
        34,
        1213,
        "All 82 requested regions. White gaps separate unsampled areas. Adjacent groups keep their internal geometry. Percentages use labelled pixels only.",
        17,
        muted,
    )
    label(
        34,
        1252,
        "Vesuvius Challenge data  /  CC BY-NC 4.0      Stable predictions can disagree with ink labels. No new text is claimed.",
        17,
        teal,
    )
    image.save(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    plot(args.results, args.output)
