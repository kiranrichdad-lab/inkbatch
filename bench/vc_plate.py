"""Plot native project arrays without interpolation or inference."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .run import CASES


def make(root, output, fonts):
    paper = "#f7f7f2"
    dark = "#142f3c"
    muted = "#4f6670"
    accent = "#006858"
    canvas = Image.new("RGB", (1520, 1320), paper)
    draw = ImageDraw.Draw(canvas)

    def txt(x, y, t, size, bold=False, fill=dark):
        face = fonts / ("Arial Bold.ttf" if bold else "Arial.ttf")
        draw.text(
            (x, y), t, font=ImageFont.truetype(str(face), size), fill=fill, anchor="lt"
        )

    def line(y):
        draw.line((60, y, 1460, y), fill="#cbd4d1", width=2)

    txt(
        60,
        46,
        "INKBATCH     /     VC3D PROJECT DATA                                      READER V3    •    0.50 THRESHOLD    •    128 × 128 PIXELS",
        20,
        True,
        accent,
    )
    txt(58, 97, "What changes when one patch goes first?", 55, True)
    txt(
        60,
        175,
        "Auto and Focus use the same number of model calls in each row. The full run shows the eventual prediction.",
        26,
        False,
        muted,
    )
    palette = {
        32: (18, 48, 65),
        127: (133, 155, 173),
        255: (255, 221, 142),
        0: (224, 228, 224),
    }
    for x, (key, word) in zip(
        [60, 286, 520, 790],
        [
            (255, "Predicted ink"),
            (32, "Background"),
            (127, "Still pending"),
            (0, "Outside label coverage"),
        ],
    ):
        draw.rounded_rectangle((x, 236, x + 23, 259), 4, fill=palette[key])
        txt(x + 34, 238, word, 21, True)
    line(297)
    xs = [367, 649, 931, 1213]
    for x, t in zip(
        [60, *xs], ["Selected patch", "Auto", "Focus", "Full run", "Public labels"]
    ):
        txt(x, 325, t, 25, True)
    for i, (tag, title) in enumerate(
        zip(CASES, ["PHerc. 814", "PHerc. 139", "PHerc. 1667"])
    ):
        folder = root / tag
        rec = json.loads((folder / "receipt.json").read_text())
        x, y = rec["native_box"][:2]
        top = 378 + 269 * i
        txt(60, top + 8, title, 33, True)
        txt(
            60,
            top + 59,
            f"Region {rec['focus']}   /   {rec['calls_before'] + rec['focus_extra']} of {rec['calls_total']} calls",
            22,
            False,
            muted,
        )
        txt(60, top + 119, "Pending pixels", 20, True, muted)
        txt(60, top + 155, f"{rec['auto_pending']:,} to 0", 30, True, accent)
        for col, key in enumerate(["02-Auto", "03-Focus", "04-Complete", "05-Labels"]):
            values = np.fromfile(
                folder / key / "0" / f"0.{y // 128}.{x // 128}", dtype="u1"
            ).reshape(17, 128, 128)[8]
            rgb = np.zeros((128, 128, 3), "u1")
            for v, c in palette.items():
                rgb[values == v] = c
            if not np.isin(values, list(palette)).all():
                raise ValueError("unknown state")
            block = Image.fromarray(rgb).resize((238, 238), Image.Resampling.NEAREST)
            canvas.paste(block, (xs[col], top))
    line(1196)
    txt(
        60,
        1221,
        "Focus matches the completed model. On PHerc. 1667 it also repeats 1,799 false positives in the labelled part of this patch.",
        22,
        True,
    )
    txt(
        60,
        1264,
        "Nearest patch to each sample’s centre. Data from the Vesuvius Challenge, CC BY-NC 4.0. These are plotted arrays, not screenshots.",
        20,
        False,
        muted,
    )
    canvas.save(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ["root", "output", "fonts"]:
        p.add_argument(a, type=Path)
    a = p.parse_args()
    make(a.root, a.output, a.fonts)
