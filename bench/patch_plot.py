"""Plot directly from numeric masks, with no inferred or fabricated pixels."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .patch_trial import CASES, split

PICKS = [((1664, 384), 2), ((4992, 3584), 10), ((4608, 4992), 11)]
COLORS = ["#102635", "#FFE39F", "#637892", "#D7DEDF"]


def build(src, out, fontdir):
    ink = "#142E39"
    muted = "#485F68"
    accent = "#006F65"
    bg = "#FAF9F5"
    sheet = Image.new("RGB", (1440, 1250), bg)
    draw = ImageDraw.Draw(sheet)

    def txt(x, y, s, size, bold=False, fill=ink, anchor="la"):
        f = ImageFont.truetype(
            str(fontdir / ("Arial Bold.ttf" if bold else "Arial.ttf")), size
        )
        draw.text((x, y), s, fill=fill, font=f, anchor=anchor)

    def rule(y):
        draw.line((48, y, 1392, y), fill="#D2DBD9", width=2)

    txt(
        48,
        30,
        "INKBATCH     /     READER V3                                      THREE SCROLLS     •     SAME CALL BUDGET WITHIN EACH ROW",
        19,
        True,
        accent,
    )
    txt(46, 65, "Which ink predictions arrive earlier?", 48, True)
    txt(
        48,
        130,
        "Selected 384 × 384 crops where patch order helps. Counts cover all sampled regions on each scroll.",
        24,
        False,
        muted,
    )
    for x, c, label in zip(
        [48, 384, 665, 935],
        COLORS,
        ["Negative", "Positive", "Pending", "Unlabelled or unsampled"],
        strict=True,
    ):
        draw.rounded_rectangle((x, 183, x + 23, 206), radius=4, fill=c)
        txt(x + 34, 182, label, 21, False, ink)
    centers = [420, 700, 980, 1260]
    for x, label in zip(
        centers,
        ["Before · Weight", "Area control", "After · Patch", "Public labels"],
        strict=True,
    ):
        txt(x, 253, label, 24, True, accent if x == 980 else ink, "mm")
    for row, ((tag, cfg), (idx, step)) in enumerate(
        zip(CASES.items(), PICKS, strict=True)
    ):
        y = 290 + row * 288
        rule(y - 12)
        z = np.load(src / ("reader-v3-" + tag + ".npz"))
        target = z["truth"] & z["valid"]
        eligible = split(target).sum(1) >= 32
        n = int(z["weight"].max())
        a, c = idx

        def crop(arr):
            result = np.full((384, 384), 3, "u1")
            for k, (y, b, x, r) in enumerate(cfg["boxes"]):
                if a <= y < a + 384 and c <= x < c + 384:
                    result[y - a : b - a, x - c : r - c] = arr[k]
            return result

        txt(48, y + 14, "PHerc. " + str(int(tag[5:9])), 32, True)
        txt(48, y + 63, f"{step} of {n} calls", 26, True, accent)
        txt(48, y + 110, "384 × 384 crop", 21, False, muted)
        txt(48, y + 141, f"Row {a}, col {c}", 20, False, muted)
        txt(48, y + 201, "Complete patches", 20, False, muted)
        txt(48, y + 229, "across this sample", 20, False, muted)
        for x, key in zip(centers, ["weight", "area", "patch", "truth"], strict=True):
            if key == "truth":
                data = crop(np.where(z["valid"], z[key], 3))
                label = f"{eligible.sum()} eligible"
            else:
                data = crop(np.where(z[key] <= step, z["final"], 2))
                ready = (split(z[key]).max(1) <= step) & eligible
                label = f"{ready.sum()} / {eligible.sum()}"
            # Use a discrete colour palette.
            palette = np.array(
                [[int(cc[i : i + 2], 16) for i in (1, 3, 5)] for cc in COLORS],
                dtype="u1",
            )
            pix = palette[data.astype(int)]
            # Nearest neighbour for the plate. The viewer keeps native samples.
            sheet.paste(
                Image.fromarray(pix).resize((216, 216), Image.Resampling.NEAREST),
                (x - 108, y),
            )
            txt(x, y + 243, label, 24, True, accent if key == "patch" else ink, "mm")
    rule(1154)
    txt(
        48,
        1170,
        "Complete means every pixel is decided in a 32 × 32 square with at least 32 labelled ink pixels. Legibility needs human review.",
        20,
        False,
        ink,
    )
    txt(
        48,
        1205,
        "Vesuvius Challenge 9 µm data · Reader v3 INT8 · Threshold 0.50 · Derived views under CC BY-NC 4.0 · See NOTICE.md for credits.",
        18,
        False,
        muted,
    )
    sheet.save(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--fonts", type=Path, default=Path("/System/Library/Fonts/Supplemental")
    )
    a = parser.parse_args()
    build(a.source, a.output, a.fonts)
