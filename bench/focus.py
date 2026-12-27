"""Build a no-tracking comparison from exact, equal-call preview states."""

import argparse
import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .patch_trial import CASES

MODELS = ["reader-v3", "reader-v4", "argus-v3"]


def png(a):
    picture = Image.fromarray(a.astype("u1"))
    picture.putpalette([16, 38, 53, 255, 227, 159, 99, 120, 146, 215, 222, 223])
    out = io.BytesIO()
    picture.save(out, format="PNG", bits=2)
    np.testing.assert_array_equal(np.array(Image.open(io.BytesIO(out.getvalue()))), a)
    return base64.b64encode(out.getvalue()).decode("ascii")


def neighbourhood(data, boxes, k):
    a, _, c, _ = boxes[k]
    view = np.full((384, 384), 3, "u1")
    for j, (y, _, x, _) in enumerate(boxes):
        dy, dx = y - a + 128, x - c + 128
        if 0 <= dy <= 256 and 0 <= dx <= 256:
            view[dy : dy + 128, dx : dx + 128] = data[j]
    return view


def build(folder, target):
    with (folder / "focus.csv").open() as fp:
        trials = list(csv.DictReader(fp))
    cases = []
    for tag, cfg in CASES.items():
        boxes = cfg["boxes"]
        for name in MODELS:
            z = np.load(folder / (name + "-" + tag + ".npz"))
            ticks, binary, focused = [z[key] for key in ("patch", "final", "focused")]
            ref = np.where(z["valid"], z["truth"], 3)
            rows = [r for r in trials if r["surface"] == tag and r["model"] == name]
            assert len(boxes) == len(rows)
            for k, r in enumerate(rows):
                assert k == int(r["region"])
                start, extra, auto = [
                    int(r[key]) for key in ("start", "focus_calls", "score_auto")
                ]
                stop = start + extra
                baseline = neighbourhood(np.where(ticks <= stop, binary, 2), boxes, k)
                focus = focused[k]
                complete = neighbourhood(binary, boxes, k)
                for candidate in (focus, baseline):
                    assert np.array_equal(candidate == 3, complete == 3)
                    assert not np.any((candidate != 2) & (candidate != complete))
                np.testing.assert_array_equal(focus[128:256, 128:256], binary[k])
                assert extra <= auto
                cases.append(
                    dict(
                        scroll=int(tag[5:9]),
                        model=MODELS.index(name),
                        region=k,
                        y=boxes[k][0],
                        x=boxes[k][2],
                        start=start,
                        extra=extra,
                        auto=auto,
                        total=int(ticks.max()),
                        images=[
                            png(v)
                            for v in (
                                baseline,
                                focus,
                                complete,
                                neighbourhood(ref, boxes, k),
                            )
                        ],
                    )
                )
    assert (
        len(cases) == 246
        and len({(r["model"], r["scroll"], r["region"]) for r in cases}) == 246
    )
    page = Path(__file__).with_name("focus.html").read_text()
    target.write_text(
        page.replace("/*CASES*/", json.dumps(cases, separators=(",", ":")))
    )
    print(len(cases), "same-budget pairs with final and label controls")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("target", type=Path)
    a = p.parse_args()
    build(a.folder, a.target)
