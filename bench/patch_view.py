"""Pack measured maps and first-decision times into one offline HTML viewer."""

import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np

from .patch_plot import PICKS
from .patch_trial import CASES, ORDERS, split


def encode(data):
    # One byte per value, two per run length, split before uint16 overflow.
    a = data.astype("u1").ravel()
    cuts = np.unique(
        np.r_[
            0, np.flatnonzero(a[1:] != a[:-1]) + 1, np.arange(0, len(a), 65535), len(a)
        ]
    )
    sizes = np.diff(cuts)
    pack = np.stack([a[cuts[:-1]], sizes & 255, sizes >> 8], axis=1).astype("u1")
    np.testing.assert_array_equal(
        np.repeat(pack[:, 0], pack[:, 1].astype(int) + pack[:, 2].astype(int) * 256), a
    )
    return base64.b64encode(pack.tobytes()).decode("ascii")


def build(folder, output):
    models = ["reader-v3", "reader-v4", "argus-v3"]
    with (folder / "focus.csv").open() as f:
        focus = list(csv.DictReader(f))
    with (folder / "patches.csv").open() as f:
        rows = list(csv.DictReader(f))
    plots = []
    for (tag, cfg), ((y, x), step) in zip(CASES.items(), PICKS, strict=True):
        coords = [[a, c] for a, b, c, r in cfg["boxes"]]
        num = int(tag[5:9])
        entry = dict(
            id=num,
            coords=coords,
            start=coords.index([y + 128, x + 128]),
            at=step,
            models=[],
        )
        for name in models:
            z = np.load(folder / (name + "-" + tag + ".npz"))
            positive = z["truth"] & z["valid"]
            eligible = split(positive).sum(1) >= 32
            finish = np.stack([split(z[k]).max(1) for k in ORDERS])
            total = int(finish.max())
            assert z["final"].shape == (len(coords), 128, 128)
            m = dict(
                total=total,
                n=int(eligible.sum()),
                truth=encode(np.where(z["valid"], z["truth"], 3)),
                final=encode(z["final"]),
                ticks=[encode(z[k]) for k in ORDERS],
                count=[],
                focus=[],
            )
            for method, key in enumerate(ORDERS):
                counts = [
                    int((eligible & (finish[method] <= i)).sum())
                    for i in range(total + 1)
                ]
                refs = [
                    int(r["complete"])
                    for r in rows
                    if r["model"] == name and r["surface"] == tag and r["order"] == key
                ]
                assert counts[1:] == refs
                m["count"].append(counts)
            for r in focus:
                if r["model"] == name and r["surface"] == tag:
                    assert int(r["region"]) == len(m["focus"])
                    m["focus"].append(
                        [int(r[k]) for k in ("start", "score_auto", "focus_calls")]
                    )
            assert len(m["focus"]) == len(coords)
            entry["models"].append(m)
        plots.append(entry)
    template = Path(__file__).with_name("patch_view.html").read_text()
    output.write_text(
        template.replace("/*PAYLOAD*/", json.dumps(plots, separators=(",", ":")))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    build(a.folder, a.output)
