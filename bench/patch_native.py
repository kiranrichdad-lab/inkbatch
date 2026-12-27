"""Check native pilot previews and focus requests against the ordinary CPU trial."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .run import CASES


def verify(root, baseline, runs, output):
    checks = []
    for tag, cfg in CASES.items():
        ref = np.load(baseline / ("reader-v3-" + tag + ".npz"))["final"]
        m = np.load(runs / ("reader-v3-" + tag + ".npz"))
        for mode in ["half", "focus"]:
            folder = root / ("native-" + mode + "-" + tag)
            full = np.load(folder / "complete" / "scores.npy")
            np.testing.assert_array_equal(ref, full)
            info = json.loads((folder / "preview" / "receipt.json").read_text())
            n = info["calls"]
            assert n == info["total"] // (2 if mode == "half" else 4)
            expected = np.where(m["patch"] <= n, m["final"] * 255, 127)
            got = np.stack(
                [
                    np.asarray(Image.open(folder / "preview" / f"region-{k:04d}.tif"))
                    for k in range(len(cfg["boxes"]))
                ]
            )
            np.testing.assert_array_equal(expected, got)
            record = dict(
                surface=tag,
                mode=mode,
                preview_calls=n,
                total=info["total"],
                preview_pixels=got.size,
                changed_at_finish=0,
                final_scores=full.size,
                score_mismatches=0,
            )
            if mode == "focus":
                f = json.loads((folder / "focus" / "receipt.json").read_text())
                assert f["focus"] == 0
                focused = np.asarray(Image.open(folder / "focus" / "region-0000.tif"))
                np.testing.assert_array_equal(focused, m["final"][0] * 255)
                record.update(selected_region=0, additional_calls=f["calls"] - n)
            checks.append(record)
    output.write_text(json.dumps(checks, indent=2) + "\n")
    print(
        "Checked",
        len(checks),
        "runs and",
        sum(row["final_scores"] for row in checks),
        "score comparisons",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("native_root", "baseline", "trial", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    verify(a.native_root, a.baseline, a.trial, a.output)
