"""Export exact arrays and counts for the optional macOS scientific plot."""

import argparse
from pathlib import Path

import numpy as np

from .run import CASES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    root = p.parse_args().results
    for k, tag in enumerate(CASES):
        with (
            np.load(root / (tag + "-demo.npz")) as a,
            np.load(root / (tag + "-bounds.npz")) as b,
        ):
            np.testing.assert_array_equal(b["damaged"], a["gap"])
            flip = a["flips"]
            high = a["gap"] >= 0.5
            base = np.where(high, 1, 0)
            ref = a["restored"] >= 0.5
            all_mask = np.where(b["exposed"], 2, base)
            keep = b["decision"] != 127
            chosen = np.where(keep, base, 2)
            assert not np.any(flip & keep)
            matrix = np.stack([np.where(flip, 3, base), all_mask, chosen, ref])
            matrix.astype("u1").tofile(root / f"plot-{k}.bin")
            nums = [int((~b["exposed"]).sum()), int(keep.sum()), int(flip.sum())]
            (root / f"plot-{k}.txt").write_text(" ".join(map(str, nums)))
            print(tag, nums)


if __name__ == "__main__":
    main()
