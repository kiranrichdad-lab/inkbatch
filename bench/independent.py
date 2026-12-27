"""Cross-check exposure and retained positives without the planner or stitcher."""

import argparse
import json
from pathlib import Path

import numpy as np

from inkbatch import Surface

from .controls import setup
from .run import CASES


def audit(data, out, tag, cfg, model, backend):
    prior = json.loads((out / "bounds.json").read_text())[tag]
    src = Surface(data / tag / "surface", pool109=True, allow_missing=True)
    with np.load(out / (tag + ".npz")) as a:
        valid, ink, ref = a["valid"], a["ink"], a["separate"]
    boxes = cfg["boxes"]
    w = np.hanning(256).astype("f")
    weight = np.maximum(np.outer(w, w), 0.001)

    def starts(n):
        return sorted(set(range(0, n - 255, 192)) | {n - 256})

    links = []
    for j in starts(src.shape[1]):
        for i in starts(src.shape[2]):
            clips = []
            for k, (y, b, x, r) in enumerate(boxes):
                t, left = max(j, y), max(i, x)
                u, v = min(j + 256, b), min(i + 256, r)
                if t < u and left < v:
                    clips.append(
                        (
                            np.s_[k, t - y : u - y, left - x : v - x],
                            np.s_[t - j : u - j, left - i : v - i],
                        )
                    )
            if clips:
                block = src[:, j : j + 256, i : i + 256]
                p = model.predict_probs(
                    backend.normalize_stack_zscore(block)[None, None]
                )[0, 0]
                links.append((j, i, clips, p))
    pre = [tuple(int(i) * 128 for i in name.split(src.sep)[1:]) for name in src.missing]
    ever = np.zeros_like(valid)
    records = []
    for k, (y, _, x, _) in enumerate(boxes):
        low, high, denom = np.zeros((3, *ref.shape), "f")
        exposed = np.zeros_like(valid)
        for j, i, clips, p in links:
            unknown = any(
                a < j + 256 and a + 128 > j and b < i + 256 and b + 128 > i
                for a, b in [*pre, (y, x)]
            )
            for dst, sl in clips:
                denom[dst] += weight[sl]
                if unknown:
                    high[dst] += weight[sl]
                    exposed[dst] = True
                else:
                    v = weight[sl] * p[sl]
                    low[dst] += v
                    high[dst] += v
        assert (denom > 0).all()
        low /= denom
        high /= denom
        assert ((ref >= low) & (ref <= high)).all()
        extra = valid & exposed & ((low >= 0.5) | (high < 0.5))
        target = prior["trials"][k]
        assert extra.sum() == target["recovered_valid"]
        assert (extra & ((ref >= 0.5) != ink)).sum() == target[
            "recovered_valid_disagree_ink"
        ]
        ever |= extra

        def stats(mask):
            return dict(
                tp=int((mask & ink & (ref >= 0.5)).sum()),
                fp=int((mask & ~ink & (ref >= 0.5)).sum()),
                tn=int((mask & ~ink & (ref < 0.5)).sum()),
                fn=int((mask & ink & (ref < 0.5)).sum()),
            )

        records.append(stats(extra))
    return dict(
        extra_across_trials={key: sum(r[key] for r in records) for key in records[0]},
        extra_distinct_once_or_more=stats(ever),
        checked_trials=len(records),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("results", type=Path)
    args = p.parse_args()
    model, backend = setup(args.data)
    by_tag = {
        tag: audit(args.data, args.results, tag, cfg, model, backend)
        for tag, cfg in CASES.items()
    }
    (args.results / "independent.json").write_text(json.dumps(by_tag, indent=2) + "\n")
    print(by_tag)
