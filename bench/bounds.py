"""Test selective threshold output on the identical 82 separate block outages."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from inkbatch import Refresh, Surface

from .controls import Memo, setup
from .fetch import FILES
from .gaps import count
from .report import examples
from .run import CASES


def evaluate(result, gap, observed, valid, ink, direct):
    lo, hi = np.stack(result.lower), np.stack(result.upper)
    damaged = np.stack(gap.scores)
    exposed = np.stack(gap.exposed)
    decisions = np.stack(result.decisions())
    keep = decisions != 127
    ref = observed >= 0.5
    diff = ref != (damaged >= 0.5)
    if np.any(lo > hi) or np.any(~keep & ~exposed):
        raise AssertionError("invalid interval or abstention")
    for candidate in [observed, damaged]:
        if ((candidate < lo) | (candidate > hi)).any():
            raise AssertionError("interval failed")
        if np.any(keep & ((candidate >= 0.5) != (decisions == 255))):
            raise AssertionError("unstable emitted decision")
    outside = np.ones_like(valid)
    if direct is not None:
        outside[direct] = False
    return dict(
        output_pixels=keep.size,
        valid=count(valid),
        valid_outside=count(valid & outside),
        full_exposure_mask_retained=count(valid & ~exposed),
        exposed_valid=count(valid & exposed),
        retained_valid=count(keep & valid),
        recovered_valid=count(keep & exposed & valid),
        recovered_valid_disagree_ink=count(keep & exposed & valid & (ref != ink)),
        retained_disagree_ink=count(keep & valid & (ref != ink)),
        retained_all=count(keep),
        retained_flips=count(keep & diff),
        withheld_valid=count(~keep & valid),
        flips_all=count(diff),
        flips_valid=count(diff & valid),
        flips_outside_valid=count(diff & valid & outside),
        evaluated_tiles=result.model_calls,
        skipped_tiles=result.skipped,
        interval_violations=count(
            (observed < lo) | (observed > hi) | (damaged < lo) | (damaged > hi)
        ),
    )


def measure(src, tag, cfg, dest, model):
    with np.load(dest / (tag + ".npz")) as a:
        observed = a["separate"]
        valid = a["valid"]
        ink = a["ink"]
    boxes = cfg["boxes"]
    memo = Memo(model)
    session = Refresh(src, memo.predict_probs, boxes)
    baseline = session.refresh()
    np.testing.assert_array_equal(baseline.scores, observed)
    natural = evaluate(session.bounds(), baseline, observed, valid, ink, None)
    rows = []
    _, _, _, indices = examples(boxes, valid)
    for k, (y, b, x, r) in enumerate(boxes):
        key = src.sep.join(map(str, (0, y // 128, x // 128)))
        path = src.path / key
        backup = src.path / "removed"
        path.rename(backup)
        try:
            # The interval algorithm gets no pixels from the missing file.
            bounded = session.bounds()
            gap = session.refresh()
            assert set(bounded.missing) == set(baseline.missing) | {key}
            flags = evaluate(bounded, gap, observed, valid, ink, k)
            rows.append(dict(index=k, **flags))
            if k == indices[0]:

                def square(a):
                    return (
                        np.stack(a)[indices]
                        .reshape(2, 2, 128, 128)
                        .transpose(0, 2, 1, 3)
                        .reshape(256, 256)
                    )

                np.savez_compressed(
                    dest / (tag + "-bounds.npz"),
                    decision=square(bounded.decisions()),
                    exposed=square(gap.exposed),
                    damaged=square(gap.scores),
                )
        finally:
            backup.rename(path)
        if k % 8 == 0:
            print(tag, k + 1, len(boxes), flush=True)
    return dict(
        original=natural,
        totals={k: sum(row[k] for row in rows) for k in rows[0] if k != "index"},
        trials=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("results", type=Path)
    args = p.parse_args()
    model, _ = setup(args.data)
    records = {}
    for tag, cfg in CASES.items():
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            prefix = tag + "/surface/"
            for name, (_, _, digest) in FILES.items():
                if name.startswith(prefix) and digest != "sparse":
                    f = folder / name[len(prefix) :]
                    f.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(args.data / name, f)
            src = Surface(folder, pool109=True, allow_missing=True)
            records[tag] = measure(src, tag, cfg, args.results, model)
            (args.results / "bounds.json").write_text(
                json.dumps(records, indent=2) + "\n"
            )
            print(tag, records[tag]["totals"], flush=True)


if __name__ == "__main__":
    main()
