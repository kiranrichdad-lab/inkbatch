"""Drop and restore each requested real CT block individually in a private copy."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from inkbatch import Refresh, Surface, exposure

from .controls import Memo, setup
from .fetch import FILES
from .report import examples
from .run import CASES, reference


def count(x):
    return int(np.count_nonzero(x))


def measure(folder, tag, cfg, dest, model, backend):
    boxes = cfg["boxes"]
    with np.load(dest / (tag + ".npz")) as base:
        full = base["separate"]
        valid = base["valid"]
        ink = base["ink"]
    src = Surface(folder, allow_missing=True, pool109=True)
    live = Refresh(src, model.predict_probs, boxes)
    cold = live.refresh()
    np.testing.assert_array_equal(cold.scores, full)
    warm = live.refresh()
    np.testing.assert_array_equal(warm.scores, full)
    assert warm.model_calls == 0 and warm.loads == 0
    natural = np.stack(cold.exposed)
    summary = dict(
        n_requests=len(boxes),
        n_valid=count(valid),
        cold_calls=cold.model_calls,
        cold_loads=cold.loads,
        warm_calls=warm.model_calls,
        warm_loads=warm.loads,
        stat_checks=warm.stat_checks,
        missing=cold.missing,
        baseline_exposed=count(natural),
        baseline_exposed_valid=count(natural & valid),
        baseline_exposed_regions=count(natural.any(axis=(1, 2))),
    )
    # For display use the most labelled 2x2 square, drop its top-left block.
    _, y0, x0, indices = examples(boxes, valid)
    summary["display"] = [y0, x0, indices[0]]
    rows = []
    oracle = Memo(model)
    cold_src = Surface(folder, allow_missing=True, pool109=True)
    for k, (y, b, x, r) in enumerate(boxes):
        assert y % 128 == x % 128 == 0 and (b - y, r - x) == (128, 128)
        key = src.sep.join(map(str, (0, y // 128, x // 128)))
        f = folder / key
        backup = folder / "withheld"
        f.rename(backup)
        try:
            gap = live.refresh()
            assert gap.changed == (key,)
            gap_scores = np.stack(gap.scores)
            # Re-read every request in the upstream tiler. This comparison never
            # sees the session's version metadata, dependency graph or tile IDs.
            cold_src.clear()
            baseline, n = reference(oracle, cold_src, boxes, backend, False)
            np.testing.assert_array_equal(gap_scores, baseline)
            assert cold_src.missing == set(gap.missing)
        finally:
            backup.rename(f)
        after = live.refresh()
        assert after.changed == (key,) and after.missing == cold.missing
        restored = np.stack(after.scores)
        np.testing.assert_array_equal(restored, full)
        np.testing.assert_array_equal(after.exposed, natural)
        exposed = np.stack([exposure(src, box, {key}) for box in boxes])
        np.testing.assert_array_equal(gap.exposed, exposed | natural)
        delta = gap_scores != full
        flips = (gap_scores >= 0.5) != (full >= 0.5)
        if (delta & ~exposed).any():
            raise AssertionError("unmarked change")
        outside = np.ones_like(valid)
        outside[k] = False
        correct = (full >= 0.5) == ink
        row = dict(
            index=k,
            withheld=key,
            gap_calls=gap.model_calls,
            restore_calls=after.model_calls,
            restore_loads=after.loads,
            independent_requests_tiles=n,
            gap_vs_reference_unequal=count(gap_scores != baseline),
            restored_unequal=count(restored != full),
            flagged=count(exposed),
            flagged_valid=count(exposed & valid),
            direct_valid=count(valid[k]),
            changed=count(delta),
            changed_unflagged=count(delta & ~exposed),
            flips=count(flips),
            flips_valid=count(flips & valid),
            flips_valid_elsewhere=count(flips & valid & outside),
            elsewhere_correct_to_wrong=count(correct & valid & outside & flips),
            elsewhere_wrong_to_correct=count(~correct & valid & outside & flips),
            elsewhere_exposed_valid=count(exposed & outside & valid),
            elsewhere_fully_observed_flips=count(flips & valid & outside & ~natural),
        )
        rows.append(row)
        if k == indices[0]:

            def square(a):
                return (
                    a[indices]
                    .reshape(2, 2, 128, 128)
                    .transpose(0, 2, 1, 3)
                    .reshape(256, 256)
                )

            np.savez_compressed(
                dest / (tag + "-demo.npz"),
                gap=square(gap_scores),
                restored=square(restored),
                flags=square(exposed),
                flips=square(flips),
                valid=square(valid),
                labels=square(ink),
                natural=square(natural),
            )
        if k % 5 == 0 or k == len(boxes) - 1:
            print(tag, k + 1, len(boxes), row["flips_valid_elsewhere"], flush=True)
    summary.update(
        totals={
            j: sum(row[j] for row in rows)
            for j in rows[0]
            if j not in ("index", "withheld")
        },
        cases_with_external_flips=sum(row["flips_valid_elsewhere"] > 0 for row in rows),
        model_calls_memo_gap_sweep=len(oracle.cache),
        trials=rows,
    )
    summary["restore_full_calls"] = cold.model_calls * len(boxes)
    summary["restore_full_loads"] = cold.loads * len(boxes)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("results", type=Path)
    args = p.parse_args()
    model, backend = setup(args.data)
    records = {}
    for tag, cfg in CASES.items():
        with TemporaryDirectory() as temp:
            root = Path(temp)
            prefix = tag + "/surface/"
            for name, (_, _, digest) in FILES.items():
                if name.startswith(prefix) and digest != "sparse":
                    f = root / name[len(prefix) :]
                    f.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(args.data / name, f)
            records[tag] = measure(root, tag, cfg, args.results, model, backend)
            (args.results / "gaps.json").write_text(
                json.dumps(records, indent=2) + "\n"
            )
            print(tag, records[tag]["totals"], flush=True)


if __name__ == "__main__":
    main()
