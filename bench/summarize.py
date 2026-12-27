"""Join two independently executed outage sweeps and check their denominators."""

import argparse
import json
from pathlib import Path

from .run import CASES


def summarize(root):
    gaps = json.loads((root / "gaps.json").read_text())
    bounds = json.loads((root / "bounds.json").read_text())
    if set(gaps) != set(bounds) or set(gaps) != set(CASES):
        raise ValueError("run both sweeps on all surfaces")
    by_case = {}
    for tag, cfg in CASES.items():
        a, b = gaps[tag], bounds[tag]
        totals = b["totals"]
        assert len(a["trials"]) == len(b["trials"]) == len(cfg["boxes"])
        assert totals["valid"] == len(cfg["boxes"]) * a["n_valid"]
        assert totals["valid_outside"] == totals["valid"] - a["n_valid"]
        assert totals["retained_valid"] + totals["withheld_valid"] == totals["valid"]
        assert (
            totals["retained_valid"] - totals["full_exposure_mask_retained"]
            == totals["recovered_valid"]
        )
        for i, (x, y) in enumerate(zip(a["trials"], b["trials"], strict=True)):
            assert x["index"] == y["index"] == i
            assert x["flips_valid"] == y["flips_valid"]
            assert x["flips_valid_elsewhere"] == y["flips_outside_valid"]
            assert x["flips"] == y["flips_all"]
            assert not any(
                (
                    x["restored_unequal"],
                    x["gap_vs_reference_unequal"],
                    y["retained_flips"],
                    y["interval_violations"],
                )
            )
        by_case[tag] = dict(
            trials=a["n_requests"],
            valid_once=a["n_valid"],
            trials_with_neighbor_flips=a["cases_with_external_flips"],
            restore_full_calls=a["restore_full_calls"],
            restore_full_loads=a["restore_full_loads"],
            **{
                k: a["totals"][k]
                for k in (
                    "restore_calls",
                    "restore_loads",
                    "elsewhere_correct_to_wrong",
                    "elsewhere_wrong_to_correct",
                    "elsewhere_fully_observed_flips",
                )
            },
            **totals,
        )
    total = {
        k: sum(row[k] for row in by_case.values()) for k in next(iter(by_case.values()))
    }
    return dict(per_scroll=by_case, pooled=total)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    path = p.parse_args().results
    out = summarize(path)
    (path / "combined.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["pooled"], indent=2))
