"""Build portable Reader v3 review projects. Consult labels only after predictions finish."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

from .fetch import check
from .run import CASES, labels
from .vc_focus import Geometry, check_volume, invoke


def read_map(folder, layer, g):
    parts = []
    for y, b, x, r in g.local:
        p = folder / layer / "0" / f"0.{y // 128}.{x // 128}"
        raw = np.fromfile(p, dtype="u1").reshape(17, 128, 128)
        if not np.array_equal(raw, np.broadcast_to(raw[8], raw.shape)):
            raise ValueError("Inconsistent planes")
        parts.append(raw[8])
    return np.stack(parts)


def build(args):
    args.output.mkdir(parents=True)
    rows = []
    for tag, config in CASES.items():
        check(args.data, tag)
        boxes = config["boxes"]
        g = Geometry(boxes)
        truth = labels(args.data / tag, boxes, "inklabels")
        mask = labels(args.data / tag, boxes, "validation_mask")
        for model in ("reader-v3", "reader-v4", "argus-v3"):
            run = args.runs / (model + "-" + tag)
            record = json.loads((run / "receipt.json").read_text())
            target = record["focus"]
            final = read_map(run, "04-Complete", g)
            focus = read_map(run, "03-Focus", g)
            if not np.isin(final, [32, 255]).all():
                raise ValueError("Final decisions expected")
            np.testing.assert_array_equal(final[target], focus[target])
            for region, active in [("all", slice(None)), (target, target)]:
                pred = final[active] == 255
                y = truth[active]
                m = mask[active]
                rows.append(
                    dict(
                        surface=tag,
                        model=model,
                        region=region,
                        valid=int(m.sum()),
                        label_ink=int((y & m).sum()),
                        model_ink=int((pred & m).sum()),
                        false_positive=int((pred & ~y & m).sum()),
                        false_negative=int((~pred & y & m).sum()),
                    )
                )
            if model != "reader-v3":
                continue
            root = args.output / tag
            root.mkdir()
            volumes = []
            for name in [
                record["volume_id"],
                "01-Preview",
                "02-Auto",
                "03-Focus",
                "04-Complete",
            ]:
                volumes.append(Path(shutil.copytree(run / name, root / name)))
            # Outside validation coverage, the label layer is deliberately silent.
            for name, pixels in [
                ("05-Labels", np.where(mask, np.where(truth, 255, 32), 0)),
                ("06-Disagreement", np.where(mask & ((final == 255) != truth), 255, 0)),
            ]:
                pixels = pixels.astype("u1")
                path = g.export(root, name, pixels)
                check_volume(path, args.bridge, g, pixels)
                volumes.append(path)
            p = root / "Review"
            p.mkdir()
            invoke(args.tool, "create", p, *volumes)
            saved = invoke(args.tool, "select", p, *g.coords(target))
            assert (
                len(saved["ids"]) == 7
                and g.resolve(saved, record["volume_id"]) == target
            )
            for f in ["regions.json", "receipt.json"]:
                shutil.copyfile(run / f, root / f)
            print(tag, "7 volumes ready")
    with (args.output / "validation.csv").open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("tool", "bridge", "data", "runs", "output"):
        p.add_argument(arg, type=Path)
    build(p.parse_args())
