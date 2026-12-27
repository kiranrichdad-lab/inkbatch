"""VC3D BBox-driven scheduling on three pinned, flattened surface samples."""

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np

from inkbatch.__main__ import load_model
from inkbatch.progressive import Progressive

from .early import OPTIONAL
from .fetch import check, verify
from .inkbatch_vcr import NativeSurface
from .run import CASES


def invoke(tool, op, folder, *args):
    p = folder / "inkbatch.vcproj"
    result = subprocess.run(
        [str(tool.resolve()), op, str(p), *map(str, args)],
        capture_output=True,
        text=True,
        timeout=45,
    )
    if result.returncode:
        raise RuntimeError(f"VC3D {op} failed: {result.stderr[-650:]}")
    messages = [
        line[9:] for line in result.stdout.splitlines() if line.startswith("INKBATCH ")
    ]
    if len(messages) != 1:
        raise ValueError("Missing native project receipt")
    return json.loads(messages[0])


def wait_for_box(tool, picker, geometry, base, *, timeout=1800, interval=0.4):
    """Watch the private picker's atomic saves. Read the native state only after a change."""
    project = picker / "inkbatch.vcproj"
    deadline = time.monotonic() + timeout
    previous = None
    while time.monotonic() < deadline:
        before = project.read_bytes()
        if before != previous:
            previous = before
            state = invoke(tool, "inspect", picker)
            if project.read_bytes() != before:
                previous = None
                continue
            try:
                return geometry.resolve(state, base)
            except ValueError as exc:
                print(f"Waiting for BBox. {exc}", flush=True)
        time.sleep(interval)
    raise TimeoutError("No valid VC3D selection within the allotted time")


class Geometry:
    """Local XY in VC3D. Keep the inference grid in the original parent coordinates."""

    def __init__(self, boxes):
        self.boxes = boxes
        if (
            not boxes
            or len(set(map(tuple, boxes))) != len(boxes)
            or any(
                b - y != 128 or r - x != 128 or min(x, y) < 0 or y % 128 or x % 128
                for y, b, x, r in boxes
            )
        ):
            raise ValueError("Expected distinct aligned 128-square sample boxes")
        cy, cx = [sum(b[i] for b in boxes) / len(boxes) for i in (0, 2)]
        self.central = min(
            range(len(boxes)),
            key=lambda k: (boxes[k][0] - cy) ** 2 + (boxes[k][2] - cx) ** 2,
        )
        y, _, x, _ = boxes[self.central]
        dy = max(abs(b[0] - y) for b in boxes)
        dx = max(abs(b[2] - x) for b in boxes)
        self.oy, self.ox = y - dy, x - dx
        self.shape = (17, 2 * dy + 128, 2 * dx + 128)
        self.local = [
            (y - self.oy, b - self.oy, x - self.ox, r - self.ox) for y, b, x, r in boxes
        ]

    def coords(self, k):
        y, b, x, r = self.local[k]
        return (x, y, 0, r - 1, b - 1, 16)

    def resolve(self, state, base):
        if state.get("active") != base or state.get("enabled") is not True:
            raise ValueError("Select the CT base volume and enable BBox")
        low, high = state.get("low"), state.get("high")
        if not all(isinstance(v, list) and len(v) == 3 for v in [low, high]):
            raise ValueError("Missing XYZ corners")
        for a, b, n in zip(low, high, self.shape[::-1], strict=True):
            if (
                not all(type(f) in (int, float) and math.isfinite(f) for f in [a, b])
                or not 0 <= a <= b < n
            ):
                raise ValueError("Invalid bounds")
        # Inclusive max in VC3D. Never snap across gaps or span multiple requested regions.
        for i, (y, b, x, r) in enumerate(self.local):
            if x <= low[0] <= high[0] < r and y <= low[1] <= high[1] < b:
                return i
        raise ValueError("Choose a box wholly inside one requested patch")

    def export(self, root, name, patches):
        path = root / name
        arr = path / "0"
        arr.mkdir(parents=True)
        d, h, w = self.shape

        def write(p, data):
            p.write_text(json.dumps(data, indent=2) + "\n")

        write(path / ".zgroup", dict(zarr_format=2))
        write(
            path / "meta.json",
            dict(
                type="vol",
                uuid=name,
                name=name,
                format="zarr",
                width=w,
                height=h,
                slices=d,
                voxelsize=1.0,
                min=0.0,
                max=255.0,
            ),
        )
        write(
            arr / ".zarray",
            dict(
                zarr_format=2,
                shape=self.shape,
                chunks=[d, 128, 128],
                dtype="|u1",
                compressor=None,
                fill_value=0,
                order="C",
                filters=None,
                dimension_separator=".",
            ),
        )
        for (y, b, x, r), v in zip(self.local, patches, strict=True):
            if v.dtype != np.uint8 or v.shape not in [(128, 128), (17, 128, 128)]:
                raise ValueError("Wrong block")
            np.broadcast_to(v, (17, 128, 128)).tofile(arr / f"0.{y // 128}.{x // 128}")
        return path


def check_volume(path, bridge, geom, patches):
    with NativeSurface(path / "0", bridge) as data:
        if data.shape != geom.shape:
            raise ValueError("Incorrect volume extent")
        for (y, b, x, r), v in zip(geom.local, patches, strict=True):
            actual = data[:, y:b, x:r]
            np.testing.assert_array_equal(actual, np.broadcast_to(v, (17, 128, 128)))
        return data.native_samples


def encode(d):
    # Keep unrequested areas at zero. Above threshold is a model prediction only.
    return np.where(d == 0, 32, d).astype("u1")


def run(args, tag, model, folder):
    check(args.data, tag)
    modelfile = (args.data if model == "reader-v3" else args.models) / (
        model + "-int8.onnx"
    )
    if model in OPTIONAL:
        verify(modelfile, *OPTIONAL[model])
    predict = load_model(modelfile, threads=3)
    boxes = CASES[tag]["boxes"]
    g = Geometry(boxes)
    folder.mkdir(parents=True)
    ct = "CT-" + tag
    with NativeSurface(
        args.data / tag / "surface", args.bridge, pool109=True, allow_missing=True
    ) as src:
        calls = 0

        def counter(x):
            nonlocal calls
            calls += 1
            return predict(x)

        live = Progressive(src, counter, boxes, order="patch", pin_fill=True)
        n = len(live.order)
        start = n // 4
        preview = np.stack(live.advance(start).decisions())
        ct_data = [src[:, y:b, x:r] for y, b, x, r in boxes]
        volumes = []
        samples = 0

        def add(name, patches):
            nonlocal samples
            p = g.export(folder, name, patches)
            samples += check_volume(p, args.bridge, g, patches)
            volumes.append(p)

        add(ct, ct_data)
        add("01-Preview", encode(preview))
        picker = folder / "Choose"
        picker.mkdir()
        invoke(args.tool, "create", picker, *volumes)
        choices = [
            dict(region=k, local_xyz_inclusive=g.coords(k), parent_y0_y1_x0_x1=box)
            for k, box in enumerate(boxes)
        ]
        (folder / "regions.json").write_text(json.dumps(choices, indent=2) + "\n")
        if args.interactive:
            print(
                f"Open {picker.resolve()}/inkbatch.vcproj in VC3D. Keep {ct} selected."
            )
            print(
                "Enter the two XYZ corners inside a single region in the BBox fields. Enable BBox. See regions.json."
            )
            print("Suggested Min and Max", g.coords(g.central))
            print(
                "Set both corners before enabling BBox. Watching for up to 30 minutes.",
                flush=True,
            )
            k = wait_for_box(args.tool, picker, g, ct)
        else:
            requested = args.region if args.region is not None else g.central
            if not 0 <= requested < len(boxes):
                raise ValueError("Unknown region")
            invoke(args.tool, "select", picker, *g.coords(requested))
            k = g.resolve(invoke(args.tool, "inspect", picker), ct)
            if k != requested:
                raise ValueError("Incorrect saved selection")
        extra = live.prioritize(k)
        chosen = live.advance(start + extra)
        after = np.stack(chosen.decisions())
        if calls != start + extra or np.any(after[k] == 127):
            raise AssertionError("Focus did not finish or exceeded budget")
        # Run the normal policy independently. No extra reference run in interactive mode.
        if not args.interactive:
            auto = Progressive(src, predict, boxes, order="patch", pin_fill=True)
            normal = np.stack(auto.advance(start + extra).decisions())
            add("02-Auto", encode(normal))
        add("03-Focus", encode(after))

        def project(dest):
            dest.mkdir()
            state = invoke(args.tool, "create", dest, *volumes)
            if sorted(state["ids"]) != sorted(p.name for p in volumes):
                raise ValueError("Missing project volume")
            saved = invoke(args.tool, "select", dest, *g.coords(k))
            if g.resolve(saved, ct) != k:
                raise ValueError("Focus round trip failed")
            print(
                "Open",
                dest.resolve() / "inkbatch.vcproj",
                "and choose the 03-Focus overlay.",
                flush=True,
            )

        project(folder / "Review")

        done = live.advance(n)
        scores = np.stack(done.lower)
        np.testing.assert_array_equal(scores, np.stack(done.upper))
        np.testing.assert_array_equal(chosen.lower[k], scores[k])
        np.testing.assert_array_equal(chosen.upper[k], scores[k])
        if calls != n or len(set(live.order)) != n:
            raise AssertionError("Duplicate model work")
        final = np.stack(done.decisions())
        for d in [preview, after]:
            np.testing.assert_array_equal(d[d != 127], final[d != 127])
        add("04-Complete", encode(final))
        project(folder / "Complete")
        rec = dict(
            surface=tag,
            model=model,
            regions=len(boxes),
            volume_id=ct,
            selection="watched-bbox" if args.interactive else "native-setter",
            focus=k,
            native_box=g.coords(k),
            parent_row_col_offset=[g.oy, g.ox],
            calls_before=start,
            focus_extra=extra,
            calls_total=n,
            preview_pending=int((preview[k] == 127).sum()),
            focus_pending=int((after[k] == 127).sum()),
            output_samples_verified=samples,
            scores=scores.size,
        )
        if not args.interactive:
            np.testing.assert_array_equal(normal[normal != 127], final[normal != 127])
            rec.update(
                auto_pending=int((normal[k] == 127).sum()),
                auto_control_calls=start + extra,
            )
        if getattr(args, "baseline", None):
            ref = np.load(args.baseline / (model + "-" + tag + ".npz"))["final"]
            np.testing.assert_array_equal(scores, ref)
            if ref.dtype != scores.dtype or scores.tobytes() != ref.tobytes():
                raise AssertionError("Final scores differ")
            rec.update(reference_mismatches=0)
        (folder / "receipt.json").write_text(json.dumps(rec, indent=2) + "\n")
        print(json.dumps(rec), flush=True)
        return rec, live


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["tool", "bridge", "data", "output"]:
        p.add_argument(name, type=Path)
    p.add_argument("--tag", choices=list(CASES), default=next(iter(CASES)))
    p.add_argument("--models", type=Path)
    p.add_argument("--model", choices=["reader-v3", *OPTIONAL], default="reader-v3")
    p.add_argument("--baseline", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--interactive", action="store_true")
    mode.add_argument("--region", type=int)
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    if args.model in OPTIONAL and not args.models:
        raise SystemExit("Supply --models for additional models")
    run(args, args.tag, args.model, args.output)
