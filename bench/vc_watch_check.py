"""Drive the live watcher with native BBox saves on three fresh picker projects."""

import json
import subprocess
import sys
import time

from .run import CASES
from .vc_focus import Geometry, invoke, parser


def check_picker(args, tag):
    folder = args.output / tag
    picker = folder / "Choose"
    g = Geometry(CASES[tag]["boxes"])
    # Select a noncentral patch. Write an invalid project-spanning box first.
    k = 0
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "bench.vc_focus",
        str(args.tool),
        str(args.bridge),
        str(args.data),
        str(folder),
        "--tag",
        tag,
        "--interactive",
    ]
    if args.baseline:
        cmd += ["--baseline", str(args.baseline)]
    logpath = args.output / (tag + ".log")
    with (
        logpath.open("w") as log,
        subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
        ) as p,
    ):

        def wait_for(text):
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline and p.poll() is None:
                if text in logpath.read_text():
                    return
                time.sleep(0.1)
            raise RuntimeError(logpath.read_text()[-450:])

        try:
            wait_for("Waiting for BBox.")
            invoke(
                args.tool, "select", picker, 0, 0, 0, g.shape[2] - 1, g.shape[1] - 1, 16
            )
            wait_for("wholly inside one requested patch")
            if (folder / "03-Focus").exists():
                raise AssertionError("Invalid request accepted")
            invoke(args.tool, "select", picker, *g.coords(k))
            if p.wait(timeout=150) != 0:
                raise RuntimeError(logpath.read_text()[-450:])
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
    rec = json.loads((folder / "receipt.json").read_text())
    assert rec["focus"] == k and rec["focus_pending"] == 0
    assert rec["selection"] == "watched-bbox"
    assert not (folder / "02-Auto").exists()
    print(
        tag,
        "rejected invalid BBox, completed selected region",
        k,
        "calls",
        rec["focus_extra"],
        flush=True,
    )


if __name__ == "__main__":
    args = parser().parse_args()
    args.output.mkdir(parents=True)
    for tag in CASES:
        check_picker(args, tag)
