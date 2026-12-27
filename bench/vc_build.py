"""Build against the tested VC3D release, without changing the application or installing dependencies."""

import argparse
import hashlib
import json
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--offline", action="store_true", help="Use previously cached verified headers"
    )
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    spec = json.loads((here / "vc_headers.json").read_text())
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("This build recipe targets arm64 macOS.")
    f = (args.app / "Contents" / "Frameworks").resolve(strict=True)
    for lib, sha in spec["libraries"].items():
        if digest((f / lib).read_bytes()) != sha:
            raise SystemExit("Unexpected VC3D library: " + lib)
    root = args.output.resolve()
    h = root / "include"
    h.mkdir(parents=True, exist_ok=True)

    def header(item):
        name, (remote, sha) = item
        local = h / name
        if not local.is_file() and not args.offline:
            with urlopen(
                "https://raw.githubusercontent.com/" + remote, timeout=35
            ) as r:
                data = r.read(2_000_000)
            if digest(data) != sha:
                raise ValueError("Unexpected download: " + name)
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(data)
        if digest(local.read_bytes()) != sha:
            raise ValueError("Header mismatch: " + name)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(header, spec["headers"].items()))
    # Only the OpenCV core module's public types are used.
    (h / "opencv2/opencv_modules.hpp").write_text("#define HAVE_OPENCV_CORE\n")
    frameworks = root / "Frameworks"
    if not frameworks.exists():
        frameworks.symlink_to(f, target_is_directory=True)
    if not frameworks.is_symlink() or frameworks.resolve() != f:
        raise ValueError("Wrong frameworks directory")
    b = root / "bin"
    b.mkdir(exist_ok=True)
    flags = [
        "-Wall",
        "-Wextra",
        "-Werror",
        "-isystem",
        str(h),
        "-L" + str(f),
        "-Wl,-rpath," + str(f),
    ]
    subprocess.run(
        [
            "clang++",
            "-std=c++20",
            "-O1",
            *flags,
            here / "vc_project.cpp",
            "-lvc_core",
            f / "libopencv_core.413.dylib",
            "-o",
            b / "project",
        ],
        check=True,
    )
    subprocess.run(
        [
            "clang",
            "-std=c99",
            "-O2",
            "-dynamiclib",
            *flags,
            here / "inkbatch_vcr.c",
            "-lvc_reader_c",
            "-o",
            b / "libinkreader.dylib",
        ],
        check=True,
    )
    print("Built native helpers in", b)


if __name__ == "__main__":
    main()
