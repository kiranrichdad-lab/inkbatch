import hashlib
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def run(app, p, seconds=4, layer="03-Focus"):
    with TemporaryDirectory(dir="/tmp") as d:
        env = dict(
            os.environ,
            HOME=d,
            CFFIXED_USER_HOME=d,
            TMPDIR=d,
            VC3D_CONFIG_DIR=d,
            XDG_DATA_HOME=d + "/data",
            XDG_CONFIG_HOME=d,
            XDG_CACHE_HOME=d + "/cache",
        )
        env["QT_QPA_PLATFORM"] = "offscreen"
        h = hashlib.sha1(str(p.resolve()).encode()).hexdigest()
        (Path(d) / "VC3D.ini").write_text(
            "[viewer]\nusername=InkBatch\nremote_cache_dir="
            + d
            + "/cache\n[project]\nshow_open_data_catalog_on_startup=false\nauto_open=0\n[overlay_state]\n"
            + h
            + "\\volume_id="
            + layer
            + "\n"
            + h
            + "\\opacity=0.82\n"
            + h
            + "\\colormap=viridis\n"
            + h
            + "\\intensity_as_alpha=true\n"
        )
        with (Path(d) / "out").open("w") as log:
            proc = subprocess.Popen(
                [str(app.resolve()), "--project", str(p.resolve())],
                env=env,
                cwd=d,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                try:
                    proc.wait(timeout=seconds)
                except subprocess.TimeoutExpired:
                    pass
                status = proc.poll()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=4)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
        output = (Path(d) / "out").read_text(errors="replace")
        return status, output


def main():
    import argparse
    import json
    import shutil

    parser = argparse.ArgumentParser(
        description="Isolated offscreen startup check with a missing-project control."
    )
    for arg in ["app", "runs", "report"]:
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    if a.report.exists():
        raise FileExistsError(a.report)
    marker = "no normal_grids entries in project"
    with TemporaryDirectory(dir="/tmp") as tmp:
        rc, log = run(a.app, Path(tmp) / "missing.vcproj")
        if rc != 2 or marker in log or "Error:" not in log:
            raise RuntimeError(f"Missing-project control failed, {rc}, {log[-240:]}")
    projects = sorted(a.runs.glob("*/Complete/inkbatch.vcproj"))
    if len(projects) != 9:
        raise ValueError("Expected nine complete projects")
    out = []
    for original in projects:
        with TemporaryDirectory(dir="/tmp") as root:
            work = Path(root) / "moved"
            shutil.copytree(original.parents[1], work)
            p = work / "Complete" / "inkbatch.vcproj"
            for v in json.loads(p.read_text())["volumes"]:
                loc = Path(v["location"])
                file = (p.parent / loc).resolve()
                if (
                    loc.is_absolute()
                    or not file.is_relative_to(work.resolve())
                    or not (file / "0" / ".zarray").is_file()
                ):
                    raise ValueError("Nonportable layer")
            s, log = run(a.app, p)
            recognized = marker in log
            ok = s is None and recognized and "Error: " not in log
            print(original.parts[-3], s, recognized, ok, flush=True)
            if not ok:
                raise RuntimeError(log[-700:])
            out.append(
                dict(
                    run=original.parts[-3],
                    loaded=recognized,
                    running_4s=s is None,
                    opengl_unavailable="QOpenGLWidget is not supported" in log,
                    ok=ok,
                )
            )
    a.report.write_text(
        json.dumps(dict(missing_project_exit=rc, projects=out), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
