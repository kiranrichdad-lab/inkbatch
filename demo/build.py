"""Assemble a single-file, offline client. Run after demo.export."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    demo = Path(__file__).resolve().parent
    root = demo.parent
    report = json.loads((root / "evidence/combined.json").read_text())
    tags = list(json.loads((root / "bench/cases.json").read_text()))
    payload = dict(
        report=report,
        scrolls=[
            json.loads((args.replay / (tag + ".data.json")).read_text()) for tag in tags
        ],
    )
    truth = [
        json.loads((args.replay / (tag + ".truth.json")).read_text()) for tag in tags
    ]
    page = (demo / "page.html").read_text()
    for key, value in [
        ("/*CSS*/", "style.css"),
        ("/*CORE*/", "core.js"),
        ("/*APP*/", "app.js"),
    ]:
        page = page.replace(key, (demo / value).read_text())
    data = json.dumps(payload, separators=(",", ":"))
    if "<" in data:
        raise ValueError("unsafe inlined dataset")
    dest = root / "docs"
    dest.mkdir(exist_ok=True)
    (dest / "index.html").write_text(page.replace("__DATA__", data))
    (dest / ".nojekyll").touch()
    (root / "evidence/browser-checks.json").write_text(
        json.dumps(truth, separators=(",", ":")) + "\n"
    )
    print("HTML bytes", (dest / "index.html").stat().st_size)


if __name__ == "__main__":
    main()
