"""Build a lossless decision replay from the pinned inputs. No model weights in HTML."""

import argparse
import base64
import gzip
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from bench.bounds import evaluate
from bench.controls import Memo, setup
from bench.fetch import FILES
from bench.run import CASES
from inkbatch import Refresh, Surface

CUTOFFS = [0.3, 0.4, 0.5, 0.6, 0.7]


def encode(buf):
    return base64.b64encode(gzip.compress(buf, compresslevel=4, mtime=0)).decode(
        "ascii"
    )


def bins(scores):
    return np.searchsorted(np.array(CUTOFFS, dtype="f"), scores, side="right").astype(
        "u1"
    )


def generate(src, tag, cfg, old, model, results):
    boxes = cfg["boxes"]
    with np.load(results / (tag + ".npz")) as a:
        ref, valid, ink = a["separate"], a["valid"], a["ink"]
    memo = Memo(model)
    session = Refresh(src, memo.predict_probs, boxes)
    original = session.refresh()
    np.testing.assert_array_equal(original.scores, ref)
    texture = np.stack([src.chunk(y // 128, x // 128)[8] for y, _, x, _ in boxes])
    hints = np.percentile(texture, [1, 99])
    ground = bins(ref) | (valid.astype("u1") << 3) | ((ink & valid).astype("u1") << 4)
    payload = dict(
        tag=tag,
        boxes=[[y, x] for y, _, x, _ in boxes],
        levels=hints.tolist(),
        shape=cfg["shape"],
        surface=cfg["key"],
        missing=original.missing,
        ref=encode(ground.tobytes()),
        ct=encode(texture.tobytes()),
        trials=[],
    )
    expected = []
    base = None
    for k in range(-1, len(boxes)):
        if k >= 0:
            y, _, x, _ = boxes[k]
            name = src.sep.join(map(str, (0, y // 128, x // 128)))
            a = src.path / name
            backup = src.path / "hold"
            a.rename(backup)
        try:
            interval = session.bounds()
            gap = session.refresh()
            metrics = evaluate(interval, gap, ref, valid, ink, k if k >= 0 else None)
            recorded = old["original" if k < 0 else "trials"]
            recorded = recorded if k < 0 else recorded[k]
            for key, val in metrics.items():
                if val != recorded[key]:
                    raise ValueError((tag, k, key, val, recorded[key]))
            damaged = np.stack(gap.scores)
            lo, hi = np.stack(interval.lower), np.stack(interval.upper)
            exposed = np.stack(gap.exposed)
            words = (
                bins(damaged).astype("<u2")
                | (bins(lo).astype("<u2") << 3)
                | (bins(hi).astype("<u2") << 6)
                | (exposed.astype("<u2") << 9)
            )
            if k < 0:
                base = words
            info = dict(
                raw=encode((words if k < 0 else words ^ base).astype("<u2").tobytes()),
                skipped=interval.skipped,
                calls=interval.model_calls,
            )
            payload["trials"].append(info)
            checks = []
            for threshold in CUTOFFS:
                true = ref >= threshold
                flip = true != (damaged >= threshold)
                keep = (lo >= threshold) | (hi < threshold)
                if np.any(keep & flip) or np.any(~keep & ~exposed):
                    raise ValueError("decision consistency")
                extra = keep & exposed & valid
                outside = flip & valid
                if k >= 0:
                    outside[k] = False
                checks.append(
                    [
                        int(arr.sum())
                        for arr in (
                            valid,
                            valid & ~exposed,
                            keep & valid,
                            flip & valid,
                            outside,
                            keep & flip & valid,
                            extra,
                            extra & (true != ink),
                            extra & true,
                            extra & true & ink,
                            flip,
                        )
                    ]
                )
            expected.append(
                dict(
                    index=k,
                    stats=checks,
                    sha256=hashlib.sha256(words.astype("<u2").tobytes()).hexdigest(),
                )
            )
        finally:
            if k >= 0:
                backup.rename(a)
        if (k + 1) % 8 == 0:
            print(tag, k + 1, flush=True)
    return payload, dict(
        checks=expected,
        ref=hashlib.sha256(ground.tobytes()).hexdigest(),
        ct=hashlib.sha256(texture.tobytes()).hexdigest(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    model, _ = setup(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    previous = json.loads(Path("evidence/bounds.json").read_text())
    for tag, cfg in CASES.items():
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            prefix = tag + "/surface/"
            for name, (_, _, checksum) in FILES.items():
                if name.startswith(prefix) and checksum != "sparse":
                    dst = folder / name[len(prefix) :]
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(args.data / name, dst)
            src = Surface(folder, pool109=True, allow_missing=True)
            data, test = generate(src, tag, cfg, previous[tag], model, args.results)
            for ext, value in (("data", data), ("truth", test)):
                path = args.out / f"{tag}.{ext}.json"
                path.write_text(json.dumps(value, separators=(",", ":")) + "\n")
                print(path, path.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
