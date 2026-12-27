"""Audit exact completion times and annotation overlap without changing the scheduler."""

import argparse
from pathlib import Path

import numpy as np

from .early import write
from .patch_trial import CASES, ORDERS, split


def audit(folder):
    rows = []
    for tag, cfg in CASES.items():
        for path in sorted(folder.glob("*-" + tag + ".npz")):
            model = path.stem.removesuffix("-" + tag)
            data = np.load(path)
            valid, truth, final = [data[k] for k in ("valid", "truth", "final")]
            ticks = {k: data[k] for k in ORDERS}
            n = int(ticks["patch"].max())
            for offset in (0, 16):

                def blocks(x):
                    if offset == 0:
                        return split(x)
                    return (
                        x[:, 16:112, 16:112]
                        .reshape(-1, 3, 32, 3, 32)
                        .transpose(0, 1, 3, 2, 4)
                        .reshape(-1, 1024)
                    )

                side = 4 if offset == 0 else 3
                e = blocks(valid & truth).sum(1) >= 32
                tp = blocks(valid & truth & final).sum(1)
                fp = blocks(valid & ~truth & final).sum(1)
                fn = blocks(valid & truth & ~final).sum(1)
                pos = [
                    (y + offset + 32 * j, x + offset + 32 * i)
                    for y, _, x, _ in cfg["boxes"]
                    for j in range(side)
                    for i in range(side)
                ]
                finish = {k: blocks(x).max(1).astype(int) for k, x in ticks.items()}
                for k, t in finish.items():
                    chosen = e & (t <= n // 2)
                    coords = {xy for xy, yes in zip(pos, chosen, strict=True) if yes}
                    pairs = sum(
                        ((y + 32, x) in coords) + ((y, x + 32) in coords)
                        for y, x in coords
                    )
                    for control in ("weight", "area"):
                        base = finish[control]
                        gain = chosen & (base > n // 2)
                        loss = e & (base <= n // 2) & ~chosen
                        rows.append(
                            dict(
                                model=model,
                                surface=tag,
                                offset=offset,
                                order=k,
                                control=control,
                                total=n,
                                eligible=int(e.sum()),
                                sooner=int((e & (t < base)).sum()),
                                later=int((e & (t > base)).sum()),
                                rank_sum=int(t[e].sum()),
                                complete=int(chosen.sum()),
                                adjacent_pairs=pairs,
                                gained=int(gain.sum()),
                                lost=int(loss.sum()),
                                hits=int((gain & (tp > 0)).sum()),
                                extra_tp=int(tp[gain].sum()),
                                extra_fp=int(fp[gain].sum()),
                                extra_fn=int(fn[gain].sum()),
                            )
                        )
    write(folder / "patch_audit.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    audit(p.parse_args().folder)
