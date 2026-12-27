"""Use evidence from completed tiles to choose between equal-area candidates."""

import numpy as np


class PatchQueue:
    """Per-region 32-square hints. They select work and never enter stitching."""

    def __init__(self, boxes, visits, tile):
        self.area = {}
        self.parts = {}
        self.hints = [
            np.zeros(((b - y + 31) // 32, (r - x + 31) // 32), dtype=np.int32)
            for y, b, x, r in boxes
        ]
        for pos, ids in visits.items():
            j, i = pos
            self.area[pos] = 0
            self.parts[pos] = []
            for k in ids:
                y, b, x, r = boxes[k]
                a, e = max(y, j), min(b, j + tile)
                c, f = max(x, i), min(r, i + tile)
                self.area[pos] += (e - a) * (f - c)
                rows = slice((a - y) // 32, (e - y + 31) // 32)
                cols = slice((c - x) // 32, (f - x + 31) // 32)
                # Reductions start on the clipped edge and each ROI grid line.
                sy = [0, *range(32 - (a - y) % 32, e - a, 32)]
                sx = [0, *range(32 - (c - x) % 32, f - c, 32)]
                self.parts[pos].append(
                    (
                        self.hints[k][rows, cols],
                        np.s_[a - j : e - j, c - i : f - i],
                        sy,
                        sx,
                    )
                )

    def observe(self, pos, scores):
        pos_mask = scores >= np.float32(0.5)
        for hint, src, sy, sx in self.parts[pos]:
            counts = np.add.reduceat(pos_mask[src], sy, axis=0, dtype=np.int32)
            counts = np.add.reduceat(counts, sx, axis=1, dtype=np.int32)
            # Do not add overlapping tiles' observations of the same mark.
            np.maximum(hint, counts, out=hint)

    def rank(self, pos):
        support = sum(int(a.sum()) for a, *_ in self.parts[pos])
        return (-self.area[pos], -support, pos)
