import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from inkbatch import Engine, Surface, plan


def fake(batch):
    """Nonlinear context-dependent output for numerical regression tests only."""
    return (1 / (1 + np.exp(-batch.mean(axis=2)))).astype("f")


def reference(a, t, s):
    # Brute-force full frame. Tests do not call the planner to form the oracle.
    h, w = a.shape[1:]

    def grid(n):
        vals = list(range(0, n - t + 1, s))
        last = max(0, n - t)
        return vals if vals and vals[-1] == last else vals + [last]

    win = np.hanning(t).astype("f")
    win = np.maximum(np.outer(win, win), 0.001)
    acc, wei = np.zeros((2, h, w), "f")
    for y in grid(h):
        for x in grid(w):
            q = a[:, y : y + t, x : x + t]
            d, m, n = q.shape
            slab = np.zeros((d, t, t), "f")
            slab[:, :m, :n] = q
            v = (slab - slab.mean()) / max(float(slab.std()), 1e-6)
            z = fake(v[None, None])[0, 0, :m, :n]
            acc[y : y + m, x : x + n] += z * win[:m, :n]
            wei[y : y + m, x : x + n] += win[:m, :n]
    return acc / wei


class Regression(unittest.TestCase):
    def test_random_rectangle_equivalence(self):
        g = np.random.default_rng(5283)
        for h, w in [(1, 2), (6, 7), (21, 31), (40, 17), (43, 45), (16, 16)]:
            a = g.integers(0, 256, (5, h, w), dtype="u1")
            for s in [2, 5, 8]:
                engine = Engine(fake, tile=8, stride=s)
                box = [(h - 1, h, w - 1, w), (0, 1, 0, 1), (0, 1, 0, 1)]
                for _ in range(30):
                    y = int(g.integers(h))
                    x = int(g.integers(w))
                    box.append(
                        (
                            y,
                            int(g.integers(y + 1, h + 1)),
                            x,
                            int(g.integers(x + 1, w + 1)),
                        )
                    )
                oracle = reference(a, 8, s)
                for roi, p in zip(box, engine.run(a, box), strict=True):
                    y, b, x, r = roi
                    np.testing.assert_array_equal(p, oracle[y:b, x:r])
                self.assertEqual(engine.stats.union_tiles, engine.stats.model_calls)

    def test_no_enclosing_rectangle(self):
        class Sparse:
            shape = (17, 10**9, 10**9)

            def __getitem__(self, key):
                _, y, x = key
                return np.ones((17, y.stop - y.start, x.stop - x.start), "u1")

        e = Engine(fake)
        out = e.run(Sparse(), [(0, 1, 0, 1), (10**9 - 1, 10**9, 10**9 - 1, 10**9)])
        self.assertEqual(e.stats.model_calls, 2)
        self.assertEqual(e.stats.peak_live_regions, 1)
        self.assertEqual(len(out), 2)

    def test_edit_and_evict(self):
        a = np.arange(3 * 20 * 20, dtype="f").reshape(3, 20, 20)
        boxes = [(0, 20, 0, 20)]
        eng = Engine(fake, tile=8, stride=6, cache_tiles=12)
        original = eng.run(a, boxes)[0]
        np.testing.assert_array_equal(original, eng.run(a, boxes)[0])
        self.assertEqual(eng.stats.model_calls, 0)
        a[1, 6, 6] += 101
        updated = eng.run(a, boxes)[0]
        self.assertEqual(eng.stats.model_calls, 4)
        np.testing.assert_array_equal(updated, reference(a, 8, 6))
        self.assertFalse(np.array_equal(original, updated))
        e = Engine(fake, tile=8, stride=6, cache_tiles=1)
        for _ in range(2):
            np.testing.assert_array_equal(e.run(a, boxes)[0], updated)
            self.assertEqual(e.stats.model_calls, 9)

    def test_input_validation(self):
        for box in [
            (1, 1, 0, 3),
            (-1, 1, 0, 3),
            (1.0, 2, 0, 3),
            (True, 2, 0, 3),
            (0, 1, 0, 11),
        ]:
            with self.assertRaises(ValueError):
                plan((10, 10), [box])
        with self.assertRaises(ValueError):
            Engine(fake, stride=257)
        self.assertEqual(Engine(fake).run(np.zeros((3, 4, 5)), []), [])
        for fn in [
            lambda x: x,
            lambda x: x.mean(axis=2) + np.inf,
            lambda x: x.mean(axis=2) + 2,
        ]:
            with self.assertRaises(ValueError):
                Engine(fn).run(np.zeros((3, 4, 5)), [(1, 2, 1, 2)])

    def test_zarr_boundary(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            md = dict(
                zarr_format=2,
                shape=[109, 5, 5],
                chunks=[109, 4, 4],
                dtype="|u1",
                compressor=None,
                fill_value=0,
                order="C",
            )
            (root / ".zarray").write_text(json.dumps(md))
            z = np.broadcast_to(np.arange(109, dtype="u1")[:, None, None], (109, 4, 4))
            z.tofile(root / "0.0.0")
            s = Surface(root, pool109=True)
            np.testing.assert_array_equal(s[:, 1:3, 1:3][:, 0, 0], np.arange(22, 87, 4))
            with self.assertRaises(FileNotFoundError):
                s[:, 3:5, 3:5]
            f = Surface(root, pool109=True, allow_missing=True)
            self.assertEqual(f[:, 3:5, 3:5][8].tolist(), [[54, 0], [0, 0]])
            self.assertEqual(len(f.missing), 3)
            f.clear()
            self.assertFalse(f.missing)


if __name__ == "__main__":
    unittest.main()
