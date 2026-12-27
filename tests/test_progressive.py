import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from inkbatch import Engine, Surface
from inkbatch.progressive import Progressive


class TestProgressive(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / ".zarray").write_text(
            json.dumps(
                dict(
                    shape=[2, 13, 17],
                    chunks=[2, 4, 4],
                    zarr_format=2,
                    order="C",
                    compressor=None,
                    dtype="|u1",
                    fill_value=0,
                )
            )
        )
        rand = np.random.default_rng(77)
        for y in range(4):
            for x in range(5):
                rand.integers(0, 256, (2, 4, 4), dtype="u1").tofile(
                    self.root / f"0.{y}.{x}"
                )
        self.src = Surface(self.root)
        self.boxes = [[0, 13, 0, 17], [1, 9, 6, 12], [12, 13, 15, 17], [1, 9, 6, 12]]
        self.calls = 0
        self.key = self.root / "0.0.0"

    def predict(self, x):
        self.calls += 1
        return (1 / (1 + np.exp(-x.mean(axis=2)))).astype("f")

    def session(self, **kwargs):
        return Progressive(
            self.src, self.predict, self.boxes, tile=8, stride=6, **kwargs
        )

    def test_all_prefixes_and_orders(self):
        final = Engine(self.predict, tile=8, stride=6).run(self.src, self.boxes)
        for order in ("raster", "area", "weight", "patch"):
            run = self.session(order=order)
            self.calls = 0
            self.assertEqual(len(set(run.order)), 6)
            prev = None
            for count in range(7):
                b = run.advance(count)
                self.assertEqual(self.calls, count)
                self.assertEqual(b.model_calls, count)
                self.assertEqual(b.skipped, 6 - count)
                for k, a in enumerate(final):
                    self.assertTrue(np.all((b.lower[k] <= a) & (a <= b.upper[k])))
                    if prev:
                        self.assertTrue(np.all(prev.lower[k] <= b.lower[k]))
                        self.assertTrue(np.all(prev.upper[k] >= b.upper[k]))
                    if count == 6:
                        np.testing.assert_array_equal(b.upper[k], a)
                        np.testing.assert_array_equal(b.lower[k], a)
                    for t in (0, 0.2, 0.5, 0.95, 1):
                        d = b.decisions(t)[k]
                        self.assertTrue(np.all((d == 127) | ((d == 255) == (a >= t))))
                prev = b

    def test_budget_and_mutable_return(self):
        run = self.session()
        for n in (-1, True, 1.5, 7):
            with self.assertRaises(ValueError):
                run.advance(n)
        frame = run.advance(3)
        copy = frame.lower[0].copy()
        frame.lower[0].fill(-1)
        np.testing.assert_array_equal(run.advance(3).lower[0], copy)
        self.assertEqual(self.calls, 3)
        with self.assertRaises(ValueError):
            run.advance(2)
        with self.assertRaises(ValueError):
            self.session(order="unknown")
        with self.assertRaises(ValueError):
            self.session(max_tiles=2)

    def test_missing_requires_explicit_fill(self):
        self.key.unlink()
        with self.assertRaises(FileNotFoundError):
            self.session()
        self.src = Surface(self.root, allow_missing=True)
        with self.assertRaises(ValueError):
            self.session()
        run = self.session(pin_fill=True)
        self.assertEqual(run.advance(1).missing, ("0.0.0",))
        self.key.write_bytes(bytes(32))
        with self.assertRaises(RuntimeError):
            run.advance(2)

    def test_atomic_change_between_passes(self):
        run = self.session()
        run.advance(2)
        other = self.root / "other"
        other.write_bytes(bytes(32))
        other.replace(self.key)
        with self.assertRaises(RuntimeError):
            run.advance(3)
        with self.assertRaises(RuntimeError):
            run.advance(4)

    def test_midpass_change(self):
        def mutate(x):
            other = self.root / "other"
            other.write_bytes(bytes(32))
            other.replace(self.key)
            return self.predict(x)

        run = Progressive(self.src, mutate, self.boxes, tile=8, stride=6)
        with self.assertRaises(RuntimeError):
            run.advance(1)

    def test_threshold_equality_and_padded_tile(self):
        run = Progressive(
            self.src,
            lambda x: np.full((1, 1, 20, 20), 0.5, "f"),
            self.boxes,
            tile=20,
            stride=16,
        )
        self.assertTrue(np.all(run.advance(0).decisions()[0] == 127))
        self.assertTrue(np.all(run.advance(1).decisions()[0] == 255))

    def test_incremental_matches_one_pass(self):
        a, b = self.session(order="patch"), self.session(order="patch")
        for i in range(1, 7):
            processed = a.order[: i - 1]
            result = a.advance(i)
            self.assertEqual(a.order[: i - 1], processed)
        full = b.advance(6)
        self.assertEqual(a.order, b.order)
        for x, y in zip(result.lower, full.lower, strict=True):
            np.testing.assert_array_equal(x, y)

    def test_focus_and_clear(self):
        for mode in ("patch", "weight", "area", "raster"):
            run = self.session(order=mode)
            run.advance(1)
            old = run.order
            n = run.prioritize(2)
            self.assertEqual(run.order[0], old[0])
            self.assertEqual(
                n, len({t for t in old[1:] if 2 in run._session._visits[t]})
            )
            self.assertEqual(run.prioritize(None), 0)
            self.assertEqual(run.order, old)
            run.prioritize(1)
            self.assertEqual(run.prioritize(2), n)
            frame = run.advance(1 + n)
            np.testing.assert_array_equal(frame.lower[2], frame.upper[2])
            self.assertEqual(run.prioritize(2), 0)
            final = run.advance(6)
            self.assertEqual(final.model_calls, 6)
            np.testing.assert_array_equal(frame.lower[2], final.lower[2])
            for invalid in (-1, True, 4, 1.0):
                with self.assertRaises(ValueError):
                    run.prioritize(invalid)

    def test_patch_hints_choose_only_between_ties(self):
        from inkbatch.patch import PatchQueue

        # One completed patch contains a mark on the right. Of two equal-area
        # neighbours the right-hand one gets the next call.
        boxes = [(0, 64, 0, 128)]
        queue = PatchQueue(boxes, {(0, i): [0] for i in [0, 32, 64, 96]}, 64)
        self.assertLess(queue.rank((0, 0)), queue.rank((0, 64)))
        scores = np.zeros((64, 64), "f")
        scores[0:32, 32:] = 0.5
        queue.observe((0, 32), scores)
        self.assertLess(queue.rank((0, 64)), queue.rank((0, 0)))
        self.assertLess(queue.rank((0, 0)), queue.rank((0, 96)))
        queue.observe((0, 32), scores)
        self.assertEqual(queue.hints[0].sum(), 1024)

    def test_patch_hints_against_pixel_loop(self):
        from inkbatch.core import plan
        from inkbatch.patch import PatchQueue

        boxes, visits = plan(
            (175, 201), [(3, 156, 30, 201), (0, 172, 0, 131), (12, 25, 4, 6)], 69, 46
        )
        queue = PatchQueue(boxes, visits, 69)
        expected = [np.zeros_like(a) for a in queue.hints]
        rng = np.random.default_rng(331)
        for (j, i), ids in visits.items():
            tile = rng.random((69, 69), dtype="f")
            queue.observe((j, i), tile)
            for k in ids:
                y, b, x, r = boxes[k]
                counts = np.zeros_like(expected[k])
                for a, c in zip(*np.where(tile >= 0.5), strict=True):
                    if y <= j + a < b and x <= i + c < r:
                        counts[(j + a - y) // 32, (i + c - x) // 32] += 1
                np.maximum(expected[k], counts, out=expected[k])
                np.testing.assert_array_equal(expected[k], queue.hints[k])
