import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from inkbatch import Engine, Refresh, Surface, exposure


def predict(x):
    return (1 / (1 + np.exp(-x.mean(axis=2)))).astype("f")


class TestRefresh(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.meta = self.root / ".zarray"
        self.meta.write_text(
            json.dumps(
                dict(
                    zarr_format=2,
                    shape=[2, 13, 17],
                    chunks=[2, 4, 4],
                    order="C",
                    compressor=None,
                    fill_value=0,
                    dtype="|u1",
                )
            )
        )
        rng = np.random.default_rng(42)
        for y in range(4):
            for x in range(5):
                rng.integers(0, 256, (2, 4, 4), dtype="u1").tofile(
                    self.root / f"0.{y}.{x}"
                )
        self.src = Surface(self.root, allow_missing=True)
        self.boxes = [[0, 3, 0, 3], [11, 13, 15, 17], [0, 3, 0, 3], [0, 13, 0, 17]]
        self.live = Refresh(self.src, predict, self.boxes, tile=8, stride=6)
        self.target = self.root / "0.1.1"

    def test_outside_direct_footprint(self):
        cold = self.live.refresh()
        self.assertEqual(cold.model_calls, 6)
        # An output edit must not mutate the private cache.
        cached = cold.scores[0].copy()
        cold.scores[0].fill(0)
        warm = self.live.refresh()
        self.assertEqual((warm.loads, warm.model_calls), (0, 0))
        np.testing.assert_array_equal(warm.scores[0], cached)
        self.target.rename(self.root / "waiting")
        gap = self.live.refresh()
        self.assertEqual(gap.changed, ("0.1.1",))
        self.assertEqual(gap.model_calls, 4)
        self.assertTrue(gap.exposed[0].all())
        self.assertFalse(gap.exposed[1].any())
        self.assertTrue(np.any(gap.scores[0] != cached))
        np.testing.assert_array_equal(gap.scores[0], gap.scores[2])
        (self.root / "waiting").rename(self.target)
        fixed = self.live.refresh()
        self.assertEqual(fixed.model_calls, 4)
        self.assertEqual(fixed.missing, ())
        for a, b in zip(fixed.scores, warm.scores, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_all_positions_vs_brute_force(self):
        for key in sorted(self.root.glob("0.*.*")):
            _, y, x = map(int, key.name.split("."))
            expected = np.zeros((13, 17), bool)
            for j in (0, 5):
                for i in (0, 6, 9):
                    if (
                        j < y * 4 + 4
                        and j + 8 > y * 4
                        and i < x * 4 + 4
                        and i + 8 > x * 4
                    ):
                        expected[j : j + 8, i : i + 8] = True
            mask = exposure(self.src, self.boxes[3], {key.name}, tile=8, stride=6)
            np.testing.assert_array_equal(mask, expected)
            key.rename(self.root / "waiting")
            gap = self.live.refresh()
            oracle = Engine(predict, tile=8, stride=6).run(
                Surface(self.root, allow_missing=True), self.boxes
            )
            for a, b in zip(gap.scores, oracle, strict=True):
                np.testing.assert_array_equal(a, b)
            (self.root / "waiting").rename(key)

    def test_atomic_replacement_and_failed_pass(self):
        self.live.refresh()
        new = self.root / "new"
        new.write_bytes(bytes(32))
        new.replace(self.target)
        self.assertEqual(self.live.refresh().model_calls, 4)
        self.target.write_bytes(b"x")
        with self.assertRaises(ValueError):
            self.live.refresh()
        self.target.write_bytes(bytes(32))
        self.assertEqual(self.live.refresh().model_calls, 6)
        self.assertEqual(self.live.refresh(force=True).model_calls, 6)
        self.meta.write_text("{}")
        with self.assertRaises(RuntimeError):
            self.live.refresh()

    def test_metadata_change_during_inference(self):
        def write_once(x):
            if self.target.exists():
                self.target.rename(self.root / "waiting")
            return predict(x)

        session = Refresh(self.src, write_once, self.boxes, tile=8, stride=6)
        with self.assertRaises(RuntimeError):
            session.refresh()
        self.assertEqual(session.refresh().model_calls, 6)

    def test_strict_mode_and_cap(self):
        with self.assertRaises(ValueError):
            Refresh(self.src, predict, self.boxes, tile=8, stride=6, max_tiles=5)
        strict = Refresh(Surface(self.root), predict, self.boxes, tile=8, stride=6)
        strict.refresh()
        self.target.rename(self.root / "waiting")
        with self.assertRaises(FileNotFoundError):
            strict.refresh()

    def test_bounds_for_every_single_gap(self):
        original = self.live.refresh()
        for key in sorted(self.root.glob("0.*.*")):
            key.rename(self.root / "waiting")
            bounds = self.live.bounds()
            self.assertEqual(bounds.model_calls + bounds.skipped, 6)
            self.assertTrue(bounds.skipped)
            self.assertFalse(self.src.missing)
            for trial in [original, self.live.refresh()]:
                for k, scores in enumerate(trial.scores):
                    self.assertTrue(np.all(bounds.lower[k] <= scores))
                    self.assertTrue(np.all(bounds.upper[k] >= scores))
                    for t in (0.0, 0.35, 0.5, 0.9, 1.0):
                        d = bounds.decisions(t)[k]
                        self.assertTrue(
                            np.all((d == 127) | ((d == 255) == (scores >= t)))
                        )
            (self.root / "waiting").rename(key)
        self.assertEqual(self.live.bounds().skipped, 0)

    def test_no_evidence_does_not_mean_negative(self):
        for key in self.root.glob("0.*.*"):
            key.unlink()

        def forbid(x):
            raise AssertionError("predictor saw incomplete input")

        bounds = Refresh(self.src, forbid, self.boxes, tile=8, stride=6).bounds()
        self.assertEqual(bounds.loads, 0)
        self.assertEqual(bounds.model_calls, 0)
        for d in bounds.decisions():
            self.assertTrue(np.all(d == 127))
        with self.assertRaises(ValueError):
            bounds.decisions(float("nan"))

    def test_threshold_ties(self):
        from inkbatch import Bounds

        f = Bounds(
            (np.array([0.5, 0.1, 0.1], "f"),),
            (np.array([0.8, 0.5, 0.49], "f"),),
            (),
            1,
            1,
            1,
        )
        self.assertEqual(f.decisions()[0].tolist(), [255, 127, 0])
