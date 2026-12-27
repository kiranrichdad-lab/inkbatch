import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench.vc_focus import Geometry, encode, wait_for_box
from inkbatch import Surface


class NativeSelectionTests(unittest.TestCase):
    def setUp(self):
        self.g = Geometry(
            [[256, 384, 128, 256], [256, 384, 256, 384], [384, 512, 128, 256]]
        )
        self.assertEqual((self.g.oy, self.g.ox), (128, 0))
        self.assertEqual(self.g.coords(0), (128, 128, 0, 255, 255, 16))
        self.s = {
            "active": "CT",
            "enabled": True,
            "low": [128, 128, 0],
            "high": [255, 255, 16],
        }

    def test_inclusive_edges_and_xyz(self):
        self.assertEqual(self.g.resolve(self.s, "CT"), 0)
        for i in range(3):
            p = self.g.coords(i)
            self.assertEqual(
                self.g.resolve(dict(self.s, low=list(p[:3]), high=list(p[3:])), "CT"), i
            )
        self.assertEqual(
            self.g.resolve(dict(self.s, low=[256, 128, 8], high=[256, 128, 8]), "CT"), 1
        )
        self.assertEqual(
            self.g.resolve(dict(self.s, low=[128, 256, 8], high=[128, 256, 8]), "CT"), 2
        )

    def test_refuses_invalid_selections(self):
        for change in [
            dict(enabled=False),
            dict(active="Other"),
            dict(low=[0, 0]),
            dict(high=None),
            dict(high=[256, 255, 16]),
            dict(low=[-1, 0, 0]),
            dict(low=[10, 10, 8], high=[9, 20, 10]),
            dict(high=[127, 127, 17]),
            dict(low=[True, 0, 0]),
            dict(low=[float("nan"), 0, 0]),
            dict(high=[1, float("inf"), 1]),
            dict(low=[270, 270, 0], high=[280, 280, 16]),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.g.resolve(dict(self.s, **change), "CT")

    def test_reject_bad_geometry(self):
        for boxes in [
            [],
            [[0, 128, 1, 129]],
            [[0, 127, 0, 128]],
            [[0, 128, 0, 128]] * 2,
        ]:
            with self.assertRaises(ValueError):
                Geometry(boxes)

    def test_codes_and_padding(self):
        with tempfile.TemporaryDirectory() as root:
            a = np.stack([np.full((128, 128), v, "u1") for v in (0, 127, 255)])
            p = self.g.export(Path(root), "state", encode(a))
            z = Surface(p / "0", allow_missing=True)
            for i, v in enumerate([32, 127, 255]):
                y, b, x, r = self.g.local[i]
                self.assertTrue(np.all(z[:, y:b, x:r] == v))
            self.assertFalse(z[:, 256:384, 256:384].any())
            self.assertEqual(json.loads((p / "meta.json").read_text())["slices"], 17)
            with self.assertRaises(FileExistsError):
                self.g.export(Path(root), "state", a)

    def test_watcher_ignores_raced_save(self):
        with tempfile.TemporaryDirectory() as root:
            picker = Path(root)
            p = picker / "inkbatch.vcproj"
            p.write_text("first")

            def read(tool, op, path):
                if p.read_text() == "first":
                    p.write_text("second")
                    return self.s
                return dict(self.s, low=[256, 128, 0], high=[265, 133, 16])

            with patch("bench.vc_focus.invoke", read):
                self.assertEqual(
                    wait_for_box(None, picker, self.g, "CT", timeout=1, interval=0), 1
                )
            with self.assertRaises(TimeoutError):
                wait_for_box(None, picker, self.g, "CT", timeout=0)


if __name__ == "__main__":
    unittest.main()
