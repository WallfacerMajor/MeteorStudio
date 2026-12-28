import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

from experiments.winter_milky_way.prepare_sample import blend_display
from experiments.winter_milky_way.stack_sequence import locate_common_crop, recompose, validate_sequence


class StackSequenceTests(unittest.TestCase):
    def test_explicit_sequence_uses_capture_order(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"frame{i}.ARW" for i in (3, 1, 2)]
            for path in paths:
                path.write_bytes(b"test")
            with patch("experiments.winter_milky_way.stack_sequence.exif",
                       side_effect=lambda path: {"captured": f"2026:01:01 00:00:{path.stem[-1]}0"}):
                ordered, _ = validate_sequence(paths)
            self.assertEqual([path.name for path in ordered], ["frame1.ARW", "frame2.ARW", "frame3.ARW"])

    def test_siril_common_crop_located_by_pixels(self):
        with tempfile.TemporaryDirectory() as directory:
            rng = np.random.default_rng(21)
            full = rng.integers(0, 2000, (320, 480, 3), dtype=np.uint16)
            for x, y in ((25, 35), (190, 90), (340, 120), (420, 270)):
                full[y-2:y+3, x-2:x+3] += 20000
            crop = (13, 7, 450, 300)
            root = Path(directory)
            tifffile.imwrite(root / "full.tif", full, photometric="rgb")
            tifffile.imwrite(root / "min.tif", full[7:307, 13:463], photometric="rgb")
            self.assertEqual(locate_common_crop(root / "full.tif", root / "min.tif"), crop)

    def test_recompose_restarts_from_immutable_layers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sky = np.full((24, 32, 3), 30000, np.uint16)
            ground = np.full((24, 32, 3), 7000, np.uint16)
            tifffile.imwrite(root / "sky.tif", sky, photometric="rgb")
            tifffile.imwrite(root / "ground.tif", ground, photometric="rgb")
            sidecar = {"kind": "winter_siril_stack", "schema": 1,
                       "crop_xywh": [0, 0, 32, 24], "source_shape": [24, 32],
                       "sources": ["placeholder.ARW"], "reference_index_1based": 1,
                       "reference_index_current": 1, "gains": [1, 1, 1],
                       "sky_layer": "sky.tif", "reference_layer": "ground.tif",
                       "base_image": "base.tif", "default_ground_mask": "default.tif",
                       "current_image": "base.tif", "current_ground_mask": "default.tif", "versions": []}
            (root / "winter-stack.json").write_text(json.dumps(sidecar), encoding="utf-8")
            first_mask = np.full((24, 32), 255, np.uint8)
            first_mask[4:10, 5:15] = 0
            recompose(root, first_mask)
            second_mask = np.full((24, 32), 255, np.uint8)
            second_mask[14:18, 20:25] = 128
            second = tifffile.imread(recompose(root, second_mask))
            np.testing.assert_array_equal(second[:10, :15], ground[:10, :15])
            self.assertTrue(np.all(second[14:18, 20:25] > 7000))
            self.assertTrue(np.all(second[14:18, 20:25] < 30000))
            updated = json.loads((root / "winter-stack.json").read_text(encoding="utf-8"))
            self.assertEqual(len(updated["versions"]), 2)
            self.assertEqual(updated["current_image"], updated["versions"][-1]["image"])
            zero = np.zeros((2, 2), np.float32)
            np.testing.assert_array_equal(blend_display(sky[:2, :2], ground[:2, :2], zero), ground[:2, :2])


if __name__ == "__main__":
    unittest.main()
